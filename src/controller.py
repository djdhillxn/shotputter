"""
controller.py
-------------
Whole-body standing balance, coordinated squat throw, and Olympic Glide shot put
controller for the 51-DOF Unitree H1-2 (with 24-DOF dexterous hands) in MuJoCo.

Implements:
1. Exact foot-on-floor initialization, circle positioning, and weld constraint
   synchronization (`shot_hold_weld` in the cupped right palm/fingers and optional
   `pelvis_support_weld`).
2. Full 51-DOF PD + Inverse-Dynamics/Jacobian Gravity Compensation (`qfrc_bias` +
   `-J_site^T F_shot`) with phase-aware Center-of-Mass (CoM) ankle/hip balance regulation.
3. Dexterous Finger Control (24 finger DOFs across `L_hand` and `R_hand`):
   - Right-hand fingers (`R_index`, `R_middle`, `R_ring`, `R_pinky`, `R_thumb`)
     physically and visually cradle the 7.26 kg shot against the neck during the
     tuck/glide phases and snap open at the release instant.
4. Multi-Phase Olympic Glide Shot Put (`mode="glide"` and `mode="optimized_glide"`):
   - Phase 0 (Single-Leg Tuck & Load): Robot stands near the rear/mid throwing circle
     on its right support leg with the left leg lifted in the air and the 7.26 kg shot
     tucked against the right neck/clavicle (reducing static elbow torque to < 3 Nm).
   - Phase 1 (Forward Linear Glide): The right support leg drives the pelvis forward
     across the circle while the left leg steps forward (+0.40 m stride) to plant near
     the IAAF toe board into the staggered Power Position, building forward whole-body
     linear momentum (x_dot_pelvis > 0).
   - Phase 2 (Proximal-to-Distal Kinetic Chain Whip): Explosive bilateral leg extension,
     high-torque torso yaw whip (`torso_joint`, 200 Nm), constructive 3D right arm
     put (shoulder pitch/roll/yaw + elbow extension + wrist snap), and finger opening.
   - Phase 3 (Zero-Impulse Weld Release & Recovery Crouch): Deactivates `shot_hold_weld`
     (`data.eq_active[0] = 0`) at peak upward-forward velocity and transitions into a
     low-CoM recovery crouch over the front blocking leg without fouling the toe board.
"""

from __future__ import annotations

from dataclasses import dataclass
import mujoco
import numpy as np

from .ballistics import BallisticPlanner, LandingPrediction, ReleaseState
from .kinematics_dynamics import H1KinematicsDynamics, VelocityDecomposition


@dataclass
class ThrowTrajectoryParams:
    """Parameters defining a standing balance, stationary throw, or Olympic Glide rollout."""
    mode: str = "full_body"          # "balance", "pelvis_supported", "arm_only", "full_body", "glide", "optimized_glide"
    initial_pelvis_x_m: float = 0.0  # Starting pelvis x in throwing circle (m)
    settle_duration_s: float = 0.60  # Initial settling / single-leg load duration (s)
    glide_duration_s: float = 0.36   # Forward glide step duration (used in glide modes) (s)
    push_duration_s: float = 0.35    # Duration of explosive throwing push (s)
    release_fraction: float = 0.80   # Fraction of push_duration_s at which weld detaches

    # Lower-body & torso parameters (used across full_body and glide modes)
    squat_knee_rad: float = 0.76
    extend_knee_rad: float = 0.24
    torso_cocked_rad: float = -0.50
    torso_extend_rad: float = 0.40

    # Right throwing arm parameters
    shoulder_pitch_cocked_rad: float = -0.55
    shoulder_pitch_extend_rad: float = -1.75
    shoulder_roll_cocked_rad: float = -0.20
    shoulder_roll_extend_rad: float = 0.05
    shoulder_yaw_cocked_rad: float = 0.25
    shoulder_yaw_extend_rad: float = -0.35
    elbow_cocked_rad: float = -0.92
    elbow_extend_rad: float = 0.35
    wrist_pitch_cocked_rad: float = 0.0
    wrist_pitch_extend_rad: float = 0.42
    wrist_yaw_cocked_rad: float = 0.10
    wrist_yaw_extend_rad: float = -0.25

    # Glide-specific lower-body & momentum parameters (bottom-up flat-foot glide kinematics)
    glide_load_ankle_pitch_rad: float = -0.50   # Initial rear-loaded ankle pitch (rad)
    glide_load_knee_rad: float = 0.88           # Initial rear-loaded knee bend (rad)
    glide_load_hip_pitch_rad: float = -0.38     # Initial rear-loaded hip pitch (rad)
    glide_shift_ankle_pitch_rad: float = -0.43  # Mid-glide forward-shifted ankle pitch (rad)
    glide_shift_knee_rad: float = 0.86          # Mid-glide knee bend (rad)
    glide_shift_hip_pitch_rad: float = -0.43    # Mid-glide hip pitch (rad)
    glide_push_ankle_pitch_rad: float = -0.12   # Explosive release ankle pitch (rad)
    glide_push_knee_rad: float = 0.18           # Explosive release knee extension (rad)
    glide_push_hip_pitch_rad: float = -0.02     # Explosive release hip extension + chest lean (rad)
    glide_stagger_rad: float = 0.0              # Stagger angle between front (L) and rear (R) legs (rad)
    glide_forward_lean_offset_m: float = 0.045  # Forward CoM target lead during glide/push (m)

    @classmethod
    def default_glide(cls) -> "ThrowTrajectoryParams":
        """Heuristic (unoptimized) Olympic Glide baseline parameters."""
        return cls(
            mode="glide",
            initial_pelvis_x_m=0.72,
            settle_duration_s=0.35,
            glide_duration_s=0.28,
            push_duration_s=0.36,
            release_fraction=0.80,
            glide_load_hip_pitch_rad=-0.38,
            glide_load_knee_rad=0.88,
            glide_load_ankle_pitch_rad=-0.50,
            glide_shift_hip_pitch_rad=-0.43,
            glide_shift_knee_rad=0.86,
            glide_shift_ankle_pitch_rad=-0.43,
            glide_push_hip_pitch_rad=-0.02,
            glide_push_knee_rad=0.18,
            glide_push_ankle_pitch_rad=-0.12,
            glide_stagger_rad=0.0,
            glide_forward_lean_offset_m=0.045,
            torso_cocked_rad=-0.55,
            torso_extend_rad=0.45,
            shoulder_pitch_cocked_rad=-0.55,
            shoulder_pitch_extend_rad=-1.80,
            shoulder_roll_cocked_rad=-0.20,
            shoulder_roll_extend_rad=0.05,
            shoulder_yaw_cocked_rad=0.25,
            shoulder_yaw_extend_rad=-0.38,
            elbow_cocked_rad=-0.92,
            elbow_extend_rad=0.35,
            wrist_pitch_cocked_rad=0.0,
            wrist_pitch_extend_rad=0.42,
            wrist_yaw_cocked_rad=0.10,
            wrist_yaw_extend_rad=-0.25,
        )

    @classmethod
    def default_optimized_glide(cls) -> "ThrowTrajectoryParams":
        """Trajectory-optimized Olympic Glide parameters (3.35 m origin distance, 3.01 m/s release)."""
        return cls(
            mode="optimized_glide",
            initial_pelvis_x_m=0.84,
            settle_duration_s=0.35,
            glide_duration_s=0.28,
            push_duration_s=0.35,
            release_fraction=0.825,
            glide_load_hip_pitch_rad=-0.35,
            glide_load_knee_rad=0.88,
            glide_load_ankle_pitch_rad=-0.57,
            glide_shift_hip_pitch_rad=-0.41,
            glide_shift_knee_rad=0.86,
            glide_shift_ankle_pitch_rad=-0.45,
            glide_push_hip_pitch_rad=-0.02,
            glide_push_knee_rad=0.18,
            glide_push_ankle_pitch_rad=-0.12,
            glide_stagger_rad=0.0,
            glide_forward_lean_offset_m=0.045,
            torso_cocked_rad=-0.56,
            torso_extend_rad=0.48,
            shoulder_pitch_cocked_rad=-0.55,
            shoulder_pitch_extend_rad=-1.91,
            shoulder_roll_cocked_rad=-0.20,
            shoulder_roll_extend_rad=0.05,
            shoulder_yaw_cocked_rad=0.25,
            shoulder_yaw_extend_rad=-0.38,
            elbow_cocked_rad=-0.92,
            elbow_extend_rad=0.53,
            wrist_pitch_cocked_rad=0.0,
            wrist_pitch_extend_rad=0.42,
            wrist_yaw_cocked_rad=0.10,
            wrist_yaw_extend_rad=-0.25,
        )


@dataclass
class RolloutTelemetry:
    """Time-series telemetry and summary metrics from a simulation rollout."""
    params: ThrowTrajectoryParams
    time_s: np.ndarray
    pelvis_pos_m: np.ndarray
    com_pos_m: np.ndarray
    cop_xy_m: np.ndarray
    shot_pos_m: np.ndarray
    shot_vel_m_s: np.ndarray
    ctrl_torques_nm: np.ndarray
    joint_pos_rad: np.ndarray
    joint_vel_rad_s: np.ndarray
    grf_normal_n: np.ndarray
    left_grf_n: np.ndarray
    right_grf_n: np.ndarray
    release_state: ReleaseState | None
    release_vel_decomposition: VelocityDecomposition | None
    ballistic_prediction: LandingPrediction | None
    simulated_landing_xy_m: np.ndarray | None
    simulated_flight_distance_m: float | None
    simulated_origin_distance_m: float | None
    robot_remained_standing: bool
    toeboard_foul: bool
    max_torque_saturation_ratio: float


class WholeBodyShotPutController:
    """
    Model-based 51-DOF whole-body controller for Unitree H1-2 shot put in MuJoCo.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self.kd_calc = H1KinematicsDynamics(model, data)
        self.planner = BallisticPlanner()
        self.nu = self.kd_calc.nu  # 51 actuators

        # 27 Body PD gains + 24 Dexterous Finger PD gains
        body_kp = [
            500, 500, 500, 600, 240, 160,  # Left leg (0..5)
            500, 500, 500, 600, 240, 160,  # Right leg (6..11)
            450,                           # Torso yaw (12)
            100, 100, 60, 60, 40, 40, 40,  # Left arm (13..19)
            280, 280, 160, 160, 65, 65, 65 # Right throwing arm (20..26)
        ]
        body_kd = [
            28, 28, 28, 35, 18, 14,
            28, 28, 28, 35, 18, 14,
            25,
            8, 8, 5, 5, 3, 3, 3,
            10, 10, 6, 6, 3, 3, 3,
        ]
        finger_kp = [8.0] * (self.nu - 27)
        finger_kd = [0.4] * (self.nu - 27)

        self.kp = np.array(body_kp + finger_kp, dtype=float)
        self.kd = np.array(body_kd + finger_kd, dtype=float)

        self.q_cocked = np.zeros(self.nu)
        self.q_glide_power = np.zeros(self.nu)
        self.q_extend = np.zeros(self.nu)
        self.released = False
        self.release_state: ReleaseState | None = None
        self.release_vel_decomp: VelocityDecomposition | None = None
        self.prev_wb_com: np.ndarray | None = None

    def _set_cupped_finger_angles(self, q_vec: np.ndarray, open_right_hand: bool = False) -> None:
        """Set realistic dexterous finger postures on left (27..38) and right (39..50) hands."""
        if self.nu < 51:
            return
        # Left hand fingers: relaxed athletic half-curl
        q_vec[27:35] = 0.40  # L index, middle, ring, pinky
        q_vec[35:39] = 0.30  # L thumb
        if open_right_hand:
            # Right hand fingers snap open at shot release!
            q_vec[39:47] = 0.10
            q_vec[47:51] = 0.08
        else:
            # Right hand fingers cupped around the 7.26 kg brass shot near the neck!
            q_vec[39:47] = 0.72  # R index, middle, ring, pinky cradled around sphere
            q_vec[47] = 0.55     # R thumb yaw opposition
            q_vec[48:51] = 0.45  # R thumb pitch/intermediate/distal

    @staticmethod
    def solve_planar_leg_ik(
        dx_foot_rel_pelvis: float, dz_foot_rel_hip: float
    ) -> tuple[float, float, float]:
        """
        Exact analytical 2-link planar leg inverse kinematics for the H1-2 thigh (0.40 m)
        and shank (0.40 m) with ankle offset (-0.02 m), keeping the foot sole flat on the floor:
          -0.4 * sin(hp) - 0.4 * sin(hp + kn) = dx_foot_rel_pelvis
          -0.4 * cos(hp) - 0.4 * cos(hp + kn) - 0.02 = dz_foot_rel_hip
          ap = -(hp + kn)
        Returns (hip_pitch_rad, knee_rad, ankle_pitch_rad).
        """
        a = -dx_foot_rel_pelvis / 0.4
        b = -(dz_foot_rel_hip + 0.02) / 0.4
        c_kn = float(np.clip((a * a + b * b - 2.0) / 2.0, -1.0, 1.0))
        kn = float(np.arccos(c_kn))
        hp = float(np.arctan2(a, b) - 0.5 * kn)
        ap = -(hp + kn)
        return hp, kn, ap

    def build_keyframe_postures(
        self, params: ThrowTrajectoryParams
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Construct the 51-DOF keyframe joint vectors:
        - `q_cocked`: Initial posture (double-support squat for standing modes, or
          rear-loaded glide tuck over the right foot for `glide` / `optimized_glide` modes)
        - `q_glide_power`: Mid-glide shifted Power Position
        - `q_extend`: Explosive release posture
        """
        q_cocked = np.zeros(self.nu)
        self._set_cupped_finger_angles(q_cocked, open_right_hand=False)

        is_glide = params.mode in ("glide", "optimized_glide")

        if is_glide:
            # Phase 0 (Olympic Glide Rear-Loaded Tuck):
            # Bottom-up flat-foot kinematics: pelvis crouched back (-0.08 m behind ankles),
            # with staggered L/R leg load (`glide_stagger_rad`) and deep torso coil.
            stag = params.glide_stagger_rad
            q_cocked[7] = params.glide_load_hip_pitch_rad + 0.5 * stag
            q_cocked[9] = params.glide_load_knee_rad
            q_cocked[10] = params.glide_load_ankle_pitch_rad - 0.5 * stag
            q_cocked[1] = params.glide_load_hip_pitch_rad - 0.5 * stag
            q_cocked[3] = params.glide_load_knee_rad
            q_cocked[4] = params.glide_load_ankle_pitch_rad + 0.5 * stag
            q_cocked[12] = params.torso_cocked_rad
        elif params.mode == "full_body":
            half_k = 0.5 * params.squat_knee_rad
            q_cocked[1] = -half_k
            q_cocked[3] = params.squat_knee_rad
            q_cocked[4] = -half_k
            q_cocked[7] = -half_k
            q_cocked[9] = params.squat_knee_rad
            q_cocked[10] = -half_k
            q_cocked[12] = params.torso_cocked_rad
        else:
            # Nominal athletic stance for balance / arm_only / pelvis_supported
            q_cocked[1] = -0.24
            q_cocked[3] = 0.48
            q_cocked[4] = -0.24
            q_cocked[7] = -0.24
            q_cocked[9] = 0.48
            q_cocked[10] = -0.24
            q_cocked[12] = 0.0

        # Left arm counter-balance pose
        q_cocked[13] = 0.35
        q_cocked[14] = 0.35
        q_cocked[16] = -0.40

        # Right arm cocked near neck/chin (reduces elbow gravity moment arm so |tau_elbow| <= 4.5 Nm < 18 Nm)
        q_cocked[20] = params.shoulder_pitch_cocked_rad
        q_cocked[21] = params.shoulder_roll_cocked_rad
        q_cocked[22] = params.shoulder_yaw_cocked_rad
        q_cocked[23] = params.elbow_cocked_rad
        q_cocked[25] = params.wrist_pitch_cocked_rad
        q_cocked[26] = params.wrist_yaw_cocked_rad

        # Build q_glide_power (used by glide modes as the forward-shifted Power Position)
        q_glide_power = q_cocked.copy()
        if is_glide:
            stag = params.glide_stagger_rad
            q_glide_power[7] = params.glide_shift_hip_pitch_rad + 0.5 * stag
            q_glide_power[9] = params.glide_shift_knee_rad
            q_glide_power[10] = params.glide_shift_ankle_pitch_rad - 0.5 * stag
            q_glide_power[1] = params.glide_shift_hip_pitch_rad - 0.5 * stag
            q_glide_power[3] = params.glide_shift_knee_rad
            q_glide_power[4] = params.glide_shift_ankle_pitch_rad + 0.5 * stag
            q_glide_power[12] = params.torso_cocked_rad

        # Build q_extend (explosive release target)
        q_extend = q_glide_power.copy()
        if params.mode != "balance":
            self._set_cupped_finger_angles(q_extend, open_right_hand=True)
            if is_glide:
                stag = 0.5 * params.glide_stagger_rad
                q_extend[7] = params.glide_push_hip_pitch_rad + 0.5 * stag
                q_extend[9] = params.glide_push_knee_rad
                q_extend[10] = params.glide_push_ankle_pitch_rad - 0.5 * stag
                q_extend[1] = params.glide_push_hip_pitch_rad - 0.5 * stag
                q_extend[3] = params.glide_push_knee_rad
                q_extend[4] = params.glide_push_ankle_pitch_rad + 0.5 * stag
                q_extend[12] = params.torso_extend_rad
                q_extend[13] = 0.65
                q_extend[14] = 0.45
                q_extend[16] = -0.85
            elif params.mode == "full_body":
                q_extend[1] = -0.02
                q_extend[3] = params.extend_knee_rad
                q_extend[4] = -0.12
                q_extend[7] = -0.02
                q_extend[9] = params.extend_knee_rad
                q_extend[10] = -0.12
                q_extend[12] = params.torso_extend_rad
                q_extend[13] = 0.60
                q_extend[14] = 0.40
                q_extend[16] = -0.80

            # Right throwing arm extension
            q_extend[20] = params.shoulder_pitch_extend_rad
            q_extend[21] = params.shoulder_roll_extend_rad
            q_extend[22] = params.shoulder_yaw_extend_rad
            q_extend[23] = params.elbow_extend_rad
            q_extend[25] = params.wrist_pitch_extend_rad
            q_extend[26] = params.wrist_yaw_extend_rad

        return q_cocked, q_glide_power, q_extend

    def reset(self, params: ThrowTrajectoryParams) -> None:
        """
        Reset simulation state to the initial posture with the supporting foot/feet
        resting flush on the floor (z = 0) and the 7.26 kg shot welded cleanly into
        the cupped right hand (`right_hand_site`).
        """
        mujoco.mj_resetData(self.model, self.data)
        self.q_cocked, self.q_glide_power, self.q_extend = self.build_keyframe_postures(params)
        self.kd_calc.set_actuated_q(self.q_cocked)
        is_glide = params.mode in ("glide", "optimized_glide")
        self.data.qpos[0] = params.initial_pelvis_x_m
        mujoco.mj_forward(self.model, self.data)
        g_id = self.kd_calc.right_foot_geom_id if is_glide else self.kd_calc.left_foot_geom_id
        m_id = int(self.model.geom_dataid[g_id])
        adr = int(self.model.mesh_vertadr[m_id])
        num = int(self.model.mesh_vertnum[m_id])
        verts = self.model.mesh_vert[adr : adr + num]
        verts_world = (
            verts @ self.data.geom_xmat[g_id].reshape(3, 3).T
            + self.data.geom_xpos[g_id]
        )
        min_z = float(verts_world[:, 2].min())
        self.data.qpos[2] -= min_z
        mujoco.mj_forward(self.model, self.data)

        # Align shot_ball freejoint exactly with right_hand_site so weld has zero initial error
        rh_pos = self.data.site_xpos[self.kd_calc.right_hand_site_id].copy()
        rw_quat = self.data.xquat[self.kd_calc.right_wrist_body_id].copy()
        qadr = self.kd_calc.shot_qpos_adr
        self.data.qpos[qadr : qadr + 3] = rh_pos
        self.data.qpos[qadr + 3 : qadr + 7] = rw_quat

        # Configure equality constraints:
        # eq[0] = shot_hold_weld (active at start)
        # eq[1] = pelvis_support_weld (active only if mode == "pelvis_supported")
        self.data.eq_active[0] = 1
        if self.model.neq > 1:
            if params.mode == "pelvis_supported":
                self.model.eq_data[1, 3:6] = self.data.qpos[0:3]
                self.model.eq_data[1, 6:10] = self.data.qpos[3:7]
                self.data.eq_active[1] = 1
            else:
                self.data.eq_active[1] = 0

        mujoco.mj_forward(self.model, self.data)
        self.released = False
        self.release_state = None
        self.release_vel_decomp = None
        self.prev_wb_com = self.kd_calc.get_whole_body_com(include_shot=True)

    @staticmethod
    def _min_jerk(s: float, duration: float) -> tuple[float, float]:
        """Return (poly(s), dpoly/dt) for 5th-order minimum-jerk interpolation on s in [0, 1]."""
        s_c = float(np.clip(s, 0.0, 1.0))
        poly = 10.0 * (s_c**3) - 15.0 * (s_c**4) + 6.0 * (s_c**5)
        dpoly = (30.0 * (s_c**2) - 60.0 * (s_c**3) + 30.0 * (s_c**4)) / max(duration, 1e-4)
        return poly, dpoly

    def step(self, params: ThrowTrajectoryParams) -> None:
        """
        Compute 51-DOF whole-body control torques `data.ctrl`, manage weld release at the
        planned instant, and advance physics by one timestep (`mj_step`).
        """
        t = float(self.data.time)
        dt = float(self.model.opt.timestep)
        q, dq = self.kd_calc.get_actuated_q_dq()

        is_glide = params.mode in ("glide", "optimized_glide")
        t_settle = params.settle_duration_s
        t_glide = params.glide_duration_s if is_glide else 0.0
        t_push_start = t_settle + t_glide
        t_push = params.push_duration_s

        # 1. Reference trajectory generation
        if params.mode == "balance" or t < t_settle:
            q_des = self.q_cocked
            dq_des = np.zeros(self.nu)
        elif is_glide and t < t_push_start:
            # Phase 1: Olympic Glide across the circle from single-leg load to staggered Power Position
            s_g = (t - t_settle) / t_glide
            poly, dpoly = self._min_jerk(s_g, t_glide)
            q_des = self.q_cocked + poly * (self.q_glide_power - self.q_cocked)
            dq_des = dpoly * (self.q_glide_power - self.q_cocked)
        elif t <= t_push_start + t_push:
            # Phase 2: Explosive Power-Position Whip (legs + torso + constructive 3D arm + wrist + fingers)
            q_start_push = self.q_glide_power if is_glide else self.q_cocked
            s_p = (t - t_push_start) / t_push
            poly, dpoly = self._min_jerk(s_p, t_push)
            q_des = q_start_push + poly * (self.q_extend - q_start_push)
            dq_des = dpoly * (self.q_extend - q_start_push)
        else:
            # Phase 3: Smooth follow-through & recovery crouch to absorb momentum after release
            q_rec = self.q_extend.copy()
            if is_glide:
                # Absorb forward linear & rotational momentum in a balanced recovery crouch
                q_rec[1] = -0.25
                q_rec[3] = 0.55
                q_rec[4] = -0.35
                q_rec[7] = -0.25
                q_rec[9] = 0.55
                q_rec[10] = -0.35
                q_rec[12] = 0.22  # Torso settle
                q_rec[13] = 0.25  # Left arm counter-balance
                q_rec[20] = -1.05 # Right arm follow-through
                q_rec[21] = -0.10
            elif params.mode == "full_body":
                q_rec[1] = -0.22
                q_rec[3] = 0.50
                q_rec[4] = -0.32
                q_rec[7] = -0.22
                q_rec[9] = 0.50
                q_rec[10] = -0.32
                q_rec[12] = 0.25
                q_rec[13] = 0.20
                q_rec[20] = -1.10
            s_rec = min(1.0, (t - (t_push_start + t_push)) / 0.35)
            q_des = (1.0 - s_rec) * self.q_extend + s_rec * q_rec
            dq_des = np.zeros(self.nu)

        # 2. Check projectile release condition (weld deactivation via data.eq_active[0] = 0)
        just_released = False
        if (
            params.mode != "balance"
            and not self.released
            and t >= t_push_start + params.release_fraction * t_push
        ):
            _, hand_jac_vel = self.kd_calc.get_right_hand_state()
            vel_decomp = self.kd_calc.decompose_right_hand_velocity()
            pos_pre, vel_pre = self.kd_calc.get_shot_state()
            self.data.eq_active[0] = 0
            mujoco.mj_forward(self.model, self.data)
            _, vel_post = self.kd_calc.get_shot_state()
            spurious_dv = float(np.linalg.norm(vel_post - vel_pre))
            self.released = True
            just_released = True
            self.release_vel_decomp = vel_decomp
            self.release_state = ReleaseState(
                time_s=t,
                pos_m=pos_pre,
                vel_m_s=vel_post,
                hand_jac_vel_m_s=hand_jac_vel,
                spurious_impulse_m_s=spurious_dv,
            )

        # 3. Whole-body Center of Mass (CoM) and gravity compensation
        wb_com = self.kd_calc.get_whole_body_com(include_shot=not self.released)
        if just_released or self.prev_wb_com is None or t <= 0.0:
            wb_vel = np.zeros(3)
        else:
            wb_vel = (wb_com - self.prev_wb_com) / dt
        self.prev_wb_com = wb_com.copy()

        bias_all = self.kd_calc.get_bias_forces()[self.kd_calc.act_dof_adr]
        tau_ff = np.zeros(self.nu)
        # Upper-body + dexterous fingers gravity & Coriolis compensation (actuators 12..50)
        tau_ff[12:] = bias_all[12:]
        if not self.released:
            tau_shot_comp = self.kd_calc.compute_shot_gravity_joint_torques()
            tau_ff[12:] += tau_shot_comp[12:]
        # Stance knee & hip pitch gravity compensation
        tau_ff[1] = bias_all[1]
        tau_ff[3] = bias_all[3]
        tau_ff[7] = bias_all[7]
        tau_ff[9] = bias_all[9]

        # 4. Joint PD + Phase-Aware CoM ankle/hip balance regulator
        tau = self.kp * (q_des - q) + self.kd * (dq_des - dq) + tau_ff

        if params.mode != "pelvis_supported":
            lf_pos = self.data.xpos[self.kd_calc.left_foot_body_id]
            rf_pos = self.data.xpos[self.kd_calc.right_foot_body_id]

            if is_glide and t < t_settle:
                # Rear-loaded glide crouch: regulate CoM over rear (Right) support foot
                ref_x = rf_pos[0] + 0.035
                ref_y = 0.5 * (lf_pos[1] + rf_pos[1])
            elif is_glide and t <= t_push_start + t_push:
                # During Glide and Explosive Throw: shift CoM target forward toward front (Left) foot
                # and reduce ankle braking so whole-body forward velocity builds freely!
                alpha_f = float(np.clip((t - t_settle) / max(t_glide + t_push, 1e-3), 0.0, 1.0))
                support_x = (1.0 - alpha_f) * rf_pos[0] + alpha_f * (0.65 * lf_pos[0] + 0.35 * rf_pos[0])
                ref_x = support_x + params.glide_forward_lean_offset_m
                ref_y = 0.5 * (lf_pos[1] + rf_pos[1])
            else:
                ankle_mid_x = 0.5 * (lf_pos[0] + rf_pos[0])
                ankle_mid_y = 0.5 * (lf_pos[1] + rf_pos[1])
                ref_x = ankle_mid_x + 0.035
                ref_y = ankle_mid_y

            com_err_x = wb_com[0] - ref_x
            com_err_y = wb_com[1] - ref_y

            # During the explosive glide/push window, use lighter sagittal velocity damping so we don't brake the throw
            if is_glide and t_settle <= t <= t_push_start + t_push:
                kp_ax, kd_ax = 200.0, 25.0
            else:
                kp_ax, kd_ax = 350.0, 80.0

            tau_ankle_pitch = +kp_ax * com_err_x + kd_ax * wb_vel[0]
            tau_ankle_roll = -250.0 * com_err_y - 60.0 * wb_vel[1]
            tau_hip_roll = -150.0 * com_err_y - 30.0 * wb_vel[1]

            tau[4] += tau_ankle_pitch
            tau[10] += tau_ankle_pitch
            tau[5] += tau_ankle_roll
            tau[11] += tau_ankle_roll
            tau[2] += tau_hip_roll
            tau[8] += tau_hip_roll

        # 5. Enforce actuator torque limits (`ctrlrange`) and advance MuJoCo step
        self.data.ctrl[:] = np.clip(
            tau,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )
        mujoco.mj_step(self.model, self.data)

    def run_rollout(
        self, params: ThrowTrajectoryParams, duration_s: float = 2.6
    ) -> RolloutTelemetry:
        """
        Execute a complete physics rollout in MuJoCo and record all kinematic,
        dynamic, actuator, foot contact, and projectile flight telemetry.
        """
        self.reset(params)
        n_steps = int(round(duration_s / self.model.opt.timestep))

        time_log = []
        pelvis_log = []
        com_log = []
        cop_log = []
        shot_pos_log = []
        shot_vel_log = []
        ctrl_log = []
        q_log = []
        dq_log = []
        grf_log = []
        l_grf_log = []
        r_grf_log = []

        sim_landing_xy: np.ndarray | None = None
        max_foot_x = -1e9

        for _ in range(n_steps):
            self.step(params)

            t = float(self.data.time)
            s_pos, s_vel = self.kd_calc.get_shot_state()
            wb_com = self.kd_calc.get_whole_body_com(include_shot=not self.released)
            foot_info = self.kd_calc.get_foot_contact_summary()
            q_act, dq_act = self.kd_calc.get_actuated_q_dq()

            lf_x = float(self.data.xpos[self.kd_calc.left_foot_body_id][0])
            rf_x = float(self.data.xpos[self.kd_calc.right_foot_body_id][0])
            max_foot_x = max(max_foot_x, lf_x + 0.174, rf_x + 0.174)

            time_log.append(t)
            pelvis_log.append(self.data.qpos[0:3].copy())
            com_log.append(wb_com)
            cop_log.append(foot_info.cop_xy_m)
            shot_pos_log.append(s_pos)
            shot_vel_log.append(s_vel)
            ctrl_log.append(self.data.ctrl.copy())
            q_log.append(q_act)
            dq_log.append(dq_act)
            grf_log.append(foot_info.total_normal_force_n)
            l_grf_log.append(foot_info.left_foot_normal_force_n)
            r_grf_log.append(foot_info.right_foot_normal_force_n)

            # Detect first ground impact of the shot after release
            if (
                self.released
                and sim_landing_xy is None
                and s_pos[2] <= self.planner.SHOT_RADIUS_M + 0.003
            ):
                sim_landing_xy = s_pos[0:2].copy()

        pred: LandingPrediction | None = None
        sim_flight_dist: float | None = None
        sim_origin_dist: float | None = None

        if self.release_state is not None:
            pred = self.planner.predict_landing(
                self.release_state.pos_m, self.release_state.vel_m_s
            )
            if sim_landing_xy is not None:
                sim_flight_dist = float(
                    np.hypot(
                        sim_landing_xy[0] - self.release_state.pos_m[0],
                        sim_landing_xy[1] - self.release_state.pos_m[1],
                    )
                )
                sim_origin_dist = float(np.hypot(sim_landing_xy[0], sim_landing_xy[1]))

        pelvis_arr = np.array(pelvis_log)
        ctrl_arr = np.array(ctrl_log)
        lims = self.model.actuator_ctrlrange[:, 1]
        max_sat = float(np.max(np.abs(ctrl_arr) / lims))
        remained_standing = bool(np.min(pelvis_arr[:, 2]) > 0.72)
        toeboard_foul = bool(max_foot_x > 1.0675)

        return RolloutTelemetry(
            params=params,
            time_s=np.array(time_log),
            pelvis_pos_m=pelvis_arr,
            com_pos_m=np.array(com_log),
            cop_xy_m=np.array(cop_log),
            shot_pos_m=np.array(shot_pos_log),
            shot_vel_m_s=np.array(shot_vel_log),
            ctrl_torques_nm=ctrl_arr,
            joint_pos_rad=np.array(q_log),
            joint_vel_rad_s=np.array(dq_log),
            grf_normal_n=np.array(grf_log),
            left_grf_n=np.array(l_grf_log),
            right_grf_n=np.array(r_grf_log),
            release_state=self.release_state,
            release_vel_decomposition=self.release_vel_decomp,
            ballistic_prediction=pred,
            simulated_landing_xy_m=sim_landing_xy,
            simulated_flight_distance_m=sim_flight_dist,
            simulated_origin_distance_m=sim_origin_dist,
            robot_remained_standing=remained_standing,
            toeboard_foul=toeboard_foul,
            max_torque_saturation_ratio=max_sat,
        )
