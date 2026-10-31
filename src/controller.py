"""
controller.py
-------------
Whole-body standing balance and dynamic shot put throwing controller for the
Unitree H1-2 in MuJoCo.

Implements:
1. Exact foot-on-floor initialization and weld constraint synchronization (`shot_hold_weld`
   and optional `pelvis_support_weld`).
2. Whole-body PD + Inverse-Dynamics/Jacobian Gravity Compensation (`qfrc_bias` + `-J_site^T F_shot`)
   with Center-of-Mass (CoM) ankle/hip balance feedback.
3. Minimum-jerk (5th-order polynomial) whole-body trajectory generation coordinating:
   - Lower-body squat-to-extension drive (hip pitch, knee extension, ankle push)
   - Torso axial rotation (`torso_joint` yaw)
   - Right throwing arm push from cocked shoulder position while respecting the
     strict 18 Nm elbow/shoulder-yaw and 40 Nm shoulder-pitch/roll limits
   - Left counter-balance arm block
   - Post-release follow-through & crouch recovery to maintain standing balance after release.
"""

from __future__ import annotations

from dataclasses import dataclass
import mujoco
import numpy as np

from .ballistics import BallisticPlanner, LandingPrediction, ReleaseState
from .kinematics_dynamics import H1KinematicsDynamics


@dataclass
class ThrowTrajectoryParams:
    """Parameters defining a standing balance or shot put throwing rollout."""
    mode: str = "full_body"          # "balance", "pelvis_supported", "arm_only", "full_body"
    settle_duration_s: float = 0.60  # Initial settling phase before push
    push_duration_s: float = 0.35    # Duration of explosive throwing push
    release_fraction: float = 0.80   # Fraction of push_duration_s at which weld detaches
    squat_knee_rad: float = 0.76     # Initial knee bend in cocked pose (rad)
    extend_knee_rad: float = 0.24    # Target knee angle at full extension (rad)
    torso_cocked_rad: float = -0.50  # Initial torso yaw twist (rad)
    torso_extend_rad: float = 0.40   # Target torso yaw twist at release (rad)
    shoulder_pitch_cocked_rad: float = -0.55
    shoulder_pitch_extend_rad: float = -1.75
    shoulder_roll_extend_rad: float = 0.05
    shoulder_yaw_extend_rad: float = -0.35
    elbow_cocked_rad: float = -0.92
    elbow_extend_rad: float = 0.05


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
    release_state: ReleaseState | None
    ballistic_prediction: LandingPrediction | None
    simulated_landing_xy_m: np.ndarray | None
    simulated_flight_distance_m: float | None
    simulated_origin_distance_m: float | None
    robot_remained_standing: bool
    max_torque_saturation_ratio: float


class WholeBodyShotPutController:
    """
    Model-based whole-body controller for Unitree H1-2 shot put in MuJoCo.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self.kd_calc = H1KinematicsDynamics(model, data)
        self.planner = BallisticPlanner()

        # Joint PD gains tuned for H1-2 (respecting actuator torque limits via clamping)
        self.kp = np.array(
            [
                500, 500, 500, 600, 240, 160,  # Left leg (hip Y/P/R, knee, ankle P/R)
                500, 500, 500, 600, 240, 160,  # Right leg
                450,                           # Torso yaw
                100, 100, 60, 60, 40, 40, 40,  # Left arm (7 DOF)
                260, 260, 150, 150, 60, 60, 60 # Right throwing arm (7 DOF)
            ],
            dtype=float,
        )
        self.kd = np.array(
            [
                28, 28, 28, 35, 18, 14,
                28, 28, 28, 35, 18, 14,
                25,
                8, 8, 5, 5, 3, 3, 3,
                10, 10, 6, 6, 3, 3, 3,
            ],
            dtype=float,
        )

        self.q_cocked = np.zeros(27)
        self.q_extend = np.zeros(27)
        self.released = False
        self.release_state: ReleaseState | None = None
        self.prev_wb_com: np.ndarray | None = None

    def build_keyframe_postures(
        self, params: ThrowTrajectoryParams
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct the 27-DOF cocked (`q_cocked`) and extended (`q_extend`) joint vectors."""
        q_cocked = np.zeros(27)
        if params.mode == "full_body":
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

        # Right arm cocked near chin/shoulder (reduces elbow gravity moment arm so |tau_elbow| <= 4.6 Nm < 18 Nm)
        q_cocked[20] = params.shoulder_pitch_cocked_rad
        q_cocked[21] = -0.20
        q_cocked[22] = 0.25
        q_cocked[23] = params.elbow_cocked_rad

        q_extend = q_cocked.copy()
        if params.mode != "balance":
            if params.mode == "full_body":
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

        return q_cocked, q_extend

    def reset(self, params: ThrowTrajectoryParams) -> None:
        """
        Reset simulation state to the cocked posture with feet resting flush on the floor
        and the 7.26 kg shot welded cleanly to `right_wrist_yaw_link`.
        """
        mujoco.mj_resetData(self.model, self.data)
        self.q_cocked, self.q_extend = self.build_keyframe_postures(params)
        self.data.qpos[7:34] = self.q_cocked
        mujoco.mj_forward(self.model, self.data)

        # Compute exact minimum z of left foot collision mesh and place soles on z = 0
        g_id = self.kd_calc.left_foot_geom_id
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
        self.data.qpos[34:37] = rh_pos
        self.data.qpos[37:41] = rw_quat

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
        self.prev_wb_com = self.kd_calc.get_whole_body_com(include_shot=True)

    def step(self, params: ThrowTrajectoryParams) -> None:
        """
        Compute whole-body control torques `data.ctrl`, manage weld release at the
        planned instant, and advance physics by one timestep (`mj_step`).
        """
        t = float(self.data.time)
        dt = float(self.model.opt.timestep)
        q = self.data.qpos[7:34]
        dq = self.data.qvel[6:33]

        t_start = params.settle_duration_s
        t_push = params.push_duration_s

        # 1. Reference trajectory generation (5th-order minimum-jerk polynomial)
        if params.mode == "balance" or t < t_start:
            q_des = self.q_cocked
            dq_des = np.zeros(27)
        elif t <= t_start + t_push:
            s = (t - t_start) / t_push
            poly = 10.0 * (s**3) - 15.0 * (s**4) + 6.0 * (s**5)
            dpoly = (30.0 * (s**2) - 60.0 * (s**3) + 30.0 * (s**4)) / t_push
            q_des = self.q_cocked + poly * (self.q_extend - self.q_cocked)
            dq_des = dpoly * (self.q_extend - self.q_cocked)
        else:
            # Smooth follow-through & recovery crouch to absorb momentum after release
            q_rec = self.q_extend.copy()
            if params.mode == "full_body":
                # Lean forward into the throw (ankle_pitch = -0.32, knee = 0.50, hip_pitch = -0.22)
                # to counteract the backward recoil impulse of the 7.26 kg shot!
                q_rec[1] = -0.22
                q_rec[3] = 0.50
                q_rec[4] = -0.32
                q_rec[7] = -0.22
                q_rec[9] = 0.50
                q_rec[10] = -0.32
                q_rec[12] = 0.25
                q_rec[13] = 0.20  # Left arm swings forward to keep CoM over support polygon
                q_rec[20] = -1.10 # Right arm follow-through forward
            s_rec = min(1.0, (t - (t_start + t_push)) / 0.35)
            q_des = (1.0 - s_rec) * self.q_extend + s_rec * q_rec
            dq_des = np.zeros(27)

        # 2. Check projectile release condition (weld deactivation via data.eq_active[0] = 0)
        just_released = False
        if (
            params.mode != "balance"
            and not self.released
            and t >= t_start + params.release_fraction * t_push
        ):
            _, hand_jac_vel = self.kd_calc.get_right_hand_state()
            pos_pre, vel_pre = self.kd_calc.get_shot_state()
            self.data.eq_active[0] = 0
            mujoco.mj_forward(self.model, self.data)
            _, vel_post = self.kd_calc.get_shot_state()
            spurious_dv = float(np.linalg.norm(vel_post - vel_pre))
            self.released = True
            just_released = True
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

        tau_ff = np.zeros(27)
        bias = self.kd_calc.get_bias_forces()
        # Upper-body gravity + Coriolis compensation
        tau_ff[12:27] = bias[6 + 12 : 6 + 27]
        if not self.released:
            tau_shot_comp = self.kd_calc.compute_shot_gravity_joint_torques()
            tau_ff[12:27] += tau_shot_comp[12:27]
        # Stance knee & hip pitch gravity compensation
        tau_ff[1] = bias[6 + 1]
        tau_ff[3] = bias[6 + 3]
        tau_ff[7] = bias[6 + 7]
        tau_ff[9] = bias[6 + 9]

        # 4. Joint PD + CoM ankle/hip balance regulator
        tau = self.kp * (q_des - q) + self.kd * (dq_des - dq) + tau_ff

        if params.mode != "pelvis_supported":
            ankle_mid_x = 0.5 * (
                self.data.xpos[self.kd_calc.left_foot_body_id][0]
                + self.data.xpos[self.kd_calc.right_foot_body_id][0]
            )
            ankle_mid_y = 0.5 * (
                self.data.xpos[self.kd_calc.left_foot_body_id][1]
                + self.data.xpos[self.kd_calc.right_foot_body_id][1]
            )
            com_err_x = wb_com[0] - (ankle_mid_x + 0.035)
            com_err_y = wb_com[1] - ankle_mid_y

            tau_ankle_pitch = +350.0 * com_err_x + 80.0 * wb_vel[0]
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
        dynamic, actuator, and projectile flight telemetry.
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

        sim_landing_xy: np.ndarray | None = None

        for _ in range(n_steps):
            self.step(params)

            t = float(self.data.time)
            s_pos, s_vel = self.kd_calc.get_shot_state()
            wb_com = self.kd_calc.get_whole_body_com(include_shot=not self.released)
            foot_info = self.kd_calc.get_foot_contact_summary()

            time_log.append(t)
            pelvis_log.append(self.data.qpos[0:3].copy())
            com_log.append(wb_com)
            cop_log.append(foot_info.cop_xy_m)
            shot_pos_log.append(s_pos)
            shot_vel_log.append(s_vel)
            ctrl_log.append(self.data.ctrl.copy())
            q_log.append(self.data.qpos[7:34].copy())
            dq_log.append(self.data.qvel[6:33].copy())
            grf_log.append(foot_info.total_normal_force_n)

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
        remained_standing = bool(np.min(pelvis_arr[:, 2]) > 0.75)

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
            release_state=self.release_state,
            ballistic_prediction=pred,
            simulated_landing_xy_m=sim_landing_xy,
            simulated_flight_distance_m=sim_flight_dist,
            simulated_origin_distance_m=sim_origin_dist,
            robot_remained_standing=remained_standing,
            max_torque_saturation_ratio=max_sat,
        )
