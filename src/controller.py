"""
controller.py
-------------
Joint PD control, gravity/bias feedforward, and a CoM balance heuristic for H1-2.
Read reset(), build_keyframe_postures(), step(), then run_rollout().

The modes called "glide" are an early crouch/weight-shift baseline. Both legs
receive symmetric pitch targets when glide_stagger_rad is zero. There is no
explicit swing-foot trajectory, touchdown-driven state machine, or independent
leg/torso/arm timing yet. The README describes how to develop those next.

The shot is a free body supported only by physical contacts. A scheduled release
opens the fingers; actual separation (including an early drop) is measured.
Invalid contact steps are rejected, never repaired by teleporting the ball.
"""

from copy import deepcopy

import mujoco
import numpy as np

from .configuration import FOOT_ORIGIN_HEIGHT_M, load_config, load_defaults, merge_config, start_heading_rad, validate_config
from .kinematics import H1Kinematics, solve_planar_leg_ik
from .dynamics import H1Dynamics
from .shot import BallisticPlanner, ContactPhysicsError, ReleaseState, ShotContact
from .stance import CONTACT_WEIGHTS, StanceSolver
from .utils import min_jerk, quintic, world_vertices

SHOT_PARKED_XY_M = (4.0, 0.0)   # where the shot lies in a pose without it (start_pose.holding_shot false)


class ThrowTrajectoryParams:
    """Plain experiment values loaded from configs/, with optional Python overrides.

    The familiar scalar attributes stay available. settings holds controller,
    optimizer, named posture, initial-base, and run settings for this experiment.
    """

    def __init__(self, mode=None, settings=None, **overrides):
        config = load_defaults()
        if settings is not None:
            config = merge_config(config, settings)
        if mode is not None:
            config["parameters"]["mode"] = mode
        clean_overrides = {k: v for k, v in overrides.items() if not k.startswith("_")}
        config["parameters"].update(clean_overrides)
        if "_config_source" in overrides:
            self._config_source = overrides["_config_source"]
        self._assign_config(validate_config(config))

    def _assign_config(self, config):
        config = deepcopy(config)
        self.__dict__.update(config.pop("parameters"))
        self.settings = config

    @classmethod
    def from_config(cls, name_or_path):
        instance = cls.__new__(cls)
        instance._config_source = str(name_or_path)
        instance._assign_config(load_config(name_or_path))
        return instance

    @classmethod
    def default_glide(cls):
        return cls.from_config("glide")

    @classmethod
    def default_optimized_glide(cls):
        return cls.from_config("optimized_glide")

    @property
    def holds_initial_pose(self):
        run = self.settings["run"]
        return self.mode == "balance" or run["hold_pose"] or run["preview"]

    def to_config(self):
        result = deepcopy(self.settings)
        result["parameters"] = {name: deepcopy(value) for name, value in vars(self).items()
                                if name != "settings" and not name.startswith("_")}
        return result

    def validate(self):
        validate_config(self.to_config())
        return self


class RolloutTelemetry:
    """Time-series telemetry and summary metrics from a simulation rollout."""

    def __init__(
        self,
        params,
        time_s,
        pelvis_pos_m,
        com_pos_m,
        cop_xy_m,
        shot_pos_m,
        shot_vel_m_s,
        ctrl_torques_nm,
        joint_pos_rad,
        joint_vel_rad_s,
        grf_normal_n,
        left_grf_n,
        right_grf_n,
        release_state,
        release_vel_decomposition,
        ballistic_prediction,
        simulated_landing_xy_m,
        simulated_flight_distance_m,
        simulated_origin_distance_m,
        robot_remained_standing,
        toeboard_foul,
        max_torque_saturation_ratio,
    ):
        self.params = params
        self.time_s = time_s
        self.pelvis_pos_m = pelvis_pos_m
        self.com_pos_m = com_pos_m
        self.cop_xy_m = cop_xy_m
        self.shot_pos_m = shot_pos_m
        self.shot_vel_m_s = shot_vel_m_s
        self.ctrl_torques_nm = ctrl_torques_nm
        self.joint_pos_rad = joint_pos_rad
        self.joint_vel_rad_s = joint_vel_rad_s
        self.grf_normal_n = grf_normal_n
        self.left_grf_n = left_grf_n
        self.right_grf_n = right_grf_n
        self.release_state = release_state
        self.release_vel_decomposition = release_vel_decomposition
        self.ballistic_prediction = ballistic_prediction
        self.simulated_landing_xy_m = simulated_landing_xy_m
        self.simulated_flight_distance_m = simulated_flight_distance_m
        self.simulated_origin_distance_m = simulated_origin_distance_m
        self.robot_remained_standing = robot_remained_standing
        self.toeboard_foul = toeboard_foul
        self.max_torque_saturation_ratio = max_torque_saturation_ratio


class WholeBodyShotPutController:
    """
    Model-based 51-DOF whole-body controller for Unitree H1-2 shot put in MuJoCo.
    """

    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.kinematics = H1Kinematics(model, data)
        self.dynamics = H1Dynamics(model, data, self.kinematics)
        self.kd_calc = self.kinematics
        defaults = load_defaults()["controller"]
        self.shot_contact = ShotContact(model, data, self.kinematics, defaults["shot_contact"])
        self.stance = StanceSolver(model, data, self.kinematics)
        self.stance_solution = None
        self.stance_palm_tilt_deg = None
        self.planner = BallisticPlanner.for_model(model)
        self._previous_data = mujoco.MjData(model)
        self.pelvis_support_eq_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_EQUALITY, "pelvis_support_weld")
        self.nu = self.kinematics.nu
        self.joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(joint_id))
                            for joint_id in self.kinematics.act_joint_ids]
        self.joint_indices = {name: i for i, name in enumerate(self.joint_names)}
        self._configure_control(defaults)
        self.q_cocked = np.zeros(self.nu)
        self.q_glide_power = np.zeros(self.nu)
        self.q_extend = np.zeros(self.nu)
        self.q_recovery = np.zeros(self.nu)
        self.released = False
        self.release_state = None
        self.release_vel_decomp = None
        self.prev_wb_com = None

    def _configure_control(self, settings):
        self.control_settings = settings
        self.shot_contact.settings = settings["shot_contact"]
        gains = settings["joint_gains"]
        unknown = set(gains) - set(self.joint_names)
        missing = set(self.joint_names) - set(gains)
        if unknown or missing:
            raise ValueError(f"Controller gains: unknown joints {sorted(unknown)}, missing joints {sorted(missing)}")
        self.kp = np.array([gains[name]["kp"] for name in self.joint_names], dtype=float)
        self.kd = np.array([gains[name]["kd"] for name in self.joint_names], dtype=float)

    def _apply_named_pose(self, q_vec, pose, label="posture", check_limits=False):
        for name, angle in pose.items():
            if name not in self.joint_indices:
                raise ValueError(f"Unknown joint in {label}: {name}")
            index = self.joint_indices[name]
            joint_id = self.kinematics.act_joint_ids[index]
            if check_limits and self.model.jnt_limited[joint_id]:
                low, high = self.model.jnt_range[joint_id]
                if not low <= angle <= high:
                    raise ValueError(f"{label}.{name}={angle} rad is outside joint limits [{low}, {high}]")
            q_vec[index] = angle

    def _set_cupped_finger_angles(self, q_vec, open_right_hand=False):
        """Physical finger joint targets from configs/controller/default.json."""
        if self.nu < 51:
            return
        postures = self.control_settings["posture_defaults"]
        self._apply_named_pose(q_vec, postures["fingers_held"])
        if open_right_hand:
            self._apply_named_pose(q_vec, postures["right_fingers_open"])

    @staticmethod
    def solve_planar_leg_ik(
        dx_foot_rel_pelvis, dz_foot_rel_hip
    ):
        """
        Simplified side-view IK: thigh/shank lengths are both 0.40 m.
        Target the ankle-roll/foot reference, 0.02 m below the ankle-pitch
        joint when level. dz is relative to the hip, not the pelvis or floor.
        The ankle angle keeps the foot level; sole height is handled separately.
        Diagram and worked example: docs/planar_leg_ik.md (relative to project root).
        Delegated to `src.kinematics.solve_planar_leg_ik`.
        """
        return solve_planar_leg_ik(dx_foot_rel_pelvis, dz_foot_rel_hip)

    def build_keyframe_postures(
        self, params
    ):
        """
        Construct the 51-DOF keyframe joint vectors:
        - `q_cocked`: Initial joint-angle reference.
        - `q_glide_power`: Weight-shift reference for the glide baseline.
        - `q_extend`: End-of-push reference (release may happen before reaching it).

        These are actuator-order arrays, not all of qpos. Left leg = 0..5,
        right leg = 6..11, torso = 12, arms = 13..26, fingers = 27..50.
        """
        self._configure_control(params.settings["controller"])
        defaults = self.control_settings["posture_defaults"]
        overrides = params.settings["postures"]
        q_cocked = np.zeros(self.nu)
        self._set_cupped_finger_angles(q_cocked, open_right_hand=False)

        is_glide = params.mode in ("glide", "optimized_glide")

        if is_glide:
            # Both legs use the same pitch targets unless stag is nonzero.
            # This changes angles; it does not plan a lifted or stepping foot.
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
            self._apply_named_pose(q_cocked, defaults["nominal_initial"])

        # Left arm counter-balance pose
        self._apply_named_pose(q_cocked, defaults["left_arm_initial"])

        # Keep the shot near the shoulder to reduce its static elbow lever arm.
        q_cocked[20] = params.shoulder_pitch_cocked_rad
        q_cocked[21] = params.shoulder_roll_cocked_rad
        q_cocked[22] = params.shoulder_yaw_cocked_rad
        q_cocked[23] = params.elbow_cocked_rad
        q_cocked[25] = params.wrist_pitch_cocked_rad
        q_cocked[26] = params.wrist_yaw_cocked_rad
        self._apply_named_pose(q_cocked, overrides["initial"], "postures.initial", check_limits=True)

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
        self._apply_named_pose(q_glide_power, overrides["power"], "postures.power", check_limits=True)

        # Build q_extend (explosive release target)
        q_extend = q_glide_power.copy()
        if params.mode != "balance":
            self._set_cupped_finger_angles(q_extend, open_right_hand=False)
            if is_glide:
                stag = 0.5 * params.glide_stagger_rad
                q_extend[7] = params.glide_push_hip_pitch_rad + 0.5 * stag
                q_extend[9] = params.glide_push_knee_rad
                q_extend[10] = params.glide_push_ankle_pitch_rad - 0.5 * stag
                q_extend[1] = params.glide_push_hip_pitch_rad - 0.5 * stag
                q_extend[3] = params.glide_push_knee_rad
                q_extend[4] = params.glide_push_ankle_pitch_rad + 0.5 * stag
                q_extend[12] = params.torso_extend_rad
                self._apply_named_pose(q_extend, defaults["glide_release"])
            elif params.mode == "full_body":
                q_extend[3] = params.extend_knee_rad
                q_extend[9] = params.extend_knee_rad
                q_extend[12] = params.torso_extend_rad
                self._apply_named_pose(q_extend, defaults["standing_release"])

            # Right throwing arm extension
            q_extend[20] = params.shoulder_pitch_extend_rad
            q_extend[21] = params.shoulder_roll_extend_rad
            q_extend[22] = params.shoulder_yaw_extend_rad
            q_extend[23] = params.elbow_extend_rad
            q_extend[25] = params.wrist_pitch_extend_rad
            q_extend[26] = params.wrist_yaw_extend_rad
        self._apply_named_pose(q_extend, overrides["release"], "postures.release", check_limits=True)

        return q_cocked, q_glide_power, q_extend

    def _build_recovery_posture(self, params):
        posture = self.q_extend.copy()
        defaults = self.control_settings["posture_defaults"]
        if params.mode in ("glide", "optimized_glide"):
            self._apply_named_pose(posture, defaults["glide_recovery"])
        elif params.mode == "full_body":
            self._apply_named_pose(posture, defaults["standing_recovery"])
        self._apply_named_pose(posture, params.settings["postures"]["recovery"],
                               "postures.recovery", check_limits=True)
        return posture

    def _foot_minimum_z(self, geom_id):
        return float(world_vertices(self.model, self.data, geom_id)[:, 2].min())

    def reset(self, params):
        """
        Reset simulation state to the initial posture with the supporting foot/feet
        resting flush on the floor (z = 0) and a collision-free shot near the hand.
        No equality constraint or external force holds the ball.
        """
        params.validate()
        mujoco.mj_resetData(self.model, self.data)
        self.q_cocked, self.q_glide_power, self.q_extend = self.build_keyframe_postures(params)
        self.q_recovery = self._build_recovery_posture(params)
        self.trajectory_waypoints = self._build_waypoints(params)
        if self.trajectory_waypoints:
            self.q_cocked = self.trajectory_waypoints[0]["q"].copy()
        self.kinematics.set_actuated_q(self.q_cocked)
        is_glide = params.mode in ("glide", "optimized_glide")
        pose = params.settings["start_pose"]   # see configs/README.md
        planted = pose["planted_foot"]

        if planted in ("right", "left"):
            # Hang the robot from the planted foot: that sole flat on z = 0 at the
            # given floor point and heading; everything else follows from the joints.
            x, y = pose["planted_foot_xy_m"]
            self.kinematics.ground_from_stance_foot(
                stance_foot=planted,
                foot_target_pos=[x, y, FOOT_ORIGIN_HEIGHT_M],
                foot_target_yaw=np.radians(pose["planted_foot_heading_deg"]),
            )
            # Toe kiss for the other foot. The balance solve puts both soles flat instead.
            if pose["other_foot"] == "toe" and not params.settings["balance_solve"]["on"]:
                other = "left" if planted == "right" else "right"
                tuned = self.kinematics.ground_brace_toe(brace_foot=other, target_z=0.0)
                idx = self.joint_indices[f"{other}_ankle_pitch_joint"]
                self.q_cocked[idx] = tuned
                if self.trajectory_waypoints:
                    first = self.trajectory_waypoints[0]["q"]
                    old_value = first[idx]
                    for wp in self.trajectory_waypoints:   # later waypoints that inherited it follow
                        if np.isclose(wp["q"][idx], old_value, atol=1e-12):
                            wp["q"][idx] = tuned
            self.data.qpos[2] += pose["raise_m"]
            mujoco.mj_forward(self.model, self.data)
        else:
            # Old pelvis placement (glide-era configs): pelvis at (initial_pelvis_x_m, y),
            # then lowered until a foot touches the floor.
            placement = pose["pelvis_placement"]
            self.data.qpos[0] = params.initial_pelvis_x_m
            self.data.qpos[1] = placement["y_m"]
            if placement["heading_deg"]:
                half_yaw = 0.5 * np.radians(placement["heading_deg"])
                self.data.qpos[3:7] = [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)]
            mujoco.mj_forward(self.model, self.data)
            alignment = placement["lower_onto"]
            if alignment == "auto":
                alignment = "right" if is_glide else "left"
            geoms = {"left": self.kinematics.left_foot_geom_id,
                     "right": self.kinematics.right_foot_geom_id}
            if alignment == "lowest":
                min_z = min(self._foot_minimum_z(geom_id) for geom_id in geoms.values())
                self.data.qpos[2] -= min_z
            elif alignment != "none":
                self.data.qpos[2] -= self._foot_minimum_z(geoms[alignment])
            self.data.qpos[2] += pose["raise_m"]
            mujoco.mj_forward(self.model, self.data)

        self._solve_initial_stance(params)
        self._plan_planted_transitions(params)

        # Only the optional pelvis fixture is an equality constraint. Resolve it
        # by name; XML equality ordering must not affect shot behavior.
        eq_id = self.pelvis_support_eq_id
        if eq_id >= 0:
            self.data.eq_active[eq_id] = params.mode == "pelvis_supported"
            if params.mode == "pelvis_supported":
                self.model.eq_data[eq_id, 3:6] = self.data.qpos[0:3]
                self.model.eq_data[eq_id, 6:10] = self.data.qpos[3:7]
        self.shot_contact.validate_model()
        holding = pose["holding_shot"]
        if holding:
            self.contact_info = self.shot_contact.place_at_reset()
        else:   # a pose without the shot (e.g. after the throw): it lies where a put lands
            self.contact_info = self.shot_contact.park(SHOT_PARKED_XY_M)
        self.shot_contact.check(self.contact_info)
        self.released = not holding
        self.release_requested = False
        self.release_command_time_s = None
        self.release_reason = None if holding else "not_held"
        self.release_state = None
        self.release_vel_decomp = None
        self.physics_error = None
        self.max_shot_penetration_m = self.contact_info["max_penetration_m"]
        self.max_shot_robot_penetration_m = self.contact_info["robot_penetration_m"]
        self.post_release_robot_contact = False
        self.max_contact_substeps = 1
        self.step_shot_penetration_m = 0.0
        self.step_shot_robot_penetration_m = 0.0
        self._was_carrying_shot = self.contact_info["hand_normal_force_n"] > 1e-3
        self._last_hand_contact_s = 0.0 if self._was_carrying_shot else None
        self.prev_wb_com = self.kinematics.get_whole_body_com(include_shot=holding)

    def _solve_initial_stance(self, params):
        """Replace the grounded human prior by the nearest balanced stance (see src/stance.py).

        Runs only when the config's balance_solve.on is true. Both soles end flat on
        the floor with the CoM over the configured support point; the throwing hand
        is turned palm-up so the free shot rests in it. With start_pose.holding_shot
        false the robot is balanced alone (no shot weight, the hand left as posed).
        With start_pose.other_foot_xy_m the feet are held where the file puts them (the
        planted foot at its spot, the other at that one, each at its heading) instead of
        near where the posture puts them; balance_solve.pelvis_heading_deg and
        max_trunk_tilt_deg turn the pelvis to a heading and keep pelvis and torso upright.
        Later waypoints that merely inherited a joint from waypoint 0 inherit the
        solved value instead.
        """
        self.stance_solution = None
        self.stance_palm_tilt_deg = None
        settings = params.settings["balance_solve"]
        if not settings["on"] or params.mode == "pelvis_supported":
            return
        pose = params.settings["start_pose"]
        holding = pose["holding_shot"]
        if not holding and any(wp.get("feet_planted") for wp in params.settings.get("waypoints") or []):
            raise ValueError("feet_planted waypoints carry the shot; they need start_pose.holding_shot true")
        targets = {}
        if pose["other_foot_xy_m"] is not None:
            targets.update(foot_targets=self._start_foot_targets(pose), weights=dict(CONTACT_WEIGHTS))
        if settings["pelvis_heading_deg"] is not None:
            targets["pelvis_yaw_target"] = np.radians(settings["pelvis_heading_deg"])
        if settings["max_trunk_tilt_deg"] is not None:
            targets["max_trunk_tilt_deg"] = settings["max_trunk_tilt_deg"]
        solution, palm_tilt = self.stance.solve_with_shot(
            self.q_cocked, self.data.qpos[0:7].copy(),
            support_ratio=settings["left_foot_weight"], cradle=settings["shot_in_palm"], with_shot=holding,
            stance_scale=settings["foot_spacing_scale"], joint_margin_rad=settings["leg_joint_margin_rad"], **targets)
        self.stance.apply(solution)
        if self.trajectory_waypoints:
            first = self.trajectory_waypoints[0]
            old_first = first["q"].copy()
            for wp in self.trajectory_waypoints:
                inherited = np.isclose(wp["q"], old_first, atol=1e-12)
                wp["q"][inherited] = solution.q[inherited]
            first["support_ratio"] = solution.support_ratio
        self.q_cocked = solution.q.copy()
        self.stance_solution = solution
        self.stance_palm_tilt_deg = palm_tilt

    def _start_foot_targets(self, pose):
        """Both feet flat where start_pose puts them, as StanceSolver foot targets: the planted
        foot at planted_foot_xy_m / planted_foot_heading_deg, the other at other_foot_xy_m /
        other_foot_heading_deg (each an ankle point, as the file states it; a target is held
        at the foot's toe edge)."""
        planted = pose["planted_foot"]
        other = "left" if planted == "right" else "right"
        spots = {planted: (pose["planted_foot_xy_m"], pose["planted_foot_heading_deg"]),
                 other: (pose["other_foot_xy_m"], pose["other_foot_heading_deg"])}
        targets = {}
        for side, (xy, heading_deg) in spots.items():
            yaw = np.radians(heading_deg)
            turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            targets[side] = {"anchor": np.asarray(xy, dtype=float) + turn @ self.stance.toe_edge_local[side][:2],
                             "yaw": yaw, "heel": 0.0, "edge": "toe"}
        return targets

    CARRY_RADIUS_M = 0.04   # shot centre within this of the hand site ...
    CARRY_MEMORY_S = 0.05   # ... and in palm contact within this long ago counts as carried

    def _shot_in_hand(self):
        """Whether the hand is carrying the shot: contact with a short memory, near the hand.

        The instantaneous palm contact force flickers to zero on micro-bounces; using
        it alone drops the shot's weight from the arm feedforward for single steps,
        which jerks the arm and causes the next bounce. Contact within the last
        CARRY_MEMORY_S rides through those gaps, and still lets go promptly after a
        real release. It does not depend on the release command itself. Used with
        the stance solve (keyframe control); other modes use the contact force alone.
        """
        if self.stance_solution is None:
            # Throw / preset modes keep the original contact-force test unchanged.
            return self.contact_info["hand_normal_force_n"] > 1e-3
        t = float(self.data.time)
        if self.contact_info["hand_normal_force_n"] > 1e-3:
            self._last_hand_contact_s = t
        last = getattr(self, "_last_hand_contact_s", None)
        if last is None or t - last > self.CARRY_MEMORY_S:
            return False
        shot = self.data.qpos[self.kinematics.shot_qpos_adr:self.kinematics.shot_qpos_adr + 3]
        hand = self.data.site_xpos[self.kinematics.right_hand_site_id]
        return bool(np.linalg.norm(shot - hand) < self.CARRY_RADIUS_M)

    def _plan_planted_transitions(self, params):
        """Contact-consistent paths into waypoints marked "feet_planted": true (needs the stance solve).

        Each foot keeps its pivot edge where the stance put it. A waypoint's optional
        "feet" entry moves a foot relative to the stance: {"right": {"turn_deg": 45,
        "heel_deg": 10}} pivots it about its toe edge with the heel lifted;
        {"left": {"turn_deg": 40, "toe_deg": 10}} pivots it about its heel edge with the
        toe lifted (see stance.foot_edges). Keys left out keep the previous waypoint's
        value (so heel_deg / toe_deg 0 later puts the foot back down flat).
        The transition is replaced by statically balanced in-between poses
        (StanceSolver.contact_path) followed on a cubic spline with minimum-jerk
        timing; the target's joints are projected onto its contacts, and later
        waypoints that inherited them follow. Solved waypoints carry their CoM
        ("com_xy") and heel lifts ("heel") for the balance loop and feedforward.
        """
        self.planted_paths = {}
        wps = self.trajectory_waypoints
        if self.stance_solution is None or not wps or params.holds_initial_pose:
            return   # holding / previewing uses waypoint 0 only
        from scipy.interpolate import CubicSpline
        raw = params.settings.get("waypoints", [])
        sides = ("left", "right")
        from .stance import feet_from_spec, foot_edges
        self.stance.apply(self.stance_solution)
        feet_stance = self.stance.foot_targets(foot_edges([wp.get("feet") for wp in raw]))
        for side in sides:
            feet_stance[side]["heel"] = 0.0
        spec = {side: {} for side in sides}
        feet_current = feet_stance
        wps[0]["com_xy"] = self.stance_solution.com_xy.copy()
        wps[0]["heel"] = {side: 0.0 for side in sides}
        current = self.stance_solution
        for i in range(1, len(wps)):
            if not raw[i].get("feet_planted", False):
                if not np.allclose(wps[i]["q"], current.q, atol=1e-9):
                    break   # an unplanned move: later poses are not solved keyframes
                wps[i]["com_xy"] = current.com_xy.copy()   # a hold of the solved pose
                wps[i]["heel"] = {side: feet_current[side]["heel"] for side in sides}
                continue
            for side, change in (raw[i].get("feet") or {}).items():
                spec[side].update({k: float(v) for k, v in change.items()})
            feet_target = feet_from_spec(feet_stance, spec)
            ratio = wps[i]["support_ratio"]
            if ratio is None:
                ratio = current.support_ratio
            turn = max(abs(feet_target[s]["yaw"] - feet_current[s]["yaw"]) for s in sides)
            nodes = max(8, int(np.ceil(np.degrees(turn) / 4.0)))   # <= 4 deg of foot turn per node
            old_target = wps[i]["q"].copy()
            alphas, path = self.stance.contact_path(
                current, feet_current, old_target, feet_target, ratio, nodes=nodes,
                joint_margin_rad=params.settings["balance_solve"]["leg_joint_margin_rad"])
            end = path[-1]
            for wp in wps[i:]:
                inherited = np.isclose(wp["q"], old_target, atol=1e-12)
                wp["q"][inherited] = end.q[inherited]
            wps[i]["support_ratio"] = ratio
            wps[i]["com_xy"] = end.com_xy.copy()
            wps[i]["heel"] = {side: feet_target[side]["heel"] for side in sides}
            heel_nodes = np.array([[(1 - a) * feet_current[side]["heel"] + a * feet_target[side]["heel"]
                                    for side in sides] for a in alphas])
            self.planted_paths[i] = {
                "q": CubicSpline(alphas, np.array([n.q for n in path]), bc_type="clamped"),
                "com": CubicSpline(alphas, np.array([n.com_xy for n in path]), bc_type="clamped"),
                "alphas": alphas, "heel": heel_nodes, "solutions": path, "feet": feet_target,
            }
            current, feet_current = end, feet_target
        self.stance.apply(self.stance_solution)

    def _build_waypoints(self, params):
        raw_waypoints = params.settings.get("waypoints")
        if not raw_waypoints:
            return None
        waypoints = []
        q_current = self.q_cocked.copy()
        current_time = 0.0
        for i, wp in enumerate(raw_waypoints):
            name = wp.get("name", f"waypoint_{i}")
            dur = wp.get("duration_s", wp.get("hold_duration_s", wp.get("transition_duration_s", 1.0)))
            current_time += float(dur)
            q_target = q_current.copy()
            if "posture" in wp:
                self._apply_named_pose(q_target, wp["posture"], f"waypoints[{i}].posture", check_limits=True)
            v_target = np.zeros(self.nu)
            if "velocity" in wp:
                for jname, spd in wp["velocity"].items():
                    if jname in self.joint_indices:
                        v_target[self.joint_indices[jname]] = float(spd)
            a_target = np.zeros(self.nu)
            if "acceleration" in wp:
                for jname, acc in wp["acceleration"].items():
                    if jname in self.joint_indices:
                        a_target[self.joint_indices[jname]] = float(acc)
            sr_raw = wp.get("support_ratio", None)
            if sr_raw is not None and sr_raw != "auto":
                sr_val = float(sr_raw)
            else:
                sr_val = None
            waypoints.append({
                "name": name,
                "time_s": current_time,
                "q": q_target,
                "v": v_target,
                "a": a_target,
                "support_ratio": sr_val,
            })
            q_current = q_target
        return waypoints

    def step(self, params):
        """
        Compute joint torques and finger opening, then advance one checked physics step.
        """
        if self.physics_error:
            raise ContactPhysicsError(self.physics_error)
        t = float(self.data.time)
        dt = float(self.model.opt.timestep)
        q, dq = self.kinematics.get_actuated_q_dq()

        has_power_phase = (params.mode in ("glide", "optimized_glide") or bool(params.settings["postures"].get("power"))) and not params.holds_initial_pose
        is_glide = params.mode in ("glide", "optimized_glide") and not params.holds_initial_pose
        t_settle = params.settle_duration_s
        t_glide = params.glide_duration_s if has_power_phase else 0.0
        t_push_start = t_settle + t_glide
        t_push = params.push_duration_s

        # 1. Reference trajectory generation
        current_support_ratio = None if self.trajectory_waypoints else 0.5
        com_ref_xy = None   # set when following solved (stance / feet-planted) keyframes
        com_ref_vel = np.zeros(2)
        heel_now = {"left": 0.0, "right": 0.0}
        if params.holds_initial_pose:
            q_des = self.q_cocked
            dq_des = np.zeros(self.nu)
            if self.trajectory_waypoints:
                current_support_ratio = self.trajectory_waypoints[0].get("support_ratio", None)
            if self.stance_solution is not None:
                com_ref_xy = self.stance_solution.com_xy
        elif self.trajectory_waypoints:
            wps = self.trajectory_waypoints
            if t <= wps[0]["time_s"]:
                q_des = self.q_cocked
                dq_des = np.zeros(self.nu)
                current_support_ratio = wps[0].get("support_ratio", None)
                com_ref_xy = wps[0].get("com_xy")
            elif t >= wps[-1]["time_s"]:
                q_des = wps[-1]["q"]
                dq_des = wps[-1]["v"]
                current_support_ratio = wps[-1].get("support_ratio", None)
                com_ref_xy = wps[-1].get("com_xy")
                heel_now = wps[-1].get("heel", heel_now)
            else:
                q_des = wps[-1]["q"]
                dq_des = wps[-1]["v"]
                current_support_ratio = None
                for i in range(len(wps) - 1):
                    w0, w1 = wps[i], wps[i + 1]
                    if w0["time_s"] <= t <= w1["time_s"]:
                        duration = w1["time_s"] - w0["time_s"]
                        elapsed = t - w0["time_s"]
                        path = self.planted_paths.get(i + 1)
                        if path is not None:
                            s_r, ds_dt = min_jerk(elapsed / max(duration, 1e-4), duration)
                            q_des = path["q"](s_r)
                            dq_des = path["q"](s_r, 1) * ds_dt
                            com_ref_xy = path["com"](s_r)
                            com_ref_vel = path["com"](s_r, 1) * ds_dt
                            heel_now = {side: float(np.interp(s_r, path["alphas"], path["heel"][:, j]))
                                        for j, side in enumerate(("left", "right"))}
                        else:
                            q_des, dq_des = quintic(
                                w0["q"], w0["v"], w0["a"],
                                w1["q"], w1["v"], w1["a"],
                                duration, elapsed
                            )
                            s_r = elapsed / max(duration, 1e-4)
                            if "com_xy" in w0 and "com_xy" in w1:
                                com_ref_xy = (1.0 - s_r) * w0["com_xy"] + s_r * w1["com_xy"]
                                heel_now = w1.get("heel", heel_now)
                        sr0 = w0.get("support_ratio", None)
                        sr1 = w1.get("support_ratio", None)
                        if sr0 is not None and sr1 is not None:
                            current_support_ratio = (1.0 - s_r) * sr0 + s_r * sr1
                        elif sr0 is not None:
                            current_support_ratio = sr0
                        elif sr1 is not None:
                            current_support_ratio = sr1
                        else:
                            current_support_ratio = None
                        break
        elif t < t_settle:
            q_des = self.q_cocked
            dq_des = np.zeros(self.nu)
        elif has_power_phase and t < t_push_start:
            # Power / Weight-shift interval: interpolate joint angles using minimum jerk.
            s_g = (t - t_settle) / t_glide
            poly, dpoly = min_jerk(s_g, t_glide)
            q_des = self.q_cocked + poly * (self.q_glide_power - self.q_cocked)
            dq_des = dpoly * (self.q_glide_power - self.q_cocked)
        elif t <= t_push_start + t_push:
            # Every joint shares poly and dpoly here, so there are no separate
            # onset times for legs, hips, shoulders, elbow, or fingers yet.
            q_start_push = self.q_glide_power if has_power_phase else self.q_cocked
            s_p = (t - t_push_start) / t_push
            poly, dpoly = min_jerk(s_p, t_push)
            q_des = q_start_push + poly * (self.q_extend - q_start_push)
            dq_des = dpoly * (self.q_extend - q_start_push)
        else:
            # Phase 3: Smooth follow-through & recovery crouch to absorb momentum after release
            s_rec = min(1.0, (t - (t_push_start + t_push)) / params.recovery_duration_s)
            q_des = (1.0 - s_rec) * self.q_extend + s_rec * self.q_recovery
            dq_des = np.zeros(self.nu)

        # 2. The schedule commands finger opening, never detaches or kicks the
        # ball. Its actual separation is measured after the contact solve.
        release_scheduled = False
        if not params.holds_initial_pose and params.settings["run"]["release_shot"] and not self.release_requested:
            if params.settings["run"].get("release_time_s") is not None:
                release_scheduled = (t + 1e-10 >= params.settings["run"]["release_time_s"])
            elif self.trajectory_waypoints:
                release_scheduled = (t + 1e-10 >= self.trajectory_waypoints[-1]["time_s"])
            else:
                release_scheduled = (t + 1e-10 >= t_push_start + params.release_fraction * t_push)

        if release_scheduled:
            self.release_requested = True
            self.release_command_time_s = t
            self._opening_start_q = q_des.copy()
        if self.release_requested:
            q_des, dq_des = q_des.copy(), dq_des.copy()
            duration = 0.08
            poly, dpoly = min_jerk((t - self.release_command_time_s) / duration, duration)
            for name, angle in self.control_settings["posture_defaults"]["right_fingers_open"].items():
                index = self.joint_indices[name]
                delta = angle - self._opening_start_q[index]
                q_des[index] = self._opening_start_q[index] + poly * delta
                dq_des[index] = dpoly * delta

        carrying_shot = self._shot_in_hand()
        # 3. Whole-body Center of Mass (CoM) and gravity compensation
        wb_com = self.kinematics.get_whole_body_com(include_shot=carrying_shot)
        if carrying_shot != getattr(self, "_was_carrying_shot", carrying_shot) or self.prev_wb_com is None or t <= 0.0:
            wb_vel = np.zeros(3)
        else:
            wb_vel = (wb_com - self.prev_wb_com) / dt
        self.prev_wb_com = wb_com.copy()
        self._was_carrying_shot = carrying_shot

        if params.mode == "pelvis_supported":
            bias_all = self.dynamics.get_bias_forces()[self.kinematics.act_dof_adr]
            tau_ff = np.zeros(self.nu)
            tau_ff[12:] = bias_all[12:]
            if carrying_shot:
                tau_shot_comp = self.dynamics.compute_shot_gravity_joint_torques()
                tau_ff[12:] += tau_shot_comp[12:]
            tau_ff[1] = bias_all[1]
            tau_ff[3] = bias_all[3]
            tau_ff[7] = bias_all[7]
            tau_ff[9] = bias_all[9]
        elif self.stance_solution is not None and com_ref_xy is not None:
            # Solved keyframes: closed-form contact-consistent statics with each foot's
            # load at its real support point (mid-sole, or toe edge with the heel up).
            tau_ff, _ = self.stance.static_contact_torques(include_shot=carrying_shot, heel=heel_now)
        else:
            pose = params.settings["start_pose"]
            toe_foot = None
            if pose["other_foot"] == "toe" and pose["planted_foot"] in ("right", "left"):
                toe_foot = "left" if pose["planted_foot"] == "right" else "right"
            tau_ff = self.dynamics.compute_contact_consistent_static_torques(
                support_ratio=current_support_ratio,
                include_shot=carrying_shot,
                left_contact_type="toe" if toe_foot == "left" else "flat",
                right_contact_type="toe" if toe_foot == "right" else "flat",
            )

        # 4. Joint PD + Phase-Aware CoM ankle/hip balance regulator
        # kp corrects angle error; kd corrects speed error; tau_ff offsets load.
        # This is joint tracking plus a balance heuristic, not a contact-force QP.
        tau = self.kp * (q_des - q) + self.kd * (dq_des - dq) + tau_ff
        # Diagnostics only: the parts of the last command (feedforward, joint PD, balance).
        self.last_torque_terms = {"ff": tau_ff.copy(), "pd": tau - tau_ff, "q_des": np.array(q_des, copy=True)}

        if params.mode != "pelvis_supported" and self.stance_solution is not None and com_ref_xy is not None:
            # Following solved keyframes: CoM position/velocity feedback about the
            # planned CoM, applied through each foot's ankle in that foot's own frame.
            # An ankle can only move its centre of pressure in proportion to the load
            # on that foot, so the feedback is split by the planned weight share
            # (and a foot on an edge, which cannot move its CoP, gets none). Equal
            # shares reproduce the full gain on each foot. The other foot is NOT
            # scaled up to make up for a foot on its edge: its ankle torque must stay
            # within what its own load can hold, or that foot tips onto its edge.
            balance = self.control_settings["balance"]
            err = wb_com[:2] - np.asarray(com_ref_xy)
            err_vel = wb_vel[:2] - com_ref_vel
            left_share = 0.5 if current_support_ratio is None else float(np.clip(current_support_ratio, 0.0, 1.0))
            share = {side: (left_share if side == "left" else 1.0 - left_share)
                     * (1.0 - self.stance.toe_load_blend(heel_now[side])) for side in ("left", "right")}
            for side, (pitch_i, roll_i) in (("left", (4, 5)), ("right", (10, 11))):
                flat = 2.0 * share[side]
                rot = self.stance.foot_rotation(side)[:2, :2]
                e_f, v_f = rot.T @ err, rot.T @ err_vel
                tau[pitch_i] += flat * (balance["standing_sagittal"]["kp"] * e_f[0]
                                        + balance["standing_sagittal"]["kd"] * v_f[0])
                tau[roll_i] -= flat * (balance["ankle_roll"]["kp"] * e_f[1]
                                       + balance["ankle_roll"]["kd"] * v_f[1])
        elif params.mode != "pelvis_supported":
            balance = self.control_settings["balance"]
            if self.stance_solution is not None:
                # Solved keyframes place the CoM between sole centres, not ankle joints.
                lf_pos = self.stance.sole_center_world("left")
                rf_pos = self.stance.sole_center_world("right")
            else:
                lf_pos = self.data.xpos[self.kinematics.left_foot_body_id]
                rf_pos = self.data.xpos[self.kinematics.right_foot_body_id]

            if self.trajectory_waypoints:
                pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
                mat_p = self.data.xmat[pelvis_id].reshape(3, 3)
                yaw = float(np.arctan2(mat_p[1, 0], mat_p[0, 0]))
            else:
                yaw = start_heading_rad(params.settings)

            if not yaw:
                cos_y = 1.0
                sin_y = 0.0
            else:
                cos_y = float(np.cos(yaw))
                sin_y = float(np.sin(yaw))

            if is_glide and t < t_settle:
                # Current hold uses right-foot x but still the two-foot y
                # midpoint. Single-leg support needs a different lateral target.
                ref_x = rf_pos[0] + balance["neutral_forward_offset_m"] * cos_y
                ref_y = 0.5 * (lf_pos[1] + rf_pos[1]) + balance["neutral_forward_offset_m"] * sin_y
            elif is_glide and t <= t_push_start + t_push:
                # During Glide and Explosive Throw: shift CoM target forward toward front (Left) foot
                # and reduce ankle braking so whole-body forward velocity builds freely!
                alpha_f = float(np.clip((t - t_settle) / max(t_glide + t_push, 1e-3), 0.0, 1.0))
                support_x = (1.0 - alpha_f) * rf_pos[0] + alpha_f * (
                    balance["glide_left_support_weight"] * lf_pos[0]
                    + balance["glide_right_support_weight"] * rf_pos[0])
                ref_x = support_x + params.glide_forward_lean_offset_m * cos_y
                ref_y = 0.5 * (lf_pos[1] + rf_pos[1]) + params.glide_forward_lean_offset_m * sin_y
            elif self.trajectory_waypoints:
                if current_support_ratio is not None:
                    alpha = float(np.clip(current_support_ratio, 0.0, 1.0))
                else:
                    alpha = self.kinematics.get_stance_com_projection(include_shot=carrying_shot)
                support_x = (1.0 - alpha) * rf_pos[0] + alpha * lf_pos[0]
                support_y = (1.0 - alpha) * rf_pos[1] + alpha * lf_pos[1]
                ref_x = support_x + balance["neutral_forward_offset_m"] * cos_y
                ref_y = support_y + balance["neutral_forward_offset_m"] * sin_y
            else:
                ankle_mid_x = 0.5 * (lf_pos[0] + rf_pos[0])
                ankle_mid_y = 0.5 * (lf_pos[1] + rf_pos[1])
                ref_x = ankle_mid_x + balance["neutral_forward_offset_m"] * cos_y
                ref_y = ankle_mid_y + balance["neutral_forward_offset_m"] * sin_y

            com_err_x = wb_com[0] - ref_x
            com_err_y = wb_com[1] - ref_y

            # Project world errors and velocities into the robot body frame (sagittal = pitch, coronal = roll)
            err_sagittal = com_err_x * cos_y + com_err_y * sin_y
            err_coronal = -com_err_x * sin_y + com_err_y * cos_y
            vel_sagittal = wb_vel[0] * cos_y + wb_vel[1] * sin_y
            vel_coronal = -wb_vel[0] * sin_y + wb_vel[1] * cos_y

            # During the explosive glide/push window, use lighter sagittal velocity damping so we don't brake the throw
            if is_glide and t_settle <= t <= t_push_start + t_push:
                kp_ax, kd_ax = balance["glide_sagittal"]["kp"], balance["glide_sagittal"]["kd"]
            else:
                kp_ax, kd_ax = balance["standing_sagittal"]["kp"], balance["standing_sagittal"]["kd"]

            tau_ankle_pitch = +kp_ax * err_sagittal + kd_ax * vel_sagittal
            tau_ankle_roll = -balance["ankle_roll"]["kp"] * err_coronal - balance["ankle_roll"]["kd"] * vel_coronal
            tau_hip_roll = -balance["hip_roll"]["kp"] * err_coronal - balance["hip_roll"]["kd"] * vel_coronal

            if self.trajectory_waypoints:
                psi_l = float(q[0])
                psi_r = float(q[6])
                tau_lf_pitch = tau_ankle_pitch * np.cos(psi_l) - tau_ankle_roll * np.sin(psi_l)
                tau_lf_roll = tau_ankle_pitch * np.sin(psi_l) + tau_ankle_roll * np.cos(psi_l)
                tau_rf_pitch = tau_ankle_pitch * np.cos(psi_r) - tau_ankle_roll * np.sin(psi_r)
                tau_rf_roll = tau_ankle_pitch * np.sin(psi_r) + tau_ankle_roll * np.cos(psi_r)
                tau[4] += tau_lf_pitch
                tau[10] += tau_rf_pitch
                tau[5] += tau_lf_roll
                tau[11] += tau_rf_roll
            else:
                tau[4] += tau_ankle_pitch
                tau[10] += tau_ankle_pitch
                tau[5] += tau_ankle_roll
                tau[11] += tau_ankle_roll
            tau[2] += tau_hip_roll
            tau[8] += tau_hip_roll

        self.last_torque_terms["balance"] = tau - self.last_torque_terms["ff"] - self.last_torque_terms["pd"]
        self.apply_torques(tau)

    def apply_torques(self, tau):
        """Clip tau to the actuator limits and advance one contact-checked physics step.

        Records the shot's separation from the hand (release, or grip loss when no release
        was requested). step() uses it; so does a planned throw (src/traj_opt.py).
        """
        dt = float(self.model.opt.timestep)
        # 5. Enforce actuator torque limits (`ctrlrange`) and advance MuJoCo step
        self.data.ctrl[:] = np.clip(
            tau,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )
        # Keep the last accepted state for failure display. Never project the
        # shot out of a collision and then continue with fabricated momentum.
        mujoco.mj_copyData(self._previous_data, self.model, self.data)
        try:
            info, peak, robot_peak, separation, recontact = self._advance_contact_physics(dt)
        except ContactPhysicsError as error:
            self.physics_error = str(error)
            mujoco.mj_copyData(self.data, self.model, self._previous_data)
            raise
        self.contact_info = info
        self.max_shot_penetration_m = max(self.max_shot_penetration_m, peak)
        self.max_shot_robot_penetration_m = max(self.max_shot_robot_penetration_m, robot_peak)
        self.step_shot_penetration_m = peak
        self.step_shot_robot_penetration_m = robot_peak
        self.post_release_robot_contact |= recontact
        if separation is not None:
            self.released = True
            self.release_reason = "commanded_release" if self.release_requested else "grip_loss"
            self.release_state, self.release_vel_decomp = separation

    def _advance_contact_physics(self, dt):
        """Retry stiff impacts with smaller physical steps, using unchanged torques.

        Every accepted substep is checked. Failed attempts are discarded in full;
        no position/velocity projection or collision-mask change is permitted.
        """
        # Bound travel between collision queries (shot_contact.max_travel_per_substep_m), including
        # motion of nearby robot surfaces. This prevents a fast shot skipping thin fingers.
        velocity = np.zeros(6)
        speed = float(np.linalg.norm(self.kinematics.get_shot_state()[1]))
        robot_speed = 0.0
        for g in self.shot_contact.robot_geoms:
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM,
                                    g, velocity, 0)
            bound = np.linalg.norm(velocity[3:]) + np.linalg.norm(velocity[:3]) * self.model.geom_rbound[g]
            robot_speed = max(robot_speed, float(bound))
        limits = self.shot_contact.settings
        minimum = max(1, int(np.ceil((speed + robot_speed) * dt / limits["max_travel_per_substep_m"])))
        subdivisions = 2 ** int(np.ceil(np.log2(minimum)))
        failure = ContactPhysicsError("Motion exceeds the contact integration speed limit")
        try:
            while subdivisions <= limits["max_substeps"]:
                mujoco.mj_copyData(self.data, self.model, self._previous_data)
                self.model.opt.timestep = dt / subdivisions
                peak = robot_peak = 0.0
                separation = None
                recontact = False
                try:
                    for _ in range(subdivisions):
                        warnings = self.data.warning.number.copy()
                        mujoco.mj_step(self.model, self.data)
                        mujoco.mj_forward(self.model, self.data)
                        if np.any(self.data.warning.number > warnings):
                            raise ContactPhysicsError("MuJoCo reported a numerical warning; step rejected")
                        info = self.shot_contact.summary()
                        self.shot_contact.check(info)
                        peak = max(peak, info["max_penetration_m"])
                        robot_peak = max(robot_peak, info["robot_penetration_m"])
                        if (self.released or separation is not None) and info["robot_contact_count"]:
                            recontact = True
                        if not self.released and separation is None and info["hand_distance_m"] > limits["release_separation_m"]:
                            pos, vel = self.kinematics.get_shot_state()
                            _, hand_vel = self.kinematics.get_right_hand_state()
                            separation = (ReleaseState(
                                time_s=float(self.data.time), pos_m=pos, vel_m_s=vel,
                                hand_jac_vel_m_s=hand_vel, spurious_impulse_m_s=0.0,
                            ), self.kinematics.decompose_right_hand_velocity())
                    self.max_contact_substeps = max(self.max_contact_substeps, subdivisions)
                    return info, peak, robot_peak, separation, recontact
                except ContactPhysicsError as error:
                    failure = error
                    subdivisions *= 2
            raise failure
        finally:
            self.model.opt.timestep = dt

    @property
    def shot_status(self):
        if self.physics_error:
            return "invalid contact step"
        if self.released:
            return "grip lost" if self.release_reason == "grip_loss" else "released"
        if self.release_requested:
            return "opening hand"
        return "hand contact" if self.contact_info["hand_contact_count"] else "separating"

    def run_rollout(
        self, params, duration_s=None
    ):
        """
        Execute a complete physics rollout in MuJoCo and record all kinematic,
        dynamic, actuator, foot contact, and projectile flight telemetry.
        """
        self.reset(params)
        if duration_s is None:
            duration_s = params.settings["run"]["rollout_duration_s"]
        diagnostics = self.control_settings["diagnostics"]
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
        shot_penetration_log = []
        shot_robot_penetration_log = []
        shot_hand_force_log = []
        shot_hand_contact_log = []

        sim_landing_xy = None
        max_foot_x = -1e9

        for _ in range(n_steps):
            try:
                self.step(params)
            except ContactPhysicsError:
                # Record the last accepted state even if the first step fails.
                if time_log:
                    break

            t = float(self.data.time)
            s_pos, s_vel = self.kinematics.get_shot_state()
            wb_com = self.kinematics.get_whole_body_com(
                include_shot=self.contact_info["hand_normal_force_n"] > 1e-3)
            foot_info = self.dynamics.get_foot_contact_summary()
            q_act, dq_act = self.kinematics.get_actuated_q_dq()

            lf_x = float(self.data.xpos[self.kinematics.left_foot_body_id][0])
            rf_x = float(self.data.xpos[self.kinematics.right_foot_body_id][0])
            max_foot_x = max(max_foot_x, lf_x + diagnostics["foot_forward_extent_m"],
                             rf_x + diagnostics["foot_forward_extent_m"])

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
            shot_penetration_log.append(getattr(self, "step_shot_penetration_m", 0.0))
            shot_robot_penetration_log.append(getattr(self, "step_shot_robot_penetration_m", 0.0))
            shot_hand_force_log.append(self.contact_info["hand_normal_force_n"])
            shot_hand_contact_log.append(self.contact_info["hand_contact_count"])

            # Detect first ground impact of the shot after release
            if (
                self.released
                and sim_landing_xy is None
                and self.contact_info["floor_contact"]
            ):
                sim_landing_xy = s_pos[0:2].copy()
            if self.physics_error:
                break

        pred = None
        sim_flight_dist = None
        sim_origin_dist = None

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
        # These are coarse diagnostics, not a full competition legality check.
        # The foot bound ignores orientation and the rest of the circular rim.
        remained_standing = bool(np.min(pelvis_arr[:, 2]) > diagnostics["minimum_pelvis_height_m"])
        toeboard_foul = bool(max_foot_x > diagnostics["circle_radius_m"])

        telemetry = RolloutTelemetry(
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
        telemetry.shot_radius_m = self.shot_contact.radius_m
        telemetry.shot_mass_kg = self.shot_contact.mass_kg
        telemetry.shot_penetration_m = np.array(shot_penetration_log)
        telemetry.shot_robot_penetration_m = np.array(shot_robot_penetration_log)
        telemetry.shot_hand_force_n = np.array(shot_hand_force_log)
        telemetry.shot_hand_contact_count = np.array(shot_hand_contact_log)
        telemetry.release_command_time_s = self.release_command_time_s
        telemetry.release_reason = self.release_reason
        telemetry.contact_valid = self.physics_error is None
        telemetry.contact_error = self.physics_error
        telemetry.max_shot_penetration_m = self.max_shot_penetration_m
        telemetry.max_shot_robot_penetration_m = self.max_shot_robot_penetration_m
        telemetry.post_release_robot_contact = self.post_release_robot_contact
        telemetry.max_contact_substeps = self.max_contact_substeps
        return telemetry
