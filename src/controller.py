"""
controller.py
-------------
Puts the H1-2 into a keyframe pose file's pose in MuJoCo and holds it under full physics.
Read reset(), then step().

reset() stands the pose on its planted foot, runs the balance solve (src/stance.py) when the file
turns it on, and places the free shot in the hand (or on the floor, for a pose without it).
step() holds a balance-solved pose: joint PD about it, the solve's contact-consistent static
torques as feedforward, and CoM feedback through the ankles. A pose without a balance solve can
be reset (previewed, used as a keyframe) but not held.

The shot is a free body supported only by physical contacts. Its separation from the hand is
measured in every step (apply_torques); invalid contact steps are rejected, never repaired by
teleporting the ball. The physics playback of a planned throw (src/playback.py) drives the robot
through apply_torques with its own torques.
"""

from copy import deepcopy

import mujoco
import numpy as np

from .configuration import FOOT_ORIGIN_HEIGHT_M, load_config, load_defaults, validate_config
from .dynamics import H1Dynamics
from .kinematics import H1Kinematics
from .shot import ContactPhysicsError, ReleaseState, ShotContact
from .stance import CONTACT_WEIGHTS, StanceSolver

SHOT_PARKED_XY_M = (4.0, 0.0)   # where the shot lies in a pose without it (start_pose.holding_shot false)


class ThrowTrajectoryParams:
    """A keyframe pose file (configs/experiments/*.json) as loaded, with every inherited value.
    settings holds its sections: start_pose, balance_solve, waypoints, controller and run."""

    def __init__(self, settings, source=None):
        self.settings = deepcopy(settings)
        self._config_source = source

    @classmethod
    def from_config(cls, name_or_path):
        return cls(load_config(name_or_path), str(name_or_path))

    def to_config(self):
        return deepcopy(self.settings)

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
        self.robot_remained_standing = robot_remained_standing
        self.toeboard_foul = toeboard_foul
        self.max_torque_saturation_ratio = max_torque_saturation_ratio


class WholeBodyShotPutController:
    """The H1-2 with the shot: a keyframe pose, its static balance hold, and contact-checked steps."""

    CARRY_RADIUS_M = 0.04   # shot centre within this of the hand site ...
    CARRY_MEMORY_S = 0.05   # ... and in palm contact within this long ago counts as carried

    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.kinematics = H1Kinematics(model, data)
        self.dynamics = H1Dynamics(model, data, self.kinematics)
        defaults = load_defaults()["controller"]
        self.shot_contact = ShotContact(model, data, self.kinematics, defaults["shot_contact"])
        self.stance = StanceSolver(model, data, self.kinematics)
        self.stance_solution = None
        self.stance_palm_tilt_deg = None
        self._previous_data = mujoco.MjData(model)
        self.nu = self.kinematics.nu
        self.joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(joint_id))
                            for joint_id in self.kinematics.act_joint_ids]
        self.joint_indices = {name: i for i, name in enumerate(self.joint_names)}
        self._configure_control(defaults)
        self.q_cocked = np.zeros(self.nu)
        self.released = False
        self.release_state = None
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

    def _set_cupped_finger_angles(self, q_vec):
        """The fingers' held grip (posture_defaults.fingers_held in configs/controller/default.json)."""
        self._apply_named_pose(q_vec, self.control_settings["posture_defaults"]["fingers_held"])

    def _build_waypoints(self, params):
        """Each waypoint's 51 joint targets: its posture over the previous waypoint's targets, the
        first one over the held finger grip. Waypoint 0 is the pose; later waypoints are only
        resolved for the file's "solved" records."""
        raw_waypoints = params.settings["waypoints"]
        if not raw_waypoints:
            raise ValueError("A pose file needs at least one waypoint: waypoint 0 is its pose")
        q_current = np.zeros(self.nu)
        self._set_cupped_finger_angles(q_current)
        waypoints = []
        for i, wp in enumerate(raw_waypoints):
            q_target = q_current.copy()
            self._apply_named_pose(q_target, wp.get("posture", {}), f"waypoints[{i}].posture", check_limits=True)
            waypoints.append({"name": wp.get("name", f"waypoint_{i}"), "q": q_target})
            q_current = q_target
        return waypoints

    def reset(self, params):
        """
        Reset to the file's pose: waypoint 0's joints, the planted foot flat on z = 0 at its spot
        and heading, the balance solve when the file turns it on, and a collision-free shot in
        the hand (or parked on the floor for a pose without it). No equality constraint or
        external force holds the ball.
        """
        params.validate()
        mujoco.mj_resetData(self.model, self.data)
        self._configure_control(params.settings["controller"])
        self.trajectory_waypoints = self._build_waypoints(params)
        self.q_cocked = self.trajectory_waypoints[0]["q"].copy()
        self.kinematics.set_actuated_q(self.q_cocked)
        pose = params.settings["start_pose"]   # see configs/README.md
        planted = pose["planted_foot"]

        # Hang the robot from the planted foot: that sole flat on z = 0 at the given floor
        # point and heading; everything else follows from the joints.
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
            old_value = self.trajectory_waypoints[0]["q"][idx]
            for wp in self.trajectory_waypoints:   # later waypoints that inherited it follow
                if np.isclose(wp["q"][idx], old_value, atol=1e-12):
                    wp["q"][idx] = tuned
        self.data.qpos[2] += pose["raise_m"]
        mujoco.mj_forward(self.model, self.data)

        self._solve_initial_stance(params)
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
        if not settings["on"]:
            return
        pose = params.settings["start_pose"]
        holding = pose["holding_shot"]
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
        old_first = self.trajectory_waypoints[0]["q"].copy()
        for wp in self.trajectory_waypoints:
            inherited = np.isclose(wp["q"], old_first, atol=1e-12)
            wp["q"][inherited] = solution.q[inherited]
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
                             "yaw": yaw}
        return targets

    def _shot_in_hand(self):
        """Whether the hand is carrying the shot: contact with a short memory, near the hand.

        The instantaneous palm contact force flickers to zero on micro-bounces; using
        it alone drops the shot's weight from the arm feedforward for single steps,
        which jerks the arm and causes the next bounce. Contact within the last
        CARRY_MEMORY_S rides through those gaps, and still lets go promptly after a
        real release.
        """
        t = float(self.data.time)
        if self.contact_info["hand_normal_force_n"] > 1e-3:
            self._last_hand_contact_s = t
        last = self._last_hand_contact_s
        if last is None or t - last > self.CARRY_MEMORY_S:
            return False
        shot = self.data.qpos[self.kinematics.shot_qpos_adr:self.kinematics.shot_qpos_adr + 3]
        hand = self.data.site_xpos[self.kinematics.right_hand_site_id]
        return bool(np.linalg.norm(shot - hand) < self.CARRY_RADIUS_M)

    def step(self, params):
        """
        Hold the balance-solved pose for one physics step: joint PD about it, the closed-form
        contact-consistent static torques (each foot's load at mid-sole) as feedforward, and
        CoM feedback through each loaded foot's ankle; then one checked physics step.
        """
        if self.physics_error:
            raise ContactPhysicsError(self.physics_error)
        if self.stance_solution is None:
            raise ValueError("This pose has balance_solve.on false: it can be previewed, not held under physics")
        t = float(self.data.time)
        dt = float(self.model.opt.timestep)
        q, dq = self.kinematics.get_actuated_q_dq()
        q_des = self.q_cocked
        dq_des = np.zeros(self.nu)
        com_ref_xy = self.stance_solution.com_xy

        carrying_shot = self._shot_in_hand()
        wb_com = self.kinematics.get_whole_body_com(include_shot=carrying_shot)
        if carrying_shot != self._was_carrying_shot or self.prev_wb_com is None or t <= 0.0:
            wb_vel = np.zeros(3)
        else:
            wb_vel = (wb_com - self.prev_wb_com) / dt
        self.prev_wb_com = wb_com.copy()
        self._was_carrying_shot = carrying_shot

        # Joint PD plus the closed-form statics of the solved stance: tau = kp * angle_error
        # + kd * speed_error + feedforward. Joint tracking and a balance loop, not a contact QP.
        tau_ff, _ = self.stance.static_contact_torques(include_shot=carrying_shot)
        tau = self.kp * (q_des - q) + self.kd * (dq_des - dq) + tau_ff

        # CoM position/velocity feedback about the solved CoM, applied through each foot's ankle
        # in that foot's own frame. An ankle can only move its centre of pressure in proportion
        # to the load on that foot, so the feedback is split by the solved weight share. Equal
        # shares reproduce the full gain on each foot.
        balance = self.control_settings["balance"]
        err = wb_com[:2] - np.asarray(com_ref_xy)
        err_vel = wb_vel[:2]
        left_share = float(np.clip(self.stance_solution.support_ratio, 0.0, 1.0))
        share = {"left": left_share, "right": 1.0 - left_share}
        for side, (pitch_i, roll_i) in (("left", (4, 5)), ("right", (10, 11))):
            flat = 2.0 * share[side]
            rot = self.stance.foot_rotation(side)[:2, :2]
            e_f, v_f = rot.T @ err, rot.T @ err_vel
            tau[pitch_i] += flat * (balance["standing_sagittal"]["kp"] * e_f[0]
                                    + balance["standing_sagittal"]["kd"] * v_f[0])
            tau[roll_i] -= flat * (balance["ankle_roll"]["kp"] * e_f[1]
                                   + balance["ankle_roll"]["kd"] * v_f[1])
        self.apply_torques(tau)

    def apply_torques(self, tau):
        """Clip tau to the actuator limits and advance one contact-checked physics step.

        Records the shot's separation from the hand (release, or grip loss when no release
        was requested). step() uses it; so does the playback of a planned throw (src/playback.py).
        """
        dt = float(self.model.opt.timestep)
        # Enforce actuator torque limits (`ctrlrange`) and advance the MuJoCo step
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
            self.release_state = separation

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
                            separation = ReleaseState(time_s=float(self.data.time), pos_m=pos, vel_m_s=vel)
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
        Hold the pose under physics for duration_s (default: the file's run.duration_s) and record
        the kinematic, actuator, foot contact and shot telemetry.
        """
        self.reset(params)
        if duration_s is None:
            duration_s = params.settings["run"]["duration_s"]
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
            shot_penetration_log.append(self.step_shot_penetration_m)
            shot_robot_penetration_log.append(self.step_shot_robot_penetration_m)
            shot_hand_force_log.append(self.contact_info["hand_normal_force_n"])
            shot_hand_contact_log.append(self.contact_info["hand_contact_count"])
            if self.physics_error:
                break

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
