"""
stance.py
---------
Contact-consistent stance solve for the H1-2 shot-put start position.

A human prior (joint angles from a config's first waypoint, already grounded by
the controller's reset) is rarely in static equilibrium on the robot: a foot may
be tilted, a sole may float or sink, and the whole-body CoM (robot + 7.26 kg shot
at the right hand) may fall outside the feet. StanceSolver.solve() makes the
smallest change to the floating base and the 12 leg joints so that:

  * both soles are flat (foot z-axis parallel to world z) and resting on z = 0,
  * each foot keeps its prior yaw, and the inter-foot vector stays near the prior
    (optionally scaled by stance_scale),
  * the CoM projects onto the point (1 - support_ratio) * right_sole + support_ratio
    * left_sole, i.e. support_ratio is the fraction of body weight on the LEFT foot
    (balance_solve.left_foot_weight),
  * leg joints stay close to the prior and inside their limits (with a margin),
  * the pelvis stays roughly level.

The upper body (torso, arms, fingers) is kept exactly at the prior.

static_contact_torques() then gives a closed-form feedforward tau* with
S^T tau + J_c^T f = g(q), choosing the foot wrenches whose centre of pressure is
at each sole centre. For a solved stance this needs no optimiser per step.

The controller calls these from reset() when the config's "balance_solve" section
is on; see configs/README.md. Run this file directly for a report:

    python -m src.stance configs/experiments/the_pilot.json
"""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from .utils import descends, heading, mesh_vertices, world_vertices

LEG_INDICES = np.arange(12)
HORIZONTAL_FORCE_WEIGHT = 0.01     # feedforward cost on foot shear (N^2) vs CoP moments (Nm^2)
CONTACT_WEIGHTS = {"placement": 300.0, "yaw": 100.0, "height": 300.0, "flat": 100.0}   # solve() with the feet
                                   # held at given spots (the start with both feet placed, the playback's finish)
# Cradle tilt: world 'up' in the wrist-yaw link frame. A perfectly level palm lets the
# free 7.26 kg ball roll at 2-3 deg of wobble (the 1 Nm fingers cannot grip it), so
# the palm is tipped ~11 deg toward the finger wall (-x) and ~11 deg toward the side
# wall (-z): gravity keeps the ball pressed into that corner of the cupped hand.
# Tilts from 5 to 14 deg all kept the ball through a slow 20 s whole-body turn; past
# ~17 deg the arm is over-constrained.
PALM_UP_WRIST = (-0.2, 1.0, -0.2)        # actuator order: left leg 0..5, right leg 6..11
SIDES = ("left", "right")


class StanceSolution:
    """Result of StanceSolver.solve(). Angles in radians, positions in metres.

    q: full actuated-joint target vector (nu,); base_qpos: floating base
    [x, y, z, qw, qx, qy, qz] with the soles on z = 0; support_ratio: fraction of
    weight on the left foot; com_xy / com_target_xy: solved and requested
    whole-body CoM (with shot) on the floor; sole_centers: side -> world sole
    centre; foot_tilt_deg: side -> foot z-axis angle from vertical;
    max_joint_change_rad: largest leg |q - q_prior|; q_prior: the human prior.
    """

    def __init__(self, q, base_qpos, support_ratio, com_xy, com_target_xy, sole_centers,
                 foot_tilt_deg, max_joint_change_rad, success, message="", q_prior=None):
        self.q = q
        self.base_qpos = base_qpos
        self.support_ratio = support_ratio
        self.com_xy = com_xy
        self.com_target_xy = com_target_xy
        self.sole_centers = sole_centers
        self.foot_tilt_deg = foot_tilt_deg
        self.max_joint_change_rad = max_joint_change_rad
        self.success = success
        self.message = message
        self.q_prior = q_prior

    @property
    def com_error_m(self):
        return float(np.linalg.norm(self.com_xy - self.com_target_xy))


class StanceSolver:
    """Stance solve and static feedforward torques for both feet flat on the floor."""

    def __init__(self, model, data, kinematics):
        self.model = model
        self.data = data
        self.kin = kinematics
        self.shot_mass_kg = float(model.body_mass[kinematics.shot_body_id])
        self.feet = {
            "left": (kinematics.left_foot_geom_id, kinematics.left_foot_body_id),
            "right": (kinematics.right_foot_geom_id, kinematics.right_foot_body_id),
        }
        # Sole polygon (convex hull of the lowest mesh vertices) in each foot BODY frame.
        self.sole_polygon = {}
        self.sole_center_local = {}
        for side, (geom_id, body_id) in self.feet.items():
            poly, z_sole = self._sole_local(geom_id)
            self.sole_polygon[side] = poly
            self.sole_center_local[side] = np.array([poly[:, 0].mean(), poly[:, 1].mean(), z_sole])
        # Toe edge: the middle of the sole's front edge (H1-2's sole is one rigid plate). A foot
        # target is held at it (foot_targets, the start stance with both feet placed).
        self.toe_edge_local = {}
        for side, poly in self.sole_polygon.items():
            front = poly[poly[:, 0] > poly[:, 0].max() - 0.01]
            self.toe_edge_local[side] = np.array([poly[:, 0].max(), front[:, 1].mean(),
                                                  self.sole_center_local[side][2]])
        joint_ids = kinematics.act_joint_ids[LEG_INDICES]
        self.leg_lower = model.jnt_range[joint_ids, 0].copy()
        self.leg_upper = model.jnt_range[joint_ids, 1].copy()
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in kinematics.act_joint_ids]
        self.wrist_indices = np.array([names.index(f"right_wrist_{n}_joint") for n in ("roll", "pitch", "yaw")])
        self.arm_indices = np.array([names.index(n) for n in (
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint")])
        # Robot geoms the shot must clear: everything colliding except the right hand itself.
        self.shot_geom_id = model.geom("shot_geom").id
        self.body_geoms = []
        for g in range(model.ngeom):
            body = int(model.geom_bodyid[g])
            if model.body_rootid[body] != kinematics.pelvis_id or not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            if not descends(model, body, kinematics.right_wrist_body_id):
                self.body_geoms.append(g)
        self.cradle_indices = np.concatenate([self.arm_indices, self.wrist_indices])
        self.torso_body_id = model.body("torso_link").id
        # The throwing hand must also clear the trunk (and the left upper arm across
        # the chest), or a turning chest can press the fingers into it.
        trunk_bodies = {"torso_link", "pelvis", "left_shoulder_pitch_link", "left_shoulder_roll_link",
                        "left_shoulder_yaw_link", "left_elbow_link"}
        self.trunk_geoms = [g for g in self.body_geoms if model.body(model.geom_bodyid[g]).name in trunk_bodies]
        self.hand_geoms = []
        for g in range(model.ngeom):
            body = int(model.geom_bodyid[g])
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            if descends(model, body, kinematics.right_wrist_body_id):
                self.hand_geoms.append(g)
        # Cradle target: world 'up' as seen in the right wrist-yaw link frame. +y is the
        # palm normal (where the shot sits); see PALM_UP_WRIST for the chosen tilt.
        self.palm_up_wrist = np.array(PALM_UP_WRIST, dtype=float) / np.linalg.norm(PALM_UP_WRIST)

    # ------------------------------------------------------------ shot cradle
    def palm_up_error(self):
        """World up seen from the right wrist-yaw link, minus the cradle's target direction."""
        up_in_wrist = self.data.xmat[self.kin.right_wrist_body_id].reshape(3, 3)[2, :]
        return up_in_wrist - self.palm_up_wrist

    def palm_tilt_deg(self):
        """Angle between world up and the cradle's target 'up' in the hand frame (0 = as designed)."""
        up_in_wrist = self.data.xmat[self.kin.right_wrist_body_id].reshape(3, 3)[2, :]
        return float(np.degrees(np.arccos(np.clip(up_in_wrist @ self.palm_up_wrist, -1.0, 1.0))))

    def hand_trunk_clearance(self):
        """Smallest distance (m) between the throwing hand and the trunk / left upper arm."""
        return min(mujoco.mj_geomDistance(self.model, self.data, h, t, 0.05, None)
                   for h in self.hand_geoms for t in self.trunk_geoms)

    def _shot_body_clearance(self):
        """Signed distance from a shot centred at the hand site to the nearest non-hand robot geom."""
        qadr = self.kin.shot_qpos_adr
        self.data.qpos[qadr:qadr + 3] = self.data.site_xpos[self.kin.right_hand_site_id]
        mujoco.mj_kinematics(self.model, self.data)
        return min(mujoco.mj_geomDistance(self.model, self.data, self.shot_geom_id, g, 0.1, None)
                   for g in self.body_geoms)

    def arm_static_torques(self):
        """Static right-arm torques (gravity + shot weight at the hand), in cradle index order.

        The arm is a serial chain off the torso, so these do not depend on how the
        feet share the load. Needs mj_kinematics; runs mj_comPos and mj_rne here.
        """
        mujoco.mj_comPos(self.model, self.data)
        qvel = self.data.qvel.copy()
        self.data.qvel[:] = 0.0
        gravity = np.zeros(self.model.nv)
        mujoco.mj_rne(self.model, self.data, 0, gravity)
        self.data.qvel[:] = qvel
        jac = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac, None, self.kin.right_hand_site_id)
        gravity += -jac.T @ (self.shot_mass_kg * self.model.opt.gravity)
        return gravity[self.kin.act_dof_adr[self.cradle_indices]]

    def cradle_shot(self, q_prior, base_qpos, q_current=None, joint_margin_rad=0.03, clearance_m=0.015,
                    wrist_prior_weight=0.05, arm_prior_weight=0.5, max_torque_fraction=0.6):
        """Turn the right palm up so the free 7.26 kg shot rests in it, nearest to the prior.

        Nothing glues the shot to the hand, so it is only carried when the palm
        faces up and the ball clears the torso/head. This adjusts the 3 right-wrist
        joints freely and the right shoulder/elbow (weighted to stay near the prior)
        to reach that, while keeping each joint's static load (arm + shot weight)
        under max_torque_fraction of its actuator limit so the arm does not sag.
        q_current (default q_prior) supplies the other joints, e.g. legs from a
        stance solve. Returns (q, palm_tilt_deg, clearance_m, torque_fraction).
        """
        q_prior = np.asarray(q_prior, dtype=float)
        idx = self.cradle_indices
        limits = self.model.actuator_ctrlrange[idx, 1]
        joint_ids = self.kin.act_joint_ids[idx]
        lower = self.model.jnt_range[joint_ids, 0] + joint_margin_rad
        upper = self.model.jnt_range[joint_ids, 1] - joint_margin_rad
        weights = np.array([arm_prior_weight] * len(self.arm_indices) + [wrist_prior_weight] * 3)
        self.data.qpos[0:7] = base_qpos
        saved_shot = self.data.qpos[self.kin.shot_qpos_adr:self.kin.shot_qpos_adr + 7].copy()
        q = (q_prior if q_current is None else np.asarray(q_current, dtype=float)).copy()

        def residuals(x):
            q[idx] = x
            self.kin.set_actuated_q(q)
            mujoco.mj_kinematics(self.model, self.data)
            palm_error = self.palm_up_error()
            gap = self._shot_body_clearance()
            overload = np.maximum(0.0, np.abs(self.arm_static_torques()) / limits - max_torque_fraction)
            return np.concatenate([palm_error,
                                   [20.0 * max(0.0, clearance_m - gap)],
                                   5.0 * overload,
                                   weights * (x - q_prior[idx])])

        best = None
        # Wrist roll spans almost a full turn, so try several roll starts.
        n_arm = len(self.arm_indices)
        for roll in (q[idx[n_arm]], q_prior[idx[n_arm]], lower[n_arm], upper[n_arm]):
            start = q[idx].copy()
            start[n_arm] = roll
            start = np.clip(start, lower + 1e-9, upper - 1e-9)
            result = least_squares(residuals, start, bounds=(lower, upper), xtol=1e-10, ftol=1e-10)
            if best is None or result.cost < best.cost:
                best = result
        q[idx] = best.x
        self.kin.set_actuated_q(q)
        clearance = self._shot_body_clearance()
        torque_fraction = float(np.max(np.abs(self.arm_static_torques()) / limits))
        self.data.qpos[self.kin.shot_qpos_adr:self.kin.shot_qpos_adr + 7] = saved_shot
        mujoco.mj_kinematics(self.model, self.data)
        return q.copy(), self.palm_tilt_deg(), clearance, torque_fraction

    # ------------------------------------------------------------------ geometry
    def _sole_local(self, geom_id, thickness_m=0.002):
        """Sole vertices in the foot body frame. A flat foot keeps them on one plane."""
        verts = mesh_vertices(self.model, geom_id)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, self.model.geom_quat[geom_id])
        verts_body = verts @ rot.reshape(3, 3).T + self.model.geom_pos[geom_id]
        z_sole = float(verts_body[:, 2].min())
        sole = verts_body[verts_body[:, 2] < z_sole + thickness_m]
        hull = ConvexHull(sole[:, :2])
        return sole[hull.vertices], z_sole

    def sole_center_world(self, side):
        body_id = self.feet[side][1]
        return self.data.xpos[body_id] + self.data.xmat[body_id].reshape(3, 3) @ self.sole_center_local[side]

    def toe_edge_world(self, side):
        body_id = self.feet[side][1]
        return self.data.xpos[body_id] + self.data.xmat[body_id].reshape(3, 3) @ self.toe_edge_local[side]

    def foot_rotation(self, side):
        return self.data.xmat[self.feet[side][1]].reshape(3, 3)

    def lowest_sole_z(self):
        """Lowest world z over both foot collision meshes."""
        lowest = np.inf
        for geom_id, _ in self.feet.values():
            lowest = min(lowest, float(world_vertices(self.model, self.data, geom_id)[:, 2].min()))
        return lowest

    def whole_body_com(self, with_shot=True):
        """com_with_shot(), or with with_shot False the robot's own CoM (no shot in the hand)."""
        return self.com_with_shot() if with_shot else self.data.subtree_com[self.kin.pelvis_id].copy()

    def com_with_shot(self):
        """Whole-body CoM with the shot's mass at the right-hand site (valid before contact settles)."""
        robot_com = self.data.subtree_com[self.kin.pelvis_id]
        hand = self.data.site_xpos[self.kin.right_hand_site_id]
        total = self.kin.robot_mass_kg + self.shot_mass_kg
        return (self.kin.robot_mass_kg * robot_com + self.shot_mass_kg * hand) / total

    # --------------------------------------------------------------------- solve
    def _set_state(self, x, q_fixed, quat_prior, free):
        """x = [base xyz (3), base rotation vector relative to prior (3), q[free]]."""
        self.data.qpos[0:3] = x[0:3]
        delta = np.zeros(4)
        angle = float(np.linalg.norm(x[3:6]))
        if angle < 1e-12:
            delta[:] = [1.0, 0.0, 0.0, 0.0]
        else:
            mujoco.mju_axisAngle2Quat(delta, x[3:6] / angle, angle)
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, delta, quat_prior)   # world-frame rotation applied to the prior
        self.data.qpos[3:7] = quat
        q = q_fixed.copy()
        q[free] = x[6:]
        self.kin.set_actuated_q(q)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return q

    def solve(self, q_prior, base_prior, support_ratio=0.5, stance_scale=1.0,
              joint_margin_rad=0.06, cradle=False, q_start=None, weights=None,
              clearance_m=0.015, max_torque_fraction=0.6, pelvis_yaw_target=None,
              foot_targets=None, max_trunk_tilt_deg=None, max_nfev=2000, with_shot=True):
        """Find the nearest statically balanced, both-feet-flat stance to the prior.

        q_prior: actuated joint vector (nu,), e.g. the controller's q_cocked.
        base_prior: floating-base qpos[0:7] that grounds the prior (from reset()).
        cradle: also free the right shoulder/elbow/wrist and require a palm-up hand
            that clears the body with arm torques under max_torque_fraction of their
            limits (see cradle_shot). Everything is solved together, because the
            hand's orientation depends on the base and the arm moves the CoM.
        q_start: optional warm start for the free joints (defaults to q_prior).
        pelvis_yaw_target: optional world pelvis yaw (rad) to reach
            (balance_solve.pelvis_heading_deg).
        foot_targets: optional {side: {"anchor": toe edge xy, "yaw": rad}} (see
            foot_targets()). Each foot is held flat with its toe edge at the anchor and that
            yaw. Without them the feet stay near where the prior puts them.
        max_trunk_tilt_deg: if set, the pelvis and torso stay within this angle of
            vertical (otherwise, when hip yaw limits bind, the solver may get a turn by
            leaning the whole trunk over).
        with_shot: False balances the robot alone, for a pose without the shot in the hand
            (start_pose.holding_shot false, e.g. after the throw): its weight is not
            counted and the hand is not cradled.
        Leaves data.qpos at the solution with soles on z = 0 (call mj_forward after).
        """
        w = {"trunk_tilt": 50.0, "flat": 30.0, "height": 100.0, "yaw": 3.0, "placement": 5.0, "com": 50.0,
             "prior": 0.5, "level": 0.5, "palm": 10.0, "clearance": 20.0, "torque": 5.0,
             "arm_prior": 0.5, "wrist_prior": 0.05, "pelvis_yaw": 20.0}
        if weights:
            w.update(weights)
        q_prior = np.asarray(q_prior, dtype=float).copy()
        base_prior = np.asarray(base_prior, dtype=float).copy()
        quat_prior = base_prior[3:7] / np.linalg.norm(base_prior[3:7])
        support_ratio = float(np.clip(support_ratio, 0.0, 1.0))
        cradle = cradle and with_shot
        free = np.concatenate([LEG_INDICES, self.cradle_indices]) if cradle else LEG_INDICES
        free_ids = self.kin.act_joint_ids[free]
        arm_margin = np.full(len(free) - len(LEG_INDICES), 0.03)
        margins = np.concatenate([np.full(len(LEG_INDICES), joint_margin_rad), arm_margin])
        n_arm = len(self.arm_indices)
        prior_weights = np.array([w["prior"]] * len(LEG_INDICES)
                                 + ([w["arm_prior"]] * n_arm + [w["wrist_prior"]] * 3 if cradle else []))
        arm_limits = self.model.actuator_ctrlrange[self.cradle_indices, 1]
        shot_adr = self.kin.shot_qpos_adr
        saved_shot = self.data.qpos[shot_adr:shot_adr + 7].copy()

        x_prior = np.concatenate([base_prior[0:3], np.zeros(3), q_prior[free]])
        self._set_state(x_prior, q_prior, quat_prior, free)
        foot_xy_prior = {s: self.sole_center_world(s)[:2].copy() for s in SIDES}
        foot_yaw_prior = {s: heading(self.foot_rotation(s)) for s in SIDES}
        mid_prior = 0.5 * (foot_xy_prior["left"] + foot_xy_prior["right"])
        place_target = {s: mid_prior + stance_scale * (foot_xy_prior[s] - mid_prior) for s in SIDES}

        def residuals(x):
            q = self._set_state(x, q_prior, quat_prior, free)
            r = []
            for side in SIDES:
                rot = self.foot_rotation(side)
                if foot_targets is None:
                    point = self.sole_center_world(side)
                    target_xy, target_yaw = place_target[side], foot_yaw_prior[side]
                else:
                    point = self.toe_edge_world(side)
                    target_xy, target_yaw = foot_targets[side]["anchor"], foot_targets[side]["yaw"]
                yaw_err = heading(rot) - target_yaw
                r += [w["flat"] * rot[2, 0], w["flat"] * rot[2, 1],
                      w["height"] * point[2],
                      w["yaw"] * np.arctan2(np.sin(yaw_err), np.cos(yaw_err))]
                r += list(w["placement"] * (point[:2] - np.asarray(target_xy, dtype=float)))
            p_l = self.sole_center_world("left")[:2]
            p_r = self.sole_center_world("right")[:2]
            com_target = (1.0 - support_ratio) * p_r + support_ratio * p_l
            r += list(w["com"] * (self.whole_body_com(with_shot)[:2] - com_target))
            r += list(prior_weights * (q[free] - q_prior[free]))
            pelvis_rot = self.data.xmat[self.kin.pelvis_id].reshape(3, 3)
            r += [w["level"] * pelvis_rot[0, 2], w["level"] * pelvis_rot[1, 2]]
            if pelvis_yaw_target is not None:
                err = heading(pelvis_rot) - pelvis_yaw_target
                r += [w["pelvis_yaw"] * np.arctan2(np.sin(err), np.cos(err))]
            if max_trunk_tilt_deg is not None:
                cap = np.cos(np.radians(max_trunk_tilt_deg))
                for body in (self.kin.pelvis_id, self.torso_body_id):
                    r += [w["trunk_tilt"] * max(0.0, cap - self.data.xmat[body][8])]
            if cradle:
                r += list(w["palm"] * self.palm_up_error())
                overload = np.maximum(0.0, np.abs(self.arm_static_torques()) / arm_limits - max_torque_fraction)
                r += list(w["torque"] * overload)
                r += [w["clearance"] * max(0.0, clearance_m - self._shot_body_clearance())]
                r += [w["clearance"] * max(0.0, clearance_m - self.hand_trunk_clearance())]
            return np.array(r)

        lower = np.concatenate([[-np.inf] * 3, [-0.6] * 3, self.model.jnt_range[free_ids, 0] + margins])
        upper = np.concatenate([[np.inf] * 3, [0.6] * 3, self.model.jnt_range[free_ids, 1] - margins])
        x0 = x_prior.copy()
        if q_start is not None:
            x0[6:] = np.asarray(q_start, dtype=float)[free]
        result = least_squares(residuals, np.clip(x0, lower + 1e-9, upper - 1e-9),
                               bounds=(lower, upper), xtol=1e-10, ftol=1e-10, max_nfev=max_nfev)

        q = self._set_state(result.x, q_prior, quat_prior, free)
        self.data.qpos[shot_adr:shot_adr + 7] = saved_shot
        self.data.qpos[2] -= self.lowest_sole_z()        # exact touch-down, no penetration
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

        centres = {s: self.sole_center_world(s).copy() for s in SIDES}
        tilt = {s: float(np.degrees(np.arccos(np.clip(self.foot_rotation(s)[2, 2], -1.0, 1.0))))
                for s in SIDES}
        com_target = ((1.0 - support_ratio) * self.sole_center_world("right")[:2]
                      + support_ratio * self.sole_center_world("left")[:2])
        com_xy = self.whole_body_com(with_shot)[:2].copy()
        ok = bool(result.success and max(tilt.values()) < 1.0
                  and np.linalg.norm(com_xy - com_target) < 0.01
                  and max(abs(self.sole_center_world(side)[2]) for side in SIDES) < 0.003)
        solution = StanceSolution(
            q=q, base_qpos=self.data.qpos[0:7].copy(), support_ratio=support_ratio,
            com_xy=com_xy, com_target_xy=com_target, sole_centers=centres, foot_tilt_deg=tilt,
            max_joint_change_rad=float(np.abs(q[LEG_INDICES] - q_prior[LEG_INDICES]).max()),
            success=ok, message=str(result.message), q_prior=q_prior,
        )
        solution.with_shot = with_shot
        return solution

    def apply(self, solution):
        """Put the robot at a solved stance (base + joints, zero velocity) and run mj_forward."""
        self.data.qpos[0:7] = solution.base_qpos
        self.kin.set_actuated_q(solution.q)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def solve_with_shot(self, q_prior, base_prior, support_ratio=0.5, cradle=True, with_shot=True,
                        **solve_options):
        """Stance solve that also keeps the free shot resting in a palm-up hand.

        cradle_shot() at the prior's base picks the wrist branch (the roll joint
        spans nearly a full turn, so this needs a multi-start), then one coupled
        solve() moves base, legs and right arm together. Returns
        (StanceSolution, palm_tilt_deg). With cradle=False this is plain solve();
        with with_shot=False there is no shot at all (robot alone, no cradle).
        """
        cradle = cradle and with_shot
        q_start = None
        if cradle:
            q_start, *_ = self.cradle_shot(q_prior, np.asarray(base_prior, dtype=float))
        solution = self.solve(q_prior, base_prior, support_ratio, cradle=cradle, q_start=q_start,
                              with_shot=with_shot, **solve_options)
        return solution, self.palm_tilt_deg()

    def foot_targets(self):
        """Where both feet are now, as solve() foot targets: {side: {"anchor": toe edge xy, "yaw"}}."""
        return {s: {"anchor": self.toe_edge_world(s)[:2].copy(), "yaw": heading(self.foot_rotation(s))}
                for s in SIDES}

    # ------------------------------------------------------------- feedforward
    def static_contact_torques(self, include_shot=True):
        """Closed-form static torques for two flat feet, the CoP of each at its sole centre.

        Solves S^T tau + J_c^T f = g(q): the 6 floating-base rows fix the total foot
        wrench; among those, choose the 12-D wrench with the smallest moments about
        the sole centres (so the CoP sits mid-sole) plus a tiny torque regulariser.
        Uses the current data (call mj_forward first). Returns (tau (nu,), wrench (12,)).
        Wrench order: [F_left, M_left_about_sole, F_right, M_right_about_sole].
        """
        nv = self.model.nv
        jacobians = []
        for side in SIDES:
            jac_p, jac_r = np.zeros((3, nv)), np.zeros((3, nv))
            mujoco.mj_jacBody(self.model, self.data, jac_p, jac_r, self.feet[side][1])
            jacobians += [jac_p, jac_r]
        jac_c = np.vstack(jacobians)
        g = self.data.qfrc_bias.copy()
        if include_shot:
            jac_h = np.zeros((3, nv))
            mujoco.mj_jacSite(self.model, self.data, jac_h, None, self.kin.right_hand_site_id)
            g += -jac_h.T @ (self.shot_mass_kg * self.model.opt.gravity)
        # Re-express each foot wrench about its sole centre: M_body = M_sole + r x F.
        transform = np.zeros((12, 12))
        for i, side in enumerate(SIDES):
            r = self.sole_center_world(side) - self.data.xpos[self.feet[side][1]]
            skew = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
            block = np.eye(6)
            block[3:, :3] = skew
            transform[6 * i:6 * i + 6, 6 * i:6 * i + 6] = block
        act = self.kin.act_dof_adr
        a_base = jac_c[:, 0:6].T @ transform
        a_act = jac_c[:, act].T @ transform
        # Cost per foot: horizontal force (static balance needs none; without this the
        # feet may "squeeze" each other with large internal forces that a lightly
        # loaded foot cannot hold by friction), and moments about the sole centre.
        weights = []
        for side in SIDES:
            weights += [HORIZONTAL_FORCE_WEIGHT, HORIZONTAL_FORCE_WEIGHT, 0, 1.0, 1.0, 0.1]
        moment_weight = np.diag(weights)
        hessian = moment_weight + 1e-4 * a_act.T @ a_act + 1e-8 * np.eye(12)
        kkt = np.block([[hessian, a_base.T], [a_base, np.zeros((6, 6))]])
        rhs = np.concatenate([1e-4 * a_act.T @ g[act], g[0:6]])
        wrench = np.linalg.solve(kkt, rhs)[:12]
        return g[act] - a_act @ wrench, wrench


def format_report(solution, joint_names):
    """Human-readable summary of a stance solve: residuals and per-joint changes."""
    lines = [f"Stance solve: {'OK' if solution.success else 'NOT CONVERGED'} ({solution.message})",
             f"  shot in the hand: {'yes' if getattr(solution, 'with_shot', True) else 'no (robot alone)'}",
             f"  support_ratio (weight on left foot) = {solution.support_ratio:.2f}",
             f"  CoM xy = {np.round(solution.com_xy, 4)}  target = {np.round(solution.com_target_xy, 4)}"
             f"  error = {1000 * solution.com_error_m:.1f} mm",
             f"  pelvis z = {solution.base_qpos[2]:.3f} m"]
    for side in SIDES:
        c = solution.sole_centers[side]
        lines.append(f"  {side:5s} sole centre = ({c[0]:+.3f}, {c[1]:+.3f}, {1000 * c[2]:+.1f} mm), "
                     f"tilt = {solution.foot_tilt_deg[side]:.2f} deg")
    lines.append("  joint changes vs prior (every joint that moved more than 0.1 deg):")
    for i in range(len(solution.q)):
        d = np.degrees(solution.q[i] - solution.q_prior[i])
        if abs(d) <= 0.1:
            continue
        lines.append(f"    {joint_names[i]:26s} {solution.q_prior[i]:+.3f} -> {solution.q[i]:+.3f} rad ({d:+6.1f})")
    return "\n".join(lines)


def solved_summary(ctrl, solution):
    """Read-only facts of a solved pose, written into its waypoint for the explorer:
    world yaw (deg, 0 = facing the sector) of the pelvis, chest and each foot, and the
    left-foot weight share. The controller ignores this entry."""
    stance = ctrl.stance
    stance.apply(solution)
    yaw = lambda rot: round(float(np.degrees(heading(rot))), 1)
    out = {"pelvis_yaw_deg": yaw(ctrl.data.xmat[ctrl.kinematics.pelvis_id].reshape(3, 3)),
           "chest_yaw_deg": yaw(ctrl.data.xmat[stance.torso_body_id].reshape(3, 3))}
    for side in SIDES:
        out[f"{side}_foot_yaw_deg"] = yaw(stance.foot_rotation(side))
    out["left_share"] = round(float(solution.support_ratio), 3)
    return out


def solved_entries(ctrl):
    """One read-only "solved" entry per waypoint, after ctrl.reset(params).

    Every entry has "posture": all 51 actuated joints (rad) the controller actually targets at
    that waypoint, with inherited values filled in. "stance_solved" says whether that posture
    came out of the stance solve: only waypoint 0 can (the pose, when balance_solve.on). It then
    also carries the world yaws, left-foot share and floating base ("base_pos" [x, y, z] m,
    "base_quat" [w, x, y, z]). Later waypoints are not solved: their posture is just the raw
    targets resolved over earlier waypoints."""
    saved_qpos, saved_qvel = ctrl.data.qpos.copy(), ctrl.data.qvel.copy()
    entries = []
    for i, wp in enumerate(ctrl.trajectory_waypoints):
        solution = ctrl.stance_solution if i == 0 else None
        q = solution.q if solution is not None else wp["q"]
        posture = {name: round(float(q[j]), 4) for j, name in enumerate(ctrl.joint_names)}
        if solution is None:
            entries.append({"stance_solved": False, "posture": posture})
            continue
        entry = {"stance_solved": True, **solved_summary(ctrl, solution)}
        entry["base_pos"] = [round(float(v), 4) for v in solution.base_qpos[0:3]]
        entry["base_quat"] = [round(float(v), 5) for v in solution.base_qpos[3:7]]
        entry["posture"] = posture
        entries.append(entry)
    ctrl.data.qpos[:], ctrl.data.qvel[:] = saved_qpos, saved_qvel   # leave the simulation as it was
    mujoco.mj_forward(ctrl.model, ctrl.data)
    return entries


def write_solved(config_path, ctrl=None, model=None):
    """Store every waypoint's "solved" entry (see solved_entries) in a config file.

    Only the "solved" keys change; the raw waypoints are left as written. Pass a ctrl
    that was just reset() from this same file to reuse its solve; otherwise the file is
    re-solved on a fresh MjData. Returns True when the file changed (it is not rewritten
    when nothing changed)."""
    import json
    from pathlib import Path

    from .controller import ThrowTrajectoryParams, WholeBodyShotPutController

    path = Path(config_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not raw.get("waypoints"):
        return False
    if ctrl is None:
        if model is None:
            model = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parents[1] / "assets/h1_2_shotput_scene.xml"))
        ctrl = WholeBodyShotPutController(model, mujoco.MjData(model))
        ctrl.reset(ThrowTrajectoryParams.from_config(path))
    entries = solved_entries(ctrl)
    if len(entries) != len(raw["waypoints"]):
        raise ValueError(f"{path}: {len(raw['waypoints'])} waypoints in the file, {len(entries)} resolved")
    for wp, entry in zip(raw["waypoints"], entries):
        wp["solved"] = entry
    text = json.dumps(raw, indent=2) + "\n"
    if text == path.read_text(encoding="utf-8"):
        return False
    path.write_text(text, encoding="utf-8")
    return True


def store_solved_for_run(ctrl, config_source):
    """Called by run_shotput (start and hot-reload) right after ctrl.reset(params): keep the
    config file's "solved" entries in step with the solve this run just did."""
    from pathlib import Path
    if config_source is None or Path(str(config_source)).suffix != ".json" or not Path(str(config_source)).is_file():
        return
    try:
        changed = write_solved(config_source, ctrl=ctrl)
    except Exception as error:   # never stop a simulation over this bookkeeping
        print(f"[solved] Could not store solved postures: {error}")
        return
    if changed:
        print(f"[solved] Stored every waypoint's solved posture (all joints) in {config_source}")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from .controller import ThrowTrajectoryParams, WholeBodyShotPutController

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Stance solve report of a keyframe pose file, or store its solved postures.")
    parser.add_argument("config", nargs="?", default=str(root / "configs/experiments/the_pilot.json"))
    parser.add_argument("--write-solved", action="store_true",
                        help="Store every waypoint's solved posture (all 51 joints) in the config's \"solved\" entries")
    args = parser.parse_args()
    if args.write_solved:
        changed = write_solved(args.config)
        print(f"{'Updated' if changed else 'Unchanged'}: solved postures in {args.config}")
        raise SystemExit(0)

    model = mujoco.MjModel.from_xml_path(str(root / "assets/h1_2_shotput_scene.xml"))
    data = mujoco.MjData(model)
    ctrl = WholeBodyShotPutController(model, data)
    ctrl.reset(ThrowTrajectoryParams.from_config(args.config))
    if ctrl.stance_solution is None:
        print("Config has balance_solve.on = false; solving with defaults for this report.")
        solver = StanceSolver(model, data, ctrl.kinematics)
        sol = solver.solve(ctrl.q_cocked, data.qpos[0:7].copy())
    else:
        sol = ctrl.stance_solution
    print(format_report(sol, ctrl.joint_names))
    ctrl.stance.apply(sol)
    print("  feet in pose-file terms (start_pose.planted_foot_xy_m = ankle point, heading):")
    for side, body in (("left", ctrl.kinematics.left_foot_body_id), ("right", ctrl.kinematics.right_foot_body_id)):
        rot = data.xmat[body].reshape(3, 3)
        print(f"    {side:5s} ankle = ({data.xpos[body][0]:+.4f}, {data.xpos[body][1]:+.4f}), "
              f"heading = {np.degrees(heading(rot)):+.1f} deg")
