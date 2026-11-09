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
    (same meaning as waypoint support_ratio and H1Dynamics),
  * leg joints stay close to the prior and inside their limits (with a margin),
  * the pelvis stays roughly level.

The upper body (torso, arms, fingers) is kept exactly at the prior.

static_contact_torques() then gives a closed-form feedforward tau* with
S^T tau + J_c^T f = g(q), choosing the foot wrenches whose centre of pressure is
at each sole centre. For a solved stance this needs no optimiser per step.

The controller calls these from reset() when the config's "balance_solve" section
is on; see configs/POSE_GUIDE.md. Run this file directly for a report:

    python -m src.stance configs/experiments/the_standing_technique.json
"""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

LEG_INDICES = np.arange(12)
HEEL_UP_RAD = np.radians(0.5)      # above this heel lift a foot is treated as on its toe edge
HEEL_FULL_RAD = np.radians(3.0)    # load fully at the toe edge from this heel lift on
HORIZONTAL_FORCE_WEIGHT = 0.01     # feedforward cost on foot shear (N^2) vs CoP moments (Nm^2)
# Cradle tilt: world 'up' in the wrist-yaw link frame. A perfectly level palm lets the
# free 7.26 kg ball roll at 2-3 deg of wobble (the 1 Nm fingers cannot grip it), so
# the palm is tipped ~11 deg toward the finger wall (-x) and ~11 deg toward the side
# wall (-z): gravity keeps the ball pressed into that corner of the cupped hand.
# Over the full standing turn, tilts from 5 to 14 deg all keep the ball; past ~17 deg
# the arm is over-constrained and the turn degrades.
PALM_UP_WRIST = (-0.2, 1.0, -0.2)        # actuator order: left leg 0..5, right leg 6..11
SIDES = ("left", "right")


def _same_edge(f0, f1):
    """Anchor edge shared by two targets of one foot (anchors only interpolate on one edge)."""
    e0, e1 = f0.get("edge", "toe"), f1.get("edge", "toe")
    if e0 != e1:
        raise ValueError(f"a foot cannot change its anchor edge within one move ({e0} -> {e1})")
    return e0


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
        # Toe edge: H1-2's sole is one rigid plate (no toe joint), so with the heel
        # raised the foot rests on the front edge of the sole. It is the pivot point.
        self.toe_edge_local = {}
        for side, poly in self.sole_polygon.items():
            front = poly[poly[:, 0] > poly[:, 0].max() - 0.01]
            self.toe_edge_local[side] = np.array([poly[:, 0].max(), front[:, 1].mean(),
                                                  self.sole_center_local[side][2]])
        # Heel edge: with the toe raised the foot rests on the back edge of the sole
        # (a heel pivot, e.g. turning a lightly loaded foot's toe out).
        self.heel_edge_local = {}
        for side, poly in self.sole_polygon.items():
            back = poly[poly[:, 0] < poly[:, 0].min() + 0.01]
            self.heel_edge_local[side] = np.array([poly[:, 0].min(), back[:, 1].mean(),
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
            ancestor = body
            while ancestor and ancestor != kinematics.right_wrist_body_id:
                ancestor = int(model.body_parentid[ancestor])
            if not ancestor:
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
            ancestor = body
            while ancestor and ancestor != kinematics.right_wrist_body_id:
                ancestor = int(model.body_parentid[ancestor])
            if ancestor:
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
        mesh_id = int(self.model.geom_dataid[geom_id])
        adr, num = int(self.model.mesh_vertadr[mesh_id]), int(self.model.mesh_vertnum[mesh_id])
        verts = self.model.mesh_vert[adr:adr + num]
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

    def heel_edge_world(self, side):
        body_id = self.feet[side][1]
        return self.data.xpos[body_id] + self.data.xmat[body_id].reshape(3, 3) @ self.heel_edge_local[side]

    def edge_world(self, side, edge):
        """World point of a foot's "toe" or "heel" edge (the pivot of a raised foot)."""
        return self.toe_edge_world(side) if edge == "toe" else self.heel_edge_world(side)

    def heel_angle(self, side):
        """Foot pitch (rad): positive when the heel is above the toe (on the toe edge),
        negative when the toe is above the heel (on the heel edge)."""
        return float(np.arcsin(np.clip(-self.foot_rotation(side)[2, 0], -1.0, 1.0)))

    @staticmethod
    def toe_load_blend(heel_rad):
        """0 for a flat foot, 1 once the heel (or, for negative pitch, the toe) is up:
        how much of the foot's load sits on one edge instead of the whole sole."""
        return float(np.clip(abs(heel_rad) / HEEL_FULL_RAD, 0.0, 1.0))

    def support_point_world(self, side, heel_rad):
        """Where the foot carries load: mid-sole when flat, moving to the toe edge as the
        heel lifts (heel_rad > 0) or to the heel edge as the toe lifts (heel_rad < 0)."""
        b = self.toe_load_blend(heel_rad)
        edge = self.toe_edge_world(side) if heel_rad >= 0 else self.heel_edge_world(side)
        return (1.0 - b) * self.sole_center_world(side) + b * edge

    def foot_rotation(self, side):
        return self.data.xmat[self.feet[side][1]].reshape(3, 3)

    def lowest_sole_z(self):
        """Lowest world z over both foot collision meshes."""
        lowest = np.inf
        for geom_id, _ in self.feet.values():
            mesh_id = int(self.model.geom_dataid[geom_id])
            adr, num = int(self.model.mesh_vertadr[mesh_id]), int(self.model.mesh_vertnum[mesh_id])
            verts = self.model.mesh_vert[adr:adr + num]
            world = verts @ self.data.geom_xmat[geom_id].reshape(3, 3).T + self.data.geom_xpos[geom_id]
            lowest = min(lowest, float(world[:, 2].min()))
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

    @staticmethod
    def _yaw(rot):
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def solve(self, q_prior, base_prior, support_ratio=0.5, stance_scale=1.0,
              joint_margin_rad=0.06, cradle=False, q_start=None, weights=None,
              clearance_m=0.015, max_torque_fraction=0.6, pelvis_yaw_target=None,
              pelvis_z_target=None, foot_targets=None, body_torque_fraction=None,
              max_trunk_tilt_deg=None, max_nfev=2000, with_shot=True):
        """Find the nearest statically balanced, both-feet-flat stance to the prior.

        q_prior: actuated joint vector (nu,), e.g. the controller's q_cocked.
        base_prior: floating-base qpos[0:7] that grounds the prior (from reset()).
        cradle: also free the right shoulder/elbow/wrist and require a palm-up hand
            that clears the body with arm torques under max_torque_fraction of their
            limits (see cradle_shot). Everything is solved together, because the
            hand's orientation depends on the base and the arm moves the CoM.
        q_start: optional warm start for the free joints (defaults to q_prior).
        pelvis_yaw_target / pelvis_z_target: optional world pelvis yaw (rad) and
            height (m) to reach, used for keyframes after the start (solve_keyframe).
        foot_targets: optional {side: {"anchor": edge xy, "yaw": rad, "heel": rad,
            "edge": "toe" | "heel"}} (see foot_targets()). Each foot's anchor edge (toe
            by default) is held on the floor at its anchor with that yaw and pitch
            (heel 0 = flat, > 0 heel up on the toe edge, < 0 toe up on the heel edge). Used for keyframes and
            paths after the start; the start stance keeps the prior's own placement.
        body_torque_fraction: if set, every leg and torso joint's static torque (with
            the actual contacts: load at mid-sole, or at the toe edge for a raised heel)
            is kept under this fraction of its actuator limit. The ankles are the
            binding ones on the toe edge (H1-2 ankle pitch is 60 Nm).
        max_trunk_tilt_deg: if set, the pelvis and torso stay within this angle of
            vertical (otherwise, when hip yaw limits bind, the solver may get a turn by
            leaning the whole trunk over).
        with_shot: False balances the robot alone, for a pose without the shot in the hand
            (start_pose.holding_shot false, e.g. after the throw): its weight is not
            counted and the hand is not cradled.
        Leaves data.qpos at the solution with soles on z = 0 (call mj_forward after).
        """
        body_joints = np.arange(13)   # legs + torso
        body_limits = self.model.actuator_ctrlrange[body_joints, 1]
        w = {"trunk_tilt": 50.0, "body_torque": 50.0, "flat": 30.0, "height": 100.0, "yaw": 3.0, "placement": 5.0, "com": 50.0,
             "prior": 0.5, "level": 0.5, "palm": 10.0, "clearance": 20.0, "torque": 5.0,
             "arm_prior": 0.5, "wrist_prior": 0.05, "pelvis_yaw": 20.0, "pelvis_z": 50.0}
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
        foot_yaw_prior = {s: self._yaw(self.foot_rotation(s)) for s in SIDES}
        mid_prior = 0.5 * (foot_xy_prior["left"] + foot_xy_prior["right"])
        place_target = {s: mid_prior + stance_scale * (foot_xy_prior[s] - mid_prior) for s in SIDES}
        heel = {s: 0.0 for s in SIDES}
        if foot_targets is not None:
            heel = {s: float(foot_targets[s]["heel"]) for s in SIDES}

        def support_point(side):
            return self.support_point_world(side, heel[side])

        def residuals(x):
            q = self._set_state(x, q_prior, quat_prior, free)
            r = []
            for side in SIDES:
                rot = self.foot_rotation(side)
                if foot_targets is None:
                    point = self.sole_center_world(side)
                    target_xy, target_yaw = place_target[side], foot_yaw_prior[side]
                else:
                    point = self.edge_world(side, foot_targets[side].get("edge", "toe"))
                    target_xy, target_yaw = foot_targets[side]["anchor"], foot_targets[side]["yaw"]
                yaw_err = self._yaw(rot) - target_yaw
                r += [w["flat"] * (rot[2, 0] + np.sin(heel[side])), w["flat"] * rot[2, 1],
                      w["height"] * point[2],
                      w["yaw"] * np.arctan2(np.sin(yaw_err), np.cos(yaw_err))]
                r += list(w["placement"] * (point[:2] - np.asarray(target_xy, dtype=float)))
            p_l = support_point("left")[:2]
            p_r = support_point("right")[:2]
            com_target = (1.0 - support_ratio) * p_r + support_ratio * p_l
            r += list(w["com"] * (self.whole_body_com(with_shot)[:2] - com_target))
            r += list(prior_weights * (q[free] - q_prior[free]))
            pelvis_rot = self.data.xmat[self.kin.pelvis_id].reshape(3, 3)
            r += [w["level"] * pelvis_rot[0, 2], w["level"] * pelvis_rot[1, 2]]
            if pelvis_yaw_target is not None:
                err = self._yaw(pelvis_rot) - pelvis_yaw_target
                r += [w["pelvis_yaw"] * np.arctan2(np.sin(err), np.cos(err))]
            if pelvis_z_target is not None:
                r += [w["pelvis_z"] * (self.data.qpos[2] - pelvis_z_target)]
            if max_trunk_tilt_deg is not None:
                cap = np.cos(np.radians(max_trunk_tilt_deg))
                for body in (self.kin.pelvis_id, self.torso_body_id):
                    r += [w["trunk_tilt"] * max(0.0, cap - self.data.xmat[body][8])]
            if body_torque_fraction is not None:
                tau, _ = self.static_contact_torques(heel=heel, gravity=self.gravity_forces(include_shot=with_shot))
                over = np.maximum(0.0, np.abs(tau[body_joints]) / body_limits - np.asarray(body_torque_fraction))
                r += list(w["body_torque"] * over)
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
        tilt_error = max(abs(tilt[s] - np.degrees(abs(heel[s]))) for s in SIDES)
        com_target = (1.0 - support_ratio) * support_point("right")[:2] + support_ratio * support_point("left")[:2]
        com_xy = self.whole_body_com(with_shot)[:2].copy()
        ok = bool(result.success and tilt_error < 1.0
                  and np.linalg.norm(com_xy - com_target) < 0.01
                  and max(abs(support_point(side)[2]) for side in SIDES) < 0.003)
        solution = StanceSolution(
            q=q, base_qpos=self.data.qpos[0:7].copy(), support_ratio=support_ratio,
            com_xy=com_xy, com_target_xy=com_target, sole_centers=centres, foot_tilt_deg=tilt,
            max_joint_change_rad=float(np.abs(q[LEG_INDICES] - q_prior[LEG_INDICES]).max()),
            success=ok, message=str(result.message), q_prior=q_prior,
        )
        solution.heel_rad = dict(heel)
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

    def foot_targets(self, edges=None):
        """Current {side: {"anchor", "yaw", "heel", "edge"}} of both feet. edges:
        optional {side: "toe" | "heel"}, the edge each anchor is measured at (and the
        foot would pivot about); default toe. A toe-edge foot reports heel >= 0, a
        heel-edge foot heel <= 0 (the edge it can actually stand on)."""
        edges = {s: (edges or {}).get(s, "toe") for s in SIDES}
        out = {}
        for s in SIDES:
            pitch = self.heel_angle(s)
            out[s] = {"anchor": self.edge_world(s, edges[s])[:2].copy(), "yaw": self._yaw(self.foot_rotation(s)),
                      "heel": max(0.0, pitch) if edges[s] == "toe" else min(0.0, pitch), "edge": edges[s]}
        return out

    @staticmethod
    def moved_feet(feet, side, turn_rad=0.0, heel_rad=None):
        """Copy of feet with one foot pivoted about its anchor edge by turn_rad (+ = toward
        +x from a sideways start) and/or its pitch set to heel_rad. The anchor never moves."""
        out = {s: dict(v) for s, v in feet.items()}
        out[side]["yaw"] = feet[side]["yaw"] + turn_rad
        if heel_rad is not None:
            out[side]["heel"] = heel_rad
        return out

    def grounded_pelvis_yaw(self, q, side, foot):
        """World pelvis yaw of joint vector q when foot `side` sits at target `foot`
        ({"yaw", "heel"}): rigid-body kinematics up from that foot."""
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.kin.set_actuated_q(q)
        mujoco.mj_kinematics(self.model, self.data)
        rel = self.data.xmat[self.kin.pelvis_id].reshape(3, 3).T @ self.foot_rotation(side)
        cy, sy = np.cos(foot["yaw"]), np.sin(foot["yaw"])
        ch, sh = np.cos(foot["heel"]), np.sin(foot["heel"])
        foot_rot = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[ch, 0, sh], [0, 1, 0], [-sh, 0, ch]])
        return self._yaw(foot_rot @ rel.T)

    def contact_path(self, start, feet_start, q_end, feet_end, support_ratio_end, nodes=8,
                     joint_margin_rad=0.06, cradle=True, body_torque_fraction=None,
                     max_trunk_tilt_deg=None):
        """Statically balanced poses from a solved start to q_end while the feet follow
        their contact targets (planted, heel lifting/lowering, pivoting about the toe edge).

        Straight joint interpolation between two such poses does not keep a closed
        two-foot chain on the floor (the feet drift, tilt or dig in). Each node takes
        the interpolated joints as its prior, interpolates each foot's yaw and heel
        lift (anchors fixed) and the weight split, and re-solves legs and base, and
        with cradle the right arm so the palm keeps carrying the shot all the way.
        body_torque_fraction keeps every leg/torso joint's static torque under that
        share of its limit. Node 0 is start; the last node is q_end projected onto feet_end.
        Returns (alphas, [StanceSolution, ...]).
        """
        if body_torque_fraction is None:
            body_torque_fraction = BODY_TORQUE_FRACTION
        if max_trunk_tilt_deg is None:
            max_trunk_tilt_deg = TRUNK_TILT_CAP_DEG
        alphas = np.linspace(0.0, 1.0, nodes + 1)
        # The target pose's pelvis yaw follows from its joints and a foot that does not
        # move (flat, same spot in both): track it at every node, or the re-solve may
        # rebalance by swinging the whole body about the planted foot.
        still = [side for side in SIDES if feet_end[side]["heel"] == 0.0
                 and np.allclose(feet_end[side]["anchor"], feet_start[side]["anchor"])
                 and abs(feet_end[side]["yaw"] - feet_start[side]["yaw"]) < 1e-9] or ["left"]
        self.apply(start)
        yaw_start = self._yaw(self.data.xmat[self.kin.pelvis_id].reshape(3, 3))
        yaw_end = self.grounded_pelvis_yaw(np.asarray(q_end, dtype=float), still[0], feet_end[still[0]])
        yaw_step = np.arctan2(np.sin(yaw_end - yaw_start), np.cos(yaw_end - yaw_start))
        path = [start]
        for a in alphas[1:]:
            feet = {}
            for side in SIDES:
                f0, f1 = feet_start[side], feet_end[side]
                dyaw = np.arctan2(np.sin(f1["yaw"] - f0["yaw"]), np.cos(f1["yaw"] - f0["yaw"]))
                feet[side] = {"anchor": (1 - a) * np.asarray(f0["anchor"]) + a * np.asarray(f1["anchor"]),
                              "yaw": f0["yaw"] + a * dyaw, "heel": (1 - a) * f0["heel"] + a * f1["heel"],
                              "edge": _same_edge(f0, f1)}
            q_mid = (1.0 - a) * start.q + a * np.asarray(q_end, dtype=float)
            ratio = (1.0 - a) * start.support_ratio + a * support_ratio_end
            path.append(self.solve(q_mid, path[-1].base_qpos, ratio, foot_targets=feet,
                                   pelvis_yaw_target=yaw_start + a * yaw_step,
                                   q_start=path[-1].q, cradle=cradle,
                                   body_torque_fraction=body_torque_fraction,
                                   max_trunk_tilt_deg=max_trunk_tilt_deg,
                                   weights={"placement": 300.0, "yaw": 100.0, "height": 300.0, "flat": 100.0},
                                   joint_margin_rad=joint_margin_rad))
        return alphas, path

    def planted_path(self, start, q_end, support_ratio_end, nodes=8, joint_margin_rad=0.06):
        """contact_path with both feet staying exactly where they are in start."""
        self.apply(start)
        feet = self.foot_targets()
        return self.contact_path(start, feet, q_end, feet, support_ratio_end, nodes, joint_margin_rad)

    def solve_contact_keyframe(self, previous, feet, posture=None, support_ratio=None,
                               pelvis_yaw_target=None, cradle=True, feet_previous=None, steps=8,
                               **solve_options):
        """Whole-body keyframe from a solved one with the feet at the given contact targets.

        feet: {side: {"anchor", "yaw", "heel"}} (see foot_targets / moved_feet).
        posture: upper-body intent {joint index: angle}, reached from previous.q.
        pelvis_yaw_target: world pelvis yaw to reach (rad), optional.
        feet_previous: the feet in `previous` (default: measured from it).

        Solved by continuation: every target (feet, posture, weight split, pelvis yaw)
        is ramped from `previous` in `steps` small solves, each warm-started from the
        last. A single big solve can land on a different but equally valid branch
        (the cradled arm has several palm-up solutions) that the robot cannot reach
        by a smooth move; continuation keeps the branch the robot is actually on.
        Returns (StanceSolution, palm_tilt_deg).
        """
        weights = {"placement": 300.0, "yaw": 100.0, "height": 300.0, "flat": 100.0}
        weights.update(solve_options.pop("weights", None) or {})
        self.apply(previous)
        if feet_previous is None:
            feet_previous = self.foot_targets()
        yaw_start = self._yaw(self.data.xmat[self.kin.pelvis_id].reshape(3, 3))
        ratio_end = previous.support_ratio if support_ratio is None else support_ratio
        solution = previous
        for a in np.linspace(0.0, 1.0, steps + 1)[1:]:
            step_feet = {}
            for side in SIDES:
                f0, f1 = feet_previous[side], feet[side]
                dyaw = np.arctan2(np.sin(f1["yaw"] - f0["yaw"]), np.cos(f1["yaw"] - f0["yaw"]))
                step_feet[side] = {"anchor": (1 - a) * np.asarray(f0["anchor"]) + a * np.asarray(f1["anchor"]),
                                   "yaw": f0["yaw"] + a * dyaw, "heel": (1 - a) * f0["heel"] + a * f1["heel"],
                                   "edge": _same_edge(f0, f1)}
            q_prior = solution.q.copy()
            for index, angle in (posture or {}).items():
                q_prior[index] = (1 - a) * previous.q[index] + a * angle
            yaw_target = None
            if pelvis_yaw_target is not None:
                dyaw = np.arctan2(np.sin(pelvis_yaw_target - yaw_start), np.cos(pelvis_yaw_target - yaw_start))
                yaw_target = yaw_start + a * dyaw
            solution = self.solve(
                q_prior, solution.base_qpos, (1 - a) * previous.support_ratio + a * ratio_end,
                cradle=cradle, q_start=q_prior, weights=weights, foot_targets=step_feet,
                pelvis_yaw_target=yaw_target, **solve_options)
        return solution, self.palm_tilt_deg()

    def solve_keyframe(self, previous, posture=None, pelvis_turn_rad=0.0, pelvis_rise_m=0.0,
                       support_ratio=None, cradle=True, **solve_options):
        """Next whole-body keyframe from a solved one, with both feet left exactly where they are.

        previous: StanceSolution to continue from (e.g. the controller's stance_solution).
        posture: upper-body intent, {joint index: angle} applied on top of previous.q
            (e.g. a more negative torso_joint to let the chest lag the hips).
        pelvis_turn_rad: change of world pelvis yaw (+ turns toward +x from a sideways start).
        pelvis_rise_m: change of pelvis height (> 0 extends the legs).
        support_ratio: new left-foot weight share (default: previous one).
        Legs and base are solved so the soles stay planted and flat and the CoM moves
        over the new weight split; with cradle the right palm keeps carrying the shot.
        Returns (StanceSolution, palm_tilt_deg).
        """
        self.apply(previous)
        q_prior = previous.q.copy()
        for index, angle in (posture or {}).items():
            q_prior[index] = angle
        pelvis_yaw = self._yaw(self.data.xmat[self.kin.pelvis_id].reshape(3, 3))
        solve_options.setdefault("foot_targets", self.foot_targets())
        weights = {"placement": 300.0, "yaw": 100.0}
        weights.update(solve_options.pop("weights", None) or {})
        solution = self.solve(
            q_prior, previous.base_qpos,
            previous.support_ratio if support_ratio is None else support_ratio,
            cradle=cradle, q_start=q_prior, weights=weights,
            pelvis_yaw_target=pelvis_yaw + pelvis_turn_rad,
            pelvis_z_target=previous.base_qpos[2] + pelvis_rise_m, **solve_options)
        return solution, self.palm_tilt_deg()

    # ------------------------------------------------------------- feedforward
    def gravity_forces(self, include_shot=True):
        """Generalized gravity (robot + shot weight at the hand) at the current pose, zero velocity.
        Needs mj_kinematics; runs mj_comPos and mj_rne itself."""
        mujoco.mj_comPos(self.model, self.data)
        qvel = self.data.qvel.copy()
        self.data.qvel[:] = 0.0
        g = np.zeros(self.model.nv)
        mujoco.mj_rne(self.model, self.data, 0, g)
        self.data.qvel[:] = qvel
        if include_shot:
            jac = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jac, None, self.kin.right_hand_site_id)
            g += -jac.T @ (self.shot_mass_kg * self.model.opt.gravity)
        return g

    def static_contact_torques(self, include_shot=True, heel=None, gravity=None):
        """Closed-form static torques for two feet, CoP held at each foot's support point.

        heel: optional {side: heel lift rad}; a foot with its heel up carries load at
        its toe edge (moments there weighted heavily), otherwise at mid-sole.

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
        if gravity is not None:
            g = np.asarray(gravity, dtype=float).copy()
        else:
            g = self.data.qfrc_bias.copy()
            if include_shot:
                jac_h = np.zeros((3, nv))
                mujoco.mj_jacSite(self.model, self.data, jac_h, None, self.kin.right_hand_site_id)
                g += -jac_h.T @ (self.shot_mass_kg * self.model.opt.gravity)
        # Re-express each foot wrench about its sole centre: M_body = M_sole + r x F.
        transform = np.zeros((12, 12))
        for i, side in enumerate(SIDES):
            r = (self.support_point_world(side, (heel or {}).get(side, 0.0))
                 - self.data.xpos[self.feet[side][1]])
            skew = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
            block = np.eye(6)
            block[3:, :3] = skew
            transform[6 * i:6 * i + 6, 6 * i:6 * i + 6] = block
        act = self.kin.act_dof_adr
        a_base = jac_c[:, 0:6].T @ transform
        a_act = jac_c[:, act].T @ transform
        # Cost per foot: horizontal force (static balance needs none; without this the
        # feet may "squeeze" each other with large internal forces that a lightly
        # loaded foot cannot hold by friction), and moments about the support point
        # (CoP at mid-sole, or pinned at the toe edge when the heel is up).
        weights = []
        for side in SIDES:
            w = 1.0 + 99.0 * self.toe_load_blend((heel or {}).get(side, 0.0))
            weights += [HORIZONTAL_FORCE_WEIGHT, HORIZONTAL_FORCE_WEIGHT, 0, w, w, 0.1]
        moment_weight = np.diag(weights)
        hessian = moment_weight + 1e-4 * a_act.T @ a_act + 1e-8 * np.eye(12)
        kkt = np.block([[hessian, a_base.T], [a_base, np.zeros((6, 6))]])
        rhs = np.concatenate([1e-4 * a_act.T @ g[act], g[0:6]])
        wrench = np.linalg.solve(kkt, rhs)[:12]
        return g[act] - a_act @ wrench, wrench


def stance_settings_for(params):
    """The config's "balance_solve" section (empty dict when absent)."""
    return params.settings.get("balance_solve") or {}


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


TURN_PREFIX = "turn_"   # names of the generated turn waypoints (replaced on regeneration)

# Standing-throw turn, start to rest. Each phase: name, duration (s), left-foot weight
# share, target pelvis / chest world yaw (deg, 0 = facing the sector; or "torso_deg",
# the torso joint itself, leaving the pelvis yaw to the solver), and per-foot changes
# relative to the stance: turn_deg about the foot's pivot edge, toe_deg = toe lifted
# (standing on the heel edge). Checked feasible with the real H1-2 limits from the
# standing-technique start (85% on the right foot).
TURN_PHASES = (
    # 1. Left foot: weight to ~45% on it, toe up, turn the toe 40 deg toward the sector, toe down.
    {"name": "left_load", "duration_s": 2.5, "support_ratio": 0.45, "pelvis_deg": -98, "chest_deg": -125},
    {"name": "left_toe_up", "duration_s": 2.5, "support_ratio": 0.45, "pelvis_deg": -98, "chest_deg": -125,
     "left": {"toe_deg": 8}},
    {"name": "left_turn", "duration_s": 2.5, "support_ratio": 0.45, "pelvis_deg": -90, "chest_deg": -110,
     "left": {"turn_deg": 40}},
    {"name": "left_toe_down", "duration_s": 1.0, "support_ratio": 0.45, "pelvis_deg": -90, "chest_deg": -110,
     "left": {"toe_deg": 0}},
    # 2. Right foot: toe up, turn 30 deg on the heel while the chest comes round, toe down.
    {"name": "right_toe_up", "duration_s": 3.0, "support_ratio": 0.45, "pelvis_deg": -92, "chest_deg": -110,
     "right": {"toe_deg": 8}},
    {"name": "right_turn", "duration_s": 3.0, "support_ratio": 0.45, "torso_deg": 60,
     "right": {"turn_deg": 30}},
    {"name": "right_toe_down", "duration_s": 1.5, "support_ratio": 0.55, "pelvis_deg": -72, "chest_deg": -10,
     "right": {"toe_deg": 0}},
    # 3. Settle 50/50 facing the sector.
    {"name": "settle", "duration_s": 2.5, "support_ratio": 0.5, "pelvis_deg": -72, "chest_deg": -10},
)
# Why these numbers (all from the real H1-2 limits):
# - In the wide start stance the straight left leg leans in toward the hips, so the
#   left ankle roll (+-15 deg) is already at its limit; turning that toe toward the
#   sector needs more roll. Moving ~45% of the weight onto the left foot brings the
#   hips over it and frees the ankle; below ~30% the left foot cannot turn at all.
# - A loaded flat foot cannot twist (friction), so each foot turns on an edge. The
#   heel edge, not the toe: it sits ~8 cm behind the ankle (toe edge ~17 cm ahead),
#   so standing on it costs the ankle about half the torque (right ankle <= ~50% of
#   60 Nm, against ~65% on the toe), and lifting the toe moves the ankle away from
#   its pitch limit instead of toward it.
# - Turning the left foot frees the left hip yaw (+-24.6 deg), which was what kept the
#   hips from opening; the pelvis ends ~26 deg more open than the start.
TRUNK_TILT_CAP_DEG = 25.0
# Static torque caps (fraction of each actuator's limit) for legs + torso, leaving room
# for feedback and dynamics. The margin matters most on the small ankle actuators
# (60 / 40 Nm, where balance feedback alone commands up to ~20 Nm); hips, knees and
# torso (200-300 Nm) keep 25% = 50-75 Nm. Ankle pitch is 0.65: standing upright on the
# toe edge during the pivot statically needs ~65% of the 60 Nm right ankle (less is
# only reachable by leaning the trunk), so that is the thinnest margin in the turn.
BODY_TORQUE_FRACTION = np.array([0.75, 0.75, 0.75, 0.75, 0.65, 0.6,
                                 0.75, 0.75, 0.75, 0.75, 0.65, 0.6, 0.75])


def foot_edges(feet_specs):
    """Pivot edge per foot from waypoint "feet" entries: a foot that is ever given a
    toe lift ("toe_deg") pivots about its heel edge for the whole motion, otherwise
    about its toe edge. A foot cannot use both heel_deg and toe_deg."""
    edges = {s: "toe" for s in SIDES}
    for spec in feet_specs:
        for side, change in (spec or {}).items():
            if "toe_deg" in change:
                edges[side] = "heel"
    for spec in feet_specs:
        for side, change in (spec or {}).items():
            if edges[side] == "heel" and change.get("heel_deg", 0.0):
                raise ValueError(f"feet.{side}: a foot pivots on its heel (toe_deg) or its toe (heel_deg), not both")
    return edges


def feet_from_spec(feet_stance, spec):
    """Contact targets for both feet from {side: {"turn_deg", "heel_deg", "toe_deg"}},
    all relative to the stance (feet_stance from foot_targets(edges), feet flat)."""
    out = {}
    for side in SIDES:
        change = spec.get(side, {})
        out[side] = dict(feet_stance[side])
        out[side]["yaw"] = feet_stance[side]["yaw"] + np.radians(change.get("turn_deg", 0.0))
        out[side]["heel"] = np.radians(change.get("heel_deg", 0.0) - change.get("toe_deg", 0.0))
    return out


def turn_waypoints(ctrl, phases=TURN_PHASES, rest_s=100.0, strict=True):
    """Waypoints that turn the body toward the sector and stop at rest.

    Starts from the controller's solved stance (call ctrl.reset() with the stance
    enabled). Each phase may move either foot relative to the stance ("left" /
    "right": turn_deg, and heel_deg to stand on the toe edge or toe_deg to stand on
    the heel edge); keys left out keep the previous phase's value. The whole body is
    solved with the feet on those contacts, the CoM over the phase's weight split,
    the pelvis and chest at their target yaws, and the shot cradled.
    Returns (waypoints, solutions); the last waypoint holds the final pose for rest_s s.
    strict=False keeps going past a phase that does not converge (for exploring).
    """
    start = ctrl.stance_solution
    if start is None:
        raise ValueError("turn_waypoints needs balance_solve.on = true in the config")
    stance = ctrl.stance
    stance.apply(start)
    edges = foot_edges([{s: phase[s] for s in SIDES if s in phase} for phase in phases])
    feet_stance = stance.foot_targets(edges)
    for side in SIDES:
        feet_stance[side]["heel"] = 0.0
    torso = ctrl.joint_indices["torso_joint"]
    spec = {}
    previous, waypoints, solutions = start, [], []
    feet_before = feet_stance
    for phase in phases:
        for side in SIDES:
            if side in phase:
                spec.setdefault(side, {}).update(phase[side])
        feet = feet_from_spec(feet_stance, spec)
        pelvis_deg = phase.get("pelvis_deg")
        posture = {}
        if "torso_deg" in phase:
            posture[torso] = np.radians(phase["torso_deg"])
        elif pelvis_deg is not None and "chest_deg" in phase:
            posture[torso] = np.radians(phase["chest_deg"] - pelvis_deg)
        solution, palm = stance.solve_contact_keyframe(previous, feet, posture, phase["support_ratio"],
                                                       None if pelvis_deg is None else np.radians(pelvis_deg),
                                                       feet_previous=feet_before,
                                                       body_torque_fraction=BODY_TORQUE_FRACTION,
                                                       max_trunk_tilt_deg=TRUNK_TILT_CAP_DEG)
        if strict and not solution.success:
            raise ValueError(f"turn phase {phase['name']} has no balanced solution: {solution.message}")
        waypoint = {"name": TURN_PREFIX + phase["name"], "transition_duration_s": phase["duration_s"],
                    "support_ratio": phase["support_ratio"], "feet_planted": True,
                    "posture": {ctrl.joint_names[i]: round(float(solution.q[i]), 4) for i in range(27)}}
        if spec:
            waypoint["feet"] = {side: dict(change) for side, change in spec.items()}
        waypoint["solved"] = solved_summary(ctrl, solution)
        waypoints.append(waypoint)
        solutions.append((solution, palm))
        previous, feet_before = solution, feet
    waypoints.append({"name": TURN_PREFIX + "rest", "hold_duration_s": rest_s,
                      "support_ratio": phases[-1]["support_ratio"], "solved": dict(waypoints[-1]["solved"])})
    return waypoints, solutions


def solved_summary(ctrl, solution):
    """Read-only facts of a solved pose, written into its waypoint for the explorer:
    world yaw (deg, 0 = facing the sector) of the pelvis, chest and each foot, and the
    left-foot weight share. The controller ignores this entry."""
    stance = ctrl.stance
    stance.apply(solution)
    yaw = lambda rot: round(float(np.degrees(stance._yaw(rot))), 1)
    out = {"pelvis_yaw_deg": yaw(ctrl.data.xmat[ctrl.kinematics.pelvis_id].reshape(3, 3)),
           "chest_yaw_deg": yaw(ctrl.data.xmat[stance.torso_body_id].reshape(3, 3))}
    for side in SIDES:
        out[f"{side}_foot_yaw_deg"] = yaw(stance.foot_rotation(side))
    out["left_share"] = round(float(solution.support_ratio), 3)
    return out


def solved_entries(ctrl):
    """One read-only "solved" entry per waypoint, after ctrl.reset(params) (not hold/preview).

    Every entry has "posture": all 51 actuated joints (rad) the controller actually
    targets at that waypoint, with inherited values filled in. "stance_solved" says
    whether that posture came out of the stance solve: waypoint 0's balanced start, a
    "feet_planted" waypoint (end of its contact path), or a hold of such a pose. Those
    also carry the world yaws, left-foot share and floating base ("base_pos" [x, y, z] m,
    "base_quat" [w, x, y, z]). Other waypoints (after the first unplanned move) are not
    solved: their posture is just the raw targets resolved over earlier waypoints."""
    wps = ctrl.trajectory_waypoints or []
    paths = getattr(ctrl, "planted_paths", {}) or {}
    saved_qpos, saved_qvel = ctrl.data.qpos.copy(), ctrl.data.qvel.copy()
    current = ctrl.stance_solution
    entries = []
    for i, wp in enumerate(wps):
        if i == 0:
            solution = current
        elif i in paths:
            solution = current = paths[i]["solutions"][-1]
        elif current is not None and "com_xy" in wp:
            solution = current   # a hold of the last solved pose
        else:
            solution = current = None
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
    that was just reset() from this same file without hold/preview/--set overrides to
    reuse its solve; otherwise the file is re-solved on a fresh MjData (~30 s).
    Returns True when the file changed (it is not rewritten when nothing changed)."""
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
        params = ThrowTrajectoryParams.from_config(path)
        params.settings["run"].update(hold_pose=False, preview=False)   # plan every waypoint, not just the start
        ctrl.reset(params)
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


def store_solved_for_run(ctrl, params, config_source, cli_overrides=None):
    """Called by run_shotput (start and hot-reload) right after ctrl.reset(params): keep
    the config file's "solved" entries in step with the solve this run just did. Skipped
    when the run was changed from the command line (hold/preview only plan waypoint 0;
    --set changes parameters), since the file would then get numbers it does not produce."""
    from pathlib import Path
    if config_source is None or Path(str(config_source)).suffix != ".json" or not Path(str(config_source)).is_file():
        return
    overrides = cli_overrides or {}
    if params.holds_initial_pose or overrides.get("set"):
        print(f"[solved] Not updating {Path(str(config_source)).name}: hold/preview/--set run. "
              f"Use: python -m src.stance {config_source} --write-solved")
        return
    try:
        changed = write_solved(config_source, ctrl=ctrl)
    except Exception as error:   # never stop a simulation over this bookkeeping
        print(f"[solved] Could not store solved postures: {error}")
        return
    if changed:
        print(f"[solved] Stored every waypoint's solved posture (all joints) in {config_source}")


def insert_turn(config, waypoints, start_hold_s=1.0, solved=None):
    """Put generated turn waypoints right after waypoint 0 of a raw config dict,
    replacing earlier generated ones (names starting with TURN_PREFIX). Other
    waypoints are kept in order after them."""
    kept = [wp for wp in config["waypoints"][1:] if not wp.get("name", "").startswith(TURN_PREFIX)]
    first = dict(config["waypoints"][0])
    for key in ("duration_s", "transition_duration_s"):
        first.pop(key, None)
    first["hold_duration_s"] = start_hold_s
    if solved is not None:
        first["solved"] = solved
    config["waypoints"] = [first, *waypoints, *kept]
    return config


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from .controller import ThrowTrajectoryParams, WholeBodyShotPutController
    from .configuration import apply_cli_overrides

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Stance solve report, or write a first-turn config.")
    parser.add_argument("config", nargs="?", default=str(root / "configs/experiments/the_standing_technique.json"))
    parser.add_argument("--write-turn", action="store_true",
                        help="Write the turn-to-the-sector waypoints into the config, after waypoint 0")
    parser.add_argument("--write-solved", action="store_true",
                        help="Store every waypoint's solved posture (all 51 joints) in the config's \"solved\" entries")
    args = parser.parse_args()
    if args.write_solved and not args.write_turn:
        changed = write_solved(args.config)
        print(f"{'Updated' if changed else 'Unchanged'}: solved postures in {args.config}")
        raise SystemExit(0)

    model = mujoco.MjModel.from_xml_path(str(root / "assets/h1_2_shotput_scene.xml"))
    data = mujoco.MjData(model)
    ctrl = WholeBodyShotPutController(model, data)
    params = ThrowTrajectoryParams.from_config(args.config)
    apply_cli_overrides(params, {"hold": True})
    ctrl.reset(params)
    if not args.write_turn:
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
                  f"heading = {np.degrees(np.arctan2(rot[1, 0], rot[0, 0])):+.1f} deg")
    else:
        waypoints, solutions = turn_waypoints(ctrl)
        for waypoint, (sol, palm) in zip(waypoints, solutions):
            print(f"{waypoint['name']:16s} CoM error {1000 * sol.com_error_m:4.1f} mm, palm tilt {palm:4.1f} deg")
        path = Path(args.config)
        config = insert_turn(json.loads(path.read_text()), waypoints,
                             solved=solved_summary(ctrl, ctrl.stance_solution))
        path.write_text(json.dumps(config, indent=2) + "\n")
        print(f"Wrote {len(waypoints)} turn waypoints into {path} after waypoint 0")
        write_solved(path)
        print(f"Stored solved postures (all joints) for every waypoint in {path}")
