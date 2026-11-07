"""
dynamics.py
-----------
Direct mathematical interface to MuJoCo's multibody dynamics, contact mechanics,
and torque computations for the 51-DOF Unitree H1-2 humanoid and the 7.26 kg shot put:

  M(q) * qddot + C(q, qdot) = S^T * tau + J_c(q)^T * lambda_c + J_eq(q)^T * lambda_eq

Provides clean methods to compute and extract:
- Full generalized mass matrix M(q) via `mj_fullM`
- Coriolis, centrifugal, and gravitational generalized bias vector C(q, qdot) via `data.qfrc_bias`
- Actuated joint torques for static gravity compensation: tau = -J_p(q)^T * F_g
- Contact wrenches, Ground Reaction Forces (GRF), and Center of Pressure (CoP / ZMP) on the floor
- Path timing (bottom of file): the fastest the robot can run along a fixed path through
  keyframe poses, under joint speed/acceleration limits or under motor torque and
  foot/hand contact limits (TOPP-RA). Run: python -m src.dynamics [keyframe configs...]
"""

import argparse
import json
import math

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import linprog

from .kinematics import H1Kinematics


class FootContactSummary:
    """Ground reaction force and Center of Pressure (CoP) summary."""

    def __init__(
        self,
        num_floor_contacts,
        total_normal_force_n,
        left_foot_normal_force_n,
        right_foot_normal_force_n,
        cop_xy_m,
        support_center_xy_m,
    ):
        self.num_floor_contacts = num_floor_contacts
        self.total_normal_force_n = total_normal_force_n
        self.left_foot_normal_force_n = left_foot_normal_force_n
        self.right_foot_normal_force_n = right_foot_normal_force_n
        self.cop_xy_m = cop_xy_m  # Center of Pressure [x, y] on the floor (m)
        self.support_center_xy_m = support_center_xy_m  # Midpoint of ankles projected on floor (m)


class H1Dynamics:
    """
    Multibody dynamics wrapper around `mujoco.MjModel` and `mujoco.MjData` for H1-2 shot put.
    """

    SHOT_MASS_KG = 7.26

    def __init__(self, model, data, kinematics=None):
        self.model = model
        self.data = data
        self.kinematics = kinematics if kinematics is not None else H1Kinematics(model, data)
        self.SHOT_MASS_KG = float(model.body_mass[self.kinematics.shot_body_id])
        self._full_M = np.zeros((model.nv, model.nv))

    def get_mass_matrix(self):
        """Return dense nv x nv generalized inertia matrix M(q)."""
        mujoco.mj_fullM(self.model, self.data, self._full_M)
        return self._full_M.copy()

    def get_bias_forces(self):
        """Return nv-dimensional Coriolis + centrifugal + gravity vector C(q, qdot)."""
        return self.data.qfrc_bias.copy()

    def compute_shot_gravity_joint_torques(self):
        """
        Compute the `nu`-dimensional actuated joint torques required to statically
        counteract the gravity force F_g = [0, 0, -m_shot * g] of the 7.26 kg shot
        at `right_hand_site`, ordered by actuator index:
          tau_shot_comp = - (J_p(q)^T * F_g)[act_dof_adr]
        """
        jacp, _ = self.kinematics.get_right_hand_jacobian()
        f_grav = self.SHOT_MASS_KG * self.model.opt.gravity
        tau_full = -jacp.T @ f_grav
        return tau_full[self.kinematics.act_dof_adr].copy()

    def compute_contact_consistent_static_torques(
        self,
        support_ratio=None,
        include_shot=True,
        mu=0.8,
        x_cop_margin=0.08,
        y_cop_margin=0.03,
        left_contact_type="flat",
        right_contact_type="flat",
    ):
        """
        Compute contact-consistent static feedforward joint torques for the floating-base
        humanoid by solving:
          S^T * tau + J_c^T * f = g(q)

        Floating-base rows (0..5) enforce whole-body static equilibrium:
          G * w = g_base
        where G = [G_L, G_R] is the contact grasp matrix. Actuated joint torques are then:
          tau_ff = g_total[act_dof_adr] - tau_contact[act_dof_adr]

        Parameters:
          support_ratio: fraction of vertical weight on the left (front) foot in [0, 1].
                         If None or "auto", the vertical force distribution is resolved
                         adaptively from whole-body Center of Mass moment equilibrium.
                         0.0 = single support on right foot; 1.0 = single support on left foot.
          include_shot: whether to include the 7.26 kg shot put gravity load at the right hand.
          mu: Coulomb friction coefficient limit.
          x_cop_margin: foot sole forward/backward CoP limit (m) relative to sole center.
          y_cop_margin: foot sole lateral CoP limit (m) relative to sole center.
          left_contact_type: "flat" (full planar sole) or "toe" (point/line toe brace).
          right_contact_type: "flat" (full planar sole) or "toe" (point/line toe brace).
        """
        bias = self.get_bias_forces()
        if include_shot:
            jacp_h, _ = self.kinematics.get_right_hand_jacobian()
            f_grav = self.SHOT_MASS_KG * self.model.opt.gravity
            g_shot = -jacp_h.T @ f_grav
            g_total = bias + g_shot
        else:
            g_total = bias.copy()

        g_base = g_total[0:6]

        jacp_l, jacr_l = self.kinematics.get_left_foot_jacobian()
        jacp_r, jacr_r = self.kinematics.get_right_foot_jacobian()

        G_L = np.hstack([jacp_l[:, 0:6].T, jacr_l[:, 0:6].T])
        G_R = np.hstack([jacp_r[:, 0:6].T, jacr_r[:, 0:6].T])
        G = np.hstack([G_L, G_R])

        is_auto = (support_ratio is None) or (
            isinstance(support_ratio, str) and support_ratio.lower() == "auto"
        )
        if not is_auto:
            sr = float(np.clip(float(support_ratio), 0.0, 1.0))
        else:
            sr = None

        fz_tot = float(g_base[2])

        # Contact margins and moment weighting based on contact type (flat sole vs toe brace)
        if left_contact_type == "toe":
            x_cop_margin_l = min(x_cop_margin, 0.01)
            y_cop_margin_l = min(y_cop_margin, 0.01)
            tau_weight_l = 100.0
        else:
            x_cop_margin_l = x_cop_margin
            y_cop_margin_l = y_cop_margin
            tau_weight_l = 20.0

        if right_contact_type == "toe":
            x_cop_margin_r = min(x_cop_margin, 0.01)
            y_cop_margin_r = min(y_cop_margin, 0.01)
            tau_weight_r = 100.0
        else:
            x_cop_margin_r = x_cop_margin
            y_cop_margin_r = y_cop_margin
            tau_weight_r = 20.0

        if not is_auto and sr <= 1e-4:
            # Single support: right foot only
            try:
                w_R = np.linalg.solve(G_R, g_base)
            except np.linalg.LinAlgError:
                w_R = np.linalg.pinv(G_R) @ g_base
            w_L = np.zeros(6)
            w = np.concatenate([w_L, w_R])
        elif not is_auto and sr >= 1.0 - 1e-4:
            # Single support: left foot only
            try:
                w_L = np.linalg.solve(G_L, g_base)
            except np.linalg.LinAlgError:
                w_L = np.linalg.pinv(G_L) @ g_base
            w_R = np.zeros(6)
            w = np.concatenate([w_L, w_R])
        else:
            # Double support (either adaptive CoM equilibrium or commanded force split)
            w_des = np.zeros(12)
            if is_auto:
                diag_w = np.array([
                    1.0, 1.0, 0.0001, tau_weight_l, tau_weight_l, 20.0,
                    1.0, 1.0, 0.0001, tau_weight_r, tau_weight_r, 20.0,
                ])
            else:
                w_des[2] = sr * fz_tot
                w_des[8] = (1.0 - sr) * fz_tot
                diag_w = np.array([
                    1.0, 1.0, 0.01, tau_weight_l, tau_weight_l, 20.0,
                    1.0, 1.0, 0.01, tau_weight_r, tau_weight_r, 20.0,
                ])
            W = np.diag(diag_w)

            # Fast analytic KKT solve
            KKT = np.block([[W, G.T], [G, np.zeros((6, 6))]])
            rhs = np.concatenate([W @ w_des, g_base])
            try:
                sol = np.linalg.solve(KKT, rhs)
                w = sol[:12]
            except np.linalg.LinAlgError:
                w = np.linalg.pinv(G) @ g_base

            # Check if KKT solution satisfies normal force, friction cone, and CoP limits
            fz_l, fz_r = w[2], w[8]
            valid = (fz_l >= 0.0) and (fz_r >= 0.0)
            if valid:
                if fz_l > 1.0:
                    valid = (
                        valid
                        and (abs(w[3]) <= y_cop_margin_l * fz_l)
                        and (abs(w[4]) <= x_cop_margin_l * fz_l)
                        and (abs(w[0]) <= mu * fz_l)
                        and (abs(w[1]) <= mu * fz_l)
                    )
                if fz_r > 1.0:
                    valid = (
                        valid
                        and (abs(w[9]) <= y_cop_margin_r * fz_r)
                        and (abs(w[10]) <= x_cop_margin_r * fz_r)
                        and (abs(w[6]) <= mu * fz_r)
                        and (abs(w[7]) <= mu * fz_r)
                    )

            if not valid:
                def cost(x):
                    diff = x - w_des
                    return 0.5 * float(np.dot(diag_w * diff, diff))

                def grad(x):
                    return diag_w * (x - w_des)

                eq_cons = {'type': 'eq', 'fun': lambda x: G @ x - g_base, 'jac': lambda x: G}

                def ineq_fun(x):
                    flz = x[2]
                    frz = x[8]
                    return np.array([
                        flz,
                        frz,
                        mu * flz - abs(x[0]),
                        mu * flz - abs(x[1]),
                        y_cop_margin_l * flz - abs(x[3]),
                        x_cop_margin_l * flz - abs(x[4]),
                        mu * frz - abs(x[6]),
                        mu * frz - abs(x[7]),
                        y_cop_margin_r * frz - abs(x[9]),
                        x_cop_margin_r * frz - abs(x[10]),
                    ])

                ineq_dict = {'type': 'ineq', 'fun': ineq_fun}
                bounds = [(None, None)] * 12
                bounds[2] = (0.0, None)
                bounds[8] = (0.0, None)

                import scipy.optimize
                res = scipy.optimize.minimize(
                    cost, w, jac=grad, constraints=[eq_cons, ineq_dict], bounds=bounds, method='SLSQP',
                    options={'maxiter': 50, 'ftol': 1e-4}
                )
                if res.success:
                    w = res.x

            w_L = w[:6]
            w_R = w[6:]

        J_L = np.vstack([jacp_l, jacr_l])
        J_R = np.vstack([jacp_r, jacr_r])
        tau_contact = J_L.T @ w_L + J_R.T @ w_R

        act_dofs = self.kinematics.act_dof_adr
        tau_ff = g_total[act_dofs] - tau_contact[act_dofs]
        return tau_ff

    def get_foot_contact_summary(self):
        """
        Inspect all active MuJoCo contacts (`data.contact[:data.ncon]`), extract
        6D contact wrenches via `mj_contactForce`, and compute total vertical GRF
        and the Center of Pressure (CoP / ZMP) on the floor.
        """
        floor_geom_id = self.kinematics.floor_geom_id
        shot_body_id = self.kinematics.shot_body_id
        left_foot_geom_id = self.kinematics.left_foot_geom_id
        left_foot_body_id = self.kinematics.left_foot_body_id
        right_foot_geom_id = self.kinematics.right_foot_geom_id
        right_foot_body_id = self.kinematics.right_foot_body_id

        n_floor = 0
        f_left_z = 0.0
        f_right_z = 0.0
        cop_num = np.zeros(2)
        f_total_z = 0.0
        c_force = np.zeros(6)

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if floor_geom_id not in (g1, g2):
                continue
            other_geom = g2 if g1 == floor_geom_id else g1
            other_body = int(self.model.geom_bodyid[other_geom])
            # Ignore shot-floor impact when computing robot foot CoP
            if other_body == shot_body_id:
                continue

            mujoco.mj_contactForce(self.model, self.data, i, c_force)
            frame_mat = con.frame.reshape(3, 3)
            force_world = frame_mat.T @ c_force[0:3]
            # Rotate contact-local forces into world axes before weighting CoP.
            fz = abs(float(force_world[2]))

            n_floor += 1
            f_total_z += fz
            cop_num += fz * con.pos[0:2]

            if other_geom == left_foot_geom_id or other_body == left_foot_body_id:
                f_left_z += fz
            elif other_geom == right_foot_geom_id or other_body == right_foot_body_id:
                f_right_z += fz

        ankle_mid = 0.5 * (
            self.data.xpos[left_foot_body_id][0:2]
            + self.data.xpos[right_foot_body_id][0:2]
        )
        cop_xy = cop_num / f_total_z if f_total_z > 1.0 else ankle_mid.copy()

        return FootContactSummary(
            num_floor_contacts=n_floor,
            total_normal_force_n=f_total_z,
            left_foot_normal_force_n=f_left_z,
            right_foot_normal_force_n=f_right_z,
            cop_xy_m=cop_xy,
            support_center_xy_m=ankle_mid.copy(),
        )


# ---------------------------------------------------------------------------------------
# Path timing. A path q(s) through the keyframes is fixed; only the speed along it, s(t),
# is chosen. With u = s'' and x = s'^2, joint motion is q_dot = q' s', q_ddot = q' u + q'' x,
# and the equations of motion become linear in (u, x, contact forces):
#     M q' u + (M q'' + C(q, q') q') x + g = S^T tau + J_c^T f      (Modern Robotics 9.4)
# so every limit below is a small linear program per path point, solved by TOPP-RA
# (Pham & Pham 2018): a backward pass finds, at each point, the speeds from which the rest
# of the path can still be followed; a forward pass then takes the fastest such speed.
# ---------------------------------------------------------------------------------------

KEYFRAMES = ("the_pilot", "the_one_after_the_initial_stance", "the_release_position")
BODY_JOINTS = 27                 # actuators 0..26: legs, torso, arms. Fingers keep keyframe 1's values.
CONTACT_TOL_M = 0.01             # a sole corner this close to the floor can push on it
FOOT_MU = 1.0 / math.sqrt(2.0)   # floor friction 1.0 as an inner (safe) friction pyramid
HAND_MU = 1.0                    # cupped palm and fingers around the shot
STOP_BOARD_X_M = 1.0675


def urdf_velocity_limits(model, kinematics):
    """Joint speed limits (rad/s) of the body joints, from the official H1-2 URDF."""
    from inspect_h1 import DEFAULT_FULL_URDF, parse_urdf_joint_limits
    limits = parse_urdf_joint_limits(DEFAULT_FULL_URDF)
    return np.array([limits[model.joint(int(j)).name]["velocity"]
                     for j in kinematics.act_joint_ids[:BODY_JOINTS]])


class KeyframePath:
    """Whole-body path q(s) through keyframe poses; keyframe k sits at s = k.

    Body joints follow a C2 cubic spline (so junctions are passed with nonzero speed). The
    anchor foot (the left foot, flat in every standing-throw keyframe) stays flat on the floor
    and pivots: its x, y and heading are splined between the keyframes and the base is placed
    from it. The shot rides rigidly in the right hand as in keyframe 1, where the palm holds it
    from below; that direction is the palm normal the hand may push along.
    """

    def __init__(self, model, data, kinematics, poses, anchor="left"):
        self.model, self.data, self.kin, self.anchor = model, data, kinematics, anchor
        self.length = len(poses) - 1
        self.foot_id = kinematics.left_foot_body_id if anchor == "left" else kinematics.right_foot_body_id
        self.joint_adr = kinematics.act_qpos_adr[:BODY_JOINTS]
        joints, feet = [], []
        for qpos in poses:
            data.qpos[:] = qpos
            mujoco.mj_kinematics(model, data)
            rot = data.xmat[self.foot_id].reshape(3, 3)
            joints.append(qpos[self.joint_adr])
            feet.append([*data.xpos[self.foot_id], math.atan2(rot[1, 0], rot[0, 0])])
        feet = np.array(feet)
        feet[:, 3] = np.unwrap(feet[:, 3])
        knots = np.arange(len(poses))
        self.joints = CubicSpline(knots, np.array(joints), bc_type="natural")
        self.foot = CubicSpline(knots, feet, bc_type="natural")
        self.foot_poses = feet
        self.template = np.array(poses[0], dtype=float)
        data.qpos[:] = poses[0]
        mujoco.mj_kinematics(model, data)
        wrist = kinematics.right_wrist_body_id
        rot = data.xmat[wrist].reshape(3, 3)
        self.shot_in_wrist = rot.T @ (data.xpos[kinematics.shot_body_id] - data.xpos[wrist])
        self.palm_normal_in_wrist = rot.T @ np.array([0.0, 0.0, 1.0])

    def qpos(self, s):
        """Pose at path parameter s (leaves data at that pose, kinematics computed)."""
        d, kin = self.data, self.kin
        d.qpos[:] = self.template
        d.qpos[self.joint_adr] = self.joints(s)
        x, y, z, yaw = self.foot(s)
        kin.ground_from_stance_foot(self.anchor, (x, y, z), yaw)
        wrist = kin.right_wrist_body_id
        a = kin.shot_qpos_adr
        d.qpos[a:a + 3] = d.xpos[wrist] + d.xmat[wrist].reshape(3, 3) @ self.shot_in_wrist
        return d.qpos.copy()

    def derivatives(self, s, h=1e-4):
        """q(s), dq/ds and d2q/ds2 (velocity space, by central differences)."""
        q0, q1, q2 = self.qpos(s - h), self.qpos(s), self.qpos(s + h)
        back, fwd = np.zeros(self.model.nv), np.zeros(self.model.nv)
        mujoco.mj_differentiatePos(self.model, back, h, q0, q1)
        mujoco.mj_differentiatePos(self.model, fwd, h, q1, q2)
        return q1, 0.5 * (back + fwd), (fwd - back) / h


class PathStage:
    """Linear constraints on z = [u, x, forces...] at one path point."""

    def __init__(self, s, q, dq, ddq, a_eq, b_eq, a_ub, b_ub, x_max, info):
        self.s, self.q, self.dq, self.ddq = s, q, dq, ddq
        self.a_eq, self.b_eq, self.a_ub, self.b_ub = a_eq, b_eq, a_ub, b_ub
        self.x_max, self.info = x_max, info

    def solve(self, cost, extra_ub=None, x_bounds=None):
        """Minimise cost . z; returns z or None when infeasible."""
        a_ub, b_ub = self.a_ub, self.b_ub
        if extra_ub is not None:
            a_ub, b_ub = np.vstack([a_ub, extra_ub[0]]), np.concatenate([b_ub, extra_ub[1]])
        n = len(cost)
        bounds = [(None, None), x_bounds or (0.0, self.x_max)] + [(None, None)] * (n - 2)
        res = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=self.a_eq, b_eq=self.b_eq,
                      bounds=bounds, method="highs")
        return res.x if res.status == 0 else None


class PathTiming:
    """Time-optimal speed along a KeyframePath under one of two limit sets.

    "kinematic": each body joint within its URDF speed and an acceleration limit
                 tau_max / M_jj (what its motor could do moving that joint alone).
    "dynamic":   whole-body equations of motion; body-joint torques within the motor limits;
                 the floor only pushes, within friction, through sole corners near the floor;
                 the hand only pushes the shot (along the palm normal, within friction), or,
                 with hand="grip", holds it with any force. Joint damping is accounted for by
                 a second pass that reserves the damping torque of the first pass's speeds.
    """

    def __init__(self, path, stance, points_per_segment=60, hand="push"):
        self.path, self.stance, self.hand = path, stance, hand
        self.model, self.data, self.kin = path.model, path.data, path.kin
        self.s = np.linspace(0.0, path.length, path.length * points_per_segment + 1)
        self.ds = self.s[1] - self.s[0]
        self.tau_max = self.model.actuator_ctrlrange[:BODY_JOINTS, 1].copy()
        self.v_max = urdf_velocity_limits(self.model, self.kin)
        self.body_dofs = self.kin.act_dof_adr[:BODY_JOINTS]
        self.names = [self.model.joint(int(j)).name for j in self.kin.act_joint_ids[:BODY_JOINTS]]
        self.samples = [path.derivatives(s) + self._dynamics_terms(*path.derivatives(s)) for s in self.s]

    def _dynamics_terms(self, q, dq, ddq):
        """a, b, g with  M q_ddot + c(q, q_dot) = a u + b x + g  along the path; also diag M."""
        m, d = self.model, self.data
        d.qpos[:] = q

        def rne(vel, acc):
            d.qvel[:], d.qacc[:] = vel, acc
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_comVel(m, d)
            out = np.zeros(m.nv)
            mujoco.mj_rne(m, d, 1, out)
            return out

        g = rne(0.0, 0.0)
        a = rne(0.0, dq) - g + m.dof_armature * dq      # rne leaves out rotor (armature) inertia
        b = rne(dq, ddq) - g + m.dof_armature * ddq
        mujoco.mj_makeM(m, d)
        full = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, full)
        diag_m = np.diag(full).copy()
        d.qvel[:] = 0.0
        return a, b, g, diag_m

    def _contacts(self):
        """Sole corners within CONTACT_TOL_M of the floor: (side, world point, jacobian)."""
        m, d = self.model, self.data
        out = []
        for side, (_, body) in self.stance.feet.items():
            poly = self.stance.sole_polygon[side]
            z = self.stance.sole_center_local[side][2]
            rot, pos = d.xmat[body].reshape(3, 3), d.xpos[body]
            for cx in (poly[:, 0].min(), poly[:, 0].max()):
                for cy in (poly[:, 1].min(), poly[:, 1].max()):
                    point = pos + rot @ np.array([cx, cy, z])
                    if point[2] <= CONTACT_TOL_M:
                        jac = np.zeros((3, m.nv))
                        mujoco.mj_jac(m, d, jac, None, point, body)
                        out.append((side, point, jac))
        return out

    def stage(self, i, mode, tau_reserve=0.0, hand=None, torque=1.0):
        """Constraints at path point i. For diagnosis, hand=False drops the push-only hand
        limit and torque scales the motor limits."""
        hand = self.hand == "push" if hand is None else hand
        q, dq, ddq, a, b, g, diag_m = self.samples[i]
        dq_body = dq[self.body_dofs]
        with np.errstate(divide="ignore"):
            x_max = float(np.min((self.v_max / np.abs(dq_body)) ** 2))
        if mode == "kinematic":
            acc_max = self.tau_max / diag_m[self.body_dofs]
            rows = np.column_stack([dq_body, ddq[self.body_dofs]])
            return PathStage(self.s[i], q, dq, ddq, None, None, np.vstack([rows, -rows]),
                             np.concatenate([acc_max, acc_max]), x_max, {})

        m, d = self.model, self.data
        self.path.qpos(self.s[i])                      # kinematics at this point for the jacobians
        contacts = self._contacts()
        shot_dofs = np.arange(self.kin.shot_dof_adr, self.kin.shot_dof_adr + 3)
        wrist = self.kin.right_wrist_body_id
        jac_hand = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jac_hand, None, d.xpos[self.kin.shot_body_id], wrist)
        jac_hand[:, shot_dofs] -= np.eye(3)              # hand force F pushes the shot, -F the hand
        forces = [jac for _, _, jac in contacts] + [-jac_hand]
        gen = np.vstack(forces).T                        # generalized force per unit contact force
        nf = gen.shape[1]
        # Equations of motion: a u + b x + g - gen f = S^T tau.
        unact = np.r_[np.arange(6), shot_dofs]
        lhs = np.column_stack([a, b, -gen])
        a_eq, b_eq = lhs[unact], -g[unact]
        tau_rows = lhs[self.body_dofs]
        limit = torque * self.tau_max - tau_reserve
        ub = [tau_rows, -tau_rows]
        ub_rhs = [limit - g[self.body_dofs], limit + g[self.body_dofs]]
        # Floor corners: push only, inside the friction pyramid.
        for k in range(len(contacts)):
            for row in ([0, 0, -1], [1, 0, -FOOT_MU], [-1, 0, -FOOT_MU], [0, 1, -FOOT_MU], [0, -1, -FOOT_MU]):
                r = np.zeros(2 + nf)
                r[2 + 3 * k:5 + 3 * k] = row
                ub.append(r[None])
                ub_rhs.append([0.0])
        # Hand on shot: push along the palm normal, within friction.
        normal = d.xmat[wrist].reshape(3, 3) @ self.path.palm_normal_in_wrist
        t1 = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(normal, t1)
        for row in (-normal, t1 - HAND_MU * normal, -t1 - HAND_MU * normal, t2 - HAND_MU * normal,
                    -t2 - HAND_MU * normal) if hand else ():
            r = np.zeros(2 + nf)
            r[-3:] = row
            ub.append(r[None])
            ub_rhs.append([0.0])
        info = {"contacts": [side for side, _, _ in contacts], "tau_rows": tau_rows, "g": g[self.body_dofs]}
        return PathStage(self.s[i], q, dq, ddq, a_eq, b_eq, np.vstack(ub), np.concatenate(ub_rhs), x_max, info)

    def scan(self):
        """Stretches of the path that are impossible at ANY speed, and why. A motor shortfall
        names the joint and the multiple of its torque limit it would need."""
        def solution(i, hand=None, torque=1.0):
            st = self.stage(i, "dynamic", hand=hand, torque=torque)
            cost = np.zeros(st.a_ub.shape[1])
            cost[1] = -1.0
            z = st.solve(cost)
            return None if z is None else (st, z)

        def torque_need(i, hand):
            if solution(i, hand, 1e3) is None:
                return None
            lo, hi = 1.0, 1e3
            while hi - lo > 0.02:
                mid = math.sqrt(lo * hi) if hi > 4 * lo else 0.5 * (lo + hi)
                lo, hi = (lo, mid) if solution(i, hand, mid) else (mid, hi)
            st, z = solution(i, hand, hi)
            ratio = np.abs(st.info["tau_rows"] @ z + st.info["g"]) / self.tau_max
            return self.names[int(np.argmax(ratio))], hi

        stretches = []
        for i, s in enumerate(self.s):
            if solution(i):
                continue
            joint, need = None, None
            if solution(i, hand=False):
                reason = "shot slips off the palm"
            elif (found := torque_need(i, None)):
                reason, (joint, need) = "motor torque", found
            elif (found := torque_need(i, False)):
                reason, (joint, need) = "shot slips, and motor torque", found
            else:
                reason = "cannot balance on these foot contacts"
            last = stretches[-1] if stretches else None
            if last and last["reason"] == reason and last["to_s"] == round(float(self.s[i - 1]), 3):
                last["to_s"] = round(float(s), 3)
            else:
                last = {"from_s": round(float(s), 3), "to_s": round(float(s), 3), "reason": reason}
                stretches.append(last)
            if joint:
                needs = last.setdefault("torque_needed_x", {})
                needs[joint] = round(max(needs.get(joint, 0.0), need), 2)
        return stretches

    def solve(self, mode="dynamic", start_speed=0.0):
        """Run TOPP-RA; for "dynamic" a second pass reserves the joint damping torque."""
        result = self._topp(mode, start_speed, 0.0)
        if mode == "dynamic" and result["feasible"]:
            damping = self.model.dof_damping[self.body_dofs]
            reserve = [damping * np.abs(st.dq[self.body_dofs]) * math.sqrt(x)
                       for st, x in zip(result["stages"], result["x"])]
            result = self._topp(mode, start_speed, reserve)
        return result

    def _topp(self, mode, start_speed, reserve):
        n = len(self.s)
        stages = [self.stage(i, mode, reserve if np.isscalar(reserve) else reserve[i]) for i in range(n)]
        nz = lambda st: st.a_ub.shape[1]
        unit = lambda st, k, sign=1.0: sign * np.eye(nz(st))[k]
        # Backward pass: controllable sets K_i = [lo, hi] of x = s_dot^2.
        k_set = np.zeros((n, 2))
        for i in reversed(range(n)):
            st, extra = stages[i], None
            if i < n - 1:
                step = np.zeros((2, nz(st)))
                step[0, :2] = [2 * self.ds, 1.0]
                step[1, :2] = [-2 * self.ds, -1.0]
                extra = (step, np.array([k_set[i + 1, 1], -k_set[i + 1, 0]]))
            lo, hi = st.solve(unit(st, 1), extra), st.solve(unit(st, 1, -1.0), extra)
            if lo is None or hi is None:
                return {"feasible": False, "mode": mode, "fail_s": float(self.s[i]), "stages": stages}
            k_set[i] = lo[1], hi[1]
        x0 = start_speed ** 2
        if not k_set[0, 0] - 1e-9 <= x0 <= k_set[0, 1] + 1e-9:
            return {"feasible": False, "mode": mode, "fail_s": 0.0, "stages": stages,
                    "start_speed_range": np.sqrt(k_set[0]).tolist()}
        # Forward pass: fastest admissible acceleration at every point.
        xs, zs = [x0], []
        for i in range(n):
            st, extra = stages[i], None
            if i < n - 1:
                step = np.zeros((2, nz(st)))
                step[0, :2] = [2 * self.ds, 0.0]
                step[1, :2] = [-2 * self.ds, 0.0]
                extra = (step, np.array([k_set[i + 1, 1] - xs[i], xs[i] - k_set[i + 1, 0]]))
            z = st.solve(unit(st, 0, -1.0) if i < n - 1 else unit(st, 1, -1.0), extra, (xs[i], xs[i]))
            if z is None:   # rounding at the edge of K_i: retry with the slowest admissible speed
                z = st.solve(unit(st, 0, -1.0), extra, (k_set[i, 0], xs[i]))
                if z is None:
                    return {"feasible": False, "mode": mode, "fail_s": float(self.s[i]), "stages": stages}
                xs[i] = z[1]
            zs.append(z)
            if i < n - 1:
                xs.append(float(np.clip(xs[i] + 2 * self.ds * z[0], *k_set[i + 1])))
        xs = np.maximum(xs, 0.0)
        speed = np.sqrt(xs)
        dt = 2 * self.ds / np.maximum(speed[:-1] + speed[1:], 1e-12)
        return {"feasible": True, "mode": mode, "stages": stages, "x": xs, "z": zs,
                "time": np.concatenate([[0.0], np.cumsum(dt)]), "k_set": k_set}

    def report(self, result):
        """Plain summary: per-segment times, limiting joints, junction speeds, release."""
        if not result["feasible"]:
            out = {"mode": result["mode"], "feasible": False, "stuck_at_s": result["fail_s"]}
            if "start_speed_range" in result:
                out["start_speed_range"] = result["start_speed_range"]
            if result["mode"] == "dynamic":
                out["impossible_at_any_speed"] = self.scan()
            return out
        stages, xs, zs, t = result["stages"], result["x"], result["z"], result["time"]
        speed = np.sqrt(xs)
        joint_vel = np.array([st.dq[self.body_dofs] * v for st, v in zip(stages, speed)])
        if result["mode"] == "dynamic":
            torque = np.array([st.info["tau_rows"] @ z + st.info["g"] for st, z in zip(stages, zs)])
            load = np.abs(torque) / self.tau_max
        else:
            acc = np.array([st.dq[self.body_dofs] * z[0] + st.ddq[self.body_dofs] * x
                            for st, z, x in zip(stages, zs, xs)])
            load = np.abs(acc) / np.array([st.b_ub[:BODY_JOINTS] for st in stages])
        segments = []
        for k in range(self.path.length):
            idx = np.where((self.s >= k) & (self.s <= k + 1))[0]
            seg_load = load[idx]
            busy = np.argmax(seg_load, axis=1)
            names, counts = np.unique(busy[seg_load.max(axis=1) > 0.98], return_counts=True)
            vel_load = np.abs(joint_vel[idx]) / self.v_max
            segment = {
                "segment": f"{k} -> {k + 1}",
                "duration_s": round(float(t[idx[-1]] - t[idx[0]]), 4),
                "speed_only_bound_s": round(float(np.max(np.abs(self.path.joints(k + 1) - self.path.joints(k)) / self.v_max)), 4),
                "limiting_joints": {self.names[j]: int(c) for j, c in sorted(zip(names, counts), key=lambda p: -p[1])[:3]},
                "peak_speed_fraction": {self.names[j]: round(float(vel_load[:, j].max()), 3)
                                        for j in np.argsort(-vel_load.max(axis=0))[:3]},
            }
            if result["mode"] == "dynamic":
                segment["right_foot_on_floor"] = round(float(np.mean(["right" in stages[i].info["contacts"] for i in idx])), 2)
            segments.append(segment)
        junctions = []
        for k in range(1, self.path.length + 1):
            i = int(np.argmin(np.abs(self.s - k)))
            top = np.argsort(-np.abs(joint_vel[i]))[:4]
            junctions.append({"keyframe": k, "path_speed": round(float(speed[i]), 4),
                              "joint_vel_rad_s": {self.names[j]: round(float(joint_vel[i, j]), 2) for j in top}})
        last = stages[-1]
        sd = self.kin.shot_dof_adr
        shot_pos = last.q[self.kin.shot_qpos_adr:self.kin.shot_qpos_adr + 3]
        shot_vel = last.dq[sd:sd + 3] * speed[-1]
        from .ballistics import BallisticPlanner
        landing = BallisticPlanner().predict_landing(shot_pos, shot_vel)
        return {
            "mode": result["mode"], "feasible": True, "total_s": round(float(t[-1]), 4),
            "segments": segments, "junctions": junctions,
            "profile": {"s": np.round(self.s, 3).tolist(), "time_s": np.round(t, 4).tolist(),
                        "path_speed": np.round(speed, 3).tolist()},
            "release": {"shot_pos_m": np.round(shot_pos, 3).tolist(), "shot_vel_m_s": np.round(shot_vel, 3).tolist(),
                        "speed_m_s": round(float(np.linalg.norm(shot_vel)), 3),
                        "angle_deg": round(math.degrees(math.atan2(shot_vel[2], np.linalg.norm(shot_vel[:2]))), 1),
                        "throw_m": round(float(landing.predicted_origin_distance_m - STOP_BOARD_X_M), 3)},
        }


def keyframe_poses(model, configs):
    """Each keyframe file's pose exactly as MuJoCo starts it (qpos after reset)."""
    from .controller import ThrowTrajectoryParams, WholeBodyShotPutController
    ctrl = WholeBodyShotPutController(model, mujoco.MjData(model))
    poses = []
    for name in configs:
        ctrl.reset(ThrowTrajectoryParams.from_config(name))
        poses.append(ctrl.data.qpos.copy())
    return poses


def time_keyframes(configs=KEYFRAMES, points_per_segment=60, modes=("kinematic", "dynamic"), hand="push", model=None):
    """Time-optimal timing of the path through the keyframe configs, one report per mode."""
    from pathlib import Path
    from .stance import StanceSolver
    if model is None:
        model = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parents[1] / "assets/h1_2_shotput_scene.xml"))
    poses = keyframe_poses(model, configs)
    data = mujoco.MjData(model)
    kin = H1Kinematics(model, data)
    path = KeyframePath(model, data, kin, poses)
    timing = PathTiming(path, StanceSolver(model, data, kin), points_per_segment, hand)
    return {"keyframes": [str(c) for c in configs], "hand": hand, "path_length": path.length, "points_per_segment": points_per_segment, "anchor_foot_xy_heading": [
                [round(float(f[0]), 3), round(float(f[1]), 3), round(math.degrees(f[3]), 1)] for f in path.foot_poses],
            **{mode: timing.report(timing.solve(mode)) for mode in modes}}


def main():
    parser = argparse.ArgumentParser(description="Fastest feasible timing along the path through keyframe poses.")
    parser.add_argument("configs", nargs="*", default=list(KEYFRAMES), help="keyframe configs, in order")
    parser.add_argument("--points", type=int, default=60, help="path points per segment")
    parser.add_argument("--mode", choices=("kinematic", "dynamic", "both"), default="both")
    parser.add_argument("--hand", choices=("push", "grip"), default="push",
                        help="push: the palm can only push the shot; grip: it can hold it with any force")
    parser.add_argument("--save", help="write the report as JSON here")
    args = parser.parse_args()
    modes = ("kinematic", "dynamic") if args.mode == "both" else (args.mode,)
    report = time_keyframes(args.configs, args.points, modes, args.hand)
    text = json.dumps(report, indent=2)
    print(text)
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
