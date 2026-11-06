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
"""

import mujoco
import numpy as np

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
