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
        f_grav = np.array([0.0, 0.0, -self.SHOT_MASS_KG * 9.81])
        tau_full = -jacp.T @ f_grav
        return tau_full[self.kinematics.act_dof_adr].copy()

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
