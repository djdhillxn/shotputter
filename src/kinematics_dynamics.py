"""
kinematics_dynamics.py
----------------------
Direct mathematical interface to MuJoCo's multibody kinematics and dynamics
for the 51-DOF Unitree H1-2 humanoid (with full 24-DOF dexterous hands) and
the 7.26 kg shot put:

  M(q) * qddot + C(q, qdot) = S^T * tau + J_c(q)^T * lambda_c + J_eq(q)^T * lambda_eq

Provides clean methods to extract:
- Full generalized mass matrix M(q) via `mj_fullM`
- Coriolis, centrifugal, and gravitational bias vector C(q, qdot) via `data.qfrc_bias`
- End-effector / site spatial Jacobians J_p(q), J_r(q) via `mj_jacSite`
- Actuator-to-joint index mappings (`act_qpos_adr`, `act_dof_adr`) for all 51 actuators
  (27 body actuators + 12 left-hand finger actuators + 12 right-hand finger actuators)
- Whole-body Center of Mass (CoM) and linear velocity (including or excluding the 7.26 kg shot)
- Ground reaction forces (GRF) and Center of Pressure (CoP / ZMP) on left and right feet
- Kinematic velocity decomposition (pelvis glide/drive vs. torso twist vs. arm extension)
"""

import mujoco
import numpy as np


class FootContactSummary:
    """Ground reaction force and Center of Pressure (CoP) summary."""

    def __init__(
        self,
        num_floor_contacts, total_normal_force_n,
        left_foot_normal_force_n, right_foot_normal_force_n,
        cop_xy_m, support_center_xy_m,
    ):
        self.num_floor_contacts = num_floor_contacts
        self.total_normal_force_n = total_normal_force_n
        self.left_foot_normal_force_n = left_foot_normal_force_n
        self.right_foot_normal_force_n = right_foot_normal_force_n
        self.cop_xy_m = cop_xy_m  # Center of Pressure [x, y] on the floor (m)
        self.support_center_xy_m = support_center_xy_m  # Midpoint of ankles projected on floor (m)


class VelocityDecomposition:
    """Breakdown of `right_hand_site` linear velocity into physical kinematic contributors."""

    def __init__(
        self,
        total_vel_m_s,
        base_linear_vel_m_s, base_angular_vel_m_s,
        torso_yaw_vel_m_s, right_arm_vel_m_s,
    ):
        self.total_vel_m_s = total_vel_m_s  # J_p(q) * qdot (3,)
        self.base_linear_vel_m_s = base_linear_vel_m_s  # Contribution from floating-base linear velocity qvel[0:3]
        self.base_angular_vel_m_s = base_angular_vel_m_s  # Contribution from floating-base angular velocity qvel[3:6]
        self.torso_yaw_vel_m_s = torso_yaw_vel_m_s  # Contribution from torso_joint rotation
        self.right_arm_vel_m_s = right_arm_vel_m_s  # Contribution from right shoulder + elbow + wrist + fingers


class H1KinematicsDynamics:
    """
    Mathematical wrapper around `mujoco.MjModel` and `mujoco.MjData` for H1-2 shot put.
    """

    SHOT_MASS_KG = 7.26

    def __init__(self, model, data):
        self.model = model
        self.data = data

        self.pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.left_foot_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"
        )
        self.right_foot_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"
        )
        self.right_wrist_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link"
        )
        self.shot_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "shot_ball"
        )
        self.shot_joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "shot_free_joint"
        )
        self.shot_qpos_adr = (
            int(model.jnt_qposadr[self.shot_joint_id]) if self.shot_joint_id >= 0 else 58
        )
        self.shot_dof_adr = (
            int(model.jnt_dofadr[self.shot_joint_id]) if self.shot_joint_id >= 0 else 57
        )

        # Total robot mass (pelvis subtree mass: 67.3676 kg with full dexterous hands)
        self.robot_mass_kg = float(model.body_subtreemass[self.pelvis_id])

        # Build exact actuator -> joint qpos_adr and dof_adr lookup arrays for all nu actuators
        self.nu = int(model.nu)
        self.act_joint_ids = np.array(
            [int(model.actuator_trnid[a, 0]) for a in range(self.nu)], dtype=int
        )
        # qpos uses 7 numbers per free joint (position + quaternion), while
        # qvel uses 6 (linear + angular velocity). Their addresses can differ.
        self.act_qpos_adr = np.array(
            [int(model.jnt_qposadr[jid]) for jid in self.act_joint_ids], dtype=int
        )
        self.act_dof_adr = np.array(
            [int(model.jnt_dofadr[jid]) for jid in self.act_joint_ids], dtype=int
        )

        self.right_hand_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "right_hand_site"
        )
        self.shot_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "shot_site"
        )
        self.floor_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        self.left_foot_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_collision"
        )
        self.right_foot_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_collision"
        )

        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self._full_M = np.zeros((model.nv, model.nv))

    def get_actuated_q_dq(self):
        """Return (q_act, dq_act) of shape (nu,) ordered by actuator index."""
        return (
            self.data.qpos[self.act_qpos_adr].copy(),
            self.data.qvel[self.act_dof_adr].copy(),
        )

    def set_actuated_q(self, q_act):
        """Set `data.qpos` for all `nu` actuated joints ordered by actuator index."""
        self.data.qpos[self.act_qpos_adr] = q_act

    def get_mass_matrix(self):
        """Return dense nv x nv generalized inertia matrix M(q)."""
        mujoco.mj_fullM(self.model, self.data, self._full_M)
        return self._full_M.copy()

    def get_bias_forces(self):
        """Return nv-dimensional Coriolis + centrifugal + gravity vector C(q, qdot)."""
        return self.data.qfrc_bias.copy()

    def get_right_hand_jacobian(self):
        """Return (J_linear, J_angular) each of shape (3, nv) for `right_hand_site`."""
        mujoco.mj_jacSite(
            self.model, self.data, self._jacp, self._jacr, self.right_hand_site_id
        )
        return self._jacp.copy(), self._jacr.copy()

    def get_right_hand_state(self):
        """Return (pos_world, vel_world) of `right_hand_site` using FK and J_p(q) * qdot."""
        pos = self.data.site_xpos[self.right_hand_site_id].copy()
        jacp, _ = self.get_right_hand_jacobian()
        # Each Jacobian column maps one generalized velocity to site velocity.
        # Multiplication adds all those contributions in world coordinates.
        vel = jacp @ self.data.qvel
        return pos, vel

    def decompose_right_hand_velocity(self):
        """
        Decompose `v_hand = J_p(q) * qdot` into contributions from:
        1) Floating-base linear translation (glide + leg extension): J_p[:, 0:3] * qvel[0:3]
        2) Floating-base angular rotation (forward body pitch/yaw lean): J_p[:, 3:6] * qvel[3:6]
        3) Torso yaw rotation (actuator 12): J_p[:, dof_torso] * qvel[dof_torso]
        4) Right arm + wrist + fingers (actuators 20..26, 39..50)
        """
        jacp, _ = self.get_right_hand_jacobian()
        qvel = self.data.qvel
        total_v = jacp @ qvel
        base_lin = jacp[:, 0:3] @ qvel[0:3]
        base_ang = jacp[:, 3:6] @ qvel[3:6]
        torso_dof = int(self.act_dof_adr[12])
        torso_v = jacp[:, torso_dof] * float(qvel[torso_dof])

        r_arm_act_indices = list(range(20, 27)) + list(range(39, self.nu))
        r_arm_dofs = self.act_dof_adr[r_arm_act_indices]
        r_arm_v = jacp[:, r_arm_dofs] @ qvel[r_arm_dofs]

        return VelocityDecomposition(
            total_vel_m_s=total_v,
            base_linear_vel_m_s=base_lin,
            base_angular_vel_m_s=base_ang,
            torso_yaw_vel_m_s=torso_v,
            right_arm_vel_m_s=r_arm_v,
        )

    def get_shot_state(self):
        """Return (pos_world, vel_world) of the 7.26 kg shot's center of mass."""
        qadr = self.shot_qpos_adr
        dadr = self.shot_dof_adr
        pos = self.data.qpos[qadr : qadr + 3].copy()
        vel = self.data.qvel[dadr : dadr + 3].copy()
        return pos, vel

    def get_whole_body_com(self, include_shot=True):
        """
        Compute the composite Center of Mass (CoM) in world coordinates.
        Note: `data.subtree_com[pelvis_id]` gives the 67.368 kg robot subtree CoM.
        Because `shot_ball` is a separate free body in `worldbody` linked via a weld
        equality constraint, we explicitly include its 7.26 kg mass while held.
        """
        robot_com = self.data.subtree_com[self.pelvis_id].copy()
        if not include_shot or self.shot_body_id < 0:
            return robot_com
        qadr = self.shot_qpos_adr
        shot_pos = self.data.qpos[qadr : qadr + 3]
        total_m = self.robot_mass_kg + self.SHOT_MASS_KG
        return (self.robot_mass_kg * robot_com + self.SHOT_MASS_KG * shot_pos) / total_m

    def compute_shot_gravity_joint_torques(self):
        """
        Compute the `nu`-dimensional actuated joint torques required to statically
        counteract the gravity force F_g = [0, 0, -m_shot * g] of the 7.26 kg shot
        at `right_hand_site`, ordered by actuator index:
          tau_shot_comp = - (J_p(q)^T * F_g)[act_dof_adr]
        """
        jacp, _ = self.get_right_hand_jacobian()
        f_grav = np.array([0.0, 0.0, -self.SHOT_MASS_KG * 9.81])
        tau_full = -jacp.T @ f_grav
        return tau_full[self.act_dof_adr].copy()

    def get_foot_contact_summary(self):
        """
        Inspect all active MuJoCo contacts (`data.contact[:data.ncon]`), extract
        6D contact wrenches via `mj_contactForce`, and compute total vertical GRF
        and the Center of Pressure (CoP / ZMP) on the floor.
        """
        n_floor = 0
        f_left_z = 0.0
        f_right_z = 0.0
        cop_num = np.zeros(2)
        f_total_z = 0.0
        c_force = np.zeros(6)

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if self.floor_geom_id not in (g1, g2):
                continue
            other_geom = g2 if g1 == self.floor_geom_id else g1
            other_body = int(self.model.geom_bodyid[other_geom])
            # Ignore shot-floor impact when computing robot foot CoP
            if other_body == self.shot_body_id:
                continue

            mujoco.mj_contactForce(self.model, self.data, i, c_force)
            frame_mat = con.frame.reshape(3, 3)
            force_world = frame_mat.T @ c_force[0:3]
            # Rotate contact-local forces into world axes before weighting CoP.
            fz = abs(float(force_world[2]))

            n_floor += 1
            f_total_z += fz
            cop_num += fz * con.pos[0:2]

            if other_geom == self.left_foot_geom_id or other_body == self.left_foot_body_id:
                f_left_z += fz
            elif other_geom == self.right_foot_geom_id or other_body == self.right_foot_body_id:
                f_right_z += fz

        ankle_mid = 0.5 * (
            self.data.xpos[self.left_foot_body_id][0:2]
            + self.data.xpos[self.right_foot_body_id][0:2]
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
