"""
kinematics.py
-------------
Direct mathematical interface to multibody kinematics and coordinate frames
for the 51-DOF Unitree H1-2 humanoid (with full 24-DOF dexterous hands) and
the 7.26 kg shot put.

Provides clean methods to extract and compute:
- Actuator-to-joint index mappings (act_qpos_adr, act_dof_adr) for all 51 actuators
  (27 body actuators + 12 left-hand finger actuators + 12 right-hand finger actuators)
- Actuated positions q and velocities qdot
- End-effector / site spatial Jacobians J_p(q), J_r(q) via mj_jacSite
- Forward kinematics: right-hand site position and linear velocity
- Kinematic velocity decomposition (pelvis linear/angular vs. torso twist vs. arm extension)
- Shot position and velocity tracking in world coordinates
- Whole-body Center of Mass (CoM) position (kinematic mass-geometry)
- Planar analytical inverse kinematics (IK) for the 3-joint leg (hip pitch, knee, ankle pitch)
"""

import mujoco
import numpy as np


def solve_planar_leg_ik(dx_foot_rel_pelvis, dz_foot_rel_hip):
    """
    Simplified side-view IK: thigh/shank lengths are both 0.40 m.
    Target the ankle-roll/foot reference, 0.02 m below the ankle-pitch
    joint when level. dz is relative to the hip, not the pelvis or floor.
    The ankle angle keeps the foot level; sole height is handled separately.
    Diagram and worked example: docs/planar_leg_ik.md (relative to project root).
      -0.4 * sin(hp) - 0.4 * sin(hp + kn) = dx_foot_rel_pelvis
      -0.4 * cos(hp) - 0.4 * cos(hp + kn) - 0.02 = dz_foot_rel_hip
      ap = -(hp + kn)
    Returns (hip_pitch_rad, knee_rad, ankle_pitch_rad).
    """
    a = -dx_foot_rel_pelvis / 0.4
    b = -(dz_foot_rel_hip + 0.02) / 0.4
    # Triangle geometry gives knee bend; equal link lengths then split
    # that bend evenly around the hip-to-ankle direction.
    c_kn = float(np.clip((a * a + b * b - 2.0) / 2.0, -1.0, 1.0))
    kn = float(np.arccos(c_kn))
    hp = float(np.arctan2(a, b) - 0.5 * kn)
    # Cancel accumulated hip + knee pitch so the foot frame is level.
    ap = -(hp + kn)
    return hp, kn, ap


class VelocityDecomposition:
    """Breakdown of `right_hand_site` linear velocity into physical kinematic contributors."""

    def __init__(
        self,
        total_vel_m_s,
        base_linear_vel_m_s,
        base_angular_vel_m_s,
        torso_yaw_vel_m_s,
        right_arm_vel_m_s,
    ):
        self.total_vel_m_s = total_vel_m_s  # J_p(q) * qdot (3,)
        self.base_linear_vel_m_s = base_linear_vel_m_s  # Contribution from floating-base linear velocity qvel[0:3]
        self.base_angular_vel_m_s = base_angular_vel_m_s  # Contribution from floating-base angular velocity qvel[3:6]
        self.torso_yaw_vel_m_s = torso_yaw_vel_m_s  # Contribution from torso_joint rotation
        self.right_arm_vel_m_s = right_arm_vel_m_s  # Contribution from right shoulder + elbow + wrist + fingers


class H1Kinematics:
    """
    Multibody kinematics wrapper around `mujoco.MjModel` and `mujoco.MjData` for H1-2 shot put.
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
        self.SHOT_MASS_KG = float(model.body_mass[self.shot_body_id])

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
        self.left_foot_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "left_foot_site"
        )
        self.right_foot_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "right_foot_site"
        )

        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def get_actuated_q_dq(self):
        """Return (q_act, dq_act) of shape (nu,) ordered by actuator index."""
        return (
            self.data.qpos[self.act_qpos_adr].copy(),
            self.data.qvel[self.act_dof_adr].copy(),
        )

    def set_actuated_q(self, q_act):
        """Set `data.qpos` for all `nu` actuated joints ordered by actuator index."""
        self.data.qpos[self.act_qpos_adr] = q_act

    def get_right_hand_jacobian(self):
        """Return (J_linear, J_angular) each of shape (3, nv) for `right_hand_site`."""
        mujoco.mj_jacSite(
            self.model, self.data, self._jacp, self._jacr, self.right_hand_site_id
        )
        return self._jacp.copy(), self._jacr.copy()

    def get_left_foot_jacobian(self):
        """Return (J_linear, J_angular) each of shape (3, nv) for the left foot sole center."""
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        if self.left_foot_site_id >= 0:
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.left_foot_site_id)
        else:
            sole_pt = self.data.xpos[self.left_foot_body_id] + self.data.xmat[self.left_foot_body_id].reshape(3, 3) @ np.array([0.04, 0.0, -0.048])
            mujoco.mj_jac(self.model, self.data, jacp, jacr, sole_pt, self.left_foot_body_id)
        return jacp, jacr

    def get_right_foot_jacobian(self):
        """Return (J_linear, J_angular) each of shape (3, nv) for the right foot sole center."""
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        if self.right_foot_site_id >= 0:
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.right_foot_site_id)
        else:
            sole_pt = self.data.xpos[self.right_foot_body_id] + self.data.xmat[self.right_foot_body_id].reshape(3, 3) @ np.array([0.04, 0.0, -0.048])
            mujoco.mj_jac(self.model, self.data, jacp, jacr, sole_pt, self.right_foot_body_id)
        return jacp, jacr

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
        Because `shot_ball` is a separate free body in `worldbody`, callers
        explicitly include its mass when physical contact carries its load.
        """
        robot_com = self.data.subtree_com[self.pelvis_id].copy()
        if not include_shot or self.shot_body_id < 0:
            return robot_com
        qadr = self.shot_qpos_adr
        shot_pos = self.data.qpos[qadr : qadr + 3]
        total_m = self.robot_mass_kg + self.SHOT_MASS_KG
        return (self.robot_mass_kg * robot_com + self.SHOT_MASS_KG * shot_pos) / total_m

    def ground_from_stance_foot(
        self,
        stance_foot="right",
        foot_target_pos=(-0.28, -0.15, 0.045),
        foot_target_yaw=-1.5707963267948966,
    ):
        """
        Bottom-up kinematic stance grounding:
        Derives the floating-base pelvis position and 3D orientation (including natural
        anterior tilt and lateral obliquity) such that the designated stance foot rests
        100% flat on the floor (z = 0) with target position and yaw.

        Parameters:
          stance_foot: "right" or "left" (default "right" for shot put power stance)
          foot_target_pos: (x, y, z) target for the foot body frame (default z = 0.045 m
                           places the sole flush on the floor at z = 0.0)
          foot_target_yaw: target yaw angle in radians (default -pi/2 points across the ring)
        """
        foot_body_id = (
            self.right_foot_body_id if stance_foot == "right" else self.left_foot_body_id
        )
        mujoco.mj_forward(self.model, self.data)

        R_p = self.data.xmat[self.pelvis_id].reshape(3, 3)
        p_p = self.data.xpos[self.pelvis_id]
        R_f = self.data.xmat[foot_body_id].reshape(3, 3)
        p_f = self.data.xpos[foot_body_id]

        # Relative transform from pelvis to foot
        p_rel = R_p.T @ (p_f - p_p)
        R_rel = R_p.T @ R_f

        # Desired world orientation for a flat foot at the target yaw
        c_y = float(np.cos(foot_target_yaw))
        s_y = float(np.sin(foot_target_yaw))
        R_f_des = np.array([
            [c_y, -s_y, 0.0],
            [s_y,  c_y, 0.0],
            [0.0,  0.0, 1.0],
        ])
        p_f_des = np.array(foot_target_pos, dtype=float)

        # Inverse solve for pelvis world orientation and position
        R_p_grounded = R_f_des @ R_rel.T
        p_p_grounded = p_f_des - R_p_grounded @ p_rel

        quat_p = np.zeros(4)
        mujoco.mju_mat2Quat(quat_p, R_p_grounded.flatten())

        self.data.qpos[0:3] = p_p_grounded
        self.data.qpos[3:7] = quat_p
        mujoco.mj_forward(self.model, self.data)

        return p_p_grounded, quat_p

    def ground_brace_toe(self, brace_foot="left", target_z=0.0):
        """
        Adjusts the brace foot's ankle pitch joint so that the lowest toe vertex
        achieves exact kiss-contact with the floor (target_z, typically 0.0 m)
        while the heel remains naturally elevated in an athletic brace posture.

        Returns:
          tuned_pitch_rad: the resolved joint angle for the ankle pitch joint.
        """
        foot_geom_id = (
            self.left_foot_geom_id if brace_foot == "left" else self.right_foot_geom_id
        )
        ap_act_idx = 4 if brace_foot == "left" else 10
        ap_qpos_adr = self.act_qpos_adr[ap_act_idx]
        jid = self.act_joint_ids[ap_act_idx]
        q_min, q_max = float(self.model.jnt_range[jid, 0]), float(self.model.jnt_range[jid, 1])

        mid = int(self.model.geom_dataid[foot_geom_id])
        vadr = int(self.model.mesh_vertadr[mid])
        vnum = int(self.model.mesh_vertnum[mid])
        verts = self.model.mesh_vert[vadr : vadr + vnum]

        foot_body_id = (
            self.left_foot_body_id if brace_foot == "left" else self.right_foot_body_id
        )

        def get_toe_z(q_val):
            self.data.qpos[ap_qpos_adr] = q_val
            mujoco.mj_forward(self.model, self.data)
            g_mat = self.data.geom_xmat[foot_geom_id].reshape(3, 3)
            g_pos = self.data.geom_xpos[foot_geom_id]
            b_mat = self.data.xmat[foot_body_id].reshape(3, 3)
            b_pos = self.data.xpos[foot_body_id]
            w_verts = verts @ g_mat.T + g_pos
            b_verts = (w_verts - b_pos) @ b_mat
            toe_mask = b_verts[:, 0] > 0.05
            return float(w_verts[toe_mask, 2].min())

        prior_q = float(self.data.qpos[ap_qpos_adr])
        test_angles = np.linspace(q_min + 0.05, q_max - 0.05, 30)
        z_vals = np.array([get_toe_z(a) - target_z for a in test_angles])

        brackets = [[test_angles[i], test_angles[i + 1]] for i in range(len(test_angles) - 1)
                    if z_vals[i] * z_vals[i + 1] <= 0]

        import scipy.optimize
        if brackets:
            # Several ankle angles can touch the toe down; keep the one nearest the pose as given.
            roots = [float(scipy.optimize.root_scalar(lambda a: get_toe_z(a) - target_z,
                                                      bracket=b, method="brentq").root) for b in brackets]
            tuned_q = min(roots, key=lambda r: abs(r - prior_q))
        else:
            sol = scipy.optimize.minimize_scalar(
                lambda a: abs(get_toe_z(a) - target_z),
                bounds=(q_min, q_max),
                method="bounded",
            )
            tuned_q = float(sol.x)

        self.data.qpos[ap_qpos_adr] = tuned_q
        mujoco.mj_forward(self.model, self.data)
        return tuned_q

    def get_stance_com_projection(self, include_shot=True):
        """
        Compute the scalar normalized projection alpha in [0, 1] of the composite whole-body CoM
        along the stance baseline from the right foot contact center to the left foot contact center.
        alpha = 0.0 means CoM is directly over the right foot.
        alpha = 1.0 means CoM is directly over the left foot.
        """
        rf_pos = (
            self.data.site_xpos[self.right_foot_site_id]
            if self.right_foot_site_id >= 0
            else self.data.xpos[self.right_foot_body_id]
        )
        lf_pos = (
            self.data.site_xpos[self.left_foot_site_id]
            if self.left_foot_site_id >= 0
            else self.data.xpos[self.left_foot_body_id]
        )
        wb_com = self.get_whole_body_com(include_shot=include_shot)

        vec_lr = (lf_pos - rf_pos)[:2]
        norm_sq = float(np.dot(vec_lr, vec_lr))
        if norm_sq < 1e-6:
            return 0.5
        vec_r_com = (wb_com - rf_pos)[:2]
        alpha = float(np.dot(vec_r_com, vec_lr) / norm_sq)
        return float(np.clip(alpha, 0.0, 1.0))

