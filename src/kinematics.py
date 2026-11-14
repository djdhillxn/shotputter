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
- Shot position and velocity tracking in world coordinates
- Whole-body Center of Mass (CoM) position (kinematic mass-geometry)
- Grounding a pose on its planted foot, and the toe touch of the other foot
"""

import mujoco
import numpy as np

from .utils import mesh_vertices


class H1Kinematics:
    """
    Multibody kinematics wrapper around `mujoco.MjModel` and `mujoco.MjData` for H1-2 shot put.
    """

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
        self.floor_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        self.left_foot_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_collision"
        )
        self.right_foot_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_collision"
        )

    def get_actuated_q_dq(self):
        """Return (q_act, dq_act) of shape (nu,) ordered by actuator index."""
        return (
            self.data.qpos[self.act_qpos_adr].copy(),
            self.data.qvel[self.act_dof_adr].copy(),
        )

    def set_actuated_q(self, q_act):
        """Set `data.qpos` for all `nu` actuated joints ordered by actuator index."""
        self.data.qpos[self.act_qpos_adr] = q_act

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

        verts = mesh_vertices(self.model, foot_geom_id)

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
