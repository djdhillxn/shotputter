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
