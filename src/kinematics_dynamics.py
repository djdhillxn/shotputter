"""
kinematics_dynamics.py
----------------------
Direct mathematical interface to MuJoCo's multibody kinematics and dynamics
for the Unitree H1-2 humanoid and the 7.26 kg shot put:

  M(q) * qddot + C(q, qdot) = S^T * tau + J_c(q)^T * lambda_c + J_eq(q)^T * lambda_eq

Provides clean methods to extract:
- Full generalized mass matrix M(q) via `mj_fullM`
- Coriolis, centrifugal, and gravitational bias vector C(q, qdot) via `data.qfrc_bias`
- End-effector / site spatial Jacobians J_p(q), J_r(q) via `mj_jacSite`
- Whole-body Center of Mass (CoM) and linear velocity (including or excluding the 7.26 kg shot)
- Ground reaction forces (GRF) and Center of Pressure (CoP / ZMP) on left and right feet
"""

from __future__ import annotations

from dataclasses import dataclass
import mujoco
import numpy as np


@dataclass
class FootContactSummary:
    """Ground reaction force and Center of Pressure (CoP) summary."""
    num_floor_contacts: int
    total_normal_force_n: float
    left_foot_normal_force_n: float
    right_foot_normal_force_n: float
    cop_xy_m: np.ndarray           # Center of Pressure [x, y] on the floor (m)
    support_center_xy_m: np.ndarray  # Midpoint of ankles projected on floor (m)


class H1KinematicsDynamics:
    """
    Mathematical wrapper around `mujoco.MjModel` and `mujoco.MjData` for H1-2 shot put.
    """

    ROBOT_MASS_KG: float = 66.984
    SHOT_MASS_KG: float = 7.26

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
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

    def get_mass_matrix(self) -> np.ndarray:
        """Return dense nv x nv generalized inertia matrix M(q)."""
        mujoco.mj_fullM(self.model, self.data, self._full_M)
        return self._full_M.copy()

    def get_bias_forces(self) -> np.ndarray:
        """Return nv-dimensional Coriolis + centrifugal + gravity vector C(q, qdot)."""
        return self.data.qfrc_bias.copy()

    def get_right_hand_jacobian(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (J_linear, J_angular) each of shape (3, nv) for `right_hand_site`."""
        mujoco.mj_jacSite(
            self.model, self.data, self._jacp, self._jacr, self.right_hand_site_id
        )
        return self._jacp.copy(), self._jacr.copy()

    def get_right_hand_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos_world, vel_world) of `right_hand_site` using FK and J_p(q) * qdot."""
        pos = self.data.site_xpos[self.right_hand_site_id].copy()
        jacp, _ = self.get_right_hand_jacobian()
        vel = jacp @ self.data.qvel
        return pos, vel

    def get_shot_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos_world, vel_world) of the 7.26 kg shot's center of mass."""
        pos = self.data.qpos[34:37].copy()
        vel = self.data.qvel[33:36].copy()
        return pos, vel

    def get_whole_body_com(self, include_shot: bool = True) -> np.ndarray:
        """
        Compute the composite Center of Mass (CoM) in world coordinates.
        Note: `data.subtree_com[pelvis_id]` gives the 66.984 kg robot subtree CoM.
        Because `shot_ball` is a separate free body in `worldbody` linked via a weld
        equality constraint, we explicitly include its 7.26 kg mass while held.
        """
        robot_com = self.data.subtree_com[self.pelvis_id].copy()
        if not include_shot or self.shot_body_id < 0:
            return robot_com
        shot_pos = self.data.qpos[34:37]
        total_m = self.ROBOT_MASS_KG + self.SHOT_MASS_KG
        return (self.ROBOT_MASS_KG * robot_com + self.SHOT_MASS_KG * shot_pos) / total_m

    def compute_shot_gravity_joint_torques(self) -> np.ndarray:
        """
        Compute the 27 actuated joint torques required to statically counteract
        the gravity force F_g = [0, 0, -m_shot * g] of the 7.26 kg shot at `right_hand_site`:
          tau_shot_comp = - (J_p(q)^T * F_g)[6:33]
        """
        jacp, _ = self.get_right_hand_jacobian()
        f_grav = np.array([0.0, 0.0, -self.SHOT_MASS_KG * 9.81])
        tau_full = -jacp.T @ f_grav
        return tau_full[6:33].copy()

    def get_foot_contact_summary(self) -> FootContactSummary:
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
            # Contact frame normal points from geom1 to geom2; con.frame[0:3] is normal in world
            normal_world = con.frame[0:3]
            # Force in world frame: frame rows are normal, tangent1, tangent2
            frame_mat = con.frame.reshape(3, 3)
            force_world = frame_mat.T @ c_force[0:3]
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
