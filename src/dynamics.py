"""
dynamics.py
-----------
Floor contact forces of the 51-DOF Unitree H1-2 with the 7.26 kg shot in MuJoCo, and the keyframe
inputs of the trajectory optimization:

- The feet's ground reaction forces and the centre of pressure (CoP) on the floor
  (foot_contact_summary), for the pose holds of run_shotput.py.
- Each keyframe pose file's pose as MuJoCo starts it (keyframe_poses), the H1-2 joint speed
  limits from the official URDF (urdf_velocity_limits), and the whole-body spline path through
  the keyframes that seeds the optimization's initial guess (KeyframePath), for src/traj_opt.py.
"""

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from .utils import heading

BODY_JOINTS = 27                 # actuators 0..26: legs, torso, arms (then the fingers)


def foot_contact_summary(model, data, kin):
    """The feet on the floor, from MuJoCo's active contacts (the shot's own landing left out): the
    vertical force in total and on each foot (N), and the centre of pressure on the floor (the
    midpoint of the ankles while less than 1 N pushes)."""
    floor = kin.floor_geom_id
    f_total = f_left = f_right = 0.0
    cop = np.zeros(2)
    force = np.zeros(6)
    for i in range(data.ncon):
        con = data.contact[i]
        g1, g2 = int(con.geom1), int(con.geom2)
        if floor not in (g1, g2):
            continue
        other = g2 if g1 == floor else g1
        body = int(model.geom_bodyid[other])
        if body == kin.shot_body_id:
            continue
        mujoco.mj_contactForce(model, data, i, force)
        fz = abs(float((con.frame.reshape(3, 3).T @ force[0:3])[2]))   # contact frame to world z
        f_total += fz
        cop += fz * con.pos[0:2]
        if other == kin.left_foot_geom_id or body == kin.left_foot_body_id:
            f_left += fz
        elif other == kin.right_foot_geom_id or body == kin.right_foot_body_id:
            f_right += fz
    ankles = 0.5 * (data.xpos[kin.left_foot_body_id][0:2] + data.xpos[kin.right_foot_body_id][0:2])
    return {"total_n": f_total, "left_n": f_left, "right_n": f_right,
            "cop_xy_m": cop / f_total if f_total > 1.0 else ankles.copy()}


def urdf_velocity_limits(model, kinematics):
    """Joint speed limits (rad/s) of the body joints, from the official H1-2 URDF."""
    from .inspect_h1 import DEFAULT_FULL_URDF, parse_urdf_joint_limits
    limits = parse_urdf_joint_limits(DEFAULT_FULL_URDF)
    return np.array([limits[model.joint(int(j)).name]["velocity"]
                     for j in kinematics.act_joint_ids[:BODY_JOINTS]])


class KeyframePath:
    """Whole-body path q(s) through keyframe poses; keyframe k sits at s = k.

    Body joints follow a C2 cubic spline (so junctions are passed with nonzero speed). The
    anchor foot (the left foot, flat in every standing-throw keyframe) stays flat on the floor
    and pivots: its x, y and heading are splined between the keyframes and the base is placed
    from it. The shot rides rigidly in the right hand as in keyframe 1.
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
            feet.append([*data.xpos[self.foot_id], heading(rot)])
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


def keyframe_poses(model, configs):
    """Each keyframe file's pose exactly as MuJoCo starts it (qpos after reset)."""
    from .controller import ThrowTrajectoryParams, WholeBodyShotPutController
    ctrl = WholeBodyShotPutController(model, mujoco.MjData(model))
    poses = []
    for name in configs:
        ctrl.reset(ThrowTrajectoryParams.from_config(name))
        poses.append(ctrl.data.qpos.copy())
    return poses
