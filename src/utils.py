"""
utils.py
--------
General helpers shared by the other modules: rotations and angles, the MuJoCo body tree and mesh
vertices, smooth blends between two values, and offscreen pictures of a model. Nothing here is
specific to the shot put.
"""

import math

import mujoco
import numpy as np


# ------------------------------------------------------------------------ rotations, angles
def euler_to_quat(yaw, pitch, roll):
    """Quaternion (w, x, y, z) of R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def quat_to_euler(quat):
    """(yaw, pitch, roll) of a quaternion, R = Rz(yaw) Ry(pitch) Rx(roll)."""
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=float))
    r = rot.reshape(3, 3)
    return (math.atan2(r[1, 0], r[0, 0]), -math.asin(max(-1.0, min(1.0, r[2, 0]))),
            math.atan2(r[2, 1], r[2, 2]))


def heading(rot):
    """Heading (rad) of a 3x3 rotation matrix: the angle of its x axis in the floor plane."""
    return math.atan2(rot[1, 0], rot[0, 0])


def elevation_deg(vec):
    """Angle (deg) of a 3-vector above the floor plane."""
    return math.degrees(math.atan2(vec[2], np.linalg.norm(vec[:2])))


def azimuth_deg(vec):
    """Angle (deg) of a vector's floor-plane part, from +x toward +y."""
    return math.degrees(math.atan2(vec[1], vec[0]))


# ------------------------------------------------------------------------ body tree, meshes
def descends(model, body, ancestor):
    """True if body is ancestor itself or hangs below it in the model's body tree."""
    while body and body != ancestor:
        body = int(model.body_parentid[body])
    return body == ancestor


def mesh_vertices(model, geom):
    """Vertices of a mesh geom, in the mesh's own frame."""
    mesh = int(model.geom_dataid[geom])
    adr, num = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    return model.mesh_vert[adr:adr + num]


def world_vertices(model, data, geom):
    """Vertices of a mesh geom in world coordinates, at data's current kinematics."""
    return mesh_vertices(model, geom) @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


# ------------------------------------------------------------------------- smooth blends
def min_jerk(s, duration=1.0):
    """(p, dp/dt) of the minimum-jerk blend p(s) = 10 s^3 - 15 s^4 + 6 s^5, for s clipped to
    [0, 1] and running over `duration` seconds."""
    s_c = float(np.clip(s, 0.0, 1.0))
    poly = 10.0 * (s_c**3) - 15.0 * (s_c**4) + 6.0 * (s_c**5)
    dpoly = (30.0 * (s_c**2) - 60.0 * (s_c**3) + 30.0 * (s_c**4)) / max(duration, 1e-4)
    return poly, dpoly


def quintic(q0, v0, a0, q1, v1, a1, duration, t):
    """(position, velocity) at time t of the quintic from (q0, v0, a0) to (q1, v1, a1) in
    `duration` seconds; t is clipped to [0, duration]."""
    t_c = float(np.clip(t, 0.0, duration))
    T = max(float(duration), 1e-4)
    dq = q1 - q0
    c0 = q0
    c1 = v0
    c2 = 0.5 * a0
    c3 = (10.0 * dq - (6.0 * v0 + 4.0 * v1) * T - (1.5 * a0 - 0.5 * a1) * (T**2)) / (T**3)
    c4 = (-15.0 * dq + (8.0 * v0 + 7.0 * v1) * T + (1.5 * a0 - a1) * (T**2)) / (T**4)
    c5 = (6.0 * dq - 3.0 * (v0 + v1) * T - (0.5 * a0 - 0.5 * a1) * (T**2)) / (T**5)
    pos = c0 + c1 * t_c + c2 * (t_c**2) + c3 * (t_c**3) + c4 * (t_c**4) + c5 * (t_c**5)
    vel = c1 + 2.0 * c2 * t_c + 3.0 * c3 * (t_c**2) + 4.0 * c4 * (t_c**3) + 5.0 * c5 * (t_c**4)
    return pos, vel


# ------------------------------------------------------------------------------ pictures
def camera(lookat, distance=3.2, azimuth=-90.0, elevation=-10.0):
    """A free MuJoCo camera looking at `lookat`."""
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


def render_frames(model, frames, size=(480, 400), lookat=(0.5, 0.0, 0.9), distance=3.4, azimuth=90.0,
                  elevation=-10.0):
    """Offscreen RGB images of the model at each qpos in frames."""
    data = mujoco.MjData(model)
    images = []
    with mujoco.Renderer(model, height=size[1], width=size[0]) as renderer:
        cam = camera(lookat, distance, azimuth, elevation)
        for qpos in frames:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            images.append(renderer.render().copy())
    return images
