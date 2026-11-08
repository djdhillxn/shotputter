"""
throw_optimization.py
---------------------
Whole-body trajectory optimization of the standing put. The H1-2 starts at rest in the start
stance, turns, strikes, releases the shot, follows through and comes to rest, and the shot
lands as far past the rim as possible, inside the sector.

The robot is MuJoCo's own model (assets/h1_2_shotput_scene.xml) with contacts switched off in
the equations of motion: floor and hand forces are decision variables instead, so the solver
chooses them. Time has three segments with free durations, "turn" (start stance to the turned
keyframe), "strike" (to release) and "follow" (after release); knots k = 0..N, release at knot
r. The shot rides in the hand's cradle for k < r and flies ballistically from k = r.

  variables   x_k    = [pelvis x, y, z, yaw, pitch, roll, 27 body joint angles]     whole-body pose
              tau_k  = 27 joint torques                                           (k < N)
              f_ck   = floor force at sole corner c, 4 corners per foot           (k < N)
              lam_ik = push of cradle wall i on the shot (palm, thumb, fingers)   (k < r)
              dt_turn, dt_strike, dt_follow, and a static hold (tau, f, lam) at x_0

  minimize    -D + sum_j w_j |W (x_kj - xhat_j)|^2 + w_tau mean|tau/tau_max|^2 + w_rate sum|dtau/tau_max|^2
              D = |p_land| - R (distance past the rim), p_land = p_r + v_r t_f with
              z_r + v_rz t_f - g t_f^2 / 2 = r_shot; xhat_j are the three keyframes (pilot at k = 0,
              turned keyframe at the end of "turn", release keyframe at k = r). Their weights
              shrink round by round: they start the solve, then let it go.

  subject to  M(q) a + c(q, v) - passive + J_s^T F_h - sum_c J_c^T f_c = [0_6; tau]   (mj_inverse)
              m_s (p_s'' - g) = F_h = R_hand sum_i lam_i n_i,  0 <= lam_i <= cap_i,  lam_palm >= f_min
              z_c >= 0,  f_cz >= 0,  |f_cxy| <= mu f_cz,  f_cz z_c <= eps,  f_cz |dp_cxy|^2 <= eps_slip
              joint range; |qdot| <= URDF speed; |tau| <= 0.9 tau_max
              legs-legs, arms-trunk, arms-legs, shot-body clearances >= margin
              sole corners inside the circle; landing inside the sector
              put from the shoulder: until release the shot stays at or above its start height
              relative to the neck (3 cm tolerance) and never goes behind the line of the shoulders
              after release the hand moves away from the shot; the follow-through ends nearly at rest
              x_0 is a static stance: it holds still with the shot in the hand

Velocities and accelerations are central differences of the poses; the release velocity is a
backward difference over the carried knots only, and every time step stays short (dt_bounds_ms)
so that nothing can happen unseen between knots. The feet are free: each
corner may touch (with force) or not (without), so the solver decides when a foot is flat,
on its toe, pivoting or in the air. The cradle walls and their strength are measured from
the physical hold of the pilot keyframe (measure_cradle).

    python -m src.throw_optimization                     # solve from the keyframes, several starts
    python -m src.throw_optimization --play RUN_DIR      # MuJoCo physics rollout of the best plan, pictures
    mjpython -m src.throw_optimization --view RUN_DIR    # watch that rollout
"""

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

from .dynamics import KeyframePath, keyframe_poses, urdf_velocity_limits
from .kinematics import H1Kinematics
from .stance import StanceSolver

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "h1_2_shotput_scene.xml"
KEYFRAME_FILES = tuple(str(ROOT / "configs" / "experiments" / f"{name}.json")
                       for name in ("the_pilot", "the_one_after_the_initial_stance", "the_release_position"))
BODY = 27                 # actuators 0..26: legs, torso, arms. The fingers keep the grip they settle into.
NX = 6 + BODY             # pose coordinates per knot
NCORNER = 10              # sole contact points, 5 per foot (left foot first): 4 corners and the ball
PER_FOOT = NCORNER // 2
POINT_NAMES = ("toe+y", "toe-y", "heel+y", "heel-y", "ball")
CIRCLE_R = 1.0675
DT_SCALE = 0.01           # the dt variables are in units of 10 ms
DIST_MAX = 0.05           # clearances above this are not resolved (the constraint is inactive)
FD_STEP = 1e-6
FOLLOW_DECAY_S = 0.08     # initial guess: joints coast after release with this time constant

SETTINGS = {
    "knots": {"turn": 24, "strike": 20, "follow": 12},
    # Time step bounds per segment: the dynamics hold at the knots only, so the steps stay short
    # enough that nothing can hide between them (the strike is the fastest part).
    "dt_bounds_ms": {"turn": [10.0, 35.0], "strike": [6.0, 18.0], "follow": [20.0, 40.0]},
    "start_durations_s": {"turn": 0.6, "strike": 0.3, "follow": 0.4},
    # Share of each motor's torque limit the plan may use; the rest is headroom for the feedback
    # that tracks it in the simulator. A saturated motor cannot correct anything, and the weak arm
    # motors (18-19 N m) carry the 7.26 kg shot, so they keep the most. First matching name wins.
    "torque_fraction": 0.85,
    "torque_fractions": [["ankle", 0.6], ["shoulder_pitch", 0.8], ["shoulder_roll", 0.8],
                         ["shoulder_yaw", 0.7], ["elbow", 0.7], ["wrist", 0.7]],
    # The floor carries between these shares of the weight at every knot: no hops or launches. The
    # simulator's soft feet cannot reproduce abrupt load swings the way rigid contacts allow them.
    "support_fraction": [0.8, 1.3],
    "speed_fraction": 1.0,            # of each joint's URDF speed limit
    "joint_margin_rad": 0.02,
    "foot_friction": 0.8,             # the simulator uses 1.2 for foot on floor
    "finger_strength_fraction": 0.5,  # of the push a finger's 1 N m joints could resist
    "min_palm_force_n": 15.0,         # the shot stays pressed into the palm until release
    "stance_cop_margin_m": 0.015,     # standing still: each foot's centre of pressure this far inside
                                      # its sole sideways and from the heel (a toe stance still passes)
    "motion_cop_margin_m": 0.01,      # moving: each loaded foot's centre of pressure this far inside
                                      # sideways and from the heel (rolling onto the toes stays allowed)
    "stance_friction": 0.3,           # standing still: nearly vertical foot forces. MuJoCo's soft
                                      # friction delivers sideways force only by creeping, so a still
                                      # stance that pushes its feet apart would drift
    "circle_margin_m": 0.02,
    "sector_half_angle_deg": 15.0,    # the sector is 17.46 deg each side of the centre line
    "robot_clearance_m": 0.005,
    "shot_clearance_m": 0.005,
    "final_com_speed_m_s": 0.3,
    "separation_knots": 4,
    # The put itself: from the shoulder, the hand not dropped below its start height relative to
    # the neck, the shot never behind the line of the shoulders (World Athletics shot put rule).
    "neck_drop_tolerance_m": 0.03,
    "behind_shoulders_tolerance_m": 0.02,
    "weights": {"keyframes": [5.0, 1.0, 1.0], "base_position": 4.0, "release_wrist": 0.1,
                "torque": 1e-3, "torque_rate": 1e-2, "force_rate": 0.2, "final_speed": 1e-2},
    "rounds": [
        {"keyframe_scale": 10.0, "complementarity": 3e-3, "slip": 1e-6, "max_iter": 250, "tol": 1e-4},
        {"keyframe_scale": 1.0, "complementarity": 3e-4, "slip": 1e-7, "max_iter": 300, "tol": 1e-4},
        {"keyframe_scale": 0.1, "complementarity": 3e-5, "slip": 1e-8, "max_iter": 400, "tol": 1e-4},
    ],
}


# ------------------------------------------------------------------------------- rotations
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


def _descends(model, body, ancestor):
    while body and body != ancestor:
        body = int(model.body_parentid[body])
    return body == ancestor


# ------------------------------------------------------------------------------ the cradle
def measure_cradle(settle_s=0.6, strength_fraction=SETTINGS["finger_strength_fraction"]):
    """How the right hand holds the shot: run the pilot keyframe's physical hold and read the contacts.

    Every hand body touching the settled shot is a cradle wall, with its push direction n (from
    the hand into the shot, in the right wrist-yaw link frame). The palm (the wrist-yaw link) is
    rigid. A finger or thumb can only push as hard as its 1 N m joints resist: cap = the smallest
    joint torque limit / |J_joint . n| along its chain, times strength_fraction.
    """
    from .controller import ThrowTrajectoryParams, WholeBodyShotPutController
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    ctrl = WholeBodyShotPutController(model, data)
    params = ThrowTrajectoryParams.from_config(KEYFRAME_FILES[0])
    params.settings["run"]["hold_pose"] = True
    ctrl.reset(params)
    for _ in range(int(round(settle_s / model.opt.timestep))):
        ctrl.step(params)
    kin = ctrl.kinematics
    wrist, shot_body = kin.right_wrist_body_id, kin.shot_body_id
    rot, origin = data.xmat[wrist].reshape(3, 3).copy(), data.xpos[wrist].copy()
    shot = data.xpos[shot_body].copy()
    radius = float(model.geom_size[model.geom("shot_geom").id, 0])
    actuator_of = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
    push, load = {}, {}
    force = np.zeros(6)
    for i in range(data.ncon):
        con = data.contact[i]
        b1, b2 = int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])
        if shot_body not in (b1, b2):
            continue
        other = b2 if b1 == shot_body else b1
        if not _descends(model, other, wrist):
            continue
        mujoco.mj_contactForce(model, data, i, force)
        normal = con.frame[:3] if b2 == shot_body else -con.frame[:3]     # contact normal: geom1 -> geom2
        push[other] = push.get(other, 0.0) + force[0] * normal
        load[other] = load.get(other, 0.0) + float(force[0])
    walls = []
    for body, vec in push.items():
        n = vec / np.linalg.norm(vec)
        cap = None
        if body != wrist:
            jac = np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, jac, None, shot - radius * n, body)
            limits = []
            b = body
            while b != wrist:
                for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]):
                    lever = abs(float(jac[:, model.jnt_dofadr[j]] @ n))
                    if lever > 1e-9:
                        limits.append(model.actuator_ctrlrange[actuator_of[j], 1] / lever)
                b = int(model.body_parentid[b])
            cap = strength_fraction * min(limits)
        walls.append({"body": model.body(body).name, "normal": (rot.T @ n).tolist(),
                      "cap_n": cap, "settled_load_n": load[body]})
    walls.sort(key=lambda w: -w["settled_load_n"])
    if not walls or walls[0]["body"] != model.body(wrist).name:
        raise RuntimeError("The pilot hold does not rest the shot on the palm; cannot build the cradle.")
    fingers = {model.joint(j).name: float(data.qpos[model.jnt_qposadr[j]])
               for j in range(model.njnt) if model.joint(j).name.startswith("R_")}
    return {"center_in_wrist_m": (rot.T @ (shot - origin)).tolist(), "walls": walls,
            "finger_qpos": fingers, "settle_s": settle_s, "strength_fraction": strength_fraction}


def sole_corners(model, data, kin):
    """Contact points of each sole, in the foot body frame: the four sole-polygon points nearest
    its bounding-box corners (toe +y, toe -y, heel +y, heel -y) and the ball, the middle of the toe
    edge, which a foot can pivot on. Returns (bodies, local points), left foot first."""
    stance = StanceSolver(model, data, kin)
    bodies, local = [], []
    for side, body in (("left", kin.left_foot_body_id), ("right", kin.right_foot_body_id)):
        poly, z = stance.sole_polygon[side], stance.sole_center_local[side][2]
        lo, hi = poly[:, :2].min(axis=0), poly[:, :2].max(axis=0)
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        for sx in (1.0, -1.0):          # toe, heel
            for sy in (1.0, -1.0):      # +y, -y side
                i = int(np.argmax(sx * (poly[:, 0] - mid[0]) / half[0] + sy * (poly[:, 1] - mid[1]) / half[1]))
                bodies.append(body)
                local.append([poly[i, 0], poly[i, 1], z])
        bodies.append(body)
        local.append([0.5 * (local[-4][0] + local[-3][0]), 0.5 * (local[-4][1] + local[-3][1]), z])
    return bodies, np.array(local)


# ------------------------------------------------------------------------------ the model
class ThrowModel:
    """MuJoCo pieces the optimization needs: pose <-> qpos, inverse dynamics with floor and hand
    forces as inputs, sole corners, the shot cradle and collision clearances."""

    def __init__(self, cradle, settings=SETTINGS, keyframe_qpos=None):
        self.settings = settings
        self.sim = mujoco.MjModel.from_xml_path(str(SCENE))            # full physics, for rollouts
        m = mujoco.MjModel.from_xml_path(str(SCENE))                   # equations of motion only
        m.opt.disableflags |= (int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
                               | int(mujoco.mjtDisableBit.mjDSBL_EQUALITY))
        self.m = m
        self.d = mujoco.MjData(m)        # the knot being evaluated
        self.aux = mujoco.MjData(m)      # neighbouring knots' kinematics
        kin = H1Kinematics(m, self.d)
        self.kin = kin
        self.names = [m.joint(int(j)).name for j in kin.act_joint_ids[:BODY]]
        self.qadr = kin.act_qpos_adr[:BODY].copy()
        self.dofs = np.r_[np.arange(6), kin.act_dof_adr[:BODY]]
        self.tau_max = m.actuator_ctrlrange[:BODY, 1].copy()
        self.v_max = urdf_velocity_limits(m, kin) * settings["speed_fraction"]
        ids = kin.act_joint_ids[:BODY]
        self.q_lo, self.q_hi = m.jnt_range[ids, 0].copy(), m.jnt_range[ids, 1].copy()
        self.gravity = m.opt.gravity.copy()
        self.g = abs(float(self.gravity[2]))
        self.wrist = kin.right_wrist_body_id
        self.pelvis = kin.pelvis_id
        self.shot_mass = float(m.body_mass[kin.shot_body_id])
        self.shot_geom = m.geom("shot_geom").id
        self.shot_radius = float(m.geom_size[self.shot_geom, 0])
        self.robot_mass = float(m.body_subtreemass[kin.pelvis_id])
        self.weight = (self.robot_mass + self.shot_mass) * self.g
        self.shot_weight = self.shot_mass * self.g
        self.cradle = cradle
        self.center = np.array(cradle["center_in_wrist_m"], dtype=float)
        self.normals = np.array([w["normal"] for w in cradle["walls"]], dtype=float)
        self.caps = np.array([np.inf if w["cap_n"] is None else w["cap_n"] for w in cradle["walls"]])
        self.palm = 0                    # walls are sorted by load: the palm carries the most
        if keyframe_qpos is None:
            keyframe_qpos = keyframe_poses(self.sim, KEYFRAME_FILES)
        self.keyframe_qpos = [np.array(q, dtype=float) for q in keyframe_qpos]
        self.template = self.keyframe_qpos[0].copy()
        for name, value in cradle["finger_qpos"].items():
            self.template[m.jnt_qposadr[m.joint(name).id]] = value
        self.corner_body, self.corner_local = sole_corners(m, self.d, kin)
        self._dependencies()
        self._collision_groups()
        self._diff = np.zeros(m.nv)
        self.torso = m.body("torso_link").id
        self.shoulders = (m.body("left_shoulder_pitch_link").id, m.body("right_shoulder_pitch_link").id)
        self.start_height_above_neck = self.put_measures(self.fk(self.pose(self.keyframe_qpos[0])))[0]

    def put_measures(self, d):
        """(shot height above the neck, shot distance in front of the line of the shoulders).
        The neck is the midpoint of the two shoulder joints; 'in front' is the chest's facing."""
        left, right = d.xpos[self.shoulders[0]], d.xpos[self.shoulders[1]]
        shot = self.shot_point(d)
        facing = d.xmat[self.torso].reshape(3, 3)[:, 0].copy()
        facing[2] = 0.0
        facing /= np.linalg.norm(facing)
        return shot[2] - 0.5 * (left[2] + right[2]), float((shot - right) @ facing)

    def _dependencies(self):
        """Which pose coordinates can change which equation-of-motion row, point, or force term."""
        m = self.m
        x_of_dof = {int(dof): 6 + j for j, dof in enumerate(self.kin.act_dof_adr[:BODY])}
        x_of_dof.update({i: i for i in range(6)})

        def ancestors(dof):
            out = set()
            while dof >= 0:
                out.add(int(dof))
                dof = int(m.dof_parentid[dof])
            return out

        def body_dofs(body):
            out = set()
            while body > 0:
                for j in range(m.body_jntadr[body], m.body_jntadr[body] + m.body_jntnum[body]):
                    start = m.jnt_dofadr[j]
                    count = 6 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
                    out.update(range(start, start + count))
                body = int(m.body_parentid[body])
            return out

        anc = {int(d): ancestors(d) for d in self.dofs}
        self.row_x = []                  # per equation row: pose coordinates it depends on
        for d in self.dofs:
            linked = anc[int(d)] | {int(e) for e in self.dofs if int(d) in anc[int(e)]}
            self.row_x.append(sorted({x_of_dof[e] for e in linked if e in x_of_dof} | set(range(6))))
        self.chain_x = lambda body: sorted({x_of_dof[e] for e in body_dofs(body) if e in x_of_dof})
        foot_dofs = [body_dofs(b) for b in self.corner_body]
        wrist_dofs = body_dofs(self.wrist)
        self.row_corner = np.array([[int(d) in foot_dofs[c] for c in range(NCORNER)] for d in self.dofs])
        self.row_hand = np.array([int(d) in wrist_dofs for d in self.dofs])
        self.hand_x = self.chain_x(self.wrist)
        self.corner_x = [self.chain_x(b) for b in self.corner_body]
        self.feet_x = sorted(set(self.corner_x[0]) | set(self.corner_x[-1]))

    def _collision_groups(self):
        m = self.m
        names = [m.body(i).name for i in range(m.nbody)]
        leg = lambda s: {f"{s}_{n}_link" for n in ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")}
        arm = lambda s, f: ({f"{s}_shoulder_yaw_link", f"{s}_elbow_link", f"{s}_wrist_roll_link",
                             f"{s}_wrist_pitch_link", f"{s}_wrist_yaw_link"} | {n for n in names if n.startswith(f)})
        trunk = {"pelvis", "torso_link"}
        colliding = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        geoms = lambda bodies: [g for g in colliding if names[m.geom_bodyid[g]] in bodies]
        hand = {names[b] for b in range(m.nbody) if _descends(m, b, self.wrist)}
        robot = {names[b] for b in range(1, m.nbody) if m.body_rootid[b] == self.pelvis}
        rc, sc = self.settings["robot_clearance_m"], self.settings["shot_clearance_m"]
        groups = [
            ("legs", geoms(leg("left")), geoms(leg("right")), rc),
            ("right arm-trunk", geoms(arm("right", "R_")), geoms(trunk), rc),
            ("left arm-trunk", geoms(arm("left", "L_")), geoms(trunk), rc),
            ("arms", geoms(arm("left", "L_")), geoms(arm("right", "R_")), rc),
            ("arms-legs", geoms(arm("left", "L_") | arm("right", "R_")), geoms(leg("left") | leg("right")), rc),
            ("shot-body", [self.shot_geom], geoms(robot - hand), sc),
        ]
        self.groups = []
        for name, a, b, margin in groups:
            a, b = np.array(a), np.array(b)
            ga, gb = np.meshgrid(a, b, indexing="ij")
            self.groups.append((name, ga.ravel(), gb.ravel(), margin))
        self.group_margin = np.array([g[3] for g in self.groups])

    # ---------------------------------------------------------------------- kinematics
    def qpos(self, x):
        q = self.template.copy()
        q[0:3] = x[0:3]
        q[3:7] = euler_to_quat(x[3], x[4], x[5])
        q[self.qadr] = x[6:]
        return q

    def pose(self, qpos):
        x = np.empty(NX)
        x[0:3] = qpos[0:3]
        x[3:6] = quat_to_euler(qpos[3:7])
        x[6:] = qpos[self.qadr]
        return x

    def fk(self, x, com=False, data=None):
        d = self.aux if data is None else data
        d.qpos[:] = self.qpos(x)
        mujoco.mj_kinematics(self.m, d)
        if com:
            mujoco.mj_comPos(self.m, d)
        return d

    def shot_point(self, d):
        return d.xpos[self.wrist] + d.xmat[self.wrist].reshape(3, 3) @ self.center

    def corners(self, d):
        """World positions of the 8 sole corners (left foot's 4, then the right foot's)."""
        lf, rf = self.corner_body[0], self.corner_body[PER_FOOT]
        return np.vstack([d.xpos[lf] + self.corner_local[:PER_FOOT] @ d.xmat[lf].reshape(3, 3).T,
                          d.xpos[rf] + self.corner_local[PER_FOOT:] @ d.xmat[rf].reshape(3, 3).T])

    def point_jacobian(self, d, point, body):
        jac = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, d, jac, None, point, body)
        return jac[:, self.dofs]

    def body_jacobians(self, d, body):
        """Translational Jacobian of the body origin and rotational Jacobian (3 x 33 each)."""
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, d, jacp, jacr, d.xpos[body], body)
        return jacp[:, self.dofs], jacr[:, self.dofs]

    def clearances(self, d, carry):
        """Smallest distance (m) in each collision group (DIST_MAX when nothing is close), and the
        closest pair's witness points, each fixed in its body's frame, with the separating
        direction: moving the bodies by dq changes the distance by n . (dp_b - dp_a).
        The carried shot's witness point rides with the hand."""
        m = self.m
        out = np.full(len(self.groups), DIST_MAX)
        witness = [None] * len(self.groups)
        if carry:
            d.geom_xpos[self.shot_geom] = self.shot_point(d)
            d.geom_xmat[self.shot_geom] = np.eye(3).ravel()
        pos, rb = d.geom_xpos, m.geom_rbound
        fromto = np.zeros(6)
        for i, (name, ga, gb, _) in enumerate(self.groups):
            if name == "shot-body" and not carry:
                continue
            gap = np.linalg.norm(pos[ga] - pos[gb], axis=1) - rb[ga] - rb[gb]
            best = None
            for j in np.nonzero(gap < DIST_MAX)[0]:
                dist = mujoco.mj_geomDistance(m, d, int(ga[j]), int(gb[j]), DIST_MAX, fromto)
                if dist < out[i]:
                    out[i], best = dist, (int(ga[j]), int(gb[j]), fromto.copy())
            if best is None:
                continue
            g1, g2, seg = best
            n = seg[3:] - seg[:3]
            length = np.linalg.norm(n)
            if length < 1e-9:
                continue
            n = n / length if out[i] >= 0 else -n / length
            ends = []
            for g, point in ((g1, seg[:3]), (g2, seg[3:])):
                body = self.wrist if g == self.shot_geom else int(m.geom_bodyid[g])
                rot = d.xmat[body].reshape(3, 3)
                ends += [body, rot.T @ (point - d.xpos[body]), point]
            witness[i] = (n, *ends)
        return out, witness


# --------------------------------------------------------------------------- transcription
class ThrowProblem:
    """Variables, bounds, constraints with their sparse Jacobian, objective and gradient, in
    cyipopt's problem form. Jacobians mix finite differences (anything through MuJoCo) with
    exact derivatives (everything linear or quadratic in the forces, torques and timing)."""

    def __init__(self, model, settings=SETTINGS):
        self.tm, self.s = model, settings
        kn = settings["knots"]
        self.na, self.nb, self.nf = kn["turn"], kn["strike"], kn["follow"]
        self.N = self.na + self.nb + self.nf
        self.r = self.na + self.nb
        self.seg = np.repeat([0, 1, 2], [self.na, self.nb, self.nf])     # segment of each interval
        self.nw = len(model.normals)
        self.n_sep = min(settings["separation_knots"], self.nf)
        N = self.N
        self.off, o = {}, 0
        for name, size in (("x", (N + 1) * NX), ("tau", N * BODY), ("f", N * NCORNER * 3),
                           ("lam", self.r * self.nw), ("hold", BODY + NCORNER * 3 + self.nw),
                           ("settle", BODY + NCORNER * 3), ("dt", 3)):
            self.off[name] = o
            o += size
        self.n = o
        self.mu = settings["foot_friction"]
        self.limit_r2 = (CIRCLE_R - settings["circle_margin_m"]) ** 2
        self.tan_sector = math.tan(math.radians(settings["sector_half_angle_deg"]))
        self.keyframe_x = [model.pose(q) for q in model.keyframe_qpos]
        self.keyframe_knots = (0, self.na, self.r)
        self._prior_weights()
        self._margin_rows()
        self._bounds()
        self._structure()
        self.set_round(settings["rounds"][0])
        self.iterations = 0
        self.log = []

    # --------------------------------------------------------------------- variable layout
    def ix(self, k):
        return self.off["x"] + k * NX + np.arange(NX)

    def itau(self, k):
        return self.off["tau"] + k * BODY + np.arange(BODY)

    def iforce(self, k):
        return self.off["f"] + k * NCORNER * 3 + np.arange(NCORNER * 3)

    def ilam(self, k):
        return self.off["lam"] + k * self.nw + np.arange(self.nw)

    def ihold(self):
        h = self.off["hold"]
        return h + np.arange(BODY), h + BODY + np.arange(NCORNER * 3), h + BODY + NCORNER * 3 + np.arange(self.nw)

    def isettle(self):
        h = self.off["settle"]
        return h + np.arange(BODY), h + BODY + np.arange(NCORNER * 3)

    def settle(self, z):
        """Torques and corner forces of the static stance the follow-through ends in (views)."""
        h = self.off["settle"]
        return z[h:h + BODY], z[h + BODY:h + BODY + 3 * NCORNER].reshape(NCORNER, 3)

    def idt(self, segment):
        return self.off["dt"] + segment

    def unpack(self, z):
        N, o = self.N, self.off
        X = z[o["x"]:o["x"] + (N + 1) * NX].reshape(N + 1, NX)
        T = z[o["tau"]:o["tau"] + N * BODY].reshape(N, BODY)
        F = z[o["f"]:o["f"] + N * NCORNER * 3].reshape(N, NCORNER, 3)
        L = z[o["lam"]:o["lam"] + self.r * self.nw].reshape(self.r, self.nw)
        h = o["hold"]
        hold = (z[h:h + BODY], z[h + BODY:h + BODY + 3 * NCORNER].reshape(NCORNER, 3),
                z[h + BODY + 3 * NCORNER:h + BODY + 3 * NCORNER + self.nw])      # views: writable
        dt = z[o["dt"]:o["dt"] + 3] * DT_SCALE
        return X, T, F, L, hold, dt

    def knot_dt(self, k, dt):
        """(dt left of knot k, dt right of knot k, their variable indices)."""
        left = self.seg[k - 1] if k > 0 else None
        right = self.seg[k] if k < self.N else None
        return (None if left is None else dt[left], None if right is None else dt[right],
                None if left is None else self.idt(left), None if right is None else self.idt(right))

    def times(self, dt):
        return np.concatenate([[0.0], np.cumsum(dt[self.seg])])

    # -------------------------------------------------------------------------- bounds
    def _prior_weights(self):
        w = self.s["weights"]
        base = np.r_[np.full(3, w["base_position"]), np.ones(3)]
        self.prior_w = []
        for j, kw in enumerate(w["keyframes"]):
            vec = np.r_[base, np.ones(BODY)] * kw
            if j == 2:                       # the release keyframe's hand is only a rough guess
                for name in ("right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"):
                    vec[6 + self.tm.names.index(name)] *= w["release_wrist"]
            self.prior_w.append(vec)

    def _margin_rows(self):
        self.margin_coef = self._margin_coef(self.s["stance_cop_margin_m"])
        self.motion_margin_coef = self._margin_coef(self.s["motion_cop_margin_m"])

    def _margin_coef(self, delta):
        """Rows of 'centre of pressure inside the sole by delta', as coefficients on the corner
        vertical forces (zero for an unloaded foot): per foot, the centre of pressure at least
        delta from either side and from the heel."""
        tm = self.tm
        rows = []
        for feet in (range(0, PER_FOOT), range(PER_FOOT, NCORNER)):
            loc = tm.corner_local[list(feet)]
            w, heel = np.abs(loc[:, 1]).max(), loc[:, 0].min()
            for coef in (loc[:, 1] + w - delta, w - delta - loc[:, 1], loc[:, 0] - heel - delta):
                row = np.zeros(NCORNER)
                row[list(feet)] = coef
                rows.append(row)
        return np.array(rows)                      # (6, NCORNER)

    def _bounds(self):
        tm, s, N = self.tm, self.s, self.N
        lb, ub = np.full(self.n, -np.inf), np.full(self.n, np.inf)
        margin = s["joint_margin_rad"]
        x_lo = np.r_[-CIRCLE_R, -CIRCLE_R, 0.5, -3 * math.pi, -0.9, -0.9, tm.q_lo + margin]
        x_hi = np.r_[CIRCLE_R, CIRCLE_R, 1.3, 3 * math.pi, 0.9, 0.9, tm.q_hi - margin]
        for k in range(N + 1):
            lb[self.ix(k)], ub[self.ix(k)] = x_lo, x_hi
        frac = np.array([next((f for key, f in s["torque_fractions"] if key in name), s["torque_fraction"])
                         for name in tm.names])
        self.tau_frac = frac
        f_lo = np.tile([-2.0, -2.0, 0.0], NCORNER)
        f_hi = np.tile([2.0, 2.0, 3.0], NCORNER)
        cap = np.minimum(tm.caps / tm.shot_weight, 20.0)
        lam_lo = np.zeros(self.nw)
        lam_lo[tm.palm] = s["min_palm_force_n"] / tm.shot_weight
        for k in range(N):
            lb[self.itau(k)], ub[self.itau(k)] = -frac, frac
            lb[self.iforce(k)], ub[self.iforce(k)] = f_lo, f_hi
        for k in range(self.r):
            lb[self.ilam(k)], ub[self.ilam(k)] = (lam_lo if k < self.r - 1 else 0.0), cap
        it, i_f, il = self.ihold()
        lb[it], ub[it] = -frac, frac
        lb[i_f], ub[i_f] = f_lo, f_hi
        lb[il], ub[il] = lam_lo, cap
        it, i_f = self.isettle()
        lb[it], ub[it] = -frac, frac
        lb[i_f], ub[i_f] = f_lo, f_hi
        for seg, name in enumerate(("turn", "strike", "follow")):
            lo, hi = s["dt_bounds_ms"][name]
            lb[self.idt(seg)], ub[self.idt(seg)] = 1e-3 * lo / DT_SCALE, 1e-3 * hi / DT_SCALE
        self.lb, self.ub = lb, ub

    # ------------------------------------------------------------------- constraint rows
    def _structure(self):
        """Every constraint block: its rows, bounds, local columns and sparsity pattern."""
        tm, N, r = self.tm, self.N, self.r
        self.blocks = []
        self.cl, self.cu, rows, cols = [], [], [], []

        def add(kind, k, lo, hi, local_cols, pattern):
            """pattern: list of (row, local column position) pairs."""
            start = len(self.cl)
            self.cl.extend(lo)
            self.cu.extend(hi)
            local_cols = np.asarray(local_cols, dtype=int)
            pr = np.array([p[0] for p in pattern], dtype=int)
            pc = np.array([p[1] for p in pattern], dtype=int)
            rows.append(start + pr)
            cols.append(local_cols[pc])
            self.blocks.append({"kind": kind, "k": k, "start": start, "size": len(lo),
                                "cols": local_cols, "pr": pr, "pc": pc})

        for k in range(N):
            carry = k < r
            lc, pos = self._dyn_columns(k)
            pattern = []
            nrow = NX + (3 if carry else 0)
            for row in range(nrow):
                xs = tm.row_x[row] if row < NX else tm.hand_x
                for name in ("xp", "x", "xn"):
                    if name in pos:
                        pattern += [(row, pos[name] + i) for i in xs]
                pattern += [(row, p) for p in pos["dt"]]
                if row < NX:
                    if row >= 6:
                        pattern.append((row, pos["tau"] + row - 6))
                    for c in range(NCORNER):
                        if tm.row_corner[row, c]:
                            pattern += [(row, pos["f"] + 3 * c + i) for i in range(3)]
                    if carry and tm.row_hand[row]:
                        pattern += [(row, pos["lam"] + i) for i in range(self.nw)]
                else:
                    pattern += [(row, pos["lam"] + i) for i in range(self.nw)]
            add("dyn", k, np.zeros(nrow), np.zeros(nrow), lc, pattern)
        for k in range(1, N + 1):
            lc, pos = self._vel_columns(k)
            pattern = []
            for j in range(BODY):
                for name in ("xp", "x", "xn"):
                    if name in pos:
                        pattern.append((j, pos[name] + 6 + j))
                pattern += [(j, p) for p in pos["dt"]]
            add("vel", k, -np.ones(BODY), np.ones(BODY), lc, pattern)
        for k in range(N + 1):
            lc, pos, rows_spec = self._feet_columns(k)
            lo, hi, pattern = [], [], []
            for row, (kind, c) in enumerate(rows_spec):
                xs = tm.corner_x[c] if c is not None and kind != "margin" else []
                if kind == "z":
                    lo.append(0.0), hi.append(np.inf)
                    pattern += [(row, pos["x"] + tm.feet_x.index(i)) for i in xs]
                elif kind == "circle":
                    lo.append(-np.inf), hi.append(0.0)
                    pattern += [(row, pos["x"] + tm.feet_x.index(i)) for i in xs]
                elif kind == "friction":
                    lo.append(-np.inf), hi.append(0.0)
                    pattern += [(row, pos["f"] + 3 * c + i) for i in range(3)]
                elif kind == "comp":
                    lo.append(-np.inf), hi.append(0.0)
                    pattern += [(row, pos["x"] + tm.feet_x.index(i)) for i in xs] + [(row, pos["f"] + 3 * c + 2)]
                elif kind == "slip":
                    lo.append(-np.inf), hi.append(0.0)
                    pattern += [(row, pos["xp"] + tm.feet_x.index(i)) for i in xs]
                    pattern += [(row, pos["x"] + tm.feet_x.index(i)) for i in xs]
                    pattern.append((row, pos["fp"] + 3 * c + 2))
                    if "f" in pos:
                        pattern.append((row, pos["f"] + 3 * c + 2))
                elif kind == "support":
                    lo.append(self.s["support_fraction"][0]), hi.append(self.s["support_fraction"][1])
                    pattern += [(row, pos["f"] + 3 * cc + 2) for cc in range(NCORNER)]
                elif kind == "margin":
                    lo.append(0.0), hi.append(np.inf)
                    pattern += [(row, pos["f"] + 3 * cc + 2) for cc in range(NCORNER)
                                if self.motion_margin_coef[c, cc] != 0.0]
            add("feet", k, lo, hi, lc, pattern)
        for k in range(N + 1):
            groups = [i for i, g in enumerate(tm.groups) if g[0] != "shot-body" or k < r]
            pattern = [(row, i) for row in range(len(groups)) for i in range(NX)]
            add("clear", k, tm.group_margin[groups], np.full(len(groups), np.inf), self.ix(k), pattern)
        put_lo = [tm.start_height_above_neck - self.s["neck_drop_tolerance_m"], -self.s["behind_shoulders_tolerance_m"]]
        for k in range(r):
            add("put", k, put_lo, [np.inf, np.inf], self.ix(k)[tm.hand_x],
                [(row, i) for row in range(2) for i in range(len(tm.hand_x))])
        it, i_f, il = self.ihold()
        lc = np.r_[self.ix(0), it, i_f, il]
        pattern = []
        for row in range(NX + 3):
            xs = tm.row_x[row] if row < NX else tm.hand_x
            pattern += [(row, i) for i in xs]
            if row < NX:
                if row >= 6:
                    pattern.append((row, NX + row - 6))
                for c in range(NCORNER):
                    if tm.row_corner[row, c]:
                        pattern += [(row, NX + BODY + 3 * c + i) for i in range(3)]
                if tm.row_hand[row]:
                    pattern += [(row, NX + BODY + 3 * NCORNER + i) for i in range(self.nw)]
            else:
                pattern += [(row, NX + BODY + 3 * NCORNER + i) for i in range(self.nw)]
        for c in range(NCORNER):
            pattern += [(NX + 3 + c, NX + BODY + 3 * c + i) for i in range(3)]                 # friction
            pattern += [(NX + 3 + NCORNER + c, i) for i in tm.corner_x[c]]                       # complementarity
            pattern.append((NX + 3 + NCORNER + c, NX + BODY + 3 * c + 2))
        nm = len(self.margin_coef)
        for row in range(nm):                                                                   # balance margin
            pattern += [(NX + 3 + 2 * NCORNER + row, NX + BODY + 3 * c + 2) for c in range(NCORNER)
                        if self.margin_coef[row, c] != 0.0]
        add("hold", 0, np.r_[np.zeros(NX + 3), np.full(2 * NCORNER, -np.inf), np.zeros(nm)],
            np.r_[np.zeros(NX + 3 + 2 * NCORNER), np.full(nm, np.inf)], lc, pattern)
        it, i_f = self.isettle()
        lc = np.r_[self.ix(N), it, i_f]
        pattern = []
        for row in range(NX):
            pattern += [(row, i) for i in tm.row_x[row]]
            if row >= 6:
                pattern.append((row, NX + row - 6))
            for c in range(NCORNER):
                if tm.row_corner[row, c]:
                    pattern += [(row, NX + BODY + 3 * c + i) for i in range(3)]
        for c in range(NCORNER):
            pattern += [(NX + c, NX + BODY + 3 * c + i) for i in range(3)]                          # friction
            pattern += [(NX + NCORNER + c, i) for i in tm.corner_x[c]] + [(NX + NCORNER + c, NX + BODY + 3 * c + 2)]
        for row in range(nm):
            pattern += [(NX + 2 * NCORNER + row, NX + BODY + 3 * c + 2) for c in range(NCORNER)
                        if self.margin_coef[row, c] != 0.0]
        add("settle", N, np.r_[np.zeros(NX), np.full(2 * NCORNER, -np.inf), np.zeros(nm)],
            np.r_[np.zeros(NX + 2 * NCORNER), np.full(nm, np.inf)], lc, pattern)
        lc = self._release_columns()
        nrow = 2 + self.n_sep * self.nw
        add("release", r, np.r_[-np.inf, -np.inf, np.zeros(nrow - 2)], np.r_[0.0, 0.0, np.full(nrow - 2, np.inf)],
            lc, [(row, i) for row in range(nrow) for i in range(len(lc))])
        lc = np.r_[self.ix(N - 1), self.ix(N), self.idt(2)]
        add("final", N, [-np.inf], [self.s["final_com_speed_m_s"] ** 2], lc, [(0, i) for i in range(len(lc))])
        self.cl, self.cu = np.array(self.cl, dtype=float), np.array(self.cu, dtype=float)
        self.m_rows = len(self.cl)
        self.jac_rows, self.jac_cols = np.concatenate(rows), np.concatenate(cols)

    def _dyn_columns(self, k):
        cols, pos = [], {}
        for name, kk in (("xp", k - 1), ("x", k), ("xn", k + 1)):
            if 0 <= kk <= self.N and not (name == "xp" and k == 0):
                pos[name] = len(cols)
                cols.extend(self.ix(kk))
        dts = sorted({self.idt(self.seg[i]) for i in (k - 1, k) if 0 <= i < self.N})
        pos["dt"] = list(range(len(cols), len(cols) + len(dts)))
        cols.extend(dts)
        pos["tau"] = len(cols)
        cols.extend(self.itau(k))
        pos["f"] = len(cols)
        cols.extend(self.iforce(k))
        if k < self.r:
            pos["lam"] = len(cols)
            cols.extend(self.ilam(k))
        pos["dt_ids"] = dts
        return cols, pos

    def _vel_columns(self, k):
        cols, pos = [], {}
        for name, kk in (("xp", k - 1), ("x", k), ("xn", k + 1)):
            if 0 <= kk <= self.N:
                pos[name] = len(cols)
                cols.extend(self.ix(kk))
        dts = sorted({self.idt(self.seg[i]) for i in (k - 1, k) if 0 <= i < self.N})
        pos["dt"] = list(range(len(cols), len(cols) + len(dts)))
        pos["dt_ids"] = dts
        cols.extend(dts)
        return cols, pos

    def _feet_columns(self, k):
        tm = self.tm
        cols, pos, spec = [], {}, []
        pos["x"] = len(cols)
        cols.extend(self.ix(k)[tm.feet_x])
        if k >= 1:
            pos["xp"] = len(cols)
            cols.extend(self.ix(k - 1)[tm.feet_x])
            pos["fp"] = len(cols)
            cols.extend(self.iforce(k - 1))
        if k < self.N:
            pos["f"] = len(cols)
            cols.extend(self.iforce(k))
        spec += [("z", c) for c in range(NCORNER)] + [("circle", c) for c in range(NCORNER)]
        if k < self.N:
            spec += [("friction", c) for c in range(NCORNER)] + [("comp", c) for c in range(NCORNER)]
            spec.append(("support", None))
            spec += [("margin", i) for i in range(6)]
        if k >= 1:
            spec += [("slip", c) for c in range(NCORNER)]
        return cols, pos, spec

    def _release_columns(self):
        """Release state (the last three carried knots, the strike step) first, then the
        follow step and the knots whose hand must clear the flying shot."""
        r = self.r
        cols = list(self.ix(r - 2)) + list(self.ix(r - 1)) + list(self.ix(r)) + [self.idt(1), self.idt(2)]
        for k in range(r + 1, r + self.n_sep + 1):
            cols.extend(self.ix(k))
        return np.array(cols)

    def set_round(self, rnd):
        """Apply one continuation round: keyframe pull strength and contact tolerances."""
        self.round = rnd
        self.prior_scale = rnd["keyframe_scale"]
        cu = self.cu
        for b in self.blocks:
            if b["kind"] == "feet":
                _, _, spec = self._feet_columns(b["k"])
                for row, (kind, _) in enumerate(spec):
                    if kind == "comp":
                        cu[b["start"] + row] = rnd["complementarity"]
                    elif kind == "slip":
                        cu[b["start"] + row] = rnd["slip"]
            elif b["kind"] == "hold":
                cu[b["start"] + NX + 3 + NCORNER:b["start"] + NX + 3 + 2 * NCORNER] = rnd["complementarity"]
            elif b["kind"] == "settle":
                cu[b["start"] + NX + NCORNER:b["start"] + NX + 2 * NCORNER] = rnd["complementarity"]

    # -------------------------------------------------------------------- knot dynamics
    def _rates(self, qp, q, qn, dtl, dtr):
        """(v, a) at a knot from its neighbours' qpos by central differences; qp None means the
        start, at rest (the mirrored ghost knot gives v = 0)."""
        tm = self.tm
        mujoco.mj_differentiatePos(tm.m, tm._diff, 1.0, q, qn)
        plus = tm._diff[tm.dofs].copy()
        if qp is None:
            return np.zeros(NX), 2.0 * plus / dtr ** 2
        mujoco.mj_differentiatePos(tm.m, tm._diff, 1.0, qp, q)
        minus = tm._diff[tm.dofs].copy()
        s = dtl + dtr
        return (dtl / dtr * plus + dtr / dtl * minus) / s, 2.0 * (plus / dtr - minus / dtl) / s

    def _motion(self, xp, x, xn, dtl, dtr):
        """qpos at the knot and its (v, a)."""
        tm = self.tm
        q = tm.qpos(x)
        v, a = self._rates(None if xp is None else tm.qpos(xp), q, tm.qpos(xn), dtl, dtr)
        return q, v, a

    @staticmethod
    def _accel(pp, p, pn, dtl, dtr):
        if pp is None:
            return 2.0 * (pn - p) / dtr ** 2
        return 2.0 * ((pn - p) / dtr - (p - pp) / dtl) / (dtl + dtr)

    def _inverse(self, q, v, a, skip_position=False):
        tm, d = self.tm, self.tm.d
        if not skip_position:
            d.qpos[:] = q
        d.qvel[:] = 0.0
        d.qvel[tm.dofs] = v
        d.qacc[:] = 0.0
        d.qacc[tm.dofs] = a
        if skip_position:
            mujoco.mj_inverseSkip(tm.m, d, mujoco.mjtStage.mjSTAGE_POS, 1)
        else:
            mujoco.mj_inverse(tm.m, d)
        return d.qfrc_inverse[tm.dofs].copy()

    def _contact_terms(self, f, lam, corner_jacobians=False):
        """At the knot in tm.d: generalized force of the floor and hand pushes, and their parts.

        Each foot's four corner forces act as one wrench at the foot body (force sum, moment
        sum r x f): J_c^T f = Jp^T f + Jr^T (r x f) with r the corner's offset. The corner
        Jacobians J_c = Jp - [r]x Jr themselves are only built when asked for."""
        tm, d = self.tm, self.tm.d
        forces = f * tm.weight
        pts = tm.corners(d)
        term = np.zeros(NX)
        parts = {}
        jc = np.zeros((NCORNER, 3, NX)) if corner_jacobians else None
        for half, body in ((slice(0, PER_FOOT), tm.corner_body[0]), (slice(PER_FOOT, NCORNER), tm.corner_body[PER_FOOT])):
            jp, jr = tm.body_jacobians(d, body)
            r, fh = pts[half] - d.xpos[body], forces[half]
            moment = np.array([r[:, 1] @ fh[:, 2] - r[:, 2] @ fh[:, 1], r[:, 2] @ fh[:, 0] - r[:, 0] @ fh[:, 2],
                               r[:, 0] @ fh[:, 1] - r[:, 1] @ fh[:, 0]])
            term -= jp.T @ fh.sum(axis=0) + jr.T @ moment
            if corner_jacobians:
                for c, (x, y, z) in zip(range(half.start, half.stop), r):
                    jc[c] = jp - np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]) @ jr
        parts["jc"] = jc
        if lam is not None:
            rot = d.xmat[tm.wrist].reshape(3, 3).copy()
            ps = tm.shot_point(d)
            js = tm.point_jacobian(d, ps, tm.wrist)
            push = rot @ (tm.normals.T @ (lam * tm.shot_weight))
            term += js.T @ push
            parts.update(js=js, rot=rot, ps=ps, push=push)
        return term, parts

    def _shot_residual(self, push, pp, ps, pn, dtl, dtr):
        tm = self.tm
        acc = self._accel(pp, ps, pn, dtl, dtr)
        return (tm.shot_mass * (acc - tm.gravity) - push) / tm.shot_weight

    def _scale_dyn(self, res, tau):
        tm = self.tm
        out = res.copy()
        out[6:] -= tau * tm.tau_max
        out[:6] /= tm.weight
        out[6:] /= tm.tau_max
        return out

    def _dyn_block(self, z, X, T, F, L, dt, k, want_jac):
        """Equations of motion (and, while carried, the shot's) at knot k. Finite differences:
        a neighbour's pose or a time step only changes (v, a), so those columns keep the knot's
        position stage (mj_inverseSkip) and its contact terms; the knot's own pose recomputes all."""
        tm, carry = self.tm, k < self.r
        xp = X[k - 1] if k > 0 else None
        x, xn = X[k], X[k + 1]
        dtl, dtr, _, _ = self.knot_dt(k, dt)
        lam = L[k] if carry else None
        qp, q, qn = (None if xp is None else tm.qpos(xp)), tm.qpos(x), tm.qpos(xn)
        v, a = self._rates(qp, q, qn, dtl, dtr)
        base = self._inverse(q, v, a)
        term, parts = self._contact_terms(F[k], lam, corner_jacobians=want_jac)
        values = self._scale_dyn(base + term, T[k])
        if carry:
            pn = tm.shot_point(tm.fk(xn))
            pp = None if xp is None else tm.shot_point(tm.fk(xp))
            values = np.r_[values, self._shot_residual(parts["push"], pp, parts["ps"], pn, dtl, dtr)]
        if not want_jac:
            return values, None
        b = next(bb for bb in self.blocks if bb["kind"] == "dyn" and bb["k"] == k)
        _, pos = self._dyn_columns(k)
        jac = np.zeros((len(values), len(b["cols"])))
        h = FD_STEP

        def rates_column(qp_, qn_, pp_, pn_, dtl_, dtr_):
            v_, a_ = self._rates(qp_, q, qn_, dtl_, dtr_)
            out = self._scale_dyn(self._inverse(q, v_, a_, skip_position=True) + term, T[k])
            if carry:
                out = np.r_[out, self._shot_residual(parts["push"], pp_, parts["ps"], pn_, dtl_, dtr_)]
            return (out - values) / h

        if "xp" in pos:
            for i in range(NX):
                x_ = xp.copy()
                x_[i] += h
                pp_ = tm.shot_point(tm.fk(x_)) if carry else None
                jac[:, pos["xp"] + i] = rates_column(tm.qpos(x_), qn, pp_, pn if carry else None, dtl, dtr)
        for i in range(NX):
            x_ = xn.copy()
            x_[i] += h
            pn_ = tm.shot_point(tm.fk(x_)) if carry else None
            jac[:, pos["xn"] + i] = rates_column(qp, tm.qpos(x_), pp if carry else None, pn_, dtl, dtr)
        for p, dt_id in zip(pos["dt"], pos["dt_ids"]):
            dt2 = dt.copy()
            dt2[dt_id - self.off["dt"]] += h * DT_SCALE
            dtl2, dtr2, _, _ = self.knot_dt(k, dt2)
            jac[:, p] = rates_column(qp, qn, pp if carry else None, pn if carry else None, dtl2, dtr2)
        for i in range(NX):
            x_ = x.copy()
            x_[i] += h
            q_ = tm.qpos(x_)
            v_, a_ = self._rates(qp, q_, qn, dtl, dtr)
            res = self._inverse(q_, v_, a_)
            t_, p_ = self._contact_terms(F[k], lam)
            out = self._scale_dyn(res + t_, T[k])
            if carry:
                out = np.r_[out, self._shot_residual(p_["push"], pp, p_["ps"], pn, dtl, dtr)]
            jac[:, pos["x"] + i] = (out - values) / h
        # exact columns
        self._inverse(q, v, a)                               # restore tm.d to the knot
        jac[6:NX, pos["tau"]:pos["tau"] + BODY] = -np.eye(BODY)
        jc = parts["jc"]
        scale = np.r_[np.full(6, 1.0 / tm.weight), 1.0 / tm.tau_max]
        for c in range(NCORNER):
            jac[:NX, pos["f"] + 3 * c:pos["f"] + 3 * c + 3] = -(jc[c].T * tm.weight) * scale[:, None]
        if carry:
            dirs = parts["rot"] @ tm.normals.T * tm.shot_weight         # (3, nw) newtons per unit lam
            jac[:NX, pos["lam"]:pos["lam"] + self.nw] = (parts["js"].T @ dirs) * scale[:, None]
            jac[NX:, pos["lam"]:pos["lam"] + self.nw] = -dirs / tm.shot_weight
        return values, jac

    def _static_block(self, kind, x, tau, f, lam, kt, want_jac):
        """A pose held still (v = a = 0): the start stance with the shot in the hand (kind "hold",
        lam given) or the stance the follow-through ends in (kind "settle", lam None). Rows:
        equations of motion (33), the shot's balance (3, hold only), friction (8), complementarity (8)."""
        tm = self.tm
        shot_rows = 3 if lam is not None else 0

        def values_at(x_, corner_jacobians=False):
            base = self._inverse(tm.qpos(x_), np.zeros(NX), np.zeros(NX))
            term, parts = self._contact_terms(f, lam, corner_jacobians)
            out = self._scale_dyn(base + term, tau)
            if lam is not None:
                out = np.r_[out, (tm.shot_mass * (-tm.gravity) - parts["push"]) / tm.shot_weight]
            return out, parts

        main, parts = values_at(x, want_jac)
        fz = f[:, 2]
        corner_z = kt["P"][:, 2]
        mu = self.s["stance_friction"]
        values = np.r_[main, f[:, 0] ** 2 + f[:, 1] ** 2 - (mu * fz) ** 2, fz * corner_z,
                       self.margin_coef @ fz]
        if not want_jac:
            return values, None
        b = next(bb for bb in self.blocks if bb["kind"] == kind)
        jac = np.zeros((len(values), len(b["cols"])))
        for i in range(NX):
            x_ = x.copy()
            x_[i] += FD_STEP
            jac[:NX + shot_rows, i] = (values_at(x_)[0] - main) / FD_STEP
        values_at(x)                # restore tm.d to the pose
        scale = np.r_[np.full(6, 1.0 / tm.weight), 1.0 / tm.tau_max]
        jac[6:NX, NX:NX + BODY] = -np.eye(BODY)
        fo = NX + BODY
        for c in range(NCORNER):
            jac[:NX, fo + 3 * c:fo + 3 * c + 3] = -(parts["jc"][c].T * tm.weight) * scale[:, None]
        if lam is not None:
            lo = fo + 3 * NCORNER
            dirs = parts["rot"] @ tm.normals.T * tm.shot_weight
            jac[:NX, lo:lo + self.nw] = (parts["js"].T @ dirs) * scale[:, None]
            jac[NX:NX + 3, lo:lo + self.nw] = -dirs / tm.shot_weight
        for c in range(NCORNER):
            row = NX + shot_rows + c
            jac[row, fo + 3 * c:fo + 3 * c + 3] = [2 * f[c, 0], 2 * f[c, 1], -2 * mu ** 2 * fz[c]]
            row = NX + shot_rows + NCORNER + c
            jac[row, fo + 3 * c + 2] = corner_z[c]
            jac[row, tm.feet_x] = fz[c] * kt["JP"][c, 2, tm.feet_x]
        first = NX + shot_rows + 2 * NCORNER
        for row, coef in enumerate(self.margin_coef):
            jac[first + row, fo + 2:fo + 3 * NCORNER:3] = coef
        return values, jac

    # ------------------------------------------------------------------ feet & clearances
    def _kinematic_terms(self, X, want_jac):
        """Per knot: sole corners P (8, 3), the put measures, the clearances, and if wanted their
        derivatives with respect to the knot's 33 pose coordinates, from one kinematics pass per
        coordinate (a clearance moves with its witness points, so no distance query repeats)."""
        tm = self.tm
        terms = []
        for k in range(self.N + 1):
            d = tm.fk(X[k])
            entry = {"P": tm.corners(d), "put": np.array(tm.put_measures(d))}
            entry["clear"], witness = tm.clearances(d, k < self.r)
            if want_jac:
                JP, Jput = np.zeros((NCORNER, 3, NX)), np.zeros((2, NX))
                Jclear = np.zeros((len(tm.groups), NX))
                for i in range(NX):
                    x_ = X[k].copy()
                    x_[i] += FD_STEP
                    d2 = tm.fk(x_)
                    JP[:, :, i] = (tm.corners(d2) - entry["P"]) / FD_STEP
                    Jput[:, i] = (np.array(tm.put_measures(d2)) - entry["put"]) / FD_STEP
                    for g, w in enumerate(witness):
                        if w is not None:
                            n, ba, la, pa, bb, lb, pb = w
                            pa2 = d2.xpos[ba] + d2.xmat[ba].reshape(3, 3) @ la
                            pb2 = d2.xpos[bb] + d2.xmat[bb].reshape(3, 3) @ lb
                            Jclear[g, i] = n @ ((pb2 - pb) - (pa2 - pa)) / FD_STEP
                entry.update(JP=JP, Jput=Jput, Jclear=Jclear)
            terms.append(entry)
        return terms

    def _feet_block(self, k, KT, F, want_jac):
        tm = self.tm
        cols, pos, spec = self._feet_columns(k)
        values = np.zeros(len(spec))
        jac = np.zeros((len(spec), len(cols))) if want_jac else None
        nfx = len(tm.feet_x)
        P = [KT[k - 1]["P"] if k > 0 else None, KT[k]["P"]]
        if want_jac:
            J = [KT[k - 1]["JP"][:, :, tm.feet_x] if k > 0 else None, KT[k]["JP"][:, :, tm.feet_x]]
        for row, (kind, c) in enumerate(spec):
            if kind == "support":
                values[row] = float(F[k][:, 2].sum())
                if want_jac:
                    jac[row, pos["f"] + 2:pos["f"] + 3 * NCORNER:3] = 1.0
                continue
            if kind == "margin":
                values[row] = float(self.motion_margin_coef[c] @ F[k][:, 2])
                if want_jac:
                    jac[row, pos["f"] + 2:pos["f"] + 3 * NCORNER:3] = self.motion_margin_coef[c]
                continue
            p = P[1][c]
            if kind == "z":
                values[row] = p[2]
                if want_jac:
                    jac[row, pos["x"]:pos["x"] + nfx] = J[1][c, 2]
            elif kind == "circle":
                values[row] = p[0] ** 2 + p[1] ** 2 - self.limit_r2
                if want_jac:
                    jac[row, pos["x"]:pos["x"] + nfx] = 2 * p[0] * J[1][c, 0] + 2 * p[1] * J[1][c, 1]
            elif kind == "friction":
                f = F[k][c]
                values[row] = f[0] ** 2 + f[1] ** 2 - (self.mu * f[2]) ** 2
                if want_jac:
                    jac[row, pos["f"] + 3 * c:pos["f"] + 3 * c + 3] = [2 * f[0], 2 * f[1], -2 * self.mu ** 2 * f[2]]
            elif kind == "comp":
                fz = F[k][c, 2]
                values[row] = fz * p[2]
                if want_jac:
                    jac[row, pos["x"]:pos["x"] + nfx] = fz * J[1][c, 2]
                    jac[row, pos["f"] + 3 * c + 2] = p[2]
            elif kind == "slip":
                fz = F[k - 1][c, 2] + (F[k][c, 2] if k < self.N else 0.0)
                step = P[1][c, :2] - P[0][c, :2]
                s2 = float(step @ step)
                values[row] = fz * s2
                if want_jac:
                    jac[row, pos["x"]:pos["x"] + nfx] = fz * 2 * (step @ J[1][c, :2])
                    jac[row, pos["xp"]:pos["xp"] + nfx] = -fz * 2 * (step @ J[0][c, :2])
                    jac[row, pos["fp"] + 3 * c + 2] = s2
                    if k < self.N:
                        jac[row, pos["f"] + 3 * c + 2] = s2
        return values, jac

    def _clear_block(self, KT, k, want_jac):
        groups = [i for i, g in enumerate(self.tm.groups) if g[0] != "shot-body" or k < self.r]
        return KT[k]["clear"][groups], (KT[k]["Jclear"][groups] if want_jac else None)

    def _put_block(self, KT, k, want_jac):
        return KT[k]["put"], (KT[k]["Jput"][:, self.tm.hand_x] if want_jac else None)

    # ------------------------------------------------------------------- release & flight
    def release(self, X, dt):
        """Shot position and velocity at release, flight time, landing point, distance past the rim.

        The velocity is a second-order backward difference over the last three carried knots:
        it uses only where the hand actually carried the shot, never the hand after release.
        """
        tm, r = self.tm, self.r
        p = [tm.shot_point(tm.fk(X[k])) for k in (r - 2, r - 1, r)]
        vel = (3.0 * p[2] - 4.0 * p[1] + p[0]) / (2.0 * dt[1])
        height = p[2][2] - tm.shot_radius
        flight = (vel[2] + math.sqrt(max(vel[2] ** 2 + 2 * tm.g * height, 1e-12))) / tm.g
        land = p[2][:2] + vel[:2] * flight
        return {"pos": p[2], "vel": vel, "flight_s": flight, "land": land,
                "distance": float(np.linalg.norm(land) - CIRCLE_R)}

    def _release_values(self, X, dt):
        tm, r = self.tm, self.r
        rel = self.release(X, dt)
        land = rel["land"]
        out = [land[1] - self.tan_sector * land[0], -land[1] - self.tan_sector * land[0]]
        for j in range(1, self.n_sep + 1):
            d = tm.fk(X[r + j])
            t = j * dt[2]
            ball = rel["pos"] + rel["vel"] * t + 0.5 * tm.gravity * t ** 2
            rel_wrist = d.xmat[tm.wrist].reshape(3, 3).T @ (ball - tm.shot_point(d))
            out.extend(tm.normals @ rel_wrist)
        return np.array(out)

    def _release_block(self, z, want_jac):
        b = next(bb for bb in self.blocks if bb["kind"] == "release")
        values = self._release_values(*self._x_dt(z))
        if not want_jac:
            return values, None
        jac = np.zeros((len(values), len(b["cols"])))
        for col, i in enumerate(b["cols"]):
            z2 = z.copy()
            z2[i] += FD_STEP
            jac[:, col] = (self._release_values(*self._x_dt(z2)) - values) / FD_STEP
        return values, jac

    def _x_dt(self, z):
        X, _, _, _, _, dt = self.unpack(z)
        return X, dt

    def _final_values(self, X, dt):
        tm = self.tm
        c1 = tm.fk(X[self.N], com=True).subtree_com[tm.pelvis].copy()
        c0 = tm.fk(X[self.N - 1], com=True).subtree_com[tm.pelvis].copy()
        v = (c1[:2] - c0[:2]) / dt[2]
        return np.array([float(v @ v)])

    def _final_block(self, z, want_jac):
        b = next(bb for bb in self.blocks if bb["kind"] == "final")
        values = self._final_values(*self._x_dt(z))
        if not want_jac:
            return values, None
        jac = np.zeros((1, len(b["cols"])))
        for col, i in enumerate(b["cols"]):          # central: |dc/dt|^2 curves like 1/dt^2
            zp, zm = z.copy(), z.copy()
            zp[i] += FD_STEP
            zm[i] -= FD_STEP
            jac[:, col] = (self._final_values(*self._x_dt(zp)) - self._final_values(*self._x_dt(zm))) / (2 * FD_STEP)
        return values, jac

    def _vel_block(self, X, dt, k, want_jac):
        tm = self.tm
        dtl, dtr, il, ir = self.knot_dt(k, dt)
        cols, pos = self._vel_columns(k)
        vmax = tm.v_max
        if k == self.N:
            minus = X[k, 6:] - X[k - 1, 6:]
            values = minus / dtl / vmax
            if not want_jac:
                return values, None
            jac = np.zeros((BODY, len(cols)))
            jac[:, pos["x"] + 6:pos["x"] + NX] = np.diag(1.0 / dtl / vmax)
            jac[:, pos["xp"] + 6:pos["xp"] + NX] = np.diag(-1.0 / dtl / vmax)
            jac[:, pos["dt"][0]] = -minus / dtl ** 2 / vmax * DT_SCALE
            return values, jac
        plus, minus = X[k + 1, 6:] - X[k, 6:], X[k, 6:] - X[k - 1, 6:]
        s = dtl + dtr
        v = (dtl / dtr * plus + dtr / dtl * minus) / s
        values = v / vmax
        if not want_jac:
            return values, None
        jac = np.zeros((BODY, len(cols)))
        cp, cm = (dtl / dtr) / s, (dtr / dtl) / s
        jac[:, pos["xn"] + 6:pos["xn"] + NX] = np.diag(cp / vmax)
        jac[:, pos["xp"] + 6:pos["xp"] + NX] = np.diag(-cm / vmax)
        jac[:, pos["x"] + 6:pos["x"] + NX] = np.diag((cm - cp) / vmax)
        d_dtl = ((plus / dtr - dtr * minus / dtl ** 2) / s - v / s) / vmax * DT_SCALE
        d_dtr = ((-dtl * plus / dtr ** 2 + minus / dtl) / s - v / s) / vmax * DT_SCALE
        for p, dt_id in zip(pos["dt"], pos["dt_ids"]):
            if dt_id == il:
                jac[:, p] += d_dtl
            if dt_id == ir:
                jac[:, p] += d_dtr
        return values, jac

    # ------------------------------------------------------------------ cyipopt interface
    def evaluate(self, z, want_jac):
        """All constraint values (in row order) and, if wanted, the Jacobian values (in structure order)."""
        X, T, F, L, hold, dt = self.unpack(z)
        KT = self._kinematic_terms(X, want_jac)
        g = np.zeros(self.m_rows)
        jv = [] if want_jac else None
        for b in self.blocks:
            kind, k = b["kind"], b["k"]
            if kind == "dyn":
                val, jac = self._dyn_block(z, X, T, F, L, dt, k, want_jac)
            elif kind == "vel":
                val, jac = self._vel_block(X, dt, k, want_jac)
            elif kind == "feet":
                val, jac = self._feet_block(k, KT, F, want_jac)
            elif kind == "clear":
                val, jac = self._clear_block(KT, k, want_jac)
            elif kind == "hold":
                val, jac = self._static_block("hold", X[0], *hold, KT[0], want_jac)
            elif kind == "settle":
                tau_s, f_s = self.settle(z)
                val, jac = self._static_block("settle", X[self.N], tau_s, f_s, None, KT[self.N], want_jac)
            elif kind == "release":
                val, jac = self._release_block(z, want_jac)
            elif kind == "put":
                val, jac = self._put_block(KT, k, want_jac)
            else:
                val, jac = self._final_block(z, want_jac)
            g[b["start"]:b["start"] + b["size"]] = val
            if want_jac:
                jv.append(jac[b["pr"], b["pc"]])
        return g, (np.concatenate(jv) if want_jac else None)

    def objective_terms(self, z):
        X, T, F, L, hold, dt = self.unpack(z)
        w = self.s["weights"]
        prior = sum(self.prior_scale * float(wv @ (X[k] - xh) ** 2)
                    for k, xh, wv in zip(self.keyframe_knots, self.keyframe_x, self.prior_w))
        effort = w["torque"] * float(np.mean(np.sum(T ** 2, axis=1)))
        rate = (w["torque_rate"] * float(np.sum((T[1:] - T[:-1]) ** 2))
                + w["force_rate"] * float(np.sum((F[1:] - F[:-1]) ** 2)))
        vN = (X[self.N, 6:] - X[self.N - 1, 6:]) / dt[2] / self.tm.v_max
        final = w["final_speed"] * float(vN @ vN)
        dist = self.release(X, dt)["distance"]
        return {"distance": dist, "prior": prior, "effort": effort, "rate": rate, "final": final,
                "total": -dist + prior + effort + rate + final}

    def objective(self, z):
        return self.objective_terms(z)["total"]

    def gradient(self, z):
        X, T, F, L, hold, dt = self.unpack(z)
        w = self.s["weights"]
        grad = np.zeros(self.n)
        for k, xh, wv in zip(self.keyframe_knots, self.keyframe_x, self.prior_w):
            grad[self.ix(k)] += 2 * self.prior_scale * wv * (X[k] - xh)
        it0 = self.off["tau"]
        gT = 2 * w["torque"] * T / self.N
        dT = T[1:] - T[:-1]
        gT[1:] += 2 * w["torque_rate"] * dT
        gT[:-1] -= 2 * w["torque_rate"] * dT
        grad[it0:it0 + self.N * BODY] += gT.ravel()
        dF = F[1:] - F[:-1]
        gF = np.zeros_like(F)
        gF[1:] += 2 * w["force_rate"] * dF
        gF[:-1] -= 2 * w["force_rate"] * dF
        grad[self.off["f"]:self.off["f"] + F.size] += gF.ravel()
        vN = (X[self.N, 6:] - X[self.N - 1, 6:]) / dt[2] / self.tm.v_max
        coef = 2 * w["final_speed"] * vN / dt[2] / self.tm.v_max
        grad[self.ix(self.N)[6:]] += coef
        grad[self.ix(self.N - 1)[6:]] -= coef
        grad[self.idt(2)] += -2 * w["final_speed"] * float(vN @ vN) / dt[2] * DT_SCALE
        base = self.release(X, dt)["distance"]
        for i in self._release_columns()[:3 * NX + 2]:
            z2 = z.copy()
            z2[i] += FD_STEP
            grad[i] -= (self.release(*self._x_dt(z2))["distance"] - base) / FD_STEP
        return grad

    def constraints(self, z):
        return self.evaluate(z, False)[0]

    def jacobian(self, z):
        return self.evaluate(z, True)[1]

    def jacobianstructure(self):
        return self.jac_rows, self.jac_cols

    def intermediate(self, alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm,
                     regularization_size, alpha_du, alpha_pr, ls_trials):
        self.iterations = iter_count
        self.log.append((iter_count, obj_value, inf_pr, inf_du))
        if iter_count % 10 == 0:
            print(f"    iter {iter_count:4d}  objective {obj_value:9.4f}  infeasibility {inf_pr:9.2e}  "
                  f"dual {inf_du:9.2e}", flush=True)
        return True

    def violations(self, z):
        """Largest violation in each constraint kind (0 when satisfied)."""
        g = self.constraints(z)
        out = {}
        for b in self.blocks:
            sl = slice(b["start"], b["start"] + b["size"])
            v = np.maximum(self.cl[sl] - g[sl], 0.0) + np.maximum(g[sl] - self.cu[sl], 0.0)
            name = b["kind"]
            if name == "dyn":
                out["dynamics"] = max(out.get("dynamics", 0.0), float(v[:NX].max()))
                if b["size"] > NX:
                    out["shot in hand"] = max(out.get("shot in hand", 0.0), float(v[NX:].max()))
            elif name == "feet":
                _, _, spec = self._feet_columns(b["k"])
                for row, (kind, _) in enumerate(spec):
                    out[f"feet {kind}"] = max(out.get(f"feet {kind}", 0.0), float(v[row]))
            else:
                out[name] = max(out.get(name, 0.0), float(v.max()) if len(v) else 0.0)
        return out


# ---------------------------------------------------------------------------- initial guess
def initial_guess(problem, durations=None):
    """The keyframe path (src.dynamics.KeyframePath: joints on a cubic spline, left foot flat and
    pivoting between its keyframe spots) on the knots, then coasting after release; forces from a
    least-squares fit of each knot's base wrench; torques from the joint rows."""
    tm, s = problem.tm, problem.s
    durations = durations or s["start_durations_s"]
    na, nb, nf, N, r = problem.na, problem.nb, problem.nf, problem.N, problem.r
    data = mujoco.MjData(tm.sim)
    kin = H1Kinematics(tm.sim, data)
    path = KeyframePath(tm.sim, data, kin, tm.keyframe_qpos)
    X = np.zeros((N + 1, NX))
    for k in range(r + 1):
        sk = k / na if k <= na else 1.0 + (k - na) / nb
        X[k] = tm.pose(path.qpos(sk))
    joints_r = path.joints(2.0)
    speed = path.joints(2.0, 1) / durations["strike"]
    foot = path.foot(2.0)
    margin = s["joint_margin_rad"] + 1e-3
    for j, k in enumerate(range(r + 1, N + 1), start=1):
        t = j * durations["follow"] / nf
        joints = np.clip(joints_r + speed * FOLLOW_DECAY_S * (1 - math.exp(-t / FOLLOW_DECAY_S)),
                         tm.q_lo + margin, tm.q_hi - margin)
        data.qpos[:] = path.template
        data.qpos[tm.qadr] = joints
        kin.ground_from_stance_foot("left", foot[:3], foot[3])
        X[k] = tm.pose(data.qpos)
    X[:, 3] = np.unwrap(X[:, 3])
    X[:, 6:] = np.clip(X[:, 6:], tm.q_lo + margin, tm.q_hi - margin)
    dt = np.array([durations["turn"] / na, durations["strike"] / nb, durations["follow"] / nf])
    z = np.zeros(problem.n)
    z[problem.off["x"]:problem.off["x"] + (N + 1) * NX] = X.ravel()
    z[problem.off["dt"]:problem.off["dt"] + 3] = dt / DT_SCALE
    X, T, F, L, hold, dt = problem.unpack(z)          # views into z
    P = [tm.corners(tm.fk(x)) for x in X]
    for k in list(range(N)) + ["hold", "settle"]:
        _fit_forces(problem, z, X, T, F, L, hold, dt, P, k)
    lb, ub = problem.lb, problem.ub
    return np.clip(z, np.where(np.isfinite(lb), lb, -1e19), np.where(np.isfinite(ub), ub, 1e19))


def guess_from_plan(problem, run_dir):
    """A start from an earlier solution with the same knots: its poses, timing, forces and
    torques; the start hold and the end stance are refitted. Clipped into the current bounds."""
    tm = problem.tm
    plan = np.load(Path(run_dir) / "plan.npz")
    if len(plan["t"]) != problem.N + 1 or int(plan["release_knot"]) != problem.r:
        raise ValueError(f"{run_dir}: a warm start needs the same knots as that solution")
    z = np.zeros(problem.n)
    X, T, F, L, hold, _ = problem.unpack(z)
    X[:] = np.array([tm.pose(q) for q in plan["qpos"]])
    X[:, 3] = np.unwrap(X[:, 3])
    T[:] = plan["tau"] / tm.tau_max
    old = plan["forces"] / tm.weight                       # older plans may have fewer points per foot
    per = min(old.shape[1] // 2, PER_FOOT)
    F[:] = 0.0
    F[:, :per] = old[:, :per]
    F[:, PER_FOOT:PER_FOOT + per] = old[:, old.shape[1] // 2:old.shape[1] // 2 + per]
    L[:] = plan["cradle_forces"] / tm.shot_weight
    steps = np.diff(plan["t"])
    for seg in range(3):
        z[problem.idt(seg)] = steps[problem.seg == seg].mean() / DT_SCALE
    X, T, F, L, hold, dt = problem.unpack(z)
    P = [tm.corners(tm.fk(x)) for x in X]
    for k in ("hold", "settle"):
        _fit_forces(problem, z, X, T, F, L, hold, dt, P, k)
    lb, ub = problem.lb, problem.ub
    return np.clip(z, np.where(np.isfinite(lb), lb, -1e19), np.where(np.isfinite(ub), ub, 1e19))


def _fit_forces(problem, z, X, T, F, L, hold, dt, P, k):
    """Least-squares cradle and floor forces for one knot (or the start hold, or the end
    stance), then the joint torques."""
    tm = problem.tm
    if k == "hold":
        x, xp, xn, dtl, dtr, carry, corners = X[0], None, None, None, None, True, P[0]
        tau, f, lam = hold
        q = tm.qpos(x)
        v = a = np.zeros(NX)
        acc = np.zeros(3)
    elif k == "settle":
        x, carry, corners = X[problem.N], False, P[problem.N]
        (tau, f), lam = problem.settle(z), None
        q = tm.qpos(x)
        v = a = np.zeros(NX)
    else:
        x, xp, xn = X[k], (X[k - 1] if k > 0 else None), X[k + 1]
        dtl, dtr, _, _ = problem.knot_dt(k, dt)
        carry, corners = k < problem.r, P[k]
        tau, f, lam = T[k], F[k], (L[k] if k < problem.r else None)
        q, v, a = problem._motion(xp, x, xn, dtl, dtr)
    base = problem._inverse(q, v, a)
    d = tm.d
    if carry:
        rot = d.xmat[tm.wrist].reshape(3, 3)
        ps = tm.shot_point(d)
        if k not in ("hold", "settle"):
            pn = tm.shot_point(tm.fk(xn))
            pp = pn if xp is None else tm.shot_point(tm.fk(xp))
            acc = (2.0 * (pn - ps) / dtr ** 2 if xp is None
                   else 2.0 * ((pn - ps) / dtr - (ps - pp) / dtl) / (dtl + dtr))
            problem._inverse(q, v, a)
        need = tm.shot_mass * (acc - tm.gravity) / tm.shot_weight
        dirs = rot @ tm.normals.T
        lo = np.zeros(problem.nw)
        lo[tm.palm] = problem.s["min_palm_force_n"] / tm.shot_weight
        hi = np.minimum(tm.caps / tm.shot_weight, 20.0)
        lam[:] = lsq_linear(dirs, need, bounds=(lo, hi)).x
    term, parts = problem._contact_terms(np.zeros((NCORNER, 3)), lam if carry else None, True)
    wrench = (base + term)[:6]
    near = corners[:, 2] < 0.02
    if near.any():
        jc = parts["jc"]
        cols = [c for c in range(NCORNER) if near[c]]
        A = np.column_stack([jc[c][:, :6].T[:, i] * tm.weight for c in cols for i in range(3)])
        lo = np.tile([-2.0, -2.0, 0.0], len(cols))
        hi = np.tile([2.0, 2.0, 3.0], len(cols))
        sol = lsq_linear(A, wrench, bounds=(lo, hi)).x
        f[:] = 0.0
        for j, c in enumerate(cols):
            f[c] = sol[3 * j:3 * j + 3]
    term, _ = problem._contact_terms(f, lam if carry else None)
    tau[:] = np.clip((base + term)[6:] / tm.tau_max, -problem.tau_frac, problem.tau_frac)


# ---------------------------------------------------------------------------------- solving
def solve(problem, z0, rounds=None, log_file=None, verbose=True):
    """Continuation over the settings' rounds; each round warm-starts IPOPT from the last."""
    import cyipopt
    rounds = rounds or problem.s["rounds"]
    z, mult, info = z0.copy(), None, None
    history = []
    for i, rnd in enumerate(rounds):
        problem.set_round(rnd)
        nlp = cyipopt.Problem(n=problem.n, m=problem.m_rows, problem_obj=problem,
                              lb=problem.lb, ub=problem.ub, cl=problem.cl, cu=problem.cu)
        for key, value in (("hessian_approximation", "limited-memory"), ("limited_memory_max_history", 12),
                           ("max_iter", int(rnd["max_iter"])), ("tol", float(rnd["tol"])),
                           ("acceptable_tol", 1e-3), ("acceptable_iter", 10), ("constr_viol_tol", 1e-4),
                           ("mu_strategy", "adaptive"), ("nlp_scaling_method", "gradient-based"),
                           ("print_level", 0), ("sb", "yes"), ("linear_solver", "mumps")):
            nlp.add_option(key, value)
        if log_file:
            nlp.add_option("output_file", f"{log_file}.round{i + 1}.txt")
            nlp.add_option("file_print_level", 5)
        if mult is not None:
            nlp.add_option("warm_start_init_point", "yes")
            nlp.add_option("warm_start_bound_push", 1e-6)
            nlp.add_option("warm_start_mult_bound_push", 1e-6)
            nlp.add_option("mu_init", 1e-4)
        if verbose:
            print(f"  round {i + 1}/{len(rounds)}: keyframe pull x{rnd['keyframe_scale']}, "
                  f"complementarity {rnd['complementarity']:.0e}, slip {rnd['slip']:.0e}", flush=True)
        start = time.time()
        if mult is None:
            z, info = nlp.solve(z)
        else:
            z, info = nlp.solve(z, lagrange=mult[0], zl=mult[1], zu=mult[2])
        mult = (info["mult_g"], info["mult_x_L"], info["mult_x_U"])
        terms = problem.objective_terms(z)
        history.append({"round": i + 1, "status": int(info["status"]),
                        "message": info["status_msg"].decode() if isinstance(info["status_msg"], bytes) else str(info["status_msg"]),
                        "iterations": problem.iterations, "seconds": round(time.time() - start, 1),
                        "distance_m": round(terms["distance"], 4), "objective": round(terms["total"], 5)})
        if verbose:
            print(f"  round {i + 1}: {history[-1]['message']}  distance {terms['distance']:.3f} m  "
                  f"({history[-1]['seconds']} s)", flush=True)
    return z, info, history


def summarize(problem, z):
    """Plain report of a solution: timing, release, landing, limits, feet and hand usage."""
    tm = problem.tm
    X, T, F, L, hold, dt = problem.unpack(z)
    rel = problem.release(X, dt)
    t = problem.times(dt)
    vel = rel["vel"]
    land = rel["land"]
    names = tm.names
    tau_frac = np.abs(T).max(axis=0)
    top = np.argsort(-tau_frac / problem.tau_frac)[:6]
    speeds = []
    for k in range(1, problem.N + 1):
        speeds.append(np.abs(problem._vel_block(X, dt, k, False)[0]))
    speed_frac = np.max(speeds, axis=0)
    load = F[:, :, 2] * tm.weight
    loaded = load > 20.0
    phases = []
    for k in range(problem.N):
        marks = "TTHHB"
        left = "".join(marks[c] if loaded[k, c] else "." for c in range(PER_FOOT))
        right = "".join(marks[c] if loaded[k, PER_FOOT + c] else "." for c in range(PER_FOOT))
        phases.append(f"{t[k]:.3f}s L[{left}] R[{right}]")
    return {
        "durations_s": {"turn": round(dt[0] * problem.na, 4), "strike": round(dt[1] * problem.nb, 4),
                        "follow": round(dt[2] * problem.nf, 4), "release_time_s": round(float(t[problem.r]), 4)},
        "release": {"pos_m": np.round(rel["pos"], 3).tolist(), "vel_m_s": np.round(vel, 3).tolist(),
                    "speed_m_s": round(float(np.linalg.norm(vel)), 3),
                    "elevation_deg": round(math.degrees(math.atan2(vel[2], np.linalg.norm(vel[:2]))), 1),
                    "azimuth_deg": round(math.degrees(math.atan2(vel[1], vel[0])), 1),
                    "flight_s": round(rel["flight_s"], 3)},
        "landing": {"xy_m": np.round(land, 3).tolist(),
                    "sector_angle_deg": round(math.degrees(math.atan2(land[1], land[0])), 2),
                    "distance_past_rim_m": round(rel["distance"], 3)},
        "busiest_motors": {names[j]: round(float(tau_frac[j] / problem.tau_frac[j]), 3) for j in top},
        "fastest_joints": {names[j]: round(float(speed_frac[j]), 3) for j in np.argsort(-speed_frac)[:6]},
        "palm_force_n": [round(float(v), 1) for v in L[:, tm.palm] * tm.shot_weight],
        "feet_loaded_corners": phases[::max(1, problem.N // 18)],
        "objective": {k: round(v, 5) for k, v in problem.objective_terms(z).items()},
        "violations": {k: float(f"{v:.3g}") for k, v in problem.violations(z).items()},
    }


def save_solution(problem, z, out_dir, extra=None):
    """Write plan.npz (everything needed to replay it) and summary.json."""
    tm = problem.tm
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X, T, F, L, hold, dt = problem.unpack(z)
    qpos = np.array([tm.qpos(x) for x in X])
    t = problem.times(dt)
    vel = np.zeros((problem.N + 1, NX))
    for k in range(1, problem.N):
        dtl, dtr, _, _ = problem.knot_dt(k, dt)
        vel[k] = problem._motion(X[k - 1], X[k], X[k + 1], dtl, dtr)[1]
    mujoco.mj_differentiatePos(tm.m, tm._diff, dt[2], qpos[-2], qpos[-1])
    vel[problem.N] = tm._diff[tm.dofs]
    np.savez(out_dir / "plan.npz", z=z, t=t, qpos=qpos, vel=vel, tau=T * tm.tau_max,
             forces=F * tm.weight, cradle_forces=L * tm.shot_weight, hold_tau=hold[0] * tm.tau_max,
             settle_tau=problem.settle(z)[0] * tm.tau_max,
             release_knot=problem.r, dofs=tm.dofs)
    summary = summarize(problem, z)
    if extra:
        summary.update(extra)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "settings.json").write_text(json.dumps({"settings": problem.s, "cradle": tm.cradle}, indent=2))
    return summary


# ------------------------------------------------------------------------- several starts
def _run_start(args):
    """One start, in its own process: build the problem, guess, solve, save."""
    index, durations, settings, cradle, keyframe_qpos, out_dir = args
    model = ThrowModel(cradle, settings, keyframe_qpos)
    problem = ThrowProblem(model, settings)
    z0 = guess_from_plan(problem, durations["warm"]) if "warm" in durations else initial_guess(problem, durations)
    run_dir = Path(out_dir) / f"start_{index:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[start {index}] {durations}: initial distance "
          f"{problem.objective_terms(z0)['distance']:.3f} m", flush=True)
    z, info, history = solve(problem, z0, log_file=str(run_dir / "ipopt"), verbose=True)
    summary = save_solution(problem, z, run_dir, {"start": index, "start_durations_s": durations,
                                                   "rounds": history})
    print(f"[start {index}] done: {summary['landing']['distance_past_rim_m']} m, "
          f"violations {summary['violations']}", flush=True)
    return index, summary


def optimize(out_dir, starts=None, settings=SETTINGS, workers=None):
    """Measure the cradle, then solve from several start timings in parallel; keep the best."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Measuring the shot cradle from the pilot hold...", flush=True)
    cradle = measure_cradle(strength_fraction=settings["finger_strength_fraction"])
    sim = mujoco.MjModel.from_xml_path(str(SCENE))
    keyframe_qpos = [q.tolist() for q in keyframe_poses(sim, KEYFRAME_FILES)]
    starts = starts or [settings["start_durations_s"]]
    jobs = [(i, s, settings, cradle, keyframe_qpos, str(out_dir)) for i, s in enumerate(starts)]
    workers = workers or min(len(jobs), max(1, (os.cpu_count() or 2) - 1))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"        # the workers multiply many small matrices: threads only add overhead
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run_start, jobs))
    def score(item):
        v = item[1]["violations"]
        ok = max(v.values()) < 1e-2
        return (ok, item[1]["landing"]["distance_past_rim_m"])
    best = max(results, key=score)
    (out_dir / "best.json").write_text(json.dumps({"best_start": best[0], "results": {
        i: {"distance_past_rim_m": s["landing"]["distance_past_rim_m"], "violations": s["violations"]}
        for i, s in results}}, indent=2))
    print(f"Best: start {best[0]}, {best[1]['landing']['distance_past_rim_m']} m past the rim", flush=True)
    return results


DEFAULT_STARTS = [       # segment durations the initial guesses are timed with (within dt_bounds_ms)
    {"turn": 0.6, "strike": 0.3, "follow": 0.4},
    {"turn": 0.45, "strike": 0.24, "follow": 0.36},
    {"turn": 0.75, "strike": 0.34, "follow": 0.44},
    {"turn": 0.55, "strike": 0.2, "follow": 0.4},
]


def main():
    parser = argparse.ArgumentParser(description="Whole-body trajectory optimization of the standing put.")
    parser.add_argument("--out", default=str(ROOT / "docs" / "runs" / "throw_optimization"), help="output folder")
    parser.add_argument("--starts", type=int, default=len(DEFAULT_STARTS), help="how many start timings to try")
    parser.add_argument("--workers", type=int, help="parallel processes (default: one per start, up to cores - 1)")
    parser.add_argument("--warm", metavar="RUN_DIR", action="append", default=[],
                        help="also start from an earlier solution (same knots); repeatable")
    parser.add_argument("--play", metavar="RUN_DIR", help="MuJoCo physics rollout of a solved plan, with pictures")
    parser.add_argument("--view", metavar="RUN_DIR", help="watch the physics rollout (use mjpython on macOS)")
    args = parser.parse_args()
    if args.play or args.view:
        from .throw_playback import play, view
        if args.play:
            play(args.play)
        else:
            view(args.view)
        return
    starts = DEFAULT_STARTS[:max(0, args.starts)] + [{"warm": str(Path(w).resolve())} for w in args.warm]
    optimize(args.out, starts or DEFAULT_STARTS[:1], SETTINGS, args.workers)


if __name__ == "__main__":
    main()
