"""
traj_opt.py
-----------
Whole-body trajectory optimization of the standing put. The H1-2 starts at rest in the start
stance, turns, strikes, releases the shot, follows through and comes to rest, and the shot lands
as far past the rim as possible, inside the sector.

The robot is MuJoCo's own model with contacts switched off in the equations of motion: floor and
hand forces are decision variables instead, so the solver chooses them. Time has three segments
with free time steps, "turn" (start stance to the turned keyframe), "strike" (to release) and
"follow" (after release); knots k = 0..N, release at knot r. The shot rides in the hand's cradle
for k < r and flies ballistically from k = r. Keyframes (pose files) pull the plan toward human
poses at the segment ends: start, end_of_turn, release and end (k = 0, N_1, r, N), the start one
always, the others as the config lists them.

  variables   x_k    = [pelvis x, y, z, yaw, pitch, roll, 27 body joint angles]   (k = 0..N)
              tau_k  = 27 joint torques                                          (k < N)
              f_kc   = floor force at sole point c (feet.points, 7 per foot)      (k < N)
              lam_ki = push of cradle wall i on the shot (palm, thumb, fingers)   (k < r)
              h_1..3 = the time step of each segment, a static hold (tau, f, lam) at x_0 and a
                       static end stance (tau, f) at x_N
              b_kv   = weight of support vertex v in the capture point (finish.capture_knots)

  minimize    -D + s sum_j |x_kj - xhat_j|^2_Wj + w_E sum_k dt_k |tau_k/tau_max|^2
              + w_dtau sum_k |d(tau/tau_max)|^2 + w_df sum_k |d(f/mg)|^2
              D = |p_land| - R (distance past the rim); the release state is the shot at knot r,
              free from half a step before it: (p_r - p_r-1)/dt + g dt/2. That is
              objective.kind max_distance; target_distance drops -D and adds |D - D*| <= delta to
              the constraints: reach a given distance with the least effort (Kim 2011)

  subject to  M(q) a + c(q, v) - passive + J_s^T F_h - sum_c J_c^T f_c = [0_6; tau]    (mj_inverse)
              m_s (p_s'' - g) = F_h = R_hand sum_i lam_i n_i,  0 <= lam_i <= cap_i,  lam_palm >= lam_min
              z_c >= 0,  f_cz >= 0,  |f_cxy| <= mu f_cz,  f_cz z_c <= eps_c,  f_cz |dp_cxy|^2 <= eps_s
              a foot that carries no weight lifts before it moves: |dp_cxy| <= s_0 + k_lift z_c
              floor load inside the support band; each loaded foot's centre of pressure inside the
              outline of its sole points (but for the front edge, so a foot may stand on its tip)
              joint ranges; |qdot| <= URDF speed; |tau| <= kappa tau_max (per joint)
              body-part and carried-shot clearances >= margin
              sole points inside the circle; landing inside the sector
              put from the shoulder: until release the shot stays at or above its start height
              relative to the neck and never goes behind the line of the shoulders
              after release the hand moves away from the shot; the follow-through ends at rest (every
              coordinate, on two flat feet, with a wider centre-of-pressure margin, over its last few
              knots), and over its last knots (by default all of them) the capture point
              p_cap = c + cdot sqrt(z_c / g) stays inside the feet on the floor: it can always stop
              x_0 and x_N are static stances, x_0 holding the shot

Every number (knots, bounds, margins, weights, rounds, solver options, keyframe files) is in
configs/throw/optimization.yaml; the problem in equations is the section "Trajectory Optimization"
of final_paper/cs580_robotics_the_final_one.tex. Velocities and accelerations are central
differences of the poses, and every time step stays short so that nothing can happen unseen
between knots. The cradle walls and their strength are measured from the physical hold of the
start keyframe (measure_cradle).

A solved run (RUN_DIR) holds plan.npz, summary.json, config.yaml (the config it was solved with,
its playback section that of its latest play; --config it to repeat the run) and cradle.json (the
measured cradle). The physics playback and the pose-file export of a run are in src/playback.py.

    python -m src.traj_opt [--config FILE]                # solve from the keyframes, several starts
    python -m src.traj_opt --play RUN_DIR [--config FILE] # MuJoCo physics rollout of a plan, pictures
    mjpython -m src.traj_opt --view RUN_DIR               # watch that rollout
    python -m src.traj_opt --list RUN_DIR                 # every knot: time, feet, loads
    python -m src.traj_opt --export RUN_DIR --knot 10 --out configs/experiments/MY_POSE.json
"""

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial import ConvexHull, HalfspaceIntersection

from .configuration import dump_yaml, load_optimization, load_yaml, repo_path
from .dynamics import KeyframePath, keyframe_poses, urdf_velocity_limits
from .kinematics import H1Kinematics
from .stance import StanceSolver
from .utils import azimuth_deg, descends, elevation_deg, euler_to_quat, heading, quat_to_euler, skew

ROOT = Path(__file__).resolve().parents[1]
BODY = 27                 # actuators 0..26: legs, torso, arms. The fingers keep the grip they settle into.
NX = 6 + BODY             # pose coordinates per knot: pelvis x, y, z, yaw, pitch, roll and the 27 joints
POINT_NAMES = ("tip+y", "tip-y", "toe+y", "toe-y", "heel+y", "heel-y", "tip", "ball")   # see sole_corners
POINT_MARKS = {"tip+y": "F", "tip-y": "F", "toe+y": "T", "toe-y": "T", "heel+y": "H", "heel-y": "H",
               "tip": "P", "ball": "B"}                          # summary.json: F(ront) T(oe) H(eel) P(ivot) B(all)
SOLVE_POINTS = (("tip+y", "tip-y", "heel+y", "heel-y"), ("toe+y", "toe-y", "tip"))   # required, optional
SEGMENTS = ("turn", "strike", "follow")                          # the three segments of knot intervals
KEYFRAME_KNOTS = ("start", "end_of_turn", "release", "end")      # the segment ends: k = 0, N_1, r, N
KEYFRAME_KEYS = ("file", "knot", "weight", "joint_scale", "placement")   # of one keyframe; the first three needed
OBJECTIVE_KINDS = ("max_distance", "target_distance")           # objective.kind
FINISH_SPEEDS = ("pelvis_m_s", "pelvis_rad_s", "joints_rad_s")   # finish.max_speed: pelvis x, y, z / yaw, pitch, roll / joints
# Everything else (knots, bounds, margins, weights, rounds, solver options, files) is in
# configs/throw/optimization.yaml.


def default_config():
    """configs/throw/optimization.yaml"""
    return load_optimization()


def check_config(config):
    """Reject a config this version of the optimizer cannot solve as written."""
    knots = [kf.get("knot") for kf in config["keyframes"]]
    order = [KEYFRAME_KNOTS.index(k) for k in knots if k in KEYFRAME_KNOTS]
    if (len([k for k in knots if k != "end"]) < 2 or knots[0] != "start" or len(order) != len(knots)
            or order != sorted(set(order))):
        raise ValueError(f"keyframes: at most one at each of {list(KEYFRAME_KNOTS)}, in this order, the first at "
                         f"start, and two or more besides one at end (the initial guess follows the path through "
                         f"them); not {knots}")
    for kf in config["keyframes"]:
        problems = ([f"unknown key {key!r}" for key in kf if key not in KEYFRAME_KEYS]
                    + [f"no {key!r}" for key in KEYFRAME_KEYS[:3] if key not in kf])
        if kf.get("placement", "pulled") not in ("pulled", "free"):
            problems.append(f"placement is pulled or free, not {kf['placement']!r}")
        if problems:
            raise ValueError(f"keyframes: {kf.get('file', kf)}: " + ", ".join(problems))
    points = list(config["feet"]["points"])
    required, optional = SOLVE_POINTS
    if len(set(points)) != len(points) or not set(required) <= set(points) <= set(required + optional):
        raise ValueError(f"feet.points: {list(required)} and optionally {list(optional)}, each once ('ball' sits "
                         f"38 mm behind the real toe; it is only there to read runs solved with it)")
    objective = config["objective"]
    if objective["kind"] not in OBJECTIVE_KINDS:
        raise ValueError(f"objective.kind {objective['kind']!r}: one of {list(OBJECTIVE_KINDS)}")
    if objective["kind"] == "target_distance":
        target, tolerance = objective.get("target_distance_m"), objective.get("target_tolerance_m")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (target, tolerance)) \
                or target <= 0 or tolerance < 0:
            raise ValueError("objective: target_distance needs target_distance_m > 0 (m past the rim) and "
                             f"target_tolerance_m >= 0, not {target!r} and {tolerance!r}")
    number = lambda value: isinstance(value, (int, float)) and not isinstance(value, bool)
    finish = config["finish"]
    options = {f"max_speed.{key}": value for key, value in finish["max_speed"].items()}
    options.update({key: finish[key] for key in ("max_sole_height_m", "cop_margin_m", "capture_margin_m")})
    wrong = [key for key, value in options.items()
             if key.split(".")[-1] not in FINISH_SPEEDS + ("max_sole_height_m", "cop_margin_m", "capture_margin_m")
             or not (value is None or (number(value) and value >= 0))]
    if wrong:
        raise ValueError(f"finish: {', '.join(wrong)}: null (off) or a number >= 0; max_speed has {list(FINISH_SPEEDS)}")
    knots, grading = config["time"]["knots"], config["time"]["grading"]
    whole = lambda value: isinstance(value, int) and not isinstance(value, bool) and value >= 0
    if (set(grading) != {"into_strike", "after_release", "out_of_strike"} or not all(whole(v) for v in grading.values())
            or grading["into_strike"] >= knots["turn"] or grading["after_release"] + grading["out_of_strike"] >= knots["follow"]):
        raise ValueError("time.grading: whole numbers into_strike (fewer than the turn knots) and after_release + "
                         f"out_of_strike (together fewer than the follow knots), not {grading}")
    follow = knots["follow"]
    rest, capture = finish["rest_knots"], finish["capture_knots"]
    if not (isinstance(rest, int) and not isinstance(rest, bool) and 1 <= rest <= follow):
        raise ValueError(f"finish.rest_knots: a whole number from 1 to the follow knots ({follow}), not {rest!r}")
    if not (isinstance(capture, int) and not isinstance(capture, bool) and 0 <= capture <= follow):
        raise ValueError(f"finish.capture_knots: a whole number from 0 (off) to the follow knots ({follow}), not {capture!r}")
    if capture and finish["capture_margin_m"] is None:
        raise ValueError("finish.capture_knots needs finish.capture_margin_m")
    lift = config["feet"]["lift_to_move"]
    if lift is not None and (set(lift) != {"slide_m", "per_height", "exempt_share"}
                             or not all(number(v) and v >= 0 for v in lift.values()) or not 0 < lift["exempt_share"] <= 1):
        raise ValueError("feet.lift_to_move: null (off) or {slide_m, per_height} >= 0 and 0 < exempt_share <= 1")
    return config


def scene_path(config):
    return str(repo_path(config["robot"]["scene"]))


def keyframe_files(config):
    return tuple(str(repo_path(kf["file"])) for kf in config["keyframes"])


def load_run(run_dir):
    """(config, cradle) of a solved run: its config.yaml and cradle.json."""
    run_dir = Path(run_dir)
    return load_yaml(run_dir / "config.yaml"), json.loads((run_dir / "cradle.json").read_text())


# ------------------------------------------------------------------------------ the cradle
def measure_cradle(config=None):
    """How the right hand holds the shot: run the start keyframe's physical hold and read the contacts.

    Every hand body touching the settled shot is a cradle wall, with its push direction n (from
    the hand into the shot, in the right wrist-yaw link frame). The palm (the wrist-yaw link) is
    rigid. A finger or thumb can only push as hard as its 1 N m joints resist: cap = the smallest
    joint torque limit / |J_joint . n| along its chain, times hand.finger_strength_fraction. The
    hold is simulated for hand.settle_s first.
    """
    from .controller import ThrowTrajectoryParams, WholeBodyShotPutController
    config = config or default_config()
    settle_s = config["hand"]["settle_s"]
    strength_fraction = config["hand"]["finger_strength_fraction"]
    model = mujoco.MjModel.from_xml_path(scene_path(config))
    data = mujoco.MjData(model)
    ctrl = WholeBodyShotPutController(model, data)
    params = ThrowTrajectoryParams.from_config(keyframe_files(config)[0])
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
        if not descends(model, other, wrist):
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
        raise RuntimeError("The start keyframe's hold does not rest the shot on the palm; cannot build the cradle.")
    fingers = {model.joint(j).name: float(data.qpos[model.jnt_qposadr[j]])
               for j in range(model.njnt) if model.joint(j).name.startswith("R_")}
    return {"center_in_wrist_m": (rot.T @ (shot - origin)).tolist(), "walls": walls,
            "finger_qpos": fingers, "settle_s": settle_s, "strength_fraction": strength_fraction}


def sole_corners(model, data, kin, points=POINT_NAMES):
    """Contact points of each sole, in the foot body frame, by name (POINT_NAMES), on the outline
    of the sole (StanceSolver.sole_polygon, the lowest mesh vertices). The sole is 81 mm wide and
    tapers over its front 38 mm to a 44 mm straight front edge; H1-2 has no toe joint, so a foot
    with its heel up stands on that edge.
        tip+y, tip-y     the ends of the front edge
        tip              its middle, where a foot pivots (StanceSolver's toe edge, as the keyframes)
        toe+y, toe-y     the front ends of the full width, where the taper starts
        heel+y, heel-y   the back ends of the full width
        ball             the middle of toe+y and toe-y. Earlier runs (their config lists it) pivot on
                         it and stand on toe+y/toe-y; on a raised heel that put the real foot up to
                         34 mm into the floor. Kept only to read those runs (check_config refuses it).
    Returns (bodies, local points) of the named points, left foot first."""
    stance = StanceSolver(model, data, kin)
    bodies, local = [], []
    for side, body in (("left", kin.left_foot_body_id), ("right", kin.right_foot_body_id)):
        poly, z = stance.sole_polygon[side], stance.sole_center_local[side][2]
        lo, hi = poly[:, :2].min(axis=0), poly[:, :2].max(axis=0)
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        named = {}
        for sx, edge in ((1.0, "toe"), (-1.0, "heel")):
            for sy, sign in ((1.0, "+y"), (-1.0, "-y")):
                i = int(np.argmax(sx * (poly[:, 0] - mid[0]) / half[0] + sy * (poly[:, 1] - mid[1]) / half[1]))
                named[edge + sign] = [poly[i, 0], poly[i, 1], z]
        toe_l, toe_r = named["toe+y"], named["toe-y"]
        named["ball"] = [0.5 * (toe_l[0] + toe_r[0]), 0.5 * (toe_l[1] + toe_r[1]), z]
        front = poly[poly[:, 0] > hi[0] - 0.001]     # the straight front edge (its ends round off within 1 mm)
        named["tip+y"], named["tip-y"] = [hi[0], front[:, 1].max(), z], [hi[0], front[:, 1].min(), z]
        named["tip"] = [stance.toe_edge_local[side][0], stance.toe_edge_local[side][1], z]
        for name in points:
            bodies.append(body)
            local.append(named[name])
    return bodies, np.array(local)


# ------------------------------------------------------------------------------ the model
class ThrowModel:
    """MuJoCo pieces the optimization needs: pose <-> qpos, inverse dynamics with floor and hand
    forces as inputs, sole corners, the shot cradle and collision clearances."""

    def __init__(self, cradle, config, keyframe_qpos=None):
        self.config = config
        self.sim = mujoco.MjModel.from_xml_path(scene_path(config))   # full physics, for rollouts
        m = mujoco.MjModel.from_xml_path(scene_path(config))          # equations of motion only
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
        self.v_max = urdf_velocity_limits(m, kin) * config["limits"]["joint_speed_fraction"]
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
        self.circle_r = float(m.geom_size[m.geom("throwing_circle").id, 0])     # R, from the scene
        self.weight = (self.robot_mass + self.shot_mass) * self.g
        self.shot_weight = self.shot_mass * self.g
        self.cradle = cradle
        self.center = np.array(cradle["center_in_wrist_m"], dtype=float)
        self.normals = np.array([w["normal"] for w in cradle["walls"]], dtype=float)
        self.caps = np.array([np.inf if w["cap_n"] is None else w["cap_n"] for w in cradle["walls"]])
        self.palm = 0                    # walls are sorted by load: the palm carries the most
        if keyframe_qpos is None:
            keyframe_qpos = keyframe_poses(self.sim, keyframe_files(config))
        self.keyframe_qpos = [np.array(q, dtype=float) for q in keyframe_qpos]
        self.template = self.keyframe_qpos[0].copy()
        for name, value in cradle["finger_qpos"].items():
            self.template[m.jnt_qposadr[m.joint(name).id]] = value
        self.points = tuple(config["feet"]["points"])
        self.corner_body, self.corner_local = sole_corners(m, self.d, kin, self.points)
        self.nc = len(self.corner_body)      # sole points, the left foot's first
        self.per_foot = self.nc // 2
        self.horizon = config["clearance"]["horizon_m"]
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
        self.row_corner = np.array([[int(d) in foot_dofs[c] for c in range(self.nc)] for d in self.dofs])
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
        hand = {names[b] for b in range(m.nbody) if descends(m, b, self.wrist)}
        robot = {names[b] for b in range(1, m.nbody) if m.body_rootid[b] == self.pelvis}
        rc, sc = self.config["clearance"]["robot_m"], self.config["clearance"]["shot_m"]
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
        """World positions of the sole points (the left foot's, then the right foot's)."""
        lf, rf = self.corner_body[0], self.corner_body[self.per_foot]
        return np.vstack([d.xpos[lf] + self.corner_local[:self.per_foot] @ d.xmat[lf].reshape(3, 3).T,
                          d.xpos[rf] + self.corner_local[self.per_foot:] @ d.xmat[rf].reshape(3, 3).T])

    def point_jacobian(self, d, point, body):
        jac = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, d, jac, None, point, body)
        return jac[:, self.dofs]

    def body_jacobians(self, d, body):
        """Translational Jacobian of the body origin and rotational Jacobian (3 x 33 each)."""
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, d, jacp, jacr, d.xpos[body], body)
        return jacp[:, self.dofs], jacr[:, self.dofs]

    def point_jacobians(self, d, body, points):
        """Jacobians (n, 3, 33) of world points fixed to a body: v_p = v_o + w x (p - o)."""
        jp, jr = self.body_jacobians(d, body)
        r = np.asarray(points, dtype=float).reshape(-1, 3) - d.xpos[body]
        return jp[None] + np.cross(jr.T[None], r[:, None, :]).transpose(0, 2, 1)

    def shot_jacobians(self, d):
        """Jacobians (3 x 33 each) of the shot point in the cradle and of the hand's rotation (its
        angular velocity)."""
        jp, jr = self.body_jacobians(d, self.wrist)
        return jp + np.cross(jr.T, self.shot_point(d) - d.xpos[self.wrist]).T, jr

    @staticmethod
    def euler_rates(x):
        """The pelvis's angular velocity in its own frame (MuJoCo's free-joint velocity) per unit rate
        of its yaw, pitch and roll (columns), for R = Rz(yaw) Ry(pitch) Rx(roll)."""
        sp, cp, sr, cr = math.sin(x[4]), math.cos(x[4]), math.sin(x[5]), math.cos(x[5])
        return np.array([[-sp, 0.0, 1.0], [sr * cp, cr, 0.0], [cr * cp, -sr, 0.0]])

    @staticmethod
    def to_pose(J, E):
        """A Jacobian over MuJoCo's 33 velocity coordinates as one over the 33 pose coordinates x:
        the pelvis's yaw, pitch and roll (E, euler_rates) in place of its angular velocity."""
        out = np.array(J, dtype=float)
        out[..., 3:6] = J[..., 3:6] @ E
        return out

    def put_jacobian(self, d, shot_jac):
        """Jacobian (2 x 33 velocity coordinates) of put_measures: the shot's height above the neck
        and its distance in front of the line of the shoulders along the chest's level facing."""
        left = self.point_jacobians(d, self.shoulders[0], d.xpos[self.shoulders[0]])[0]
        right = self.point_jacobians(d, self.shoulders[1], d.xpos[self.shoulders[1]])[0]
        _, turn = self.body_jacobians(d, self.torso)
        facing = d.xmat[self.torso].reshape(3, 3)[:, 0].copy()
        level = facing.copy()
        level[2] = 0.0
        size = np.linalg.norm(level)
        u = level / size
        d_level = np.cross(turn.T, facing).T                        # d(facing) = w x facing
        d_level[2] = 0.0
        d_u = (np.eye(3) - np.outer(u, u)) @ d_level / size
        offset = self.shot_point(d) - d.xpos[self.shoulders[1]]
        return np.vstack([shot_jac[2] - 0.5 * (left[2] + right[2]), u @ (shot_jac - right) + offset @ d_u])

    def clearances(self, d, carry):
        """Smallest distance (m) in each collision group (the horizon when nothing is close), and the
        closest pair's witness points, each fixed in its body's frame, with the separating
        direction: moving the bodies by dq changes the distance by n . (dp_b - dp_a).
        The carried shot's witness point rides with the hand."""
        m = self.m
        out = np.full(len(self.groups), self.horizon)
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
            for j in np.nonzero(gap < self.horizon)[0]:
                dist = mujoco.mj_geomDistance(m, d, int(ga[j]), int(gb[j]), self.horizon, fromto)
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
    cyipopt's problem form. The derivatives are exact (MuJoCo's body, subtree-CoM and mass-matrix
    Jacobians and quaternion-difference derivatives, through the chain rule) but for one central
    difference: how the equations of motion change with a knot's own pose (_pose_columns)."""

    def __init__(self, model, config):
        self.tm, self.cfg = model, check_config(config)
        kn = config["time"]["knots"]
        self.na, self.nb, self.nf = kn["turn"], kn["strike"], kn["follow"]
        self.N = self.na + self.nb + self.nf
        self.r = self.na + self.nb
        self.seg = np.repeat([0, 1, 2], [self.na, self.nb, self.nf])     # segment of each interval
        self.C = self._grading(config["time"]["grading"])                # each interval's step from the three
        self.nw = len(model.normals)
        self.nc, self.per_foot = model.nc, model.per_foot
        self.n_sep = min(config["release"]["separation_knots"], self.nf)
        self.sep_coef = np.cumsum(self.C[self.r:self.r + self.n_sep], axis=0)   # time from release to knot r + j
        self.dt_unit = config["numerics"]["time_unit_s"]        # the dt variables are in this unit
        self.fd = config["numerics"]["finite_difference_step"]
        N = self.N
        finish = config["finish"]
        self.rest_knots = finish["rest_knots"]           # the at-rest rows hold over the last this many knots
        self.capture_knots = list(range(N - finish["capture_knots"] + 1, N + 1))
        if self.capture_knots:
            self._capture_support(finish["capture_margin_m"])
        self.ns = len(self.sup_body) if self.capture_knots else 0
        self.sup_rows = ([(b, np.nonzero(np.array(self.sup_body) == b)[0]) for b in dict.fromkeys(self.sup_body)]
                         if self.capture_knots else [])                 # each foot's support vertices
        self.com_knots = set(range(N - self.rest_knots, N + 1))         # the CoM the final rows read
        if self.capture_knots:                                           # and the capture rows
            self.com_knots |= set(range(self.capture_knots[0] - 1, N + 1))
        self.moves = [np.isin(np.arange(NX), chain)                      # the pose coordinates that move
                      for chain in (model.corner_x[0], model.corner_x[self.per_foot], model.hand_x)]  # each foot, the hand
        lift = config["feet"]["lift_to_move"]
        self.lift = None if lift is None else (lift["slide_m"], lift["per_height"],
                                               (2.0 * model.circle_r) ** 2 / lift["exempt_share"])
        self.off, o = {}, 0
        for name, size in (("x", (N + 1) * NX), ("tau", N * BODY), ("f", N * self.nc * 3),
                           ("lam", self.r * self.nw), ("hold", BODY + self.nc * 3 + self.nw),
                           ("settle", BODY + self.nc * 3), ("dt", 3), ("beta", len(self.capture_knots) * self.ns)):
            self.off[name] = o
            o += size
        self.n = o
        self.mu = config["feet"]["friction"]
        self.limit_r2 = (model.circle_r - config["rules"]["circle_margin_m"]) ** 2
        self.tan_sector = math.tan(math.radians(config["rules"]["sector_half_angle_deg"]))
        self.kind = config["objective"]["kind"]
        self.w_integral = config["objective"]["torque_integral"]
        speed = finish["max_speed"]
        self.end_joint_speed = speed["joints_rad_s"]
        self.end_pelvis = np.array([i for key, first in (("pelvis_m_s", 0), ("pelvis_rad_s", 3))
                                    if speed[key] is not None for i in range(first, first + 3)], dtype=int)
        self.end_pelvis_bound = np.array([speed["pelvis_m_s" if i < 3 else "pelvis_rad_s"] for i in self.end_pelvis])
        self.end_sole_height = finish["max_sole_height_m"]
        self.keyframe_x = [model.pose(q) for q in model.keyframe_qpos]
        at = dict(zip(KEYFRAME_KNOTS, (0, self.na, self.r, self.N)))
        self.keyframe_knots = tuple(at[kf["knot"]] for kf in config["keyframes"])
        self._prior_weights()
        self._margin_rows()
        self._bounds()
        self._structure()
        self.set_round(config["rounds"][0])
        self.iterations = 0
        self.log = []
        self.on_iteration = None         # solve() may set it: called with (iteration, infeasibility)

    # --------------------------------------------------------------------- variable layout
    def ix(self, k):
        return self.off["x"] + k * NX + np.arange(NX)

    def itau(self, k):
        return self.off["tau"] + k * BODY + np.arange(BODY)

    def iforce(self, k):
        return self.off["f"] + k * self.nc * 3 + np.arange(self.nc * 3)

    def ilam(self, k):
        return self.off["lam"] + k * self.nw + np.arange(self.nw)

    def ihold(self):
        h = self.off["hold"]
        return h + np.arange(BODY), h + BODY + np.arange(self.nc * 3), h + BODY + self.nc * 3 + np.arange(self.nw)

    def isettle(self):
        h = self.off["settle"]
        return h + np.arange(BODY), h + BODY + np.arange(self.nc * 3)

    def settle(self, z):
        """Torques and corner forces of the static stance the follow-through ends in (views)."""
        h = self.off["settle"]
        return z[h:h + BODY], z[h + BODY:h + BODY + 3 * self.nc].reshape(self.nc, 3)

    def idt(self, segment):
        return self.off["dt"] + segment

    def ibeta(self, k):
        """The support-vertex weights of capture knot k."""
        return self.off["beta"] + (k - self.capture_knots[0]) * self.ns + np.arange(self.ns)

    def unpack(self, z):
        N, o = self.N, self.off
        X = z[o["x"]:o["x"] + (N + 1) * NX].reshape(N + 1, NX)
        T = z[o["tau"]:o["tau"] + N * BODY].reshape(N, BODY)
        F = z[o["f"]:o["f"] + N * self.nc * 3].reshape(N, self.nc, 3)
        L = z[o["lam"]:o["lam"] + self.r * self.nw].reshape(self.r, self.nw)
        h = o["hold"]
        hold = (z[h:h + BODY], z[h + BODY:h + BODY + 3 * self.nc].reshape(self.nc, 3),
                z[h + BODY + 3 * self.nc:h + BODY + 3 * self.nc + self.nw])      # views: writable
        dt = z[o["dt"]:o["dt"] + 3] * self.dt_unit
        return X, T, F, L, hold, dt

    def _grading(self, grading):
        """How each knot interval's time step follows from the three step variables h = (turn, strike,
        follow): dt_i = C_i . h, C fixed. Ungraded, C_i picks the interval's own segment. time.grading
        blends neighbouring steps so that no step jumps at a segment boundary: the last into_strike
        turn intervals ramp from the turn step to the strike step, the first after_release follow
        intervals keep the strike step (the arm brakes and the free foot lands at the strike's
        resolution), and the next out_of_strike ramp from it up to the follow step."""
        C = np.zeros((self.N, 3))
        C[np.arange(self.N), self.seg] = 1.0
        ramp = lambda n: np.arange(1, n + 1)[:, None] / (n + 1.0)       # weight of the next step
        into, keep, out = grading["into_strike"], grading["after_release"], grading["out_of_strike"]
        if into:
            C[self.na - into:self.na] = (1.0 - ramp(into)) * [1.0, 0.0, 0.0] + ramp(into) * [0.0, 1.0, 0.0]
        C[self.r:self.r + keep] = [0.0, 1.0, 0.0]
        if out:
            C[self.r + keep:self.r + keep + out] = (1.0 - ramp(out)) * [0.0, 1.0, 0.0] + ramp(out) * [0.0, 0.0, 1.0]
        return C

    def knot_dt(self, k, dt):
        """(time step left of knot k, right of knot k, and their rows of C: how each depends on the
        three step variables); None past the ends."""
        cl = self.C[k - 1] if k > 0 else None
        cr = self.C[k] if k < self.N else None
        return (None if cl is None else float(cl @ dt), None if cr is None else float(cr @ dt), cl, cr)

    def steps(self, dt):
        """The time step of every knot interval (s)."""
        return self.C @ dt

    def step_variables(self, durations):
        """The three step variables (s) that give each segment the duration asked for ({turn, strike,
        follow} in s): the strike's first (its steps are its own), then the turn's and the follow's,
        whose graded steps also carry some of the strike step."""
        A = np.array([self.C[self.seg == s].sum(axis=0) for s in range(3)])    # A[segment, variable]
        turn, strike, follow = (durations[name] for name in SEGMENTS)
        h = strike / A[1, 1]
        return np.array([(turn - A[0, 1] * h) / A[0, 0], h, (follow - A[2, 1] * h) / A[2, 2]])

    def _dt_ids(self, intervals):
        """The step variables the time steps of these knot intervals depend on."""
        return sorted({self.idt(s) for i in intervals if 0 <= i < self.N for s in np.nonzero(self.C[i])[0]})

    def times(self, dt):
        return np.concatenate([[0.0], np.cumsum(self.steps(dt))])

    # -------------------------------------------------------------------------- bounds
    def _prior_weights(self):
        """Per keyframe, the diagonal of its pull W_j: the per-coordinate pattern times its weight,
        times joint_scale for the joints listed (the release keyframe's hand is only a rough guess).
        With placement free, nothing on the pelvis x, y and yaw: the pull then ignores where the
        robot stands and which way it faces (pitch and roll are about the yawed axes, so they do not
        change when the whole robot turns), and only the pose itself counts."""
        pull = self.cfg["objective"]["keyframe_pull"]
        pattern = np.r_[np.full(3, pull["pelvis_position"]), np.full(3, pull["pelvis_orientation"]),
                        np.full(BODY, pull["joints"])]
        self.prior_w = []
        for kf in self.cfg["keyframes"]:
            vec = pattern * kf["weight"]
            if kf.get("placement", "pulled") == "free":
                vec[[0, 1, 3]] = 0.0
            for name, factor in (kf.get("joint_scale") or {}).items():
                if name not in self.tm.names:
                    raise ValueError(f"keyframes: {kf['file']}: joint_scale names {name!r}, not a body joint")
                vec[6 + self.tm.names.index(name)] *= factor
            self.prior_w.append(vec)

    def _margin_rows(self):
        margin = self.cfg["feet"]["cop_margin_m"]
        self.margin_coef = self._margin_coef(margin["still"])
        self.motion_margin_coef = self._margin_coef(margin["moving"])
        end = self.cfg["finish"]["cop_margin_m"]          # null: the end stance is held like the start
        self.end_margin_coef = self.margin_coef if end is None else self._margin_coef(end, toe=True)

    def _margin_coef(self, delta, toe=False):
        """Rows of 'centre of pressure inside the sole by delta', as coefficients on the sole
        points' vertical forces (zero for an unloaded foot): per foot, one row per edge of the
        outline its points span (their convex hull in the foot frame: the sides, the taper to the
        tip, the heel), the centre of pressure at least delta inside it. The front edge only with
        toe: a moving foot may stand on its tip edge, a foot with toe cannot finish on it."""
        tm = self.tm
        rows = []
        for feet in (range(0, self.per_foot), range(self.per_foot, self.nc)):
            loc = tm.corner_local[list(feet), :2]
            edges = ConvexHull(loc).equations          # n . p + c <= 0 inside, n the outward unit normal
            edges = edges[np.argsort(np.arctan2(edges[:, 1], edges[:, 0]))]
            front = edges[:, 0] > 0.9                  # the edge that faces forward
            for n0, n1, c in np.vstack([edges[~front]] + ([edges[front]] if toe else [])):
                row = np.zeros(self.nc)
                row[list(feet)] = -(loc @ np.array([n0, n1]) + c) - delta
                rows.append(row)
        return np.array(rows)                      # (rows, number of sole points)

    def _capture_support(self, delta):
        """The vertices the capture point may lean on (finish.capture_knots): per foot, the outline of
        its sole points shrunk by delta on every side, in the foot frame on the sole's plane."""
        tm = self.tm
        self.sup_body, local = [], []
        for feet in (range(0, self.per_foot), range(self.per_foot, self.nc)):
            loc = tm.corner_local[list(feet), :2]
            edges = ConvexHull(loc).equations.copy()   # n . p + c <= 0 inside
            edges[:, 2] += delta
            inner = loc.mean(axis=0)
            if (edges[:, :2] @ inner + edges[:, 2]).max() >= 0.0:
                raise ValueError(f"finish.capture_margin_m {delta}: nothing of the sole is that far inside its outline")
            corners = HalfspaceIntersection(edges, inner).intersections
            corners = np.unique(np.round(corners, 9), axis=0)
            corners = corners[np.argsort(np.arctan2(*(corners - inner).T[::-1]))]
            self.sup_body += [tm.corner_body[feet[0]]] * len(corners)
            local += [[x, y, tm.corner_local[feet[0], 2]] for x, y in corners]
        self.sup_local = np.array(local)

    def supports(self, d):
        """World positions of the capture support vertices at the kinematics in d."""
        return np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ p for b, p in zip(self.sup_body, self.sup_local)])

    def _bounds(self):
        tm, N = self.tm, self.N
        lim, feet, hand = self.cfg["limits"], self.cfg["feet"], self.cfg["hand"]
        lb, ub = np.full(self.n, -np.inf), np.full(self.n, np.inf)
        margin = lim["joint_margin_rad"]
        (z_lo, z_hi), tilt, R = lim["pelvis_height_m"], lim["pelvis_tilt_rad"], tm.circle_r
        x_lo = np.r_[-R, -R, z_lo, -3 * math.pi, -tilt, -tilt, tm.q_lo + margin]      # the yaw is free
        x_hi = np.r_[R, R, z_hi, 3 * math.pi, tilt, tilt, tm.q_hi - margin]
        for k in range(N + 1):
            lb[self.ix(k)], ub[self.ix(k)] = x_lo, x_hi
        frac = np.array([next((f for key, f in lim["torque_fraction_by_joint"] if key in name), lim["torque_fraction"])
                         for name in tm.names])
        self.tau_frac = frac
        fh, fv = feet["max_point_force"]["horizontal"], feet["max_point_force"]["vertical"]
        f_lo = np.tile([-fh, -fh, 0.0], self.nc)
        f_hi = np.tile([fh, fh, fv], self.nc)
        cap = np.minimum(tm.caps / tm.shot_weight, hand["max_wall_force_shot_weights"])
        lam_lo = np.zeros(self.nw)
        lam_lo[tm.palm] = hand["min_palm_force_n"] / tm.shot_weight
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
            lo, hi = self.cfg["time"]["step_bounds_ms"][name]
            lb[self.idt(seg)], ub[self.idt(seg)] = 1e-3 * lo / self.dt_unit, 1e-3 * hi / self.dt_unit
        for k in self.capture_knots:
            lb[self.ibeta(k)], ub[self.ibeta(k)] = 0.0, 1.0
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
                    for c in range(self.nc):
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
            bound = np.ones(BODY)                  # |thetadot| <= its URDF speed; at the end, at rest if asked
            if k > N - self.rest_knots and self.end_joint_speed is not None:
                bound = np.minimum(1.0, self.end_joint_speed / tm.v_max)
            add("vel", k, -bound, bound, lc, pattern)
        for k in range(N + 1):
            lc, pos, rows_spec = self._feet_columns(k)
            lo, hi, pattern = [], [], []
            for row, (kind, c) in enumerate(rows_spec):
                xs = tm.corner_x[c] if c is not None and kind != "margin" else []
                if kind == "z":                    # at the end, every sole point on the floor if asked
                    flat = k > N - self.rest_knots and self.end_sole_height is not None
                    lo.append(0.0), hi.append(self.end_sole_height if flat else np.inf)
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
                    lo.append(self.cfg["feet"]["support_band"][0]), hi.append(self.cfg["feet"]["support_band"][1])
                    pattern += [(row, pos["f"] + 3 * cc + 2) for cc in range(self.nc)]
                elif kind == "margin":
                    lo.append(0.0), hi.append(np.inf)
                    pattern += [(row, pos["f"] + 3 * cc + 2) for cc in range(self.nc)
                                if self.motion_margin_coef[c, cc] != 0.0]
                elif kind == "lift":               # the step, the point's heights, its foot's loads
                    lo.append(-np.inf), hi.append(0.0)
                    pattern += [(row, pos["xp"] + tm.feet_x.index(i)) for i in xs]
                    pattern += [(row, pos["x"] + tm.feet_x.index(i)) for i in xs]
                    foot = self._foot_of(c)
                    pattern += [(row, pos["fp"] + 3 * cc + 2) for cc in foot]
                    if "f" in pos:
                        pattern += [(row, pos["f"] + 3 * cc + 2) for cc in foot]
            add("feet", k, lo, hi, lc, pattern)
        for k in range(N + 1):
            groups = [i for i, g in enumerate(tm.groups) if g[0] != "shot-body" or k < r]
            pattern = [(row, i) for row in range(len(groups)) for i in range(NX)]
            add("clear", k, tm.group_margin[groups], np.full(len(groups), np.inf), self.ix(k), pattern)
        rules = self.cfg["rules"]
        put_lo = [tm.start_height_above_neck - rules["neck_drop_tolerance_m"], -rules["behind_shoulders_tolerance_m"]]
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
                for c in range(self.nc):
                    if tm.row_corner[row, c]:
                        pattern += [(row, NX + BODY + 3 * c + i) for i in range(3)]
                if tm.row_hand[row]:
                    pattern += [(row, NX + BODY + 3 * self.nc + i) for i in range(self.nw)]
            else:
                pattern += [(row, NX + BODY + 3 * self.nc + i) for i in range(self.nw)]
        for c in range(self.nc):
            pattern += [(NX + 3 + c, NX + BODY + 3 * c + i) for i in range(3)]                 # friction
            pattern += [(NX + 3 + self.nc + c, i) for i in tm.corner_x[c]]                       # complementarity
            pattern.append((NX + 3 + self.nc + c, NX + BODY + 3 * c + 2))
        nm = len(self.margin_coef)
        for row in range(nm):                                                                   # balance margin
            pattern += [(NX + 3 + 2 * self.nc + row, NX + BODY + 3 * c + 2) for c in range(self.nc)
                        if self.margin_coef[row, c] != 0.0]
        add("hold", 0, np.r_[np.zeros(NX + 3), np.full(2 * self.nc, -np.inf), np.zeros(nm)],
            np.r_[np.zeros(NX + 3 + 2 * self.nc), np.full(nm, np.inf)], lc, pattern)
        it, i_f = self.isettle()
        lc = np.r_[self.ix(N), it, i_f]
        pattern = []
        for row in range(NX):
            pattern += [(row, i) for i in tm.row_x[row]]
            if row >= 6:
                pattern.append((row, NX + row - 6))
            for c in range(self.nc):
                if tm.row_corner[row, c]:
                    pattern += [(row, NX + BODY + 3 * c + i) for i in range(3)]
        for c in range(self.nc):
            pattern += [(NX + c, NX + BODY + 3 * c + i) for i in range(3)]                          # friction
            pattern += [(NX + self.nc + c, i) for i in tm.corner_x[c]] + [(NX + self.nc + c, NX + BODY + 3 * c + 2)]
        nm = len(self.end_margin_coef)
        for row in range(nm):
            pattern += [(NX + 2 * self.nc + row, NX + BODY + 3 * c + 2) for c in range(self.nc)
                        if self.end_margin_coef[row, c] != 0.0]
        add("settle", N, np.r_[np.zeros(NX), np.full(2 * self.nc, -np.inf), np.zeros(nm)],
            np.r_[np.zeros(NX + 2 * self.nc), np.full(nm, np.inf)], lc, pattern)
        lc = self._release_columns()
        nrow = 2 + self.n_sep * self.nw
        lo, hi = np.r_[-np.inf, -np.inf, np.zeros(nrow - 2)], np.r_[0.0, 0.0, np.full(nrow - 2, np.inf)]
        pattern = [(row, i) for row in range(nrow) for i in range(len(lc))]
        if self.kind == "target_distance":          # D itself, from the release state (2 knots, strike step)
            target, tolerance = self.cfg["objective"]["target_distance_m"], self.cfg["objective"]["target_tolerance_m"]
            lo, hi = np.r_[lo, target - tolerance], np.r_[hi, target + tolerance]
            pattern += [(nrow, i) for i in range(2 * NX + 1)]
        add("release", r, lo, hi, lc, pattern)
        for k in range(N - self.rest_knots + 1, N + 1):     # each step of the at-rest end
            lc = np.r_[self.ix(k - 1), self.ix(k), self._dt_ids((k - 1,))]
            nrow = 1 + len(self.end_pelvis)        # the CoM speed, then the pelvis speeds if asked
            add("final", k, np.r_[-np.inf, -self.end_pelvis_bound],
                np.r_[self.cfg["finish"]["max_com_speed_m_s"] ** 2, self.end_pelvis_bound], lc,
                [(row, i) for row in range(nrow) for i in range(len(lc))])
        for k in self.capture_knots:               # p_cap - sum b s = 0 (2), sum b = 1, b_v z_v <= eps_c
            lc, pos = self._capture_columns(k)
            ns = self.ns
            pattern = [(row, i) for row in range(2) for i in range(pos["b"] + ns)]
            pattern += [(2, pos["b"] + v) for v in range(ns)]
            for v, body in enumerate(self.sup_body):
                pattern += [(3 + v, pos["x"] + i) for i in tm.chain_x(body)] + [(3 + v, pos["b"] + v)]
            add("capture", k, np.r_[0.0, 0.0, 0.0, np.full(ns, -np.inf)], np.r_[0.0, 0.0, 0.0, np.zeros(ns)], lc, pattern)
        self.cl, self.cu = np.array(self.cl, dtype=float), np.array(self.cu, dtype=float)
        self.m_rows = len(self.cl)
        self.jac_rows, self.jac_cols = np.concatenate(rows), np.concatenate(cols)

    def _dyn_columns(self, k):
        cols, pos = [], {}
        for name, kk in (("xp", k - 1), ("x", k), ("xn", k + 1)):
            if 0 <= kk <= self.N and not (name == "xp" and k == 0):
                pos[name] = len(cols)
                cols.extend(self.ix(kk))
        dts = self._dt_ids((k - 1, k))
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
        dts = self._dt_ids((k - 1, k))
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
        spec += [("z", c) for c in range(self.nc)] + [("circle", c) for c in range(self.nc)]
        if k < self.N:
            spec += [("friction", c) for c in range(self.nc)] + [("comp", c) for c in range(self.nc)]
            spec.append(("support", None))
            spec += [("margin", i) for i in range(len(self.motion_margin_coef))]
        if k >= 1:
            spec += [("slip", c) for c in range(self.nc)]
            if self.lift is not None:
                spec += [("lift", c) for c in range(self.nc)]
        return cols, pos, spec

    def _foot_of(self, c):
        """The sole points of the foot sole point c belongs to."""
        return range(0, self.per_foot) if c < self.per_foot else range(self.per_foot, self.nc)

    def _capture_columns(self, k):
        """Capture knot k: its neighbours' and its own pose (the CoM and its speed), the step
        variables of the steps around it, and its support-vertex weights."""
        cols, pos = [], {}
        for name, kk in (("xp", k - 1), ("x", k), ("xn", k + 1)):
            if kk <= self.N:
                pos[name] = len(cols)
                cols.extend(self.ix(kk))
        dts = self._dt_ids((k - 1, k) if k < self.N else (k - 1,))
        pos["dt"], pos["dt_ids"] = list(range(len(cols), len(cols) + len(dts))), dts
        cols.extend(dts)
        pos["b"] = len(cols)
        cols.extend(self.ibeta(k))
        return np.array(cols), pos

    def _release_columns(self):
        """Release state (the knot before the release and the release knot, the strike step) first,
        then the follow step and the knots whose hand must clear the flying shot."""
        r = self.r
        cols = list(self.ix(r - 1)) + list(self.ix(r)) + [self.idt(1), self.idt(2)]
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
                cu[b["start"] + NX + 3 + self.nc:b["start"] + NX + 3 + 2 * self.nc] = rnd["complementarity"]
            elif b["kind"] == "settle":
                cu[b["start"] + NX + self.nc:b["start"] + NX + 2 * self.nc] = rnd["complementarity"]
            elif b["kind"] == "capture":           # a vertex above the floor carries no weight
                cu[b["start"] + 3:b["start"] + b["size"]] = rnd["complementarity"]

    # -------------------------------------------------------------------- knot dynamics
    def _differences(self, qp, q, qn):
        """(q_n - q, q - q_p) in velocity coordinates (mj_differentiatePos: the pelvis rotation as a
        rotation vector in its own frame); the second None at the start."""
        tm = self.tm
        mujoco.mj_differentiatePos(tm.m, tm._diff, 1.0, q, qn)
        plus = tm._diff[tm.dofs].copy()
        if qp is None:
            return plus, None
        mujoco.mj_differentiatePos(tm.m, tm._diff, 1.0, qp, q)
        return plus, tm._diff[tm.dofs].copy()

    @staticmethod
    def _central(plus, minus, dtl, dtr):
        """(v, a) at a knot from the differences to its neighbours, central on the uneven grid; minus
        None means the start, at rest (the mirrored ghost knot gives v = 0)."""
        if minus is None:
            return np.zeros(NX), 2.0 * plus / dtr ** 2
        s = dtl + dtr
        return (dtl / dtr * plus + dtr / dtl * minus) / s, 2.0 * (plus / dtr - minus / dtl) / s

    def _rates(self, qp, q, qn, dtl, dtr):
        """(v, a) at a knot from its neighbours' qpos."""
        return self._central(*self._differences(qp, q, qn), dtl, dtr)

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

        Each foot's point forces act as one wrench at the foot body (force sum, moment sum
        r x f): J_c^T f = Jp^T f + Jr^T (r x f) with r the point's offset. The point Jacobians
        J_c = Jp - [r]x Jr themselves are only built when asked for."""
        tm, d = self.tm, self.tm.d
        forces = f * tm.weight
        pts = tm.corners(d)
        term = np.zeros(NX)
        parts = {}
        jc = np.zeros((self.nc, 3, NX)) if corner_jacobians else None
        for half, body in ((slice(0, self.per_foot), tm.corner_body[0]), (slice(self.per_foot, self.nc), tm.corner_body[self.per_foot])):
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

    def _mass_matrix(self):
        """M (33 x 33) at the knot in tm.d: inverse dynamics' derivative with respect to a."""
        tm = self.tm
        M = np.zeros((tm.m.nv, tm.m.nv))
        mujoco.mj_fullM(tm.m, tm.d, M)
        return M[np.ix_(tm.dofs, tm.dofs)]

    def _velocity_derivative(self, v):
        """Inverse dynamics' derivative with respect to v (33 x 33) at the knot in tm.d. The bias
        forces are quadratic in v and the joint damping linear, so a central difference is exact at
        any step; a unit step keeps rounding out of it."""
        tm, d = self.tm, self.tm.d
        out = np.empty((NX, NX))
        for j, dof in enumerate(tm.dofs):
            d.qvel[dof] = v[j] + 1.0
            mujoco.mj_inverseSkip(tm.m, d, mujoco.mjtStage.mjSTAGE_POS, 1)
            up = d.qfrc_inverse[tm.dofs]
            d.qvel[dof] = v[j] - 1.0
            mujoco.mj_inverseSkip(tm.m, d, mujoco.mjtStage.mjSTAGE_POS, 1)
            out[:, j] = 0.5 * (up - d.qfrc_inverse[tm.dofs])
            d.qvel[dof] = v[j]
        return out

    def _rotation_maps(self, q_from, q_to, x_from, x_to):
        """How the pelvis rotation part of mj_differentiatePos(q_from, q_to) moves with the yaw, pitch
        and roll of x_to and of x_from (3 x 3 each): MuJoCo's derivatives of the quaternion
        difference (mjd_subQuat), through the Euler rates."""
        Da, Db = np.empty((3, 3)), np.empty((3, 3))
        mujoco.mjd_subQuat(q_to[3:7], q_from[3:7], Da, Db)
        return Da @ self.tm.euler_rates(x_to), Db @ self.tm.euler_rates(x_from)

    @staticmethod
    def _through(G, sign, R):
        """G times the derivative of a knot difference (_differences) with respect to one of its
        knots' poses: sign on every coordinate, R (_rotation_maps) on the pelvis rotation."""
        out = sign * G
        out[:, 3:6] = G[:, 3:6] @ R
        return out

    def _pose_columns(self, x, v, a, forces, lam):
        """Derivative (33 x 33) of inverse dynamics plus contact terms (_contact_terms) with respect
        to a knot's own pose at fixed v and a: the one finite difference left, central with
        numerics.finite_difference_step. Moving the whole robot changes neither, so the pelvis x, y,
        z columns are zero; of the contact terms only the parts a coordinate moves are recomputed:
        a foot's point forces (N) as one wrench at its body, the cradle's push at the shot, each
        applied by MuJoCo (mj_applyFT)."""
        tm, m, d, h = self.tm, self.tm.m, self.tm.d, self.fd
        d.qvel[:] = 0.0
        d.qvel[tm.dofs] = v
        d.qacc[:] = 0.0
        d.qacc[tm.dofs] = a
        feet = [(tm.corner_body[0], slice(0, self.per_foot)), (tm.corner_body[self.per_foot], slice(self.per_foot, self.nc))]
        totals = [-forces[half].sum(axis=0) for _, half in feet]
        walls = None if lam is None else tm.normals.T @ (lam * tm.shot_weight)     # the push in the hand's frame
        qfrc, still = np.zeros(m.nv), np.zeros(3)
        out = np.zeros((NX, NX))
        for i in range(3, NX):
            sides = []
            for step in (h, -h):
                x_ = x.copy()
                x_[i] += step
                d.qpos[:] = tm.qpos(x_)
                mujoco.mj_inverse(m, d)
                qfrc[:] = d.qfrc_inverse
                for foot, (body, half) in enumerate(feet):
                    if self.moves[foot][i]:
                        r = tm.corner_local[half] @ d.xmat[body].reshape(3, 3).T
                        mujoco.mj_applyFT(m, d, totals[foot], -np.cross(r, forces[half]).sum(axis=0),
                                          d.xpos[body], body, qfrc)
                if walls is not None and self.moves[2][i]:
                    mujoco.mj_applyFT(m, d, d.xmat[tm.wrist].reshape(3, 3) @ walls, still, tm.shot_point(d), tm.wrist, qfrc)
                sides.append(qfrc[tm.dofs])
            out[:, i] = (sides[0] - sides[1]) / (2 * h)
        return out

    def _dyn_block(self, z, X, T, F, L, dt, k, want_jac, KT):
        """Equations of motion (and, while carried, the shot's) at knot k.

        The Jacobian goes by the chain rule through (q, v, a). A neighbour's pose or a time step moves
        only v and a, and those are differences of the poses (_differences, the pelvis rotation's
        through mjd_subQuat); inverse dynamics is linear in a (the mass matrix) and quadratic in v
        (_velocity_derivative), so those columns are exact. The knot's own pose also moves q; that
        part, at fixed v and a, is the one finite difference (_pose_columns). The shot's rows are
        exact from the shot point's and the hand's Jacobians (_kinematic_terms)."""
        tm, carry = self.tm, k < self.r
        xp = X[k - 1] if k > 0 else None
        x, xn = X[k], X[k + 1]
        dtl, dtr, cl, cr = self.knot_dt(k, dt)
        lam = L[k] if carry else None
        qp, q, qn = (None if xp is None else tm.qpos(xp)), tm.qpos(x), tm.qpos(xn)
        plus, minus = self._differences(qp, q, qn)
        v, a = self._central(plus, minus, dtl, dtr)
        base = self._inverse(q, v, a)
        term, parts = self._contact_terms(F[k], lam)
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
        M = self._mass_matrix()                     # tm.d still holds the knot
        if xp is None:                              # the start: v = 0 whatever the poses, a = 2 plus / dtr^2
            Dv = np.zeros((NX, NX))
            G_plus = 2.0 / dtr ** 2 * M             # d(ID)/d(plus)
            dv_l = dv_r = da_l = np.zeros(NX)
            da_r = -2.0 * a / dtr
        else:
            s = dtl + dtr
            Dv = self._velocity_derivative(v)
            G_plus = dtl / dtr / s * Dv + 2.0 / (dtr * s) * M
            G_minus = dtr / dtl / s * Dv - 2.0 / (dtl * s) * M
            dv_l = (plus / dtr - dtr * minus / dtl ** 2) / s - v / s
            dv_r = (-dtl * plus / dtr ** 2 + minus / dtl) / s - v / s
            da_l = 2.0 * minus / dtl ** 2 / s - a / s
            da_r = -2.0 * plus / dtr ** 2 / s - a / s
        to, at = self._rotation_maps(q, qn, x, xn)                 # plus = q_n - q
        raw_xn = self._through(G_plus, 1.0, to)
        raw_x = self._through(G_plus, -1.0, at)
        if xp is not None:
            at, frm = self._rotation_maps(qp, q, xp, x)              # minus = q - q_p
            raw_x += self._through(G_minus, 1.0, at)
            raw_xp = self._through(G_minus, -1.0, frm)
        raw_x += self._pose_columns(x, v, a, F[k] * tm.weight, lam)
        scale = np.r_[np.full(6, 1.0 / tm.weight), 1.0 / tm.tau_max]
        jac[:NX, pos["xn"]:pos["xn"] + NX] = scale[:, None] * raw_xn
        jac[:NX, pos["x"]:pos["x"] + NX] = scale[:, None] * raw_x
        if xp is not None:
            jac[:NX, pos["xp"]:pos["xp"] + NX] = scale[:, None] * raw_xp
        steps = []                                  # per step variable: (column, d dtl, d dtr) in s per unit
        for p, dt_id in zip(pos["dt"], pos["dt_ids"]):
            j = dt_id - self.off["dt"]
            wl, wr = (0.0 if cl is None else cl[j]) * self.dt_unit, cr[j] * self.dt_unit
            steps.append((p, wl, wr))
            jac[:NX, p] = scale * (Dv @ (dv_l * wl + dv_r * wr) + M @ (da_l * wl + da_r * wr))
        jac[6:NX, pos["tau"]:pos["tau"] + BODY] = -np.eye(BODY)
        jc = KT[k]["JPv"]
        for c in range(self.nc):
            jac[:NX, pos["f"] + 3 * c:pos["f"] + 3 * c + 3] = -(jc[c].T * tm.weight) * scale[:, None]
        if carry:
            dirs = parts["rot"] @ tm.normals.T * tm.shot_weight         # (3, nw) newtons per unit lam
            jac[:NX, pos["lam"]:pos["lam"] + self.nw] = (parts["js"].T @ dirs) * scale[:, None]
            jac[NX:, pos["lam"]:pos["lam"] + self.nw] = -dirs / tm.shot_weight
            ps, ms = parts["ps"], tm.shot_mass / tm.shot_weight
            acc = self._accel(pp, ps, pn, dtl, dtr)
            if xp is None:                          # acc = 2 (p_n - p) / dtr^2
                c_next, c_prev = 2.0 / dtr ** 2, 0.0
                dacc_l, dacc_r = np.zeros(3), -2.0 * acc / dtr
            else:
                c_next, c_prev = 2.0 / (dtr * s), 2.0 / (dtl * s)
                dacc_l = 2.0 * (ps - pp) / dtl ** 2 / s - acc / s
                dacc_r = -2.0 * (pn - ps) / dtr ** 2 / s - acc / s
            jac[NX:, pos["xn"]:pos["xn"] + NX] = ms * c_next * KT[k + 1]["Jshot"]
            jac[NX:, pos["x"]:pos["x"] + NX] = (-ms * (c_next + c_prev) * KT[k]["Jshot"]   # the hand turns its push
                                                + skew(parts["push"]) @ KT[k]["Jrw"] / tm.shot_weight)
            if xp is not None:
                jac[NX:, pos["xp"]:pos["xp"] + NX] = ms * c_prev * KT[k - 1]["Jshot"]
            for p, wl, wr in steps:
                jac[NX:, p] = ms * (dacc_l * wl + dacc_r * wr)
        return values, jac

    def _static_block(self, kind, x, tau, f, lam, kt, want_jac):
        """A pose held still (v = a = 0): the start stance with the shot in the hand (kind "hold",
        lam given) or the stance the follow-through ends in (kind "settle", lam None). Rows:
        equations of motion (33), the shot's balance (3, hold only), friction and complementarity
        (one per sole point each), the centre-of-pressure margins (3 per foot). The Jacobian of the
        equations of motion with respect to the pose is _pose_columns' (v = a = 0 whatever the pose);
        the shot's balance turns with the hand."""
        tm = self.tm
        still = np.zeros(NX)
        base = self._inverse(tm.qpos(x), still, still)
        term, parts = self._contact_terms(f, lam)
        main = self._scale_dyn(base + term, tau)
        if lam is not None:
            main = np.r_[main, (tm.shot_mass * (-tm.gravity) - parts["push"]) / tm.shot_weight]
        fz = f[:, 2]
        corner_z = kt["P"][:, 2]
        mu = self.cfg["feet"]["still_friction"]
        margin = self.margin_coef if kind == "hold" else self.end_margin_coef
        values = np.r_[main, f[:, 0] ** 2 + f[:, 1] ** 2 - (mu * fz) ** 2, fz * corner_z, margin @ fz]
        if not want_jac:
            return values, None
        shot_rows = 3 if lam is not None else 0
        b = next(bb for bb in self.blocks if bb["kind"] == kind)
        jac = np.zeros((len(values), len(b["cols"])))
        scale = np.r_[np.full(6, 1.0 / tm.weight), 1.0 / tm.tau_max]
        jac[:NX, :NX] = scale[:, None] * self._pose_columns(x, still, still, f * tm.weight, lam)
        if lam is not None:
            jac[NX:NX + 3, :NX] = skew(parts["push"]) @ kt["Jrw"] / tm.shot_weight
        jac[6:NX, NX:NX + BODY] = -np.eye(BODY)
        fo = NX + BODY
        for c in range(self.nc):
            jac[:NX, fo + 3 * c:fo + 3 * c + 3] = -(kt["JPv"][c].T * tm.weight) * scale[:, None]
        if lam is not None:
            lo = fo + 3 * self.nc
            dirs = parts["rot"] @ tm.normals.T * tm.shot_weight
            jac[:NX, lo:lo + self.nw] = (parts["js"].T @ dirs) * scale[:, None]
            jac[NX:NX + 3, lo:lo + self.nw] = -dirs / tm.shot_weight
        for c in range(self.nc):
            row = NX + shot_rows + c
            jac[row, fo + 3 * c:fo + 3 * c + 3] = [2 * f[c, 0], 2 * f[c, 1], -2 * mu ** 2 * fz[c]]
            row = NX + shot_rows + self.nc + c
            jac[row, fo + 3 * c + 2] = corner_z[c]
            jac[row, tm.feet_x] = fz[c] * kt["JP"][c, 2, tm.feet_x]
        first = NX + shot_rows + 2 * self.nc
        for row, coef in enumerate(margin):
            jac[first + row, fo + 2:fo + 3 * self.nc:3] = coef
        return values, jac

    # ------------------------------------------------------------------ feet & clearances
    def _kinematic_terms(self, X, want_jac):
        """Per knot: the sole points P (number of points, 3), the put measures, the clearances, the
        shot point, the capture support vertices S (capture knots) and the robot's CoM (the knots the
        capture and final rows read); with want_jac their exact Jacobians with respect to the knot's
        33 pose coordinates, from MuJoCo's body Jacobians (a clearance moves with its witness points,
        so the distance query does not repeat), the hand's rotation Rw and its Jacobian Jrw, and the
        sole points' Jacobians over the velocity coordinates JPv (the equations of motion's rows)."""
        tm = self.tm
        terms = []
        for k in range(self.N + 1):
            com = k in self.com_knots
            d = tm.fk(X[k], com=com or want_jac)                  # the Jacobians need mj_comPos
            entry = {"P": tm.corners(d), "put": np.array(tm.put_measures(d)), "shot": tm.shot_point(d)}
            support = k in self.capture_knots      # the capture point's support vertices
            if support:
                entry["S"] = self.supports(d)
            if com:
                entry["com"] = d.subtree_com[tm.pelvis].copy()
            entry["clear"], witness = tm.clearances(d, k < self.r)
            if want_jac:
                E = tm.euler_rates(X[k])
                JP = np.concatenate([tm.point_jacobians(d, tm.corner_body[f.start], entry["P"][f])
                                     for f in (slice(0, self.per_foot), slice(self.per_foot, self.nc))])
                Jshot, Jrw = tm.shot_jacobians(d)
                Jclear = np.zeros((len(tm.groups), NX))
                for g, w in enumerate(witness):
                    if w is not None:
                        n, ba, la, pa, bb, lb, pb = w
                        Jclear[g] = n @ (tm.point_jacobians(d, bb, pb)[0] - tm.point_jacobians(d, ba, pa)[0])
                entry.update(JPv=JP, JP=tm.to_pose(JP, E), Jput=tm.to_pose(tm.put_jacobian(d, Jshot), E),
                             Jclear=tm.to_pose(Jclear, E), Jshot=tm.to_pose(Jshot, E), Jrw=tm.to_pose(Jrw, E),
                             Rw=d.xmat[tm.wrist].reshape(3, 3).copy(), JS=None)
                if support:
                    JS = np.concatenate([tm.point_jacobians(d, body, entry["S"][rows]) for body, rows in self.sup_rows])
                    entry["JS"] = tm.to_pose(JS, E)
                if com:
                    jac = np.zeros((3, tm.m.nv))
                    mujoco.mj_jacSubtreeCom(tm.m, d, jac, tm.pelvis)
                    entry["Jcom"] = tm.to_pose(jac[:, tm.dofs], E)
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
                    jac[row, pos["f"] + 2:pos["f"] + 3 * self.nc:3] = 1.0
                continue
            if kind == "margin":
                values[row] = float(self.motion_margin_coef[c] @ F[k][:, 2])
                if want_jac:
                    jac[row, pos["f"] + 2:pos["f"] + 3 * self.nc:3] = self.motion_margin_coef[c]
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
            elif kind == "lift":               # |step|^2 <= (s_0 + k_lift mean height)^2 + K (foot loads)
                slide, per_height, exempt = self.lift
                foot = self._foot_of(c)
                load = sum(F[k - 1][cc, 2] + (F[k][cc, 2] if k < self.N else 0.0) for cc in foot)
                step = P[1][c, :2] - P[0][c, :2]
                reach = slide + 0.5 * per_height * (P[0][c, 2] + P[1][c, 2])
                values[row] = float(step @ step) - reach ** 2 - exempt * load
                if want_jac:
                    jac[row, pos["x"]:pos["x"] + nfx] = 2 * (step @ J[1][c, :2]) - reach * per_height * J[1][c, 2]
                    jac[row, pos["xp"]:pos["xp"] + nfx] = -2 * (step @ J[0][c, :2]) - reach * per_height * J[0][c, 2]
                    for cc in foot:
                        jac[row, pos["fp"] + 3 * cc + 2] = -exempt
                        if k < self.N:
                            jac[row, pos["f"] + 3 * cc + 2] = -exempt
        return values, jac

    def _clear_block(self, KT, k, want_jac):
        groups = [i for i, g in enumerate(self.tm.groups) if g[0] != "shot-body" or k < self.r]
        return KT[k]["clear"][groups], (KT[k]["Jclear"][groups] if want_jac else None)

    def _put_block(self, KT, k, want_jac):
        return KT[k]["put"], (KT[k]["Jput"][:, self.tm.hand_x] if want_jac else None)

    # ------------------------------------------------------------------- release & flight
    def release(self, X, dt):
        """Shot position and velocity at release, flight time, landing point, distance past the rim.

        The hand's last push is at knot r - 1 and the arm carries nothing at knot r, so the shot flies
        free from half a step before knot r: its velocity there is its average over the last step,
        (p_r - p_r-1) / dt, plus gravity over that half step. (A backward difference over three knots
        would also credit it with the hand's push over the half step the arm does not pay for.)
        """
        tm, r = self.tm, self.r
        p = [tm.shot_point(tm.fk(X[k])) for k in (r - 1, r)]
        h = float(self.C[r - 1] @ dt)                  # the step into the release (the strike step)
        vel = (p[1] - p[0]) / h + 0.5 * h * tm.gravity
        height = p[1][2] - tm.shot_radius
        flight = (vel[2] + math.sqrt(max(vel[2] ** 2 + 2 * tm.g * height, 1e-12))) / tm.g
        land = p[1][:2] + vel[:2] * flight
        return {"pos": p[1], "vel": vel, "flight_s": flight, "land": land,
                "distance": float(np.linalg.norm(land) - tm.circle_r)}

    def _release_values(self, X, dt):
        tm, r = self.tm, self.r
        rel = self.release(X, dt)
        land = rel["land"]
        out = [land[1] - self.tan_sector * land[0], -land[1] - self.tan_sector * land[0]]
        for j in range(1, self.n_sep + 1):
            d = tm.fk(X[r + j])
            t = float(self.sep_coef[j - 1] @ dt)       # time from the release to knot r + j
            ball = rel["pos"] + rel["vel"] * t + 0.5 * tm.gravity * t ** 2
            rel_wrist = d.xmat[tm.wrist].reshape(3, 3).T @ (ball - tm.shot_point(d))
            out.extend(tm.normals @ rel_wrist)
        if self.kind == "target_distance":
            out.append(rel["distance"])
        return np.array(out)

    def _release_derivatives(self, X, dt, J):
        """release(), with the derivatives of its position p, velocity v, landing point and distance
        with respect to the release block's first columns: x_r-1, x_r and the strike and follow step
        variables. J: the shot point's Jacobians (pose coordinates) at knots r - 1 and r."""
        tm, r = self.tm, self.r
        rel = self.release(X, dt)
        p1, vel, flight, land = rel["pos"], rel["vel"], rel["flight_s"], rel["land"]
        p0 = tm.shot_point(tm.fk(X[r - 1]))
        h = float(self.C[r - 1] @ dt)
        dp = np.zeros((3, 2 * NX + 2))
        dp[:, NX:2 * NX] = J[1]
        dvel = dp.copy()
        dvel[:, :NX] = -J[0]
        dvel /= h
        dvel[:, 2 * NX:] += np.outer(-(p1 - p0) / h ** 2 + 0.5 * tm.gravity, self.C[r - 1, 1:] * self.dt_unit)
        root2 = vel[2] ** 2 + 2 * tm.g * (p1[2] - tm.shot_radius)
        droot = (vel[2] * dvel[2] + tm.g * dp[2]) / math.sqrt(root2) if root2 > 1e-12 else 0.0
        dland = dp[:2] + flight * dvel[:2] + np.outer(vel[:2], (dvel[2] + droot) / tm.g)
        return rel, dp, dvel, dland, land @ dland / np.linalg.norm(land)

    def _release_block(self, X, dt, KT, want_jac):
        """The landing inside the sector (2 rows), the hand moving away from the flying shot over the
        first separation_knots knots (per cradle wall), and with target_distance the distance."""
        values = self._release_values(X, dt)
        if not want_jac:
            return values, None
        tm, r, nw = self.tm, self.r, self.nw
        rel, dp, dvel, dland, ddist = self._release_derivatives(X, dt, (KT[r - 1]["Jshot"], KT[r]["Jshot"]))
        b = next(bb for bb in self.blocks if bb["kind"] == "release")
        jac = np.zeros((len(values), len(b["cols"])))
        width = 2 * NX + 2
        jac[0, :width] = dland[1] - self.tan_sector * dland[0]
        jac[1, :width] = -dland[1] - self.tan_sector * dland[0]
        for j in range(1, self.n_sep + 1):
            kt = KT[r + j]
            t = float(self.sep_coef[j - 1] @ dt)
            ball = rel["pos"] + rel["vel"] * t + 0.5 * tm.gravity * t ** 2
            dball = dp + t * dvel
            dball[:, 2 * NX:] += np.outer(rel["vel"] + tm.gravity * t, self.sep_coef[j - 1, 1:] * self.dt_unit)
            walls = tm.normals @ kt["Rw"].T            # rows: each wall's normal . (R^T (ball - shot))
            rows = slice(2 + (j - 1) * nw, 2 + j * nw)
            jac[rows, :width] = walls @ dball
            col = width + (j - 1) * NX
            jac[rows, col:col + NX] = walls @ (skew(ball - kt["shot"]) @ kt["Jrw"] - kt["Jshot"])
        if self.kind == "target_distance":
            jac[-1, :width] = ddist
        return values, jac

    def _x_dt(self, z):
        X, _, _, _, _, dt = self.unpack(z)
        return X, dt

    def _final_block(self, X, dt, k, KT, want_jac):
        """Over the step into knot k (one of the last finish.rest_knots): squared horizontal CoM
        speed, then the speeds of the pelvis coordinates finish.max_speed bounds (m/s, and rad/s of
        yaw, pitch and roll)."""
        c1, c0 = KT[k]["com"], KT[k - 1]["com"]
        step = float(self.C[k - 1] @ dt)
        v = (c1[:2] - c0[:2]) / step
        values = np.r_[float(v @ v), (X[k, self.end_pelvis] - X[k - 1, self.end_pelvis]) / step]
        if not want_jac:
            return values, None
        ids = self._dt_ids((k - 1,))
        jac = np.zeros((len(values), 2 * NX + len(ids)))
        jac[0, :NX] = -2.0 * v @ KT[k - 1]["Jcom"][:2] / step
        jac[0, NX:2 * NX] = 2.0 * v @ KT[k]["Jcom"][:2] / step
        rows = np.arange(1, len(values))
        jac[rows, self.end_pelvis] = -1.0 / step
        jac[rows, NX + self.end_pelvis] = 1.0 / step
        per_step = -np.r_[2.0 * values[0], values[1:]] / step     # |v|^2 goes as 1/step^2, a speed as 1/step
        for col, i in enumerate(ids):
            jac[:, 2 * NX + col] = per_step * self.C[k - 1, i - self.off["dt"]] * self.dt_unit
        return values, jac

    def _cdot_span(self, k, dt):
        """The time over which capture knot k's CoM velocity is differenced (from the knot before to
        the knot after it, or the last step at the end), and its coefficients on the step variables."""
        coef = self.C[k - 1] + self.C[k] if k < self.N else self.C[k - 1]
        return float(coef @ dt), coef

    def capture_point(self, k, KT, dt):
        """(p_cap, t_c, cdot) at capture knot k: the capture point p_cap = c + cdot t_c over the floor,
        t_c = sqrt(z_c / g), with the CoM velocity cdot by central differences (backward at the last
        knot). KT: _kinematic_terms (the CoM of knots k - 1 .. k + 1)."""
        c = KT[k]["com"]
        span, _ = self._cdot_span(k, dt)
        cdot = (KT[k + 1]["com"] - KT[k - 1]["com"]) / span if k < self.N else (c - KT[k - 1]["com"]) / span
        t_c = math.sqrt(c[2] / self.tm.g)
        return c[:2] + cdot[:2] * t_c, t_c, cdot

    def _capture_block(self, k, dt, z, KT, want_jac):
        """Capture knot k: p_cap - sum_v b_v s_v (2 rows, = 0), sum_v b_v - 1 (= 0) and b_v z_v (<= eps_c):
        the capture point is a weighted mean of support vertices that are on the floor."""
        tm = self.tm
        p_cap, t_c, cdot = self.capture_point(k, KT, dt)
        S, b = KT[k]["S"], z[self.ibeta(k)]
        values = np.r_[p_cap - b @ S[:, :2], b.sum() - 1.0, b * S[:, 2]]
        if not want_jac:
            return values, None
        _, pos = self._capture_columns(k)
        jac = np.zeros((len(values), pos["b"] + self.ns))
        c, Jc = KT[k]["com"], KT[k]["Jcom"]
        span, coef = self._cdot_span(k, dt)
        jac[:2, pos["x"]:pos["x"] + NX] = Jc[:2] + np.outer(cdot[:2], Jc[2]) * 0.5 / math.sqrt(c[2] * tm.g)
        if k < self.N:
            jac[:2, pos["xp"]:pos["xp"] + NX] = -KT[k - 1]["Jcom"][:2] * t_c / span
            jac[:2, pos["xn"]:pos["xn"] + NX] = KT[k + 1]["Jcom"][:2] * t_c / span
        else:
            jac[:2, pos["xp"]:pos["xp"] + NX] = -KT[k - 1]["Jcom"][:2] * t_c / span
            jac[:2, pos["x"]:pos["x"] + NX] += Jc[:2] * t_c / span
        jac[:2, pos["x"]:pos["x"] + NX] -= np.einsum("v,vjn->jn", b, KT[k]["JS"][:, :2])
        for p, dt_id in zip(pos["dt"], pos["dt_ids"]):
            jac[:2, p] = -cdot[:2] * t_c / span * coef[dt_id - self.off["dt"]] * self.dt_unit
        jac[:2, pos["b"]:] = -S[:, :2].T
        jac[2, pos["b"]:] = 1.0
        for v in range(self.ns):
            jac[3 + v, pos["x"]:pos["x"] + NX] = b[v] * KT[k]["JS"][v, 2]
            jac[3 + v, pos["b"] + v] = S[v, 2]
        return values, jac

    def _vel_block(self, X, dt, k, want_jac):
        tm = self.tm
        dtl, dtr, cl, cr = self.knot_dt(k, dt)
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
            for p, dt_id in zip(pos["dt"], pos["dt_ids"]):
                jac[:, p] = -minus / dtl ** 2 / vmax * self.dt_unit * cl[dt_id - self.off["dt"]]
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
        d_dtl = ((plus / dtr - dtr * minus / dtl ** 2) / s - v / s) / vmax * self.dt_unit
        d_dtr = ((-dtl * plus / dtr ** 2 + minus / dtl) / s - v / s) / vmax * self.dt_unit
        for p, dt_id in zip(pos["dt"], pos["dt_ids"]):
            s = dt_id - self.off["dt"]
            jac[:, p] = d_dtl * cl[s] + d_dtr * cr[s]       # each side's step moves with this variable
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
                val, jac = self._dyn_block(z, X, T, F, L, dt, k, want_jac, KT)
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
                val, jac = self._release_block(X, dt, KT, want_jac)
            elif kind == "put":
                val, jac = self._put_block(KT, k, want_jac)
            elif kind == "capture":
                val, jac = self._capture_block(k, dt, z, KT, want_jac)
            else:
                val, jac = self._final_block(X, dt, k, KT, want_jac)
            g[b["start"]:b["start"] + b["size"]] = val
            if want_jac:
                jv.append(jac[b["pr"], b["pc"]])
        return g, (np.concatenate(jv) if want_jac else None)

    def objective_terms(self, z):
        X, T, F, L, hold, dt = self.unpack(z)
        w = self.cfg["objective"]
        prior = sum(self.prior_scale * float(wv @ (X[k] - xh) ** 2)
                    for k, xh, wv in zip(self.keyframe_knots, self.keyframe_x, self.prior_w))
        rate = (w["torque_rate"] * float(np.sum((T[1:] - T[:-1]) ** 2))
                + w["force_rate"] * float(np.sum((F[1:] - F[:-1]) ** 2)))
        integral = self.w_integral * self.torque_integral(T, dt)
        dist = self.release(X, dt)["distance"]
        reach = -dist if self.kind == "max_distance" else 0.0    # a target is a constraint instead
        return {"distance": dist, "prior": prior, "rate": rate, "torque_integral": integral,
                "total": reach + prior + rate + integral}

    def torque_integral(self, T, dt):
        """sum over knots of dt_k sum_j (tau_kj / tau_max_j)^2, in s: the effort over time."""
        return float(self.steps(dt) @ np.sum(T ** 2, axis=1))

    def objective(self, z):
        return self.objective_terms(z)["total"]

    def gradient(self, z):
        X, T, F, L, hold, dt = self.unpack(z)
        w = self.cfg["objective"]
        grad = np.zeros(self.n)
        for k, xh, wv in zip(self.keyframe_knots, self.keyframe_x, self.prior_w):
            grad[self.ix(k)] += 2 * self.prior_scale * wv * (X[k] - xh)
        it0 = self.off["tau"]
        gT = np.zeros_like(T)
        dT = T[1:] - T[:-1]
        gT[1:] += 2 * w["torque_rate"] * dT
        gT[:-1] -= 2 * w["torque_rate"] * dT
        if self.w_integral:
            gT += 2 * self.w_integral * self.steps(dt)[:, None] * T
            squares = np.sum(T ** 2, axis=1)
            grad[self.off["dt"]:self.off["dt"] + 3] += self.w_integral * (self.C.T @ squares) * self.dt_unit
        grad[it0:it0 + self.N * BODY] += gT.ravel()
        dF = F[1:] - F[:-1]
        gF = np.zeros_like(F)
        gF[1:] += 2 * w["force_rate"] * dF
        gF[:-1] -= 2 * w["force_rate"] * dF
        grad[self.off["f"]:self.off["f"] + F.size] += gF.ravel()
        if self.kind == "max_distance":             # -D, exact (_release_derivatives)
            J = []
            for k in (self.r - 1, self.r):
                Jv = self.tm.shot_jacobians(self.tm.fk(X[k], com=True))[0]
                J.append(self.tm.to_pose(Jv, self.tm.euler_rates(X[k])))
            grad[self._release_columns()[:2 * NX + 2]] -= self._release_derivatives(X, dt, J)[4]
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
        if self.on_iteration is not None:
            self.on_iteration(iter_count, obj_value, inf_pr)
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
            elif name == "release" and self.kind == "target_distance":     # its last row is the target
                out["release"], out["target distance"] = float(v[:-1].max()), float(v[-1])
            else:
                out[name] = max(out.get(name, 0.0), float(v.max()) if len(v) else 0.0)
        return out


# ---------------------------------------------------------------------------- initial guess
def initial_guess(problem, durations=None):
    """The keyframe path (src.dynamics.KeyframePath: joints on a cubic spline through the
    keyframes, left foot flat and pivoting between its keyframe spots) on the knots: each keyframe
    at its knot, the knots between two keyframes evenly along the path between them. A keyframe at
    the end is not on the path: after the path's last keyframe the joints move to its pose on a
    cubic in time that starts at the path's speed and arrives at rest, the left foot sliding to
    its spot if it must (with placement free it stays where the throw left it: the plan chooses
    where the robot ends); without one they coast to a stop. Forces from a least-squares fit of
    each knot's base wrench; torques from the joint rows."""
    tm, guess = problem.tm, problem.cfg["initial_guess"]
    durations = durations or guess["starts"][0]
    decay = guess["follow_decay_s"]
    N, keyframes = problem.N, problem.cfg["keyframes"]
    finish = keyframes[-1]["knot"] == "end"
    knots = problem.keyframe_knots[:-1] if finish else problem.keyframe_knots     # those on the path
    h = problem.step_variables(durations)
    steps = problem.C @ h                                       # every interval's step, s
    data = mujoco.MjData(tm.sim)
    kin = H1Kinematics(tm.sim, data)
    path = KeyframePath(tm.sim, data, kin, tm.keyframe_qpos[:len(knots)])
    X = np.zeros((N + 1, NX))
    for k in range(knots[-1] + 1):
        a = max(0, int(np.searchsorted(knots, k)) - 1)          # k lies between keyframes a and a + 1
        w = steps[knots[a]:knots[a + 1]] / steps[knots[a]]     # evenly in time between them
        X[k] = tm.pose(path.qpos(a + w[:k - knots[a]].sum() / w.sum()))
    margin = problem.cfg["limits"]["joint_margin_rad"] + 1e-3
    if knots[-1] < N:
        s = float(path.length)                                   # the path's last keyframe
        ends = [KEYFRAME_KNOTS.index(kf["knot"]) for kf in keyframes[len(knots) - 2:len(knots)]]
        last = sum(durations[name] for name in SEGMENTS[ends[0]:ends[1]])    # its last piece, in s
        joints_end, speed, foot = path.joints(s), path.joints(s, 1) / last, path.foot(s)
        if finish:
            span = sum(durations[name] for name in SEGMENTS[ends[1]:])        # to the end keyframe, in s
            goal = tm.keyframe_qpos[-1]
            foot_goal = foot                                     # placement free: the foot stays put
            if keyframes[-1].get("placement", "pulled") == "pulled":
                data.qpos[:] = goal
                mujoco.mj_kinematics(tm.sim, data)
                body = kin.left_foot_body_id
                turn = heading(data.xmat[body].reshape(3, 3)) - foot[3]
                foot_goal = np.r_[data.xpos[body], foot[3] + math.remainder(turn, 2 * math.pi)]
        for k in range(knots[-1] + 1, N + 1):
            t = float(steps[knots[-1]:k].sum())                  # time since the path's last keyframe
            if finish:                                           # cubic Hermite: path speed -> at rest
                u = t / span
                joints = (joints_end + speed * span * (u - 2 * u ** 2 + u ** 3)
                          + (goal[tm.qadr] - joints_end) * (3 * u ** 2 - 2 * u ** 3))
                spot = foot + (foot_goal - foot) * (3 * u ** 2 - 2 * u ** 3)
            else:
                joints, spot = joints_end + speed * decay * (1 - math.exp(-t / decay)), foot
            data.qpos[:] = path.template
            data.qpos[tm.qadr] = np.clip(joints, tm.q_lo + margin, tm.q_hi - margin)
            kin.ground_from_stance_foot("left", spot[:3], spot[3])
            X[k] = tm.pose(data.qpos)
    X[:, 3] = np.unwrap(X[:, 3])
    X[:, 6:] = np.clip(X[:, 6:], tm.q_lo + margin, tm.q_hi - margin)
    z = np.zeros(problem.n)
    z[problem.off["x"]:problem.off["x"] + (N + 1) * NX] = X.ravel()
    z[problem.off["dt"]:problem.off["dt"] + 3] = h / problem.dt_unit
    X, T, F, L, hold, dt = problem.unpack(z)          # views into z
    P = [tm.corners(tm.fk(x)) for x in X]
    for k in list(range(N)) + ["hold", "settle"]:
        _fit_forces(problem, z, X, T, F, L, hold, dt, P, k)
    _fit_capture(problem, z)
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
    old = plan["forces"] / tm.weight
    old_points = load_run(run_dir)[0]["feet"]["points"]    # that plan's own sole points, matched by name
    F[:] = 0.0
    for i, name in enumerate(old_points):
        if name in tm.points:
            j = tm.points.index(name)
            F[:, j], F[:, problem.per_foot + j] = old[:, i], old[:, len(old_points) + i]
    L[:] = plan["cradle_forces"] / tm.shot_weight
    steps = np.diff(plan["t"])                         # the step variables that fit its steps best
    z[problem.off["dt"]:problem.off["dt"] + 3] = np.linalg.lstsq(problem.C, steps, rcond=None)[0] / problem.dt_unit
    X, T, F, L, hold, dt = problem.unpack(z)
    P = [tm.corners(tm.fk(x)) for x in X]
    for k in ("hold", "settle"):
        _fit_forces(problem, z, X, T, F, L, hold, dt, P, k)
    _fit_capture(problem, z)
    lb, ub = problem.lb, problem.ub
    return np.clip(z, np.where(np.isfinite(lb), lb, -1e19), np.where(np.isfinite(ub), ub, 1e19))


def _fit_forces(problem, z, X, T, F, L, hold, dt, P, k):
    """Least-squares cradle and floor forces for one knot (or the start hold, or the end
    stance), then the joint torques."""
    tm, hand, feet = problem.tm, problem.cfg["hand"], problem.cfg["feet"]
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
        lo[tm.palm] = hand["min_palm_force_n"] / tm.shot_weight
        hi = np.minimum(tm.caps / tm.shot_weight, hand["max_wall_force_shot_weights"])
        lam[:] = lsq_linear(dirs, need, bounds=(lo, hi)).x
    term, parts = problem._contact_terms(np.zeros((problem.nc, 3)), lam if carry else None, True)
    wrench = (base + term)[:6]
    near = corners[:, 2] < problem.cfg["initial_guess"]["touch_height_m"]
    if near.any():
        jc = parts["jc"]
        cols = [c for c in range(problem.nc) if near[c]]
        A = np.column_stack([jc[c][:, :6].T[:, i] * tm.weight for c in cols for i in range(3)])
        fh, fv = feet["max_point_force"]["horizontal"], feet["max_point_force"]["vertical"]
        lo = np.tile([-fh, -fh, 0.0], len(cols))
        hi = np.tile([fh, fh, fv], len(cols))
        sol = lsq_linear(A, wrench, bounds=(lo, hi)).x
        f[:] = 0.0
        for j, c in enumerate(cols):
            f[c] = sol[3 * j:3 * j + 3]
    term, _ = problem._contact_terms(f, lam if carry else None)
    tau[:] = np.clip((base + term)[6:] / tm.tau_max, -problem.tau_frac, problem.tau_frac)


def _fit_capture(problem, z):
    """The support-vertex weights of each capture knot: the capture point as the nearest weighted
    mean (least squares, weights in [0, 1] summing to one) of the vertices near the floor."""
    if not problem.capture_knots:
        return
    X, dt = problem._x_dt(z)
    KT = problem._kinematic_terms(X, False)
    for k in problem.capture_knots:
        p_cap = problem.capture_point(k, KT, dt)[0]
        S = KT[k]["S"]
        near = np.nonzero(S[:, 2] < problem.cfg["initial_guess"]["touch_height_m"])[0]
        near = near if len(near) else np.arange(problem.ns)
        A = np.vstack([S[near, :2].T, np.ones(len(near))])
        b = np.zeros(problem.ns)
        b[near] = lsq_linear(A, np.r_[p_cap, 1.0], bounds=(0.0, 1.0)).x
        z[problem.ibeta(k)] = b


# ---------------------------------------------------------------------------------- solving
def solve(problem, z0, rounds=None, log_file=None, say=print, step=None):
    """Continuation over the settings' rounds; each round warm-starts IPOPT from the last.
    say(text) reports the start and end of each round (None: nothing). step(round, iteration,
    distance, objective, infeasibility), if given, is called at every IPOPT iteration with the
    current iterate's distance past the rim; rounds count from 1 (the progress bars of optimize)."""
    import cyipopt
    rounds = rounds or problem.cfg["rounds"]
    options = problem.cfg["solver"]
    say = say or (lambda text: None)
    z, mult, info = z0.copy(), None, None
    history = []
    for i, rnd in enumerate(rounds):
        problem.set_round(rnd)
        nlp = cyipopt.Problem(n=problem.n, m=problem.m_rows, problem_obj=problem,
                              lb=problem.lb, ub=problem.ub, cl=problem.cl, cu=problem.cu)
        for key, value in {**options["ipopt"], "max_iter": int(rnd["max_iter"]), "tol": float(rnd["tol"])}.items():
            nlp.add_option(key, value)
        if log_file:
            nlp.add_option("output_file", f"{log_file}.round{i + 1}.txt")
            nlp.add_option("file_print_level", int(options["log_print_level"]))
        if mult is not None:                         # start from the previous round's solution
            for key, value in options["warm_start"].items():
                nlp.add_option(key, value)
        if step is not None:
            def report(iteration, objective, infeasibility, nlp=nlp, number=i + 1):
                x = nlp.get_current_iterate(scaled=False)["x"]
                step(number, iteration, problem.release(*problem._x_dt(x))["distance"], objective, infeasibility)
            problem.on_iteration = report
        say(f"round {i + 1}/{len(rounds)}: keyframe pull x{rnd['keyframe_scale']}, "
            f"complementarity {rnd['complementarity']:.0e}, slip {rnd['slip']:.0e}")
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
        say(f"round {i + 1}: {history[-1]['message']}  distance {terms['distance']:.3f} m  "
            f"({history[-1]['iterations']} iterations, {history[-1]['seconds']} s)")
    problem.on_iteration = None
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
        marks = "".join(POINT_MARKS[name] for name in tm.points)
        left = "".join(marks[c] if loaded[k, c] else "." for c in range(problem.per_foot))
        right = "".join(marks[c] if loaded[k, problem.per_foot + c] else "." for c in range(problem.per_foot))
        phases.append(f"{t[k]:.3f}s L[{left}] R[{right}]")
    gaps = []                            # how far the plan is from each keyframe at its knot
    for kf, k, xh in zip(problem.cfg["keyframes"], problem.keyframe_knots, problem.keyframe_x):
        joint_deg = np.degrees(np.abs(X[k, 6:] - xh[6:]))
        gaps.append({"file": kf["file"], "knot": kf["knot"], "k": k,
                     "pelvis_xy_m": round(float(np.linalg.norm(X[k, :2] - xh[:2])), 3),
                     "pelvis_height_m": round(float(X[k, 2] - xh[2]), 3),
                     "joints_rms_deg": round(float(np.sqrt(np.mean(joint_deg ** 2))), 1),
                     "largest_joint_gaps_deg": {names[j]: round(float(joint_deg[j]), 1)
                                                for j in np.argsort(-joint_deg)[:4]}})
    steps = problem.steps(dt)
    last = (X[problem.N] - X[problem.N - 1]) / steps[-1]   # how still the plan ends (finish.max_speed)
    end_f = problem.settle(z)[1][:, 2]
    end = {"joint_speed_rad_s": round(float(np.abs(last[6:]).max()), 3),
           "pelvis_speed_m_s": round(float(np.linalg.norm(last[:3])), 3),
           "pelvis_turn_rad_s": round(float(np.abs(last[3:6]).max()), 3),
           "highest_sole_point_mm": round(1000 * float(tm.corners(tm.fk(X[problem.N]))[:, 2].max()), 1),
           "left_share": round(float(end_f[:problem.per_foot].sum() / max(end_f.sum(), 1e-9)), 3)}
    return {
        "durations_s": {"turn": round(float(t[problem.na]), 4), "strike": round(float(t[problem.r] - t[problem.na]), 4),
                        "follow": round(float(t[-1] - t[problem.r]), 4), "release_time_s": round(float(t[problem.r]), 4)},
        "steps_ms": {**{name: round(1000 * float(h), 2) for name, h in zip(SEGMENTS, dt)},   # the step variables
                     "largest_neighbour_ratio": round(float(np.max(np.maximum(steps[1:] / steps[:-1], steps[:-1] / steps[1:]))), 2)},
        "release": {"pos_m": np.round(rel["pos"], 3).tolist(), "vel_m_s": np.round(vel, 3).tolist(),
                    "speed_m_s": round(float(np.linalg.norm(vel)), 3),
                    "elevation_deg": round(elevation_deg(vel), 1),
                    "azimuth_deg": round(azimuth_deg(vel), 1),
                    "flight_s": round(rel["flight_s"], 3)},
        "landing": {"xy_m": np.round(land, 3).tolist(),
                    "sector_angle_deg": round(azimuth_deg(land), 2),
                    "distance_past_rim_m": round(rel["distance"], 3),
                    **({"target_distance_m": problem.cfg["objective"]["target_distance_m"]}
                       if problem.kind == "target_distance" else {})},
        "torque_integral_s": round(problem.torque_integral(T, dt), 4),    # the effort over time, unweighted
        "busiest_motors": {names[j]: round(float(tau_frac[j] / problem.tau_frac[j]), 3) for j in top},
        "fastest_joints": {names[j]: round(float(speed_frac[j]), 3) for j in np.argsort(-speed_frac)[:6]},
        "palm_force_n": [round(float(v), 1) for v in L[:, tm.palm] * tm.shot_weight],
        "feet_loaded_corners": phases[::max(1, problem.N // 18)],
        "keyframe_gaps": gaps,
        "end": end,
        "objective": {k: round(v, 5) for k, v in problem.objective_terms(z).items()},
        "violations": {k: float(f"{v:.3g}") for k, v in problem.violations(z).items()},
    }


def save_solution(problem, z, out_dir, extra=None):
    """Write plan.npz (everything needed to replay it), summary.json, config.yaml and cradle.json."""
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
    mujoco.mj_differentiatePos(tm.m, tm._diff, problem.steps(dt)[-1], qpos[-2], qpos[-1])
    vel[problem.N] = tm._diff[tm.dofs]
    np.savez(out_dir / "plan.npz", z=z, t=t, qpos=qpos, vel=vel, tau=T * tm.tau_max,
             forces=F * tm.weight, cradle_forces=L * tm.shot_weight, hold_tau=hold[0] * tm.tau_max,
             settle_tau=problem.settle(z)[0] * tm.tau_max,
             release_knot=problem.r, dofs=tm.dofs)
    summary = summarize(problem, z)
    if extra:
        summary.update(extra)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "cradle.json").write_text(json.dumps(tm.cradle, indent=2) + "\n")
    dump_yaml(problem.cfg, out_dir / "config.yaml")     # --config this file to repeat the run
    return summary


# ------------------------------------------------------------------------- several starts
def _run_start(args):
    """One start, in its own process: build the problem, guess, solve, save. Its progress goes to
    the main process through the queue, as (start, "line", text) and (start, "step", (round,
    iteration, distance, infeasibility))."""
    index, durations, config, cradle, keyframe_qpos, out_dir, queue = args
    say = lambda text: queue.put((index, "line", f"[start {index}] {text}"))
    step = lambda *values: queue.put((index, "step", values))
    model = ThrowModel(cradle, config, keyframe_qpos)
    problem = ThrowProblem(model, config)
    z0 = guess_from_plan(problem, durations["warm"]) if "warm" in durations else initial_guess(problem, durations)
    run_dir = Path(out_dir) / f"start_{index:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    say(f"{durations}: initial distance {problem.objective_terms(z0)['distance']:.3f} m")
    z, info, history = solve(problem, z0, log_file=str(run_dir / "ipopt"), say=say, step=step)
    summary = save_solution(problem, z, run_dir, {"start": index, "start_durations_s": durations,
                                                   "rounds": history})
    worst = max(summary["violations"], key=summary["violations"].get)
    say(f"done: {summary['landing']['distance_past_rim_m']} m past the rim, effort {summary['torque_integral_s']} s, "
        f"largest violation {summary['violations'][worst]:.1e} ({worst}); {run_dir}")
    queue.put((index, "done", summary["landing"]["distance_past_rim_m"]))
    return index, summary


def _progress_bars(queue, futures, rounds, show_objective=False):
    """While the starts run: one bar per start over the IPOPT iterations of all its rounds (a round
    that converges early jumps to the next), with the round, the planned distance (and the
    objective, when it is not just the distance) and the infeasibility; the starts' report lines
    are printed above the bars. Without a terminal (output to a file) there are no bars, only the
    lines."""
    from queue import Empty
    from tqdm import tqdm
    before = np.cumsum([0] + [int(r["max_iter"]) for r in rounds])       # iterations before each round
    bars = [tqdm(total=int(before[-1]), desc=f"start {i}", position=i, unit="it", smoothing=0.0,
                 dynamic_ncols=True, disable=None) for i in range(len(futures))]
    while True:
        try:
            index, kind, value = queue.get(timeout=0.5)
        except Empty:
            if all(f.done() for f in futures):
                break
            continue
        bar = bars[index]
        if kind == "line":
            tqdm.write(value)
        elif kind == "step":
            number, iteration, distance, objective, infeasibility = value
            shown = f", objective {objective:.4f}" if show_objective else ""
            bar.set_postfix_str(f"round {number}/{len(rounds)}, {distance:.3f} m{shown}, "
                                f"infeasibility {infeasibility:.1e}", refresh=False)
            bar.update(int(before[number - 1]) + iteration - bar.n)
        else:
            bar.set_postfix_str(f"done, {value} m", refresh=False)
            bar.update(bar.total - bar.n)
    for bar in bars:
        bar.close()


def optimize(out_dir, starts=None, config=None, workers=None):
    """Measure the cradle, then solve from several start timings in parallel, with a progress bar
    per start; keep the best."""
    from multiprocessing import Manager
    config = check_config(config or default_config())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Measuring the shot cradle from the start keyframe's hold...", flush=True)
    cradle = measure_cradle(config)
    sim = mujoco.MjModel.from_xml_path(scene_path(config))
    keyframe_qpos = [q.tolist() for q in keyframe_poses(sim, keyframe_files(config))]
    starts = starts or [dict(config["initial_guess"]["starts"][0])]
    jobs = [(i, s, config, cradle, keyframe_qpos, str(out_dir)) for i, s in enumerate(starts)]
    workers = workers or min(len(jobs), max(1, (os.cpu_count() or 2) - 1))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"        # the workers multiply many small matrices: threads only add overhead
    with Manager() as manager, ProcessPoolExecutor(max_workers=workers) as pool:
        queue = manager.Queue()
        futures = [pool.submit(_run_start, job + (queue,)) for job in jobs]
        _progress_bars(queue, futures, config["rounds"], show_objective=config["objective"]["kind"] != "max_distance")
        results = [f.result() for f in futures]
    def score(item):                 # feasible first; then the farthest, or for a target the least objective
        v = item[1]["violations"]
        ok = max(v.values()) < config["selection"]["max_violation"]
        if config["objective"]["kind"] == "max_distance":
            return (ok, item[1]["landing"]["distance_past_rim_m"])
        return (ok, -item[1]["objective"]["total"])
    best = max(results, key=score)
    (out_dir / "best.json").write_text(json.dumps({"best_start": best[0], "results": {
        i: {"distance_past_rim_m": s["landing"]["distance_past_rim_m"], "objective": s["objective"]["total"],
            "torque_integral_s": s["torque_integral_s"], "violations": s["violations"]}
        for i, s in results}}, indent=2))
    print(f"Best: start {best[0]}, {best[1]['landing']['distance_past_rim_m']} m past the rim, "
          f"objective {best[1]['objective']['total']}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description="Whole-body trajectory optimization of the standing put.")
    parser.add_argument("--config", help="config, YAML (default: configs/throw/optimization.yaml); with --play / "
                                         "--view, its playback section replaces the run's own")
    solving = parser.add_argument_group("solve")
    solving.add_argument("--out", help="output folder (default: the config's output.dir); "
                                       "with --export, the pose file to write")
    solving.add_argument("--starts", type=int, help="use the first N start timings of the config (default: all)")
    solving.add_argument("--workers", type=int, help="parallel processes (default: one per start, up to cores - 1)")
    solving.add_argument("--warm", metavar="RUN_DIR", action="append", default=[],
                         help="also start from an earlier solution (same knots); repeatable")
    solved = parser.add_argument_group("a solved run (src/playback.py)")
    solved.add_argument("--play", metavar="RUN_DIR", help="MuJoCo physics rollout of a solved plan, with pictures")
    solved.add_argument("--view", metavar="RUN_DIR", help="watch the physics rollout (use mjpython on macOS)")
    solved.add_argument("--list", metavar="RUN_DIR", help="print every knot's time, foot spots and loads")
    solved.add_argument("--export", metavar="RUN_DIR", help="write one knot (--knot) as a keyframe pose file (--out)")
    solved.add_argument("--knot", type=int, help="the knot --export writes")
    solved.add_argument("--plant", choices=("right", "left"), default="right", help="the foot the exported file plants")
    solved.add_argument("--no-balance", action="store_true",
                        help="export with balance_solve.on false (an in-motion snapshot)")
    solved.add_argument("--overwrite", action="store_true", help="let --export replace an existing file")
    args = parser.parse_args()
    if args.play or args.view or args.list or args.export:
        from . import playback
        if args.list:
            print(playback.PlanMoments(args.list).table())
        if args.export:
            if args.knot is None or args.out is None:
                parser.error("--export needs --knot K and --out FILE")
            playback.export_pose(args.export, args.knot, args.out, args.plant, not args.no_balance, args.overwrite)
        if args.play or args.view:
            settings = playback.playback_settings(load_optimization(args.config), args.config) if args.config else None
            if args.play:
                playback.play(args.play, settings)
            else:
                playback.view(args.view, settings)
        return
    config = check_config(load_optimization(args.config))
    timings = config["initial_guess"]["starts"]
    count = len(timings) if args.starts is None else max(0, args.starts)
    starts = [dict(t) for t in timings[:count]] + [{"warm": str(Path(w).resolve())} for w in args.warm]
    out = args.out or str(repo_path(config["output"]["dir"]))
    optimize(out, starts or [dict(timings[0])], config, args.workers)


if __name__ == "__main__":
    main()
