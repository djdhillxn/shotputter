"""
traj_opt.py
-----------
Whole-body trajectory optimization of the standing put. The H1-2 starts at rest in the start
stance, turns, strikes, releases the shot, follows through and comes to rest, and the shot lands
as far past the rim as possible, inside the sector.

The robot is MuJoCo's own model with contacts switched off in the equations of motion: floor and
hand forces are decision variables instead, so the solver chooses them. Time has three phases,
"turn" (start stance to the turned keyframe), "strike" (to release) and "follow" (after release,
until at rest), and their durations are decision variables too: each phase's knots sit at fixed
fractions of it, so the solver stretches or shrinks a whole phase, and the knots only say where
the motion is checked. Knots k = 0..N, release at knot r. The shot rides in the hand's cradle for
k < r and flies ballistically from k = r. Keyframes (pose files) pull the plan toward human poses
at the phase ends: start, end_of_turn, release and end (k = 0, N_1, r, N), the start one always,
the others as the config lists them.

  variables   x_k    = [pelvis x, y, z, yaw, pitch, roll, 27 body joint angles]   (k = 0..N)
              tau_k  = 27 joint torques                                          (k < N)
              f_kc   = floor force at sole point c (feet.points, 7 per foot)      (k < N)
              lam_ki = push of cradle wall i on the shot (palm, thumb, fingers)   (k < r)
              T_1..3 = the duration of each phase (its steps: dt_k = rho_k T_p, rho_k the share of
                       its phase that step k takes), a static hold (tau, f, lam) at x_0 and a static
                       end stance (tau, f) at x_N
              b_kv   = weight of support vertex v in the capture point (finish.capture_knots)

  minimize    -D + w_kf sum_a |x_ka - xhat_a|^2_Qa + w_E sum_k dt_k |tau_k/tau_max|^2
              + w_rel (T_turn + T_strike) + w_rec T_follow
              + sum_{k != r} (w_dtau |d(tau/tau_max)_k|^2 + w_df |d(f/mg)_k|^2) / rho_k-1
              D = |p_land| - R (distance past the rim); the release state is the shot at knot r,
              free from half a step before it: (p_r - p_r-1)/dt + g dt/2. w_rel prices the time
              until the release, w_rec the recovery after it (the shot's flight costs nothing). The
              rates (d_k: from knot k - 1 to k) are per unit of each phase's progress, so neither the
              knot count nor the phase's length changes what they measure, and skip the release step,
              where the arm's load drops at once. That is objective.kind max_distance;
              target_distance adds |D - D*| <= delta and minimizes E plus optional rate
              regularization in the final round. Earlier rounds also use keyframe guidance;
              neither round prices time. Report and physically rank by unregularized E.

  subject to  M(q) a + c(q, v) - passive + J_s^T F_h - sum_c J_c^T f_c = [0_6; tau]    (mj_inverse)
              m_s (p_s'' - g) = F_h = R_hand sum_i lam_i n_i,  0 <= lam_i <= cap_i (a finger's strength)
              f_cz >= 0, |f_cxy| <= mu f_cz, f_cz z_c <= eps_c,
              (f_cz,k-1 + f_cz,k) |dp_cxy dt_ref / dt|^2 <= eps_s (at N only the previous force)
              z_c >= 0 and |dp_cxy dt_ref / dt| <= s_0 + k_lift zbar_c: a sole point moves sideways
              only as fast as its mean height allows, so a foot lifts to move and sets down from above
              (feet.slip_reference_step_s: dt_ref, null uses the old per-interval displacement)
              (z, circle and lift rows at the outline points: tip, the middle of the tip+-y edge, follows)
              floor load inside the support band; each loaded foot's centre of pressure inside the
              outline of its sole points (but for the front edge, so a foot may stand on its tip)
              joint ranges; |qdot| <= URDF speed; |tau| <= kappa s tau_max (per joint; s the motors'
              strength, robot.motor_strength, which the physics playback holds every body motor to)
              body-part and carried-shot clearances >= margin
              sole points inside the circle; landing inside the sector
              put from the shoulder: the shot starts at the neck (within d_neck of it) and until release
              stays at or above its start height relative to the neck and never goes behind the line
              of the shoulders
              after release the hand moves away from the shot, and over the last finish.recovery_knots
              intervals both feet share load (>= finish.min_foot_share): the free foot lands and the
              robot decelerates to rest; over the last finish.capture_knots knots the capture point
              p_cap = c + cdot sqrt(z_c / g) stays inside the feet on the floor, each sole's outline
              shrunk by finish.capture_margin_m (a weighted mean of its vertices, b_kv z_kv <= eps_c):
              from there on the robot could stop where it stands; optionally (finish.min_stance_width_m)
              the end stance's feet that far apart sideways
              x_0 and x_N are still stances (src/stance.py: StanceModel.static_rows) on two flat feet,
              each loaded foot's centre of pressure feet.cop_margin_m.still inside its sole, within
              feet.still_friction; x_0 holds the shot, the plan leaves it at rest (v_0 = 0) and arrives
              in x_N at rest (x_{N-2} = x_{N-1} = x_N), the weight split within finish.end_left_share.
              This is the formulation of the 2026-11-26 rock_solid_finish runs, all three of which stood.

Every number (knots, bounds, margins, weights, rounds, solver options, keyframe files) is in
configs/trajopt/optimization.yaml; the problem in equations is the section "Trajectory Optimization"
of final_paper/cs580_robotics_the_final_one.tex. Velocities and accelerations are central
differences of the poses, and no step may grow past time.max_step_ms, so that nothing can happen
unseen between knots (summary.json's between_knots check catches a plan that hides motion there
anyway). The cradle walls and their strength are measured from the physical hold of the start
keyframe (measure_cradle).

A solved run (RUN_DIR) holds plan.npz, summary.json, config.yaml (the config it was solved with,
its playback section that of its latest play; --config it to repeat the run) and cradle.json (the
measured cradle). The physics playback and the pose-file export of a run are in src/playback.py.

    python -m src.traj_opt [--config FILE]                # solve from the keyframes, several starts
    python -m src.traj_opt --play RUN_DIR [--config FILE] # MuJoCo physics rollout of a plan, pictures
    python -m src.traj_opt --play-candidates RUN_DIR       # replay all kept plans: the solver's unless it fails
    python -m src.traj_opt --video RUN_DIR [RUN_DIR ...]   # film played runs again (throw.mp4), simulating nothing
    mjpython -m src.traj_opt --view RUN_DIR               # watch that rollout
    python -m src.traj_opt --list RUN_DIR                 # every knot: time, feet, loads
    python -m src.traj_opt --export RUN_DIR --knot 10 --out configs/waypoints/MY_POSE.json
"""

import argparse
import heapq
import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import lsq_linear
from scipy.spatial import ConvexHull, QhullError

from .configuration import (candidate_settings, clearance_feasibility_ok, clearance_settings,
                            contact_feasibility_ok, contact_scales, dump_yaml,
                            load_optimization, load_yaml, repo_path, target_final_rate_scale,
                            terminal_tilt_feasibility_ok)
from .dynamics import KeyframePath, keyframe_poses, urdf_velocity_limits
from .kinematics import H1Kinematics
from .shot import SHOT_DIAMETER_M, SHOT_RULES, ballistic_flight
from .stance import BODY, FLAT_POINTS, NX, StanceModel, self_collision_pairs, static_forces
from .utils import azimuth_deg, descends, elevation_deg, skew

ROOT = Path(__file__).resolve().parents[1]
POINT_MARKS = {"tip+y": "F", "tip-y": "F", "toe+y": "T", "toe-y": "T", "heel+y": "H", "heel-y": "H",
               "tip": "P"}                                       # summary.json: F(ront) T(oe) H(eel) P(ivot)
SOLVE_POINTS = (("tip+y", "tip-y", "heel+y", "heel-y"), ("toe+y", "toe-y", "tip"))   # required, optional
SEGMENTS = ("turn", "strike", "follow")                          # the three phases, each with its duration
KEYFRAME_KNOTS = ("start", "end_of_turn", "release", "end")      # the phase ends: k = 0, N_1, r, N
KEYFRAME_KEYS = ("file", "knot", "joint_scale")                  # of one keyframe; the first two needed
OBJECTIVE_KINDS = ("max_distance", "target_distance")           # objective.kind
TIME_UNIT_S = 0.1                                                # solver scaling of phase duration variables
FD_STEP = 1e-6                                                   # central difference step of StanceModel.pose_columns
PELVIS_HEIGHT_M = (0.5, 1.3)                                     # the pelvis's height range at every knot
PELVIS_TILT_RAD = 0.9                                            # and its pitch and roll
REST_KNOTS = 2                                                   # the plan arrives at rest over its last 2 steps
# rounds[].slip is the load at both ends of a step times squared reference-step displacement
# (weight x m^2), equivalent to the old sliding-step budget when dt == dt_ref, as
# in every run that stood; from this up (the weight x m values 1e-3, 3e-4, 1e-4 of the evening of
# 2026-11-27) a loaded foot could slide millimetres a step, and a config with one is refused
SLIP_CEILING = 1e-5
KEEP_BEST = 20                                                   # the last round's best feasible iterates solve() keeps
# Everything else (knots, bounds, margins, weights, rounds, solver options, files) is in
# configs/trajopt/optimization.yaml.


def default_config():
    """configs/trajopt/optimization.yaml"""
    return load_optimization()


def check_config(config):
    """Reject a config this version of the optimizer cannot solve as written."""
    contact_scales(config)
    candidate_settings(config)
    clearance_settings(config)
    target_final_rate_scale(config)
    knots = [kf.get("knot") for kf in config["keyframes"]]
    order = [KEYFRAME_KNOTS.index(k) for k in knots if k in KEYFRAME_KNOTS]
    if (len([k for k in knots if k != "end"]) < 2 or knots[0] != "start" or len(order) != len(knots)
            or order != sorted(set(order))):
        raise ValueError(f"keyframes: at most one at each of {list(KEYFRAME_KNOTS)}, in this order, the first at "
                         f"start, and two or more besides one at end (the initial guess follows the path through "
                         f"them); not {knots}")
    for kf in config["keyframes"]:
        problems = ([f"unknown key {key!r}" for key in kf if key not in KEYFRAME_KEYS]
                    + [f"no {key!r}" for key in KEYFRAME_KEYS[:2] if key not in kf])
        if problems:
            raise ValueError(f"keyframes: {kf.get('file', kf)}: " + ", ".join(problems))
    points = list(config["feet"]["points"])
    required, optional = SOLVE_POINTS
    if len(set(points)) != len(points) or not set(required) <= set(points) <= set(required + optional):
        raise ValueError(f"feet.points: {list(required)} and optionally {list(optional)}, each once")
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
    whole = lambda value: isinstance(value, int) and not isinstance(value, bool) and value >= 0
    timing = config["time"]
    knots, fine = timing["knots"], timing["fine"]
    if (set(knots) != set(SEGMENTS) or not all(whole(v) and v >= 2 for v in knots.values())
            or knots["follow"] < 3):
        raise ValueError(f"time.knots: whole numbers turn >= 2, strike >= 2, follow >= 3, not {knots}")
    for name in SEGMENTS:
        bounds, step = timing["durations_s"].get(name), timing["max_step_ms"].get(name)
        if not (isinstance(bounds, list) and len(bounds) == 2 and all(number(v) for v in bounds)
                and 0 < bounds[0] < bounds[1] and number(step) and step > 0):
            raise ValueError(f"time: {name} needs durations_s [lowest, longest] with 0 < lowest < longest and "
                             f"max_step_ms > 0, not {bounds!r} and {step!r}")
    if (set(fine) != {"ratio", "into_strike", "after_release", "out_of_strike"} or not number(fine["ratio"])
            or fine["ratio"] < 1 or not all(whole(fine[key]) for key in ("into_strike", "after_release", "out_of_strike"))
            or fine["into_strike"] >= knots["turn"] or fine["after_release"] + fine["out_of_strike"] >= knots["follow"]):
        raise ValueError("time.fine: ratio >= 1 and whole numbers into_strike (fewer than the turn knots) and "
                         f"after_release + out_of_strike (together fewer than the follow knots), not {fine}")
    for key in ("time_to_release", "recovery_time", "torque_rate", "force_rate"):
        if not (number(objective.get(key)) and objective[key] >= 0):
            raise ValueError(f"objective.{key}: a nonnegative number, not {objective.get(key)!r}")
    by_joint = config["limits"].get("joint_margin_rad_by_joint")
    if by_joint is not None and not (isinstance(by_joint, list)
                                     and all(isinstance(item, (list, tuple)) and len(item) == 2
                                             and isinstance(item[0], str) and number(item[1]) and item[1] >= 0
                                             for item in by_joint)):
        raise ValueError(f"limits.joint_margin_rad_by_joint: list of [name, rad >= 0], not {by_joint!r}")
    recovery_torque_settings(config)
    follow, finish = knots["follow"], config["finish"]
    rest = finish.get("rest_knots", REST_KNOTS)
    if not (whole(rest) and 2 <= rest < follow):
        raise ValueError("finish.rest_knots: at least 2 and fewer than the follow knots")
    for key in ("max_pelvis_tilt_deg", "max_trunk_tilt_deg"):
        value = finish.get(key)
        if value is not None and not (number(value) and math.isfinite(value) and 0 < value < 90):
            raise ValueError(f"finish.{key}: null or finite degrees in (0, 90)")
    if type(config.get("selection", {}).get("screen_between_knots", False)) is not bool:
        raise ValueError("selection.screen_between_knots: boolean required")
    rec, min_share = finish["recovery_knots"], finish.get("min_foot_share")
    if not (whole(rec) and rec <= follow):
        raise ValueError(f"finish.recovery_knots: a whole number from 0 (off) to the follow knots ({follow}), not {rec!r}")
    if rec and not (number(min_share) and 0 < min_share < 0.5):
        raise ValueError(f"finish.recovery_knots needs 0 < finish.min_foot_share < 0.5, not {min_share!r}")
    capture, margin = finish["capture_knots"], finish["capture_margin_m"]
    if not (whole(capture) and capture <= follow):
        raise ValueError(f"finish.capture_knots: a whole number from 0 (off) to the follow knots ({follow}), not {capture!r}")
    if capture and not (number(margin) and margin >= 0):
        raise ValueError(f"finish.capture_knots needs finish.capture_margin_m >= 0, not {margin!r}")
    width = finish["min_stance_width_m"]
    if width is not None and not (number(width) and width >= 0):
        raise ValueError(f"finish.min_stance_width_m: null (off) or a distance >= 0, not {width!r}")
    end_share = finish["end_left_share"]
    if end_share is not None and not (isinstance(end_share, (list, tuple)) and len(end_share) == 2
                                      and all(number(v) for v in end_share)
                                      and 0.0 <= end_share[0] < end_share[1] <= 1.0):
        raise ValueError(f"finish.end_left_share: null or [low, high] with 0 <= low < high <= 1, not {end_share!r}")
    neck = config["rules"]["shot_at_neck_m"]
    if not (number(neck) and neck > 0):
        raise ValueError(f"rules.shot_at_neck_m: a distance > 0, not {neck!r}")
    reference_step = config["feet"].get("slip_reference_step_s")
    if reference_step is not None and not (number(reference_step) and math.isfinite(reference_step)
                                           and reference_step > 0):
        raise ValueError("feet.slip_reference_step_s: finite positive seconds or null (legacy per-step limits)")
    lift = config["feet"]["lift_to_move"]
    if lift is not None and (set(lift) != {"slide_m", "per_height"} or not all(number(v) for v in lift.values())
                             or lift["slide_m"] <= 0 or lift["per_height"] < 0):
        raise ValueError(f"feet.lift_to_move: null (off) or {{slide_m > 0, per_height >= 0}}, not {lift!r}")
    for i, rnd in enumerate(config["rounds"]):
        slip = rnd.get("slip")
        if not (number(slip) and 0 < slip < SLIP_CEILING):
            raise ValueError(f"rounds[{i}].slip is the load at both ends times squared reference-step displacement, in "
                             f"weight x m^2 (1e-6, 1e-7, 1e-8 by round, as in every run that stood), under "
                             f"{SLIP_CEILING:g}: not {slip!r}. The 1e-3, 3e-4, 1e-4 of the evening of 2026-11-27 were "
                             f"weight x m and here would let a loaded foot slide millimetres a step")
    mass, diameter = config["robot"]["shot_mass_kg"], config["robot"]["shot_diameter_m"]
    if not (number(mass) and any(math.isclose(mass, m) for m in SHOT_RULES)):
        raise ValueError(f"robot.shot_mass_kg must be one of {sorted(SHOT_RULES)}, got {mass!r}")
    if not (number(diameter) and math.isclose(diameter, SHOT_DIAMETER_M, rel_tol=0.0, abs_tol=1e-9)):
        raise ValueError(f"robot.shot_diameter_m must be {SHOT_DIAMETER_M:.3f} m for both shots, got {diameter!r}")
    strength = config["robot"]["motor_strength"]
    if not (number(strength) and 0 < strength <= 1):
        raise ValueError(f"robot.motor_strength: each body motor's share of its URDF torque limit, in (0, 1], "
                         f"not {strength!r}")
    return config


def recovery_torque_settings(config):
    """Optional recovery caps, as fractions of available strength (not nominal URDF limits).

    Missing/null means the historical uniform caps. The more restrictive of the existing
    per-joint cap and the recovery cap wins, including for custom experiment configs.
    """
    settings = config["limits"].get("recovery_torque")
    if settings is None:
        return None
    if not isinstance(settings, dict) or set(settings) != {"fraction", "by_joint", "ramp_fraction"}:
        raise ValueError("limits.recovery_torque: expected fraction, by_joint, ramp_fraction")
    share = lambda v: type(v) in (int, float) and math.isfinite(v) and 0 < v <= 1
    by_joint = settings["by_joint"]
    if (not share(settings["fraction"]) or not share(settings["ramp_fraction"])
            or not isinstance(by_joint, list)
            or not all(isinstance(item, (list, tuple)) and len(item) == 2
                       and isinstance(item[0], str) and item[0] and share(item[1]) for item in by_joint)):
        raise ValueError("limits.recovery_torque: fractions in (0, 1], by_joint list of [name, fraction]")
    return settings


def recovery_torque_caps(config, names, progress):
    """Normalized URDF caps at follow knots and the static end.

    progress is elapsed fraction of follow duration at the torque's own knot, not knot index.
    Smoothstep leaves the release torque cap unchanged and reaches the tighter cap by
    ramp_fraction of follow-through, independently of the optimized phase duration.
    """
    lim = config["limits"]
    strength = motor_strength(config)
    base = strength * np.array([next((f for key, f in lim["torque_fraction_by_joint"]
                                      if key in name), lim["torque_fraction"]) for name in names])
    settings = recovery_torque_settings(config)
    end = base.copy()
    if settings is not None:
        end = np.minimum(base, strength * np.array([
            next((f for key, f in settings["by_joint"] if key in name), settings["fraction"])
            for name in names]))
        u = np.clip(np.asarray(progress, dtype=float) / settings["ramp_fraction"], 0., 1.)
        blend = u * u * (3. - 2. * u)
    else:
        blend = np.zeros_like(progress, dtype=float)
    return base, base + np.asarray(blend)[..., None] * (end - base), end


def motor_strength(config):
    """robot.motor_strength of a config: each body motor's share of its URDF torque limit (a run
    solved before the key existed had full-strength motors)."""
    return float(config["robot"].get("motor_strength", 1.0))


def scene_path(config):
    return str(repo_path(config["robot"]["scene"]))


def load_scene(config):
    """Load the arena with the configured shot and its uniform-sphere inertia (2/5 m r^2).

    New solves use 110 mm. Playback honors the diameter in an archived run's config so its cradle
    still matches the physical shot. Run configs with neither shot setting use the scene's shot.
    """
    path = scene_path(config)
    model = mujoco.MjModel.from_xml_path(path)
    shot, geom = model.body("shot_ball").id, model.geom("shot_geom").id
    mass = float(config["robot"].get("shot_mass_kg") or model.body_mass[shot])
    radius = 0.5 * float(config["robot"].get("shot_diameter_m") or 2.0 * model.geom_size[geom, 0])
    if np.isclose(mass, model.body_mass[shot], rtol=0, atol=1e-12) and np.isclose(radius, model.geom_size[geom, 0], rtol=0, atol=1e-12):
        return model                              # the scene's own shot
    spec = mujoco.MjSpec.from_file(path)
    body = spec.body("shot_ball")
    body.mass = mass
    body.inertia = [0.4 * mass * radius ** 2] * 3
    spec.geom("shot_geom").size = [radius, 0.0, 0.0]
    return spec.compile()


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
    model = load_scene(config)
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


# ------------------------------------------------------------------------------ the model
class ThrowModel(StanceModel):
    """The robot as the optimization models it (StanceModel: pose <-> qpos, kinematics, inverse
    dynamics with the floor and hand forces as inputs, the sole points, collision clearances, the rows
    of a still stance), with the throw's own pieces: the shot's cradle walls, the keyframes, the
    joint speed limits and the put rule's measures."""

    def __init__(self, cradle, config, keyframe_qpos=None):
        self.config = config
        self.sim = load_scene(config)   # full physics, for rollouts
        super().__init__(self.sim, config["feet"]["points"], center=cradle["center_in_wrist_m"],
                         clearance=config["clearance"])
        m, kin = self.m, self.kin
        self.v_max = urdf_velocity_limits(m, kin)
        self.circle_r = float(m.geom_size[m.geom("throwing_circle").id, 0])     # R, from the scene
        self.cradle = cradle
        self.normals = np.array([w["normal"] for w in cradle["walls"]], dtype=float)
        self.caps = np.array([np.inf if w["cap_n"] is None else w["cap_n"] for w in cradle["walls"]])
        self.palm = 0                    # walls are sorted by load: the palm carries the most
        if keyframe_qpos is None:
            keyframe_qpos = keyframe_poses(self.sim, keyframe_files(config))
        self.keyframe_qpos = [np.array(q, dtype=float) for q in keyframe_qpos]
        self.template = self.keyframe_qpos[0].copy()
        for name, value in cradle["finger_qpos"].items():
            self.template[m.jnt_qposadr[m.joint(name).id]] = value
        self.shoulders = (m.body("left_shoulder_pitch_link").id, m.body("right_shoulder_pitch_link").id)

    def put_measures(self, d):
        """(shot height above the neck, shot distance in front of the line of the shoulders, shot
        distance from the neck). The neck is the midpoint of the two shoulder joints; 'in front' is
        the chest's facing."""
        left, right = d.xpos[self.shoulders[0]], d.xpos[self.shoulders[1]]
        shot = self.shot_point(d)
        facing = d.xmat[self.torso].reshape(3, 3)[:, 0].copy()
        facing[2] = 0.0
        facing /= np.linalg.norm(facing)
        return (shot[2] - 0.5 * (left[2] + right[2]), float((shot - right) @ facing),
                float(np.linalg.norm(shot - 0.5 * (left + right))))

    def put_jacobian(self, d, shot_jac):
        """Jacobian (3 x 33 velocity coordinates) of put_measures: the shot's height above the neck,
        its distance in front of the line of the shoulders along the chest's level facing and its
        distance from the neck."""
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
        to_shot = self.shot_point(d) - 0.5 * (d.xpos[self.shoulders[0]] + d.xpos[self.shoulders[1]])
        return np.vstack([shot_jac[2] - 0.5 * (left[2] + right[2]), u @ (shot_jac - right) + offset @ d_u,
                          to_shot @ (shot_jac - 0.5 * (left + right)) / np.linalg.norm(to_shot)])

# --------------------------------------------------------------------------- transcription
class ThrowProblem:
    """Variables, bounds, constraints with their sparse Jacobian, objective and gradient, in
    cyipopt's problem form. The derivatives are exact (MuJoCo's body, subtree-CoM and mass-matrix
    Jacobians and quaternion-difference derivatives, through the chain rule) but for one central
    difference: how the equations of motion change with a knot's own pose (StanceModel.pose_columns)."""

    def __init__(self, model, config):
        self.tm, self.cfg = model, check_config(config)
        kn = config["time"]["knots"]
        self.na, self.nb, self.nf = kn["turn"], kn["strike"], kn["follow"]
        self.N = self.na + self.nb + self.nf
        self.r = self.na + self.nb
        self.seg = np.repeat([0, 1, 2], [self.na, self.nb, self.nf])     # phase of each interval
        self.C = self._grid(config["time"]["fine"])                      # each interval's share of its phase
        self.ds = self.C[np.arange(self.N), self.seg]                    # that share, rho_k
        self.nw = len(model.normals)
        self.nc, self.per_foot = model.nc, model.per_foot
        self.n_sep = min(config["release"]["separation_knots"], self.nf)
        self.sep_coef = np.cumsum(self.C[self.r:self.r + self.n_sep], axis=0)   # time from release to knot r + j
        self.time_unit = TIME_UNIT_S
        self.fd = FD_STEP
        N = self.N
        finish = config["finish"]
        self.two_feet_from = N - finish["recovery_knots"]
        self.min_foot_force = ((finish.get("min_foot_share") or 0.0)
                               * (model.robot_mass / (model.robot_mass + model.shot_mass)))
        self.capture_knots = list(range(N - finish["capture_knots"] + 1, N + 1))
        if self.capture_knots:                    # the capture point's support: each outline shrunk
            self.sup_body, self.sup_local = model.soles.support(finish["capture_margin_m"])
        self.ns = len(self.sup_body) if self.capture_knots else 0
        self.sup_rows = ([(b, np.nonzero(np.array(self.sup_body) == b)[0]) for b in dict.fromkeys(self.sup_body)]
                         if self.capture_knots else [])                 # each foot's support vertices
        self.com_knots = set(range(self.capture_knots[0] - 1, N + 1)) if self.capture_knots else set()   # read by the capture rows
        self.terminal_tilts = [(body, math.cos(math.radians(finish[key])))
                               for body, key in (("pelvis", "max_pelvis_tilt_deg"),
                                                 ("torso", "max_trunk_tilt_deg"))
                               if finish.get(key) is not None]
        self.min_width = finish["min_stance_width_m"]                    # None: no stance-width row
        self.end_left_share = None if finish["end_left_share"] is None else tuple(finish["end_left_share"])
        self.rest_knots = finish.get("rest_knots", REST_KNOTS)
        lift = config["feet"]["lift_to_move"]
        self.lift = None if lift is None else (lift["slide_m"], lift["per_height"])
        self.slip_reference_step = config["feet"].get("slip_reference_step_s")
        # The sole points whose height, circle and lift rows are stated: all but tip, the middle of the
        # tip+-y edge, whose rows follow from theirs (each rule keeps the midpoint of two points it
        # allows). At x_0 and x_N each sole is flat: three of its points held on the floor.
        self.outline = [c for c in range(self.nc) if model.points[c % self.per_foot] != "tip"]
        self.flat = [c for c in range(self.nc) if model.points[c % self.per_foot] in FLAT_POINTS]
        self.off, o = {}, 0
        for name, size in (("x", (N + 1) * NX), ("tau", N * BODY), ("f", N * self.nc * 3),
                           ("lam", self.r * self.nw), ("hold", BODY + self.nc * 3 + self.nw),
                           ("settle", BODY + self.nc * 3), ("dur", 3), ("beta", len(self.capture_knots) * self.ns)):
            self.off[name] = o
            o += size
        self.n = o
        self.mu = config["feet"]["friction"]
        self.limit_r2 = (model.circle_r - config["rules"]["circle_margin_m"]) ** 2
        self.tan_sector = math.tan(math.radians(config["rules"]["sector_half_angle_deg"]))
        self.kind = config["objective"]["kind"]
        self.w_integral = 1.0 if self.kind == "target_distance" else config["objective"]["torque_integral"]
        self.w_release = 0.0 if self.kind == "target_distance" else config["objective"]["time_to_release"]
        self.w_recovery = 0.0 if self.kind == "target_distance" else config["objective"]["recovery_time"]
        self.shot_at_neck = config["rules"]["shot_at_neck_m"]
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
        self.on_iteration = None         # solve() sets it: called with (alg_mod, iteration, objective, infeasibility)

    # --------------------------------------------------------------------- variable layout
    def ix(self, k):
        return self.off["x"] + k * NX + np.arange(NX)

    def itau(self, k):
        return self.off["tau"] + k * BODY + np.arange(BODY)

    def iforce(self, k):
        return self.off["f"] + k * self.nc * 3 + np.arange(self.nc * 3)

    def ilam(self, k):
        return self.off["lam"] + k * self.nw + np.arange(self.nw)

    def idur(self, phase):
        """The duration variable of phase 0 (turn), 1 (strike) or 2 (follow)."""
        return self.off["dur"] + phase

    def ihold(self):
        h = self.off["hold"]
        return h + np.arange(BODY), h + BODY + np.arange(self.nc * 3), h + BODY + self.nc * 3 + np.arange(self.nw)

    def isettle(self):
        h = self.off["settle"]
        return h + np.arange(BODY), h + BODY + np.arange(self.nc * 3)

    def hold(self, z):
        """Torques, corner forces and cradle pushes of the static hold the throw starts from (views)."""
        h = self.off["hold"]
        return (z[h:h + BODY], z[h + BODY:h + BODY + 3 * self.nc].reshape(self.nc, 3),
                z[h + BODY + 3 * self.nc:h + BODY + 3 * self.nc + self.nw])

    def settle(self, z):
        """Torques and corner forces of the static stance the follow-through ends in (views)."""
        h = self.off["settle"]
        return z[h:h + BODY], z[h + BODY:h + BODY + 3 * self.nc].reshape(self.nc, 3)

    def ibeta(self, k):
        """The support-vertex weights of capture knot k."""
        return self.off["beta"] + (k - self.capture_knots[0]) * self.ns + np.arange(self.ns)

    def unpack(self, z):
        N, o = self.N, self.off
        X = z[o["x"]:o["x"] + (N + 1) * NX].reshape(N + 1, NX)
        T = z[o["tau"]:o["tau"] + N * BODY].reshape(N, BODY)
        F = z[o["f"]:o["f"] + N * self.nc * 3].reshape(N, self.nc, 3)
        L = z[o["lam"]:o["lam"] + self.r * self.nw].reshape(self.r, self.nw)
        dur = z[o["dur"]:o["dur"] + 3] * self.time_unit
        return X, T, F, L, dur

    def _grid(self, fine):
        """Where each knot interval sits in its phase: C[i, p] = ds_i, the share of phase p's duration
        that interval i takes (a phase's shares sum to one, and an interval belongs to one phase), so
        the steps are dt = C @ dur for the durations dur = (T_turn, T_strike, T_follow) and changing
        one phase's duration stretches only its own steps. A phase's steps are even, but finer next
        to the release (time.fine): the last into_strike turn steps shrink toward 1/ratio of the
        turn's others, the first after_release follow steps are that fine and the next out_of_strike
        grow back, so the step does not jump at the release, where physics used to leave the plan
        (the arm brakes, the free foot lands)."""
        w = np.ones(self.N)
        ramp = lambda n: np.arange(1, n + 1) / (n + 1.0)               # from the even step to the fine one
        small = 1.0 / fine["ratio"]
        into, keep, out = fine["into_strike"], fine["after_release"], fine["out_of_strike"]
        if into:
            w[self.na - into:self.na] = 1.0 + ramp(into) * (small - 1.0)
        w[self.r:self.r + keep] = small
        if out:
            w[self.r + keep:self.r + keep + out] = small + ramp(out) * (1.0 - small)
        C = np.zeros((self.N, 3))
        for p in range(3):
            mine = self.seg == p
            C[mine, p] = w[mine] / w[mine].sum()
        return C

    def knot_dt(self, k, dur):
        """(time step left of knot k, right of knot k, and their rows of C: how each depends on the
        three durations); None past the ends."""
        cl = self.C[k - 1] if k > 0 else None
        cr = self.C[k] if k < self.N else None
        return (None if cl is None else float(cl @ dur), None if cr is None else float(cr @ dur), cl, cr)

    def steps(self, dur):
        """The time step of every knot interval (s)."""
        return self.C @ dur

    def _dur_ids(self, intervals):
        """The duration variables the time steps of these knot intervals depend on."""
        return sorted({self.idur(s) for i in intervals if 0 <= i < self.N for s in np.nonzero(self.C[i])[0]})

    def times(self, dur):
        return np.concatenate([[0.0], np.cumsum(self.steps(dur))])

    def supports(self, d):
        """World positions of the capture support vertices at the kinematics in d."""
        return np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ p for b, p in zip(self.sup_body, self.sup_local)])

    # -------------------------------------------------------------------------- bounds
    def _prior_weights(self):
        """Per keyframe, the diagonal of its pull Q_a: the per-coordinate pattern on pelvis height,
        tilt and body joints (nothing on pelvis x, y and yaw, so the circle and sector rules decide
        where the robot stands and which way it faces), times joint_scale for any listed joints."""
        pull = self.cfg["objective"]["keyframe_pull"]
        pattern = np.r_[0.0, 0.0, pull["pelvis_position"], 0.0, pull["pelvis_orientation"], pull["pelvis_orientation"],
                        np.full(BODY, pull["joints"])]
        self.prior_w = []
        for kf in self.cfg["keyframes"]:
            vec = pattern.copy()
            for name, factor in (kf.get("joint_scale") or {}).items():
                if name not in self.tm.names:
                    raise ValueError(f"keyframes: {kf['file']}: joint_scale names {name!r}, not a body joint")
                vec[6 + self.tm.names.index(name)] *= factor
            self.prior_w.append(vec)

    def _margin_rows(self):
        """Centre-of-pressure rows (Soles.margin_rows): a still stance's (k = 0 and k = N - 1) from
        every edge of each sole, a moving foot's from every edge but the front one (it may stand on its tip)."""
        margin, soles = self.cfg["feet"]["cop_margin_m"], self.tm.soles
        self.margin_coef = soles.margin_rows(margin["still"], toe=True)
        self.motion_margin_coef = soles.margin_rows(margin["moving"])

    def joint_margins(self):
        """Per-joint URDF range margin (rad): limits.joint_margin_rad_by_joint overrides joint_margin_rad."""
        lim = self.cfg["limits"]
        by_joint = lim.get("joint_margin_rad_by_joint") or []
        return np.array([next((float(m) for key, m in by_joint if key in name), float(lim["joint_margin_rad"]))
                         for name in self.tm.names])

    def _bounds(self):
        tm, N = self.tm, self.N
        lb, ub = np.full(self.n, -np.inf), np.full(self.n, np.inf)
        margin = self.joint_margins()
        (z_lo, z_hi), tilt, R = PELVIS_HEIGHT_M, PELVIS_TILT_RAD, tm.circle_r
        x_lo = np.r_[-R, -R, z_lo, -3 * math.pi, -tilt, -tilt, tm.q_lo + margin]      # the yaw is free
        x_hi = np.r_[R, R, z_hi, 3 * math.pi, tilt, tilt, tm.q_hi - margin]
        for k in range(N + 1):
            lb[self.ix(k)], ub[self.ix(k)] = x_lo, x_hi
        # T[k] acts at knot k; T[r] is the first unloaded-shot knot. Do not
        # use the end of interval k, or a knot count on this nonuniform mesh.
        progress = np.r_[np.zeros(self.r), np.r_[0., np.cumsum(self.ds[self.r:])[:-1]]]
        self.tau_frac, self.tau_caps, self.settle_tau_frac = recovery_torque_caps(self.cfg, tm.names, progress)
        frac = self.tau_frac
        # The floor only pushes, at most the support band's top share of the weight at any one point and
        # within friction of that sideways: bounds the support band and the friction cone imply, which keep
        # the guess's least-squares fit and IPOPT's iterates in range (without them a cold start began with
        # the dynamics 20 times further off, and stalled). A wall only pushes, a finger up to its strength.
        top = self.cfg["feet"]["support_band"][1]
        f_lo, f_hi = np.tile([-self.mu * top, -self.mu * top, 0.0], self.nc), np.tile([self.mu * top, self.mu * top, top], self.nc)
        cap = tm.caps / tm.shot_weight
        for k in range(N):
            lb[self.itau(k)], ub[self.itau(k)] = -self.tau_caps[k], self.tau_caps[k]
            lb[self.iforce(k)], ub[self.iforce(k)] = f_lo, f_hi
        for k in range(self.r):
            lb[self.ilam(k)], ub[self.ilam(k)] = 0.0, cap
        it, i_f, il = self.ihold()
        lb[it], ub[it] = -frac, frac
        lb[i_f], ub[i_f] = f_lo, f_hi
        lb[il], ub[il] = 0.0, cap
        it, i_f = self.isettle()
        lb[it], ub[it] = -self.settle_tau_frac, self.settle_tau_frac
        lb[i_f], ub[i_f] = f_lo, f_hi
        for k in self.capture_knots:
            lb[self.ibeta(k)], ub[self.ibeta(k)] = 0.0, 1.0
        # Each phase lasts what the solver chooses, within time.durations_s (broad, physical) and as long
        # as its longest step stays within time.max_step_ms: past that the knots no longer resolve the
        # motion, and the phase needs more knots, not a cap on its duration (summary.json says which
        # limit, if any, set it).
        self.reach = np.zeros(3)                  # per phase: the longest duration its knots resolve, s
        for p, name in enumerate(SEGMENTS):
            lo, hi = self.cfg["time"]["durations_s"][name]
            self.reach[p] = 1e-3 * self.cfg["time"]["max_step_ms"][name] / self.C[self.seg == p, p].max()
            if self.reach[p] <= lo:
                raise ValueError(f"time: the {name}'s {int(np.sum(self.seg == p))} knots at max_step_ms reach only "
                                 f"{self.reach[p]:.3f} s, not past its lowest duration {lo} s: more knots")
            lb[self.idur(p)], ub[self.idur(p)] = lo / self.time_unit, min(hi, self.reach[p]) / self.time_unit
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
                pattern += [(row, p) for p in pos["dur"]]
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
                pattern += [(j, p) for p in pos["dur"]]
            add("vel", k, -np.ones(BODY), np.ones(BODY), lc, pattern)     # |thetadot| <= its URDF speed
        for k in range(N + 1):
            lc, pos, rows_spec = self._feet_columns(k)
            lo, hi, pattern = [], [], []
            for row, (kind, c) in enumerate(rows_spec):
                xs = tm.corner_x[c] if c is not None and kind != "margin" else []
                if kind == "z":                    # on the floor or above it; at x_0 and x_N each sole flat
                    lo.append(0.0), hi.append(0.0 if k in (0, N) and c in self.flat else np.inf)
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
                    if "dt" in pos:
                        pattern.append((row, pos["dt"]))
                elif kind == "support":
                    lo.append(self.cfg["feet"]["support_band"][0]), hi.append(self.cfg["feet"]["support_band"][1])
                    pattern += [(row, pos["f"] + 3 * cc + 2) for cc in range(self.nc)]
                elif kind == "share":
                    lo.append(self.min_foot_force), hi.append(np.inf)
                    pattern += [(row, pos["f"] + 3 * cc + 2)
                                for cc in range(c * self.per_foot, (c + 1) * self.per_foot)]
                elif kind == "margin":
                    lo.append(0.0), hi.append(np.inf)
                    pattern += [(row, pos["f"] + 3 * cc + 2) for cc in range(self.nc)
                                if self.motion_margin_coef[c, cc] != 0.0]
                elif kind == "lift":               # the step and the point's heights
                    lo.append(-np.inf), hi.append(0.0)
                    pattern += [(row, pos["xp"] + tm.feet_x.index(i)) for i in xs]
                    pattern += [(row, pos["x"] + tm.feet_x.index(i)) for i in xs]
                    if "dt" in pos:
                        pattern.append((row, pos["dt"]))
            add("feet", k, lo, hi, lc, pattern)
        for k in range(N + 1):
            groups, margins = self._clearance_bounds(k)
            pattern = [(row, i) for row in range(len(groups)) for i in range(NX)]
            add("clear", k, margins, np.full(len(groups), np.inf), self.ix(k), pattern)
        rules, nh = self.cfg["rules"], len(tm.hand_x)
        drop, behind = rules["neck_drop_tolerance_m"], -rules["behind_shoulders_tolerance_m"]
        for k in range(r):                         # the put (_put_block)
            if k == 0:                             # the start: the shot at the neck
                add("put", k, [behind, -np.inf], [np.inf, self.shot_at_neck], self.ix(0)[tm.hand_x],
                    [(row, i) for row in range(2) for i in range(nh)])
            else:                                  # then never lower than at the start, less the drop
                add("put", k, [-drop, behind], [np.inf, np.inf], np.r_[self.ix(k)[tm.hand_x], self.ix(0)[tm.hand_x]],
                    [(0, i) for i in range(2 * nh)] + [(1, i) for i in range(nh)])
        it, i_f, il = self.ihold()                  # x_0 and x_N: still stances, x_N reached at rest
        lo, hi, pattern = self._still_rows(True)
        add("hold", 0, lo, hi, np.r_[self.ix(0), it, i_f, il], pattern)
        it, i_f = self.isettle()
        lo, hi, pattern = self._still_rows(False)
        add("settle", N, lo, hi, np.r_[self.ix(N), it, i_f], pattern)
        if self.end_left_share is not None:
            add("end share", N, [0.0, -np.inf], [np.inf, 0.0], i_f[2::3],
                [(row, cc) for row in (0, 1) for cc in range(self.nc)])
        for k in range(N - self.rest_knots + 1, N + 1):
            add("rest", k, np.zeros(NX), np.zeros(NX), np.r_[self.ix(k - 1), self.ix(k)],   # x_k - x_k-1 = 0
                [(i, i) for i in range(NX)] + [(i, NX + i) for i in range(NX)])
        lc = self._release_columns()
        nrow = 2 + self.n_sep * self.nw
        lo, hi = np.r_[-np.inf, -np.inf, np.zeros(nrow - 2)], np.r_[0.0, 0.0, np.full(nrow - 2, np.inf)]
        pattern = [(row, i) for row in range(nrow) for i in range(len(lc))]
        if self.kind == "target_distance":          # D itself, from the release state (2 knots, the strike's duration)
            target, tolerance = self.cfg["objective"]["target_distance_m"], self.cfg["objective"]["target_tolerance_m"]
            lo, hi = np.r_[lo, target - tolerance], np.r_[hi, target + tolerance]
            pattern += [(nrow, i) for i in range(2 * NX + 1)]
        add("release", r, lo, hi, lc, pattern)
        for k in self.capture_knots:               # p_cap - sum b s = 0 (2), sum b = 1, b_v z_v <= eps_c
            lc, pos = self._capture_columns(k)
            ns = self.ns
            pattern = [(row, i) for row in range(2) for i in range(pos["b"] + ns)]
            pattern += [(2, pos["b"] + v) for v in range(ns)]
            for v, body in enumerate(self.sup_body):
                pattern += [(3 + v, pos["x"] + i) for i in tm.chain_x(body)] + [(3 + v, pos["b"] + v)]
            add("capture", k, np.r_[0.0, 0.0, 0.0, np.full(ns, -np.inf)], np.r_[0.0, 0.0, 0.0, np.zeros(ns)], lc, pattern)
        if self.min_width is not None:             # the end stance: the feet apart sideways (_stance_block)
            self.width_x = sorted(set(tm.chain_x(tm.corner_body[0])) | set(tm.chain_x(tm.corner_body[self.per_foot])))
            add("stance", N, [self.min_width], [np.inf], self.ix(N)[self.width_x],
                [(0, i) for i in range(len(self.width_x))])
        if getattr(self, "terminal_tilts", ()):
            add("terminal tilt", N, [cosine for _, cosine in self.terminal_tilts],
                np.full(len(self.terminal_tilts), np.inf), self.ix(N),
                [(row, i) for row in range(len(self.terminal_tilts)) for i in range(NX)])
        self.cl, self.cu = np.array(self.cl, dtype=float), np.array(self.cu, dtype=float)
        self.m_rows = len(self.cl)
        self.jac_rows, self.jac_cols = np.concatenate(rows), np.concatenate(cols)

        self._scale_contact_rows()

    def _scale_contact_rows(self):
        # Explicit scaling is part of the NLP seen by IPOPT (including its unscaled
        # feasibility test), not IPOPT's internal gradient-based scaling. Keep it
        # fixed across continuation rounds so warm-start multipliers stay compatible.
        scales = contact_scales(self.cfg)
        contact_rows = {name: [] for name in scales}
        if self.cfg["feet"].get("slip_reference_step_s") is not None:
            contact_rows["lift"] = []  # enforce the velocity-based lift bound at solver tolerance
        for b in self.blocks:
            start = b["start"]
            if b["kind"] == "feet":
                _, _, spec = self._feet_columns(b["k"])
                for row, (kind, _) in enumerate(spec):
                    if (kind in ("slip", "comp") or (kind == "friction" and scales["friction"] != 1.0)
                            or (kind == "lift" and "lift" in contact_rows)):
                        name = "complementarity" if kind == "comp" else kind
                        contact_rows[name].append(start + row)
            elif b["kind"] in ("hold", "settle") and scales["friction"] != 1.0:
                first = start + NX + (3 if b["kind"] == "hold" else 0)
                contact_rows["friction"].extend(range(first, first + self.nc))
            elif b["kind"] == "capture":
                contact_rows["capture_complementarity"].extend(range(start + 3, start + b["size"]))
        self.contact_rows = {name: np.asarray(indices, dtype=int) for name, indices in contact_rows.items()}
        self.row_scale = np.ones(self.m_rows)
        for name, indices in self.contact_rows.items():
            self.row_scale[indices] = scales.get(name, 1.0)
        self.cl *= self.row_scale
        self.cu *= self.row_scale
        self.jac_scale = self.row_scale[self.jac_rows]

    def _still_rows(self, with_walls):
        """Bounds and sparsity pattern of a still stance (StanceModel.static_rows) over its columns:
        the pose (33), the torques (27), the sole-point forces (3 each) and, holding the shot, the
        cradle pushes. Rows: the equations of motion at rest (33, then the shot's balance, 3, with
        the walls), friction (one per sole point), the centre of pressure (margin_coef)."""
        tm, shot = self.tm, 3 if with_walls else 0
        f0, l0 = NX + BODY, NX + BODY + 3 * self.nc
        pattern = []
        for row in range(NX + shot):
            pattern += [(row, i) for i in (tm.row_x[row] if row < NX else tm.hand_x)]
            if row < NX:
                if row >= 6:
                    pattern.append((row, NX + row - 6))
                for c in range(self.nc):
                    if tm.row_corner[row, c]:
                        pattern += [(row, f0 + 3 * c + i) for i in range(3)]
            if with_walls and (row >= NX or tm.row_hand[row]):
                pattern += [(row, l0 + i) for i in range(self.nw)]
        for c in range(self.nc):
            pattern += [(NX + shot + c, f0 + 3 * c + i) for i in range(3)]
        first, nm = NX + shot + self.nc, len(self.margin_coef)
        for row, coef in enumerate(self.margin_coef):
            pattern += [(first + row, f0 + 3 * c + 2) for c in range(self.nc) if coef[c] != 0.0]
        lo = np.r_[np.zeros(NX + shot), np.full(self.nc, -np.inf), np.zeros(nm)]
        hi = np.r_[np.zeros(NX + shot + self.nc), np.full(nm, np.inf)]
        return lo, hi, pattern

    def _dyn_columns(self, k):
        cols, pos = [], {}
        for name, kk in (("xp", k - 1), ("x", k), ("xn", k + 1)):
            if 0 <= kk <= self.N and not (name == "xp" and k == 0):
                pos[name] = len(cols)
                cols.extend(self.ix(kk))
        durs = self._dur_ids((k - 1, k))
        pos["dur"] = list(range(len(cols), len(cols) + len(durs)))
        cols.extend(durs)
        pos["tau"] = len(cols)
        cols.extend(self.itau(k))
        pos["f"] = len(cols)
        cols.extend(self.iforce(k))
        if k < self.r:
            pos["lam"] = len(cols)
            cols.extend(self.ilam(k))
        pos["dur_ids"] = durs
        return cols, pos

    def _vel_columns(self, k):
        cols, pos = [], {}
        for name, kk in (("xp", k - 1), ("x", k), ("xn", k + 1)):
            if 0 <= kk <= self.N:
                pos[name] = len(cols)
                cols.extend(self.ix(kk))
        durs = self._dur_ids((k - 1, k))
        pos["dur"] = list(range(len(cols), len(cols) + len(durs)))
        pos["dur_ids"] = durs
        cols.extend(durs)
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
        if k >= 1 and self.slip_reference_step is not None:
            pos["dt"] = len(cols)
            cols.append(self.idur(self.seg[k - 1]))
        spec += [("z", c) for c in self.outline] + [("circle", c) for c in self.outline]
        if k < self.N:
            spec += [("friction", c) for c in range(self.nc)] + [("comp", c) for c in range(self.nc)]
            spec.append(("support", None))
            if k >= self.two_feet_from:
                spec += [("share", 0), ("share", 1)]
            spec += [("margin", i) for i in range(len(self.motion_margin_coef))]
        if k >= 1:
            spec += [("slip", c) for c in range(self.nc)]
            if self.lift is not None:
                spec += [("lift", c) for c in self.outline]
        return cols, pos, spec

    def _release_columns(self):
        """Release state (the knot before the release and the release knot, the strike's duration) first,
        then the follow's duration and the knots whose hand must clear the flying shot."""
        r = self.r
        cols = list(self.ix(r - 1)) + list(self.ix(r)) + [self.idur(1), self.idur(2)]
        for k in range(r + 1, r + self.n_sep + 1):
            cols.extend(self.ix(k))
        return np.array(cols)

    def _capture_columns(self, k):
        """Capture knot k: its neighbours' and its own pose (the CoM and its speed), the step
        variables of the steps around it, and its support-vertex weights."""
        cols, pos = [], {}
        for name, kk in (("xp", k - 1), ("x", k), ("xn", k + 1)):
            if kk <= self.N:
                pos[name] = len(cols)
                cols.extend(self.ix(kk))
        durs = self._dur_ids((k - 1, k) if k < self.N else (k - 1,))
        pos["dur"], pos["dur_ids"] = list(range(len(cols), len(cols) + len(durs))), durs
        cols.extend(durs)
        pos["b"] = len(cols)
        cols.extend(self.ibeta(k))
        return np.array(cols), pos

    def set_round(self, rnd, target_guidance=1.0, *, final=False):
        """E2 drops keyframe pull in the final round, retaining configured rate guidance."""
        self.round = rnd
        if self.kind == "target_distance":
            self.rate_scale = target_final_rate_scale(self.cfg) if final else target_guidance
            self.prior_scale = rnd["keyframe_scale"] if not final and self.rate_scale else 0.0
        else:
            self.rate_scale = 1.0
            self.prior_scale = rnd["keyframe_scale"]
        for name, indices in self.contact_rows.items():
            # Friction and lift are zero-bound inequalities, not continuation budgets.
            budget = 0.0 if name in ("friction", "lift") else rnd["slip" if name == "slip" else "complementarity"]
            self.cu[indices] = self.row_scale[indices] * budget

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

    def _shot_residual(self, push, pp, ps, pn, dtl, dtr):
        tm = self.tm
        acc = self._accel(pp, ps, pn, dtl, dtr)
        return (tm.shot_mass * (acc - tm.gravity) - push) / tm.shot_weight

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

    def _dyn_block(self, z, X, T, F, L, dur, k, want_jac, KT):
        """Equations of motion (and, while carried, the shot's) at knot k.

        The Jacobian goes by the chain rule through (q, v, a). A neighbour's pose or a time step moves
        only v and a, and those are differences of the poses (_differences, the pelvis rotation's
        through mjd_subQuat); inverse dynamics is linear in a (the mass matrix) and quadratic in v
        (_velocity_derivative), so those columns are exact. The knot's own pose also moves q; that
        part, at fixed v and a, is the one finite difference (StanceModel.pose_columns). The shot's rows are
        exact from the shot point's and the hand's Jacobians (_kinematic_terms)."""
        tm, carry = self.tm, k < self.r
        xp = X[k - 1] if k > 0 else None
        x, xn = X[k], X[k + 1]
        dtl, dtr, cl, cr = self.knot_dt(k, dur)
        lam = L[k] if carry else None
        qp, q, qn = (None if xp is None else tm.qpos(xp)), tm.qpos(x), tm.qpos(xn)
        plus, minus = self._differences(qp, q, qn)
        v, a = self._central(plus, minus, dtl, dtr)
        base = tm.inverse(q, v, a)
        term, parts = tm.contact_terms(F[k], lam)
        values = tm.scale(base + term, T[k])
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
        raw_x += tm.pose_columns(x, v, a, F[k] * tm.weight, lam, self.fd)
        scale = np.r_[np.full(6, 1.0 / tm.weight), 1.0 / tm.tau_max]
        jac[:NX, pos["xn"]:pos["xn"] + NX] = scale[:, None] * raw_xn
        jac[:NX, pos["x"]:pos["x"] + NX] = scale[:, None] * raw_x
        if xp is not None:
            jac[:NX, pos["xp"]:pos["xp"] + NX] = scale[:, None] * raw_xp
        steps = []                                  # per duration variable: (column, d dtl, d dtr) in s per unit
        for p, dur_id in zip(pos["dur"], pos["dur_ids"]):
            j = dur_id - self.off["dur"]
            wl, wr = (0.0 if cl is None else cl[j]) * self.time_unit, cr[j] * self.time_unit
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

    # ------------------------------------------------------------------ feet & clearances
    def _kinematic_terms(self, X, want_jac):
        """Per knot: the sole points P (number of points, 3), the put measures, the clearances, the
        shot point, the capture support vertices S (capture knots), the robot's CoM (the knots the
        capture rows read) and the two sole centres (the end stance's width row); with want_jac their
        exact Jacobians with respect to the knot's 33 pose coordinates, from MuJoCo's body and
        subtree-CoM Jacobians (a clearance moves with its witness points, so the distance query
        does not repeat), the hand's rotation Rw and its Jacobian Jrw, and the sole points' Jacobians
        over the velocity coordinates JPv (the equations of motion's rows)."""
        tm = self.tm
        terms = []
        for k in range(self.N + 1):
            com = k in self.com_knots
            d = tm.fk(X[k], com=com or want_jac)                  # the Jacobians and the CoM need mj_comPos
            entry = {"P": tm.corners(d), "put": np.array(tm.put_measures(d)), "shot": tm.shot_point(d)}
            entry["clear"], witness = tm.clearances(d, k < self.r)
            support = k in self.capture_knots      # the capture point's support vertices
            if support:
                entry["S"] = self.supports(d)
            if com:
                entry["com"] = d.subtree_com[tm.pelvis].copy()
            stance = k == self.N and self.min_width is not None
            if stance:                             # the sole centres, left then right
                entry["centers"] = np.array([tm.soles.center_world(d, side) for side in ("left", "right")])
            if k == self.N and getattr(self, "terminal_tilts", ()):
                entry["tilt"], entry["Jtilt"] = self._terminal_tilt(d, X[k], want_jac)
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
                if stance:
                    Jc = np.concatenate([tm.point_jacobians(d, tm.soles.body[side], entry["centers"][i])
                                         for i, side in enumerate(("left", "right"))])
                    entry["Jcenters"] = tm.to_pose(Jc, E)
            terms.append(entry)
        return terms

    def _feet_block(self, k, KT, F, dur, want_jac):
        tm = self.tm
        cols, pos, spec = self._feet_columns(k)
        values = np.zeros(len(spec))
        jac = np.zeros((len(spec), len(cols))) if want_jac else None
        nfx = len(tm.feet_x)
        # Express horizontal displacement as the distance travelled at the same speed
        # over the reference interval. Both slip and lift limits then mean the same
        # speed at every mesh spacing. dur is in seconds; NLP duration columns are scaled.
        step_scale2, dlog_dt = 1.0, 0.0
        if "dt" in pos:
            phase = self.seg[k - 1]
            dt = self.ds[k - 1] * dur[phase]
            step_scale2 = (self.slip_reference_step / dt) ** 2
            dlog_dt = self.time_unit / dur[phase]
        P = [KT[k - 1]["P"] if k > 0 else None, KT[k]["P"]]
        if want_jac:
            J = [KT[k - 1]["JP"][:, :, tm.feet_x] if k > 0 else None, KT[k]["JP"][:, :, tm.feet_x]]
        for row, (kind, c) in enumerate(spec):
            if kind == "support":
                values[row] = float(F[k][:, 2].sum())
                if want_jac:
                    jac[row, pos["f"] + 2:pos["f"] + 3 * self.nc:3] = 1.0
                continue
            if kind == "share":
                sl = slice(c * self.per_foot, (c + 1) * self.per_foot)
                values[row] = float(F[k][sl, 2].sum())
                if want_jac:
                    jac[row, pos["f"] + 3 * sl.start + 2:pos["f"] + 3 * sl.stop:3] = 1.0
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
                s2 = float(step @ step) * step_scale2
                values[row] = fz * s2
                if want_jac:
                    jac[row, pos["x"]:pos["x"] + nfx] = fz * 2 * step_scale2 * (step @ J[1][c, :2])
                    jac[row, pos["xp"]:pos["xp"] + nfx] = -fz * 2 * step_scale2 * (step @ J[0][c, :2])
                    jac[row, pos["fp"] + 3 * c + 2] = s2
                    if k < self.N:
                        jac[row, pos["f"] + 3 * c + 2] = s2
                    if "dt" in pos:
                        jac[row, pos["dt"]] = -2 * dlog_dt * values[row]
            elif kind == "lift":               # |reference step| <= reach = s_0 + k_lift (mean height), stated as
                slide, per_height = self.lift  # (|step|^2 - max(reach, 0)^2) / (2 s_0) <= 0. Near the floor that
                step = P[1][c, :2] - P[0][c, :2]   # is |step| - s_0 in m: the solver's 1e-4 tolerance is 0.1 mm (in
                reach = max(slide + 0.5 * per_height * (P[0][c, 2] + P[1][c, 2]), 0.0)   # m^2 it would be 1 cm).
                unit = 0.5 / slide             # max(reach, 0) is reach wherever z >= 0 can hold; a point under the
                s2 = float(step @ step) * step_scale2
                values[row] = (s2 - reach ** 2) * unit   # floor (as in the guesses) may not move, and
                if want_jac:                   # its rows leave lifting it to the z rows (reach^2 pulled it down)
                    jac[row, pos["x"]:pos["x"] + nfx] = (2 * step_scale2 * (step @ J[1][c, :2]) - reach * per_height * J[1][c, 2]) * unit
                    jac[row, pos["xp"]:pos["xp"] + nfx] = (-2 * step_scale2 * (step @ J[0][c, :2]) - reach * per_height * J[0][c, 2]) * unit
                    if "dt" in pos:
                        jac[row, pos["dt"]] = -2 * dlog_dt * s2 * unit
        return values, jac

    def _clearance_bounds(self, k):
        """The existing groups, with an extra margin on carry-phase arm/shot pairs.

        Leave legs and the closely adjacent shoulder-roll/torso geometry at the baseline.
        The shot-body group is omitted at and after release, as before.
        """
        groups = [i for i, g in enumerate(self.tm.groups) if g[0] != "shot-body" or k < self.r]
        margins = self.tm.group_margin[groups].copy()
        carry, _ = clearance_settings(self.cfg)
        if carry is not None and k < self.r:
            tightened = {"right arm-trunk", "left arm-trunk", "arms", "arms-legs",
                         "right hand-shoulders", "shot-body"}
            for row, i in enumerate(groups):
                if self.tm.groups[i][0] in tightened:
                    margins[row] = max(margins[row], carry)
        return groups, margins

    def _clear_block(self, KT, k, want_jac):
        # Same row ordering as _structure; the margin changes only the lower bound.
        groups = [i for i, g in enumerate(self.tm.groups) if g[0] != "shot-body" or k < self.r]
        return KT[k]["clear"][groups], (KT[k]["Jclear"][groups] if want_jac else None)

    def _put_block(self, KT, k, want_jac):
        """The put from the shoulder at carried knot k (ThrowModel.put_measures): at k = 0 the shot
        starts in front of the shoulders and within rules.shot_at_neck_m of the neck, then stays at or
        above its start height above the neck (less the drop) and in front of the shoulders."""
        hand, put = self.tm.hand_x, KT[k]["put"]
        if k == 0:
            return put[1:], (KT[0]["Jput"][1:, hand] if want_jac else None)
        values = np.array([put[0] - KT[0]["put"][0], put[1]])
        if not want_jac:
            return values, None
        jac = np.zeros((2, 2 * len(hand)))
        jac[0] = np.r_[KT[k]["Jput"][0, hand], -KT[0]["Jput"][0, hand]]
        jac[1, :len(hand)] = KT[k]["Jput"][1, hand]
        return values, jac

    # ------------------------------------------------------------------- release & flight
    def release(self, X, dur):
        """Shot position and velocity at release, flight time, landing point, distance past the rim.

        The hand's last push is at knot r - 1 and the arm carries nothing at knot r, so the shot flies
        free from half a step before knot r: its velocity there is its average over the last step,
        (p_r - p_r-1) / dt, plus gravity over that half step. (A backward difference over three knots
        would also credit it with the hand's push over the half step the arm does not pay for.)
        """
        tm, r = self.tm, self.r
        p = [tm.shot_point(tm.fk(X[k])) for k in (r - 1, r)]
        h = float(self.C[r - 1] @ dur)                  # the step into the release (the strike's last)
        vel = (p[1] - p[0]) / h + 0.5 * h * tm.gravity
        flight, land = ballistic_flight(p[1], vel, tm.g, tm.shot_radius)
        return {"pos": p[1], "vel": vel, "flight_s": flight, "land": land,
                "distance": float(np.linalg.norm(land) - tm.circle_r)}

    def _release_values(self, X, dur):
        tm, r = self.tm, self.r
        rel = self.release(X, dur)
        land = rel["land"]
        out = [land[1] - self.tan_sector * land[0], -land[1] - self.tan_sector * land[0]]
        for j in range(1, self.n_sep + 1):
            d = tm.fk(X[r + j])
            t = float(self.sep_coef[j - 1] @ dur)       # time from the release to knot r + j
            ball = rel["pos"] + rel["vel"] * t + 0.5 * tm.gravity * t ** 2
            rel_wrist = d.xmat[tm.wrist].reshape(3, 3).T @ (ball - tm.shot_point(d))
            out.extend(tm.normals @ rel_wrist)
        if self.kind == "target_distance":
            out.append(rel["distance"])
        return np.array(out)

    def _release_derivatives(self, X, dur, J):
        """release(), with the derivatives of its position p, velocity v, landing point and distance
        with respect to the release block's first columns: x_r-1, x_r and the strike and follow
        durations. J: the shot point's Jacobians (pose coordinates) at knots r - 1 and r."""
        tm, r = self.tm, self.r
        rel = self.release(X, dur)
        p1, vel, flight, land = rel["pos"], rel["vel"], rel["flight_s"], rel["land"]
        p0 = tm.shot_point(tm.fk(X[r - 1]))
        h = float(self.C[r - 1] @ dur)
        dp = np.zeros((3, 2 * NX + 2))
        dp[:, NX:2 * NX] = J[1]
        dvel = dp.copy()
        dvel[:, :NX] = -J[0]
        dvel /= h
        dvel[:, 2 * NX:] += np.outer(-(p1 - p0) / h ** 2 + 0.5 * tm.gravity, self.C[r - 1, 1:] * self.time_unit)
        root2 = vel[2] ** 2 + 2 * tm.g * (p1[2] - tm.shot_radius)
        droot = (vel[2] * dvel[2] + tm.g * dp[2]) / math.sqrt(root2) if root2 > 1e-12 else 0.0
        dland = dp[:2] + flight * dvel[:2] + np.outer(vel[:2], (dvel[2] + droot) / tm.g)
        return rel, dp, dvel, dland, land @ dland / np.linalg.norm(land)

    def _release_block(self, X, dur, KT, want_jac):
        """The landing inside the sector (2 rows), the hand moving away from the flying shot over the
        first separation_knots knots (per cradle wall), and with target_distance the distance."""
        values = self._release_values(X, dur)
        if not want_jac:
            return values, None
        tm, r, nw = self.tm, self.r, self.nw
        rel, dp, dvel, dland, ddist = self._release_derivatives(X, dur, (KT[r - 1]["Jshot"], KT[r]["Jshot"]))
        b = next(bb for bb in self.blocks if bb["kind"] == "release")
        jac = np.zeros((len(values), len(b["cols"])))
        width = 2 * NX + 2
        jac[0, :width] = dland[1] - self.tan_sector * dland[0]
        jac[1, :width] = -dland[1] - self.tan_sector * dland[0]
        for j in range(1, self.n_sep + 1):
            kt = KT[r + j]
            t = float(self.sep_coef[j - 1] @ dur)
            ball = rel["pos"] + rel["vel"] * t + 0.5 * tm.gravity * t ** 2
            dball = dp + t * dvel
            dball[:, 2 * NX:] += np.outer(rel["vel"] + tm.gravity * t, self.sep_coef[j - 1, 1:] * self.time_unit)
            walls = tm.normals @ kt["Rw"].T            # rows: each wall's normal . (R^T (ball - shot))
            rows = slice(2 + (j - 1) * nw, 2 + j * nw)
            jac[rows, :width] = walls @ dball
            col = width + (j - 1) * NX
            jac[rows, col:col + NX] = walls @ (skew(ball - kt["shot"]) @ kt["Jrw"] - kt["Jshot"])
        if self.kind == "target_distance":
            jac[-1, :width] = ddist
        return values, jac

    def _x_dur(self, z):
        X, _, _, _, dur = self.unpack(z)
        return X, dur

    def _vel_block(self, X, dur, k, want_jac):
        tm = self.tm
        dtl, dtr, cl, cr = self.knot_dt(k, dur)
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
            for p, dur_id in zip(pos["dur"], pos["dur_ids"]):
                jac[:, p] = -minus / dtl ** 2 / vmax * self.time_unit * cl[dur_id - self.off["dur"]]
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
        d_dtl = ((plus / dtr - dtr * minus / dtl ** 2) / s - v / s) / vmax * self.time_unit
        d_dtr = ((-dtl * plus / dtr ** 2 + minus / dtl) / s - v / s) / vmax * self.time_unit
        for p, dur_id in zip(pos["dur"], pos["dur_ids"]):
            s = dur_id - self.off["dur"]
            jac[:, p] = d_dtl * cl[s] + d_dtr * cr[s]       # each side's step moves with this variable
        return values, jac

    def _capture_velocity(self, k, KT, dur):
        """Uneven-grid three-point derivative; backward at the terminal knot.

        Return velocity, pose weights (previous/current/next), and derivative w.r.t.
        physical phase durations. The same quantities feed values and sparse Jacobian.
        """
        c = KT[k]["com"]
        cl = self.C[k - 1]
        a = float(cl @ dur)
        minus = c - KT[k - 1]["com"]
        if k == self.N:
            v = minus / a
            return v, (-1 / a, 1 / a, 0.), -np.outer(v / a, cl)
        cr = self.C[k]
        b = float(cr @ dur)
        plus = KT[k + 1]["com"] - c
        span = a + b
        cm, cp = b / (a * span), a / (b * span)
        v = cm * minus + cp * plus
        da = (plus / b - b * minus / a**2 - v) / span
        db = (minus / a - a * plus / b**2 - v) / span
        return v, (-cm, cm - cp, cp), np.outer(da, cl) + np.outer(db, cr)

    def capture_point(self, k, KT, dur):
        """Capture point at the actual knot time, including nonuniform CoM velocity."""
        c = KT[k]["com"]
        cdot, _, _ = self._capture_velocity(k, KT, dur)
        t_c = math.sqrt(c[2] / self.tm.g)
        return c[:2] + cdot[:2] * t_c, t_c, cdot

    def _capture_block(self, k, dur, z, KT, want_jac):
        """Capture knot k: p_cap - sum_v b_v s_v (2 rows, = 0), sum_v b_v - 1 (= 0) and b_v z_v (<= eps_c):
        the capture point is a weighted mean of support vertices that are on the floor."""
        tm = self.tm
        p_cap, t_c, cdot = self.capture_point(k, KT, dur)
        S, b = KT[k]["S"], z[self.ibeta(k)]
        values = np.r_[p_cap - b @ S[:, :2], b.sum() - 1.0, b * S[:, 2]]
        if not want_jac:
            return values, None
        _, pos = self._capture_columns(k)
        jac = np.zeros((len(values), pos["b"] + self.ns))
        c, Jc = KT[k]["com"], KT[k]["Jcom"]
        _, weights, duration_jac = self._capture_velocity(k, KT, dur)
        jac[:2, pos["x"]:pos["x"] + NX] = Jc[:2] + np.outer(cdot[:2], Jc[2]) * 0.5 / math.sqrt(c[2] * tm.g)
        for name, knot, weight in zip(("xp", "x", "xn"), (k - 1, k, k + 1), weights):
            if name in pos:
                jac[:2, pos[name]:pos[name] + NX] += KT[knot]["Jcom"][:2] * t_c * weight
        jac[:2, pos["x"]:pos["x"] + NX] -= np.einsum("v,vjn->jn", b, KT[k]["JS"][:, :2])
        for p, dur_id in zip(pos["dur"], pos["dur_ids"]):
            jac[:2, p] = duration_jac[:2, dur_id - self.off["dur"]] * t_c * self.time_unit
        jac[:2, pos["b"]:] = -S[:, :2].T
        jac[2, pos["b"]:] = 1.0
        for v in range(self.ns):
            jac[3 + v, pos["x"]:pos["x"] + NX] = b[v] * KT[k]["JS"][v, 2]
            jac[3 + v, pos["b"] + v] = S[v, 2]
        return values, jac

    def _terminal_tilt(self, d, x, want_jac):
        """World vertical dot body-up, not independent Euler-angle limits.

        The derivative of the body-up vector is omega cross up, using world angular Jacobians.
        """
        tm = self.tm
        values, rows = [], []
        for name, _ in self.terminal_tilts:
            body = getattr(tm, name)
            up = d.xmat[body].reshape(3, 3)[:, 2]
            values.append(up[2])
            if want_jac:
                _, jr = tm.body_jacobians(d, body)
                rows.append(tm.to_pose(np.cross(jr.T, up)[:, 2], tm.euler_rates(x)))
        return np.array(values), np.array(rows) if want_jac else None

    @staticmethod
    def stance_width(x, centers):
        """How far the left sole's centre is from the right one's (centers: world, left first), sideways
        in the frame of pose x's pelvis heading: (c_L - c_R) . y with y = (-sin psi, cos psi, 0), psi
        its yaw (positive with the left foot on the left)."""
        return float((centers[0] - centers[1]) @ [-math.sin(x[3]), math.cos(x[3]), 0.0])

    def _stance_block(self, X, KT, want_jac):
        """The end stance's width (stance_width at x_N) is at least finish.min_stance_width_m: the feet
        stand apart, as in a normal stance (the plans whose soles ended under 25 cm apart all fell in
        physics)."""
        values = np.array([self.stance_width(X[self.N], KT[self.N]["centers"])])
        if not want_jac:
            return values, None
        psi, c, J = X[self.N, 3], KT[self.N]["centers"], KT[self.N]["Jcenters"]
        row = np.array([-math.sin(psi), math.cos(psi), 0.0]) @ (J[0] - J[1])   # the centres move
        row[3] -= float((c[0] - c[1])[:2] @ [math.cos(psi), math.sin(psi)])   # and the sideways direction turns
        return values, row[self.width_x][None, :]

    # ------------------------------------------------------------------ cyipopt interface
    def evaluate(self, z, want_jac):
        """All constraint values (in row order) and, if wanted, the Jacobian values (in structure order)."""
        X, T, F, L, dur = self.unpack(z)
        KT = self._kinematic_terms(X, want_jac)
        g = np.zeros(self.m_rows)
        jv = [] if want_jac else None
        for b in self.blocks:
            kind, k = b["kind"], b["k"]
            if kind == "dyn":
                val, jac = self._dyn_block(z, X, T, F, L, dur, k, want_jac, KT)
            elif kind == "vel":
                val, jac = self._vel_block(X, dur, k, want_jac)
            elif kind == "feet":
                val, jac = self._feet_block(k, KT, F, dur, want_jac)
            elif kind == "clear":
                val, jac = self._clear_block(KT, k, want_jac)
            elif kind == "hold":                   # still stances: StanceModel.static_rows
                tau_h, f_h, lam_h = self.hold(z)
                val, jac = self.tm.static_rows(X[0], tau_h, f_h, KT[0], self.cfg["feet"]["still_friction"],
                                               self.margin_coef, self.fd, want_jac, lam=lam_h)
            elif kind == "settle":
                tau_s, f_s = self.settle(z)
                val, jac = self.tm.static_rows(X[self.N], tau_s, f_s, KT[self.N], self.cfg["feet"]["still_friction"],
                                               self.margin_coef, self.fd, want_jac)
            elif kind == "end share":
                fz = self.settle(z)[1][:, 2]
                pf = self.per_foot
                fl, fr = float(fz[:pf].sum()), float(fz[pf:].sum())
                lo_s, hi_s = self.end_left_share
                val = np.array([(1.0 - lo_s) * fl - lo_s * fr, (1.0 - hi_s) * fl - hi_s * fr])
                jac = (np.vstack([np.r_[np.full(pf, 1.0 - lo_s), np.full(pf, -lo_s)],
                                  np.r_[np.full(pf, 1.0 - hi_s), np.full(pf, -hi_s)]]) if want_jac else None)
            elif kind == "rest":                   # x_k - x_k-1 = 0: the plan arrives at rest
                val, jac = X[k] - X[k - 1], (np.c_[-np.eye(NX), np.eye(NX)] if want_jac else None)
            elif kind == "release":
                val, jac = self._release_block(X, dur, KT, want_jac)
            elif kind == "put":
                val, jac = self._put_block(KT, k, want_jac)
            elif kind == "capture":
                val, jac = self._capture_block(k, dur, z, KT, want_jac)
            elif kind == "terminal tilt":
                val, jac = KT[k]["tilt"], KT[k]["Jtilt"]
            else:
                val, jac = self._stance_block(X, KT, want_jac)
            g[b["start"]:b["start"] + b["size"]] = val
            if want_jac:
                jv.append(jac[b["pr"], b["pc"]])
        return g, (np.concatenate(jv) if want_jac else None)

    def objective_terms(self, z):
        X, T, F, L, dur = self.unpack(z)
        prior = sum(self.prior_scale * float(wv @ (X[k] - xh) ** 2)
                    for k, xh, wv in zip(self.keyframe_knots, self.keyframe_x, self.prior_w))
        w = self.cfg["objective"]
        per = self._per_progress()
        rate = self.rate_scale * (w["torque_rate"] * float(per @ np.sum(self._changes(T) ** 2, axis=1))
                                  + w["force_rate"] * float(per @ np.sum(self._changes(F).reshape(self.N - 1, -1) ** 2, axis=1)))
        integral = self.w_integral * self.torque_integral(T, dur)
        priced = self.w_release * float(dur[0] + dur[1]) + self.w_recovery * float(dur[2])   # until and after release
        dist = self.release(X, dur)["distance"]
        reach = -dist if self.kind == "max_distance" else 0.0    # a target is a constraint instead
        return {"distance": dist, "prior": prior, "rate": rate, "torque_integral": integral, "time": priced,
                "total": reach + prior + rate + integral + priced}

    def _changes(self, A):
        """A_k - A_k-1 over the knot steps the rates sum (the torques or the floor forces, k < N): every
        step but the release step (k = r), where the arm's load drops at once and the floor's with it."""
        d = A[1:] - A[:-1]
        d[self.r - 1] = 0.0
        return d

    def _per_progress(self):
        """1 / ds of each change _changes takes (from knot k - 1 to k: interval k - 1): the rates sum
        |change|^2 / ds, the integral of |d/ds|^2 over each phase's progress s, so neither the number of
        knots nor the length of a phase changes what they measure."""
        return 1.0 / self.ds[:-1]

    def torque_integral(self, T, dur):
        """sum over knots of dt_k sum_j (tau_kj / tau_max_j)^2, in s: the effort over time."""
        return float(self.steps(dur) @ np.sum(T ** 2, axis=1))

    def objective(self, z):
        if self.kind == "target_distance" and self.rate_scale == 0.0:
            _, T, _, _, dur = self.unpack(z)
            return self.torque_integral(T, dur)
        return self.objective_terms(z)["total"]

    def gradient(self, z):
        X, T, F, L, dur = self.unpack(z)
        w = self.cfg["objective"]
        grad = np.zeros(self.n)
        for k, xh, wv in zip(self.keyframe_knots, self.keyframe_x, self.prior_w):
            grad[self.ix(k)] += 2 * self.prior_scale * wv * (X[k] - xh)
        it0 = self.off["tau"]
        per = self._per_progress()
        gT = np.zeros_like(T)
        dT = self._changes(T) * per[:, None]
        gT[1:] += 2 * self.rate_scale * w["torque_rate"] * dT
        gT[:-1] -= 2 * self.rate_scale * w["torque_rate"] * dT
        if self.w_integral:
            gT += 2 * self.w_integral * self.steps(dur)[:, None] * T
            squares = np.sum(T ** 2, axis=1)
            grad[self.off["dur"]:self.off["dur"] + 3] += self.w_integral * (self.C.T @ squares) * self.time_unit
        grad[self.off["dur"]:self.off["dur"] + 3] += (np.array([self.w_release, self.w_release, self.w_recovery])
                                                      * self.time_unit)      # w_rel (T_turn + T_strike) + w_rec T_follow
        grad[it0:it0 + self.N * BODY] += gT.ravel()
        dF = self._changes(F) * per[:, None, None]
        gF = np.zeros_like(F)
        gF[1:] += 2 * self.rate_scale * w["force_rate"] * dF
        gF[:-1] -= 2 * self.rate_scale * w["force_rate"] * dF
        grad[self.off["f"]:self.off["f"] + F.size] += gF.ravel()
        if self.kind == "max_distance":             # -D, exact (_release_derivatives)
            J = []
            for k in (self.r - 1, self.r):
                Jv = self.tm.shot_jacobians(self.tm.fk(X[k], com=True))[0]
                J.append(self.tm.to_pose(Jv, self.tm.euler_rates(X[k])))
            grad[self._release_columns()[:2 * NX + 2]] -= self._release_derivatives(X, dur, J)[4]
        return grad

    def constraints(self, z):
        return self.row_scale * self.evaluate(z, False)[0]

    def jacobian(self, z):
        return self.jac_scale * self.evaluate(z, True)[1]

    def jacobianstructure(self):
        return self.jac_rows, self.jac_cols

    def intermediate(self, alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm,
                     regularization_size, alpha_du, alpha_pr, ls_trials):
        self.iterations = iter_count
        self.log.append((iter_count, obj_value, inf_pr, inf_du))
        if self.on_iteration is not None:
            self.on_iteration(alg_mod, iter_count, obj_value, inf_pr)
        return True

    def worst_violation(self, z):
        """Largest violation in the explicitly scaled NLP, including variable bounds."""
        g = self.constraints(z)
        if not np.all(np.isfinite(g)) or not np.all(np.isfinite(z)):
            return math.inf
        return float(max(np.max(self.cl - g, initial=0.0), np.max(g - self.cu, initial=0.0),
                         np.max(self.lb - z, initial=0.0), np.max(z - self.ub, initial=0.0)))

    def contact_feasibility(self, z):
        """Check the sensitive contact row groups at the current continuation round.

        Report unscaled excess over the budget, without rounding near the acceptance threshold.
        With a reference interval, slip excess uses reference-interval displacement units.
        Empty groups (e.g. capture disabled) pass. Non-finite rows fail rather than silently pass.
        """
        g = self.constraints(z)
        tol = float(self.cfg["solver"]["ipopt"].get("constr_viol_tol", 1e-4))
        scales = contact_scales(self.cfg)
        report = {}
        valid = True
        for name, indices in self.contact_rows.items():
            scale = float(scales.get(name, 1.0))
            finite = bool(np.all(np.isfinite(g[indices])))
            worst = float(np.max(np.maximum(g[indices] - self.cu[indices], 0.0), initial=0.0)) if finite else None
            ok = finite and worst <= tol
            report[name] = {"valid": bool(ok), "rows": len(indices), "scale": scale,
                            "max_excess": worst / scale if finite else None, "allowed_excess": tol / scale}
            valid = valid and ok
        return {"valid": bool(valid), **report}

    def clearance_feasibility(self, z):
        """Full-precision worst shortfall against the actual per-knot clearance bounds."""
        _, tolerance = clearance_settings(self.cfg)
        g = self.constraints(z)
        worst = 0.0
        for b in self.blocks:
            if b["kind"] != "clear":
                continue
            sl = slice(b["start"], b["start"] + b["size"])
            if not np.all(np.isfinite(g[sl])):
                return {"max_excess_m": None, "allowed_excess_m": tolerance}
            worst = max(worst, float(np.max((self.cl[sl] - g[sl]) / self.row_scale[sl], initial=0.0)))
        return {"max_excess_m": worst, "allowed_excess_m": tolerance}

    def violations(self, z):
        """Largest violation in each constraint kind, before explicit row scaling."""
        g = self.constraints(z)
        out = {}
        for b in self.blocks:
            sl = slice(b["start"], b["start"] + b["size"])
            v = (np.maximum(self.cl[sl] - g[sl], 0.0) + np.maximum(g[sl] - self.cu[sl], 0.0)) / self.row_scale[sl]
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
    cubic in time that starts at the path's speed and arrives at rest over the configured finish.rest_knots
    steps, the left foot staying where the throw left it (the plan chooses where the robot ends);
    without one they coast to a stop. Forces from a least-squares fit of each knot's base wrench,
    and of the start hold's and the end stance's; torques from the joint rows. The phase durations
    asked for are only where the solver starts (each within its bounds)."""
    tm, guess = problem.tm, problem.cfg["initial_guess"]
    ids = [problem.idur(p) for p in range(3)]
    dur = np.clip([(durations or guess["starts"][0])[name] for name in SEGMENTS],
                  problem.lb[ids] * problem.time_unit, problem.ub[ids] * problem.time_unit)
    durations = dict(zip(SEGMENTS, dur))
    N, keyframes = problem.N, problem.cfg["keyframes"]
    finish = keyframes[-1]["knot"] == "end"
    knots = problem.keyframe_knots[:-1] if finish else problem.keyframe_knots     # those on the path
    steps = problem.C @ dur                                     # every interval's step, s
    data = mujoco.MjData(tm.sim)
    kin = H1Kinematics(tm.sim, data)
    path = KeyframePath(tm.sim, data, kin, tm.keyframe_qpos[:len(knots)])
    X = np.zeros((N + 1, NX))
    for k in range(knots[-1] + 1):
        a = max(0, int(np.searchsorted(knots, k)) - 1)          # k lies between keyframes a and a + 1
        w = steps[knots[a]:knots[a + 1]] / steps[knots[a]]     # evenly in time between them
        X[k] = tm.pose(path.qpos(a + w[:k - knots[a]].sum() / w.sum()))
    margin = problem.joint_margins() + 1e-3
    if knots[-1] < N:
        s = float(path.length)                                   # the path's last keyframe
        ends = [KEYFRAME_KNOTS.index(kf["knot"]) for kf in keyframes[len(knots) - 2:len(knots)]]
        last = sum(durations[name] for name in SEGMENTS[ends[0]:ends[1]])    # its last piece, in s
        joints_end, speed, foot = path.joints(s), path.joints(s, 1) / last, path.foot(s)
        move_end = max(knots[-1] + 1, N - problem.rest_knots)
        span = max(float(steps[knots[-1]:move_end].sum()), 1e-6)
        goal = tm.keyframe_qpos[-1] if finish else None
        for k in range(knots[-1] + 1, N + 1):
            t = min(float(steps[knots[-1]:k].sum()), span)       # time since the path's last keyframe
            if finish:                                           # cubic Hermite: path speed -> at rest
                u = t / span
                joints = (joints_end + speed * span * (u - 2 * u ** 2 + u ** 3)
                          + (goal[tm.qadr] - joints_end) * (3 * u ** 2 - 2 * u ** 3))
            else:
                joints = joints_end + speed * 0.08 * (1 - math.exp(-t / 0.08))
            data.qpos[:] = path.template
            data.qpos[tm.qadr] = np.clip(joints, tm.q_lo + margin, tm.q_hi - margin)
            kin.ground_from_stance_foot("left", foot[:3], foot[3])
            X[k] = tm.pose(data.qpos)
    X[:, 3] = np.unwrap(X[:, 3])
    X[:, 6:] = np.clip(X[:, 6:], tm.q_lo + margin, tm.q_hi - margin)
    z = np.zeros(problem.n)
    z[problem.off["x"]:problem.off["x"] + (N + 1) * NX] = X.ravel()
    z[problem.off["dur"]:problem.off["dur"] + 3] = dur / problem.time_unit
    return _refit_inputs(problem, z)


def _refit_inputs(problem, z):
    """Fit cradle forces, floor loads, motor torques, both static endpoints and capture weights."""
    X, T, F, L, dur = problem.unpack(z)
    hold = problem.hold(z)
    tm = problem.tm
    P = [tm.corners(tm.fk(x)) for x in X]
    for k in [*range(problem.N), "hold", "settle"]:
        _fit_forces(problem, z, X, T, F, L, hold, dur, P, k)
    _fit_capture(problem, z)
    return np.clip(z, problem.lb, problem.ub)


def _fit_forces(problem, z, X, T, F, L, hold, dur, P, k):
    """Cradle and floor forces for one knot (or the start hold, or the end stance), then the joint
    torques: the cradle walls by least squares on the shot's push, the floor by static_forces (each
    foot pushing as nearly as it can straight down through the middle of its sole) over the sole
    points near the floor."""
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
        dtl, dtr, _, _ = problem.knot_dt(k, dur)
        carry, corners = k < problem.r, P[k]
        tau, f, lam = T[k], F[k], (L[k] if k < problem.r else None)
        q, v, a = problem._motion(xp, x, xn, dtl, dtr)
    base = tm.inverse(q, v, a)
    d = tm.d
    if carry:
        rot = d.xmat[tm.wrist].reshape(3, 3)
        ps = tm.shot_point(d)
        if k not in ("hold", "settle"):
            pn = tm.shot_point(tm.fk(xn))
            pp = pn if xp is None else tm.shot_point(tm.fk(xp))
            acc = (2.0 * (pn - ps) / dtr ** 2 if xp is None
                   else 2.0 * ((pn - ps) / dtr - (ps - pp) / dtl) / (dtl + dtr))
            tm.inverse(q, v, a)
        need = tm.shot_mass * (acc - tm.gravity) / tm.shot_weight
        dirs = rot @ tm.normals.T
        lam[:] = lsq_linear(dirs, need, bounds=(0.0, tm.caps / tm.shot_weight)).x
    term, parts = tm.contact_terms(np.zeros((problem.nc, 3)), lam if carry else None, True)
    required = base + term                     # what the floor and the motors must supply
    near = corners[:, 2] < problem.cfg["initial_guess"]["touch_height_m"]
    f[:] = 0.0
    if near.any():
        centers = np.array([tm.soles.center_world(tm.d, side) for side in ("left", "right")])
        forces, _ = static_forces(parts["jc"], tm.corners(tm.d), centers, required, problem.per_foot, near)
        f[:] = forces / tm.weight
    term, _ = tm.contact_terms(f, lam if carry else None)
    caps = (problem.tau_frac if k == "hold" else problem.settle_tau_frac if k == "settle"
            else problem.tau_caps[k])
    tau[:] = np.clip((base + term)[6:] / tm.tau_max, -caps, caps)


def _fit_capture(problem, z):
    """The support-vertex weights of each capture knot: the capture point as the nearest weighted
    mean (least squares, weights in [0, 1] summing to one) of the vertices near the floor."""
    if not problem.capture_knots:
        return
    X, dur = problem._x_dur(z)
    KT = problem._kinematic_terms(X, False)
    for k in problem.capture_knots:
        p_cap = problem.capture_point(k, KT, dur)[0]
        S = KT[k]["S"]
        near = np.nonzero(S[:, 2] < problem.cfg["initial_guess"]["touch_height_m"])[0]
        near = near if len(near) else np.arange(problem.ns)
        A = np.vstack([S[near, :2].T, np.ones(len(near))])
        b = np.zeros(problem.ns)
        b[near] = lsq_linear(A, np.r_[p_cap, 1.0], bounds=(0.0, 1.0)).x
        z[problem.ibeta(k)] = b


# ---------------------------------------------------------------------------------- solving
def solve(problem, z0, rounds=None, log_file=None, say=print, step=None, candidate_pool=None):
    """Continuation over the settings' rounds; each round warm-starts IPOPT from the last.
    say(text) reports the start and end of each round (None: nothing). step(round, iteration,
    distance, objective, infeasibility), if given, is called at every IPOPT iteration with the
    current iterate's distance past the rim; rounds count from 1 (the progress bars of optimize).

    IPOPT returns its last iterate, and a round that ends at its max_iter can leave that one shorter
    than, or less feasible than, one it passed. So the last round returns the best plan it met
    (_pick): among its iterates within solver.ipopt.constr_viol_tol of every constraint and bound
    (after our explicit row scaling, before IPOPT's internal scaling; restoration iterations do
    not count) and its final point, the one that throws farthest (objective.kind max_distance; for
    target_distance, the lowest final objective including optional rate regularization), preferring
    one the between-knots check trusts. Each round's history says which iteration it returned
    (best_iteration), why (chosen) and the dual infeasibility IPOPT ended it with
    (final_dual_infeasibility). If candidate_pool is supplied, also return (via that list) the
    final round's top-scoring and temporally spread feasible iterates for later screening; the
    normal three return values and nominal selection are unchanged."""
    import cyipopt
    rounds = rounds or problem.cfg["rounds"]
    options = problem.cfg["solver"]
    feasible = float(options["ipopt"].get("constr_viol_tol", 1e-4))
    def score(x):  # larger is better
        if problem.kind == "max_distance":
            return problem.release(*problem._x_dur(x))["distance"]
        return -problem.objective(x)  # final E2 objective, not just effort when rate guidance is on
    say = say or (lambda text: None)
    z, mult, info = z0.copy(), None, None
    history = []
    for i, rnd in enumerate(rounds):
        last = i == len(rounds) - 1
        # Keep continuation nonincreasing, including for a nonzero final E2 rate weight.
        middle_rate = max(0.1, min(1.0, 2.0 * target_final_rate_scale(problem.cfg)))
        problem.set_round(rnd, target_guidance=1.0 if i == 0 else middle_rate, final=last)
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
        kept = []                                    # the last round's KEEP_BEST best feasible iterates
        # One best iterate per time bucket, independent of the top-score heap. Bounded by
        # roughly 48 vectors even if the user raises the iteration limit.
        spread = {}
        bucket_size = max(1, math.ceil((int(rnd["max_iter"]) + 1) / 48))

        def watch(alg_mod, iteration, objective, infeasibility, nlp=nlp, number=i + 1, kept=kept, last=last):
            x = None
            if last and alg_mod == 0:                # the last round, not in restoration: one to keep?
                worst = max(float(np.max(v, initial=0.0)) for key, v in nlp.get_current_violations(scaled=False).items()
                            if key in ("g_violation", "x_L_violation", "x_U_violation"))
                if worst <= feasible:
                    x = np.array(nlp.get_current_iterate(scaled=False)["x"], dtype=float)
                    value = score(x)
                    if np.isfinite(value) and np.all(np.isfinite(x)):
                        item = (value, iteration, x.copy())
                        heapq.heappush(kept, item)   # a min-heap: drop the worst
                        if len(kept) > KEEP_BEST:
                            heapq.heappop(kept)
                        if candidate_pool is not None:
                            bucket = iteration // bucket_size
                            if bucket not in spread or item[:2] > spread[bucket][:2]:
                                spread[bucket] = item
            if step is not None:
                if x is None:
                    x = nlp.get_current_iterate(scaled=False)["x"]
                step(number, iteration, problem.release(*problem._x_dur(x))["distance"], objective, infeasibility)

        problem.on_iteration = watch
        say(f"round {i + 1}/{len(rounds)}: keyframe pull x{problem.prior_scale}, "
            f"rate scale x{problem.rate_scale}, "
            f"complementarity {rnd['complementarity']:.0e}, slip {rnd['slip']:.0e}")
        start, logged = time.time(), len(problem.log)
        if mult is None:
            z, info = nlp.solve(z)
        else:
            z, info = nlp.solve(z, lagrange=mult[0], zl=mult[1], zu=mult[2])
        mult = (info["mult_g"], info["mult_x_L"], info["mult_x_U"])
        iterations = problem.iterations
        returned, chosen = iterations, "final point"
        if last:
            if candidate_pool is not None:
                candidate_pool.extend(kept)
                candidate_pool.extend(spread.values())
                if problem.worst_violation(z) <= feasible:
                    candidate_pool.append((score(z), iterations, z.copy()))
            z, returned, chosen = _pick(problem, z, iterations, kept, feasible, score)
        terms = problem.objective_terms(z)
        history.append({"round": i + 1, "status": int(info["status"]),
                        "message": info["status_msg"].decode() if isinstance(info["status_msg"], bytes) else str(info["status_msg"]),
                        "iterations": iterations, "best_iteration": returned, "chosen": chosen,
                        "final_dual_infeasibility": (float(f"{problem.log[-1][3]:.3g}") if len(problem.log) > logged else None),
                        "seconds": round(time.time() - start, 1),
                        "distance_m": round(terms["distance"], 4), "objective": round(terms["total"], 5),
                        "keyframe_scale": problem.prior_scale, "rate_scale": problem.rate_scale})
        which = "" if returned == iterations else f", returned iteration {returned}: {chosen}"
        say(f"round {i + 1}: {history[-1]['message']}  distance {terms['distance']:.3f} m  "
            f"({iterations} iterations{which}, {history[-1]['seconds']} s)")
    problem.on_iteration = None
    return z, info, history


def _pick(problem, z_final, final_iteration, kept, feasible, score):
    """The last round's result (solve): of its kept feasible iterates and its final point (if
    feasible), the best scoring (score: the distance for max_distance, minus the torque effort for
    target_distance with zero rate guidance, otherwise minus the regularized objective) that the
    between-knots check trusts (timing; of the plans it did not trust, most
    lost the shot in physics); none trusted, the best scoring; nothing feasible, the final point.
    Returns (z, its iteration, why it was chosen)."""
    pool = list(kept)
    if problem.worst_violation(z_final) <= feasible:
        pool.append((score(z_final), final_iteration, z_final))
    if not pool:
        return z_final, final_iteration, "final point, no feasible iterate"
    pool.sort(key=lambda c: (-c[0], -c[1]))          # best first; of two alike, the later
    what = ("largest distance" if problem.kind == "max_distance" else
            "lowest regularized effort" if problem.rate_scale else "least torque effort")
    for value, iteration, z in pool:
        if timing(problem, z)[1]["trusted"]:
            return z, iteration, f"{what}, trusted between knots"
    return pool[0][2], pool[0][1], f"{what}, none trusted between knots"


def _candidate_signature(problem, z):
    """Compare playback-relevant motion: pelvis translation (1 cm), angles (0.05 rad),
    phase durations (50 ms) and normalized feedforward body torques (5% of nominal limits).
    Each group is compared by RMS so long trajectories do not dominate short ones."""
    X, T, _, _, dur = problem.unpack(z)
    return (X[:, :3] / 0.01, X[:, 3:] / 0.05, dur / 0.05, T / 0.05)


def _candidate_distance(a, b):
    return max(float(np.sqrt(np.mean((x - y) ** 2))) for x, y in zip(a, b))


def _candidate_portfolio(problem, nominal, pool, count, separation):
    """Additional final-round candidates, never replacing the legacy nominal result here.

    Independently check actual final-round constraints and variable bounds, then the existing
    between-knots test. Choose objective, discretization error, capture margin, recovery
    torque reserve and motion diversity in turn. The original candidate consumes one slot.
    These are screening heuristics, not claims of physical stability.
    """
    if count <= 1:
        return []
    feasible = float(problem.cfg["solver"]["ipopt"].get("constr_viol_tol", 1e-4))
    selected = [_candidate_signature(problem, nominal)]
    available = []
    seen = set()
    for score, iteration, z in sorted(pool, key=lambda c: (-c[0], -c[1])):
        # The heap and temporal archive can reference the same callback vector; the final
        # point may have the same iteration number but a different vector.
        key = z.tobytes()
        if key in seen:
            continue
        seen.add(key)
        if not np.isfinite(score) or not np.all(np.isfinite(z)):
            continue
        signature = _candidate_signature(problem, z)
        if _candidate_distance(signature, selected[0]) < separation:
            continue
        if problem.worst_violation(z) > feasible:
            continue
        _, between = timing(problem, z)
        if not between["trusted"]:
            continue
        error = max(between["dynamics_error"].values())
        X, T, _, _, dur = problem.unpack(z)
        # T is normalized by nominal motor limits. Use peak utilization of the
        # actual available torque over follow-through, not the strike.
        reserve = 1.0 - float(np.max(np.abs(T[problem.r:])) / motor_strength(problem.cfg))
        capture = -math.inf
        if problem.capture_knots:
            KT = problem._kinematic_terms(X, False)
            capture = min(_inside(problem.capture_point(k, KT, dur)[0],
                                  KT[k]["S"][KT[k]["S"][:, 2] < 1e-3, :2])
                          for k in problem.capture_knots)
        available.append(dict(score=score, iteration=iteration, z=z, signature=signature,
                              error=error, reserve=reserve, capture=capture))
    result = []
    policies = (("objective", lambda c: c["score"]),
                ("between_knots", lambda c: -c["error"]),
                ("capture_margin", lambda c: c["capture"]),
                ("recovery_reserve", lambda c: c["reserve"]))
    for i in range(count - 1):
        for c in available:
            c["separation"] = min(_candidate_distance(c["signature"], sig) for sig in selected)
        available = [c for c in available if c["separation"] >= separation]
        if not available:
            break
        reason, rank = policies[i] if i < len(policies) else ("diversity", lambda c: c["separation"])
        if reason == "between_knots" and problem.cfg.get("selection", {}).get("screen_between_knots", False):
            # Limit expensive geometric checks to the three best old discretization scores.
            # Keep this advisory: even an unfavorable screen cannot disqualify a plan.
            shortlist = sorted(available, key=lambda c: (c["error"], -c["score"], -c["iteration"]))[:3]
            best = min(shortlist, key=lambda c: (_screening_rank(sampled_dynamics(problem, c["z"])),
                                                 c["error"], -c["score"], -c["iteration"]))
            reason = "between_knots_screened"
        else:
            best = max(available, key=lambda c: (rank(c), c["score"], c["iteration"]))
        selected.append(best["signature"])
        result.append((best["z"], int(best["iteration"]), reason))
        available = [c for c in available if c is not best]
    return result


def timing(problem, z):
    """(timing, between_knots) of a solution: how long each phase lasts and what set it, and
    whether the knots resolve the motion.

    timing, per phase: duration_s; set_by, "objective" when the solver chose it, "knots" when it
    stopped where its longest step reaches time.max_step_ms (the phase wants more knots), "bound"
    at time.durations_s; steps_ms, its shortest and longest step; one_leg_s, how long one foot
    carries the robot alone (the other under 20 N); motors_at_cap, those at their planned share of
    torque (limits.torque_fraction*) over at least half of its knots: what paces it. Also the
    release time and the largest ratio of neighbouring steps.

    between_knots: is the motion between the knots what the knots claim? A knot's acceleration is
    the central difference over its neighbours, a_h; over the knots two away, a_2h, the error is
    four times as large for a smooth motion, so a_h is off by about (a_2h - a_h) / 3 (Richardson);
    through the mass matrix that is a force, as a share of each motor's limit, or of the weight on
    the pelvis rows. dynamics_error is each phase's largest (the knots whose stencils span the
    release are left out: the arm's load drops at once there), largest_step_cm the farthest a sole
    point of each foot, and the shot, move in one step, and trusted that every error stays under
    selection.max_between_knots_error. The 4 m plans of free_finish/start_00 and time_cost/start_01
    were not: a foot moved 39-41 cm in one 35 ms step, their dynamics were off by 0.6 of a motor's
    limit between knots, and in physics they lost the shot and fell (the clean plans: under 0.09)."""
    tm, N, r, pf = problem.tm, problem.N, problem.r, problem.per_foot
    X, T, F, L, dur = problem.unpack(z)
    steps = problem.steps(dur)
    ids = [problem.idur(p) for p in range(3)]
    lo, hi = problem.lb[ids] * problem.time_unit, problem.ub[ids] * problem.time_unit
    q = [tm.qpos(x) for x in X]
    error = np.zeros(3)
    for k in range(2, N - 1):
        if abs(k - r) > 1:
            v, a = problem._rates(q[k - 1], q[k], q[k + 1], steps[k - 1], steps[k])
            a2 = problem._rates(q[k - 2], q[k], q[k + 2], steps[k - 2] + steps[k - 1], steps[k] + steps[k + 1])[1]
            tm.inverse(q[k], v, a)                    # puts the knot in tm.d for its mass matrix
            force = problem._mass_matrix() @ (a2 - a) / 3.0
            p = problem.seg[k]
            error[p] = max(error[p], np.abs(force[:6]).max() / tm.weight, (np.abs(force[6:]) / tm.tau_max).max())
    move = lambda P: np.linalg.norm(np.diff(P, axis=0), axis=-1) * 100       # cm, per knot interval
    soles = move(np.array([tm.corners(tm.fk(x)) for x in X]))
    shot = move(np.array([tm.shot_point(tm.fk(x)) for x in X]))
    one_leg = (F[:, :, 2].reshape(N, 2, pf).sum(axis=2) * tm.weight > 20.0).sum(axis=1) == 1
    capped = np.abs(T) >= 0.99 * problem.tau_caps
    report = {"release_s": round(float(dur[0] + dur[1]), 4)}
    for p, name in enumerate(SEGMENTS):
        mine = problem.seg == p
        if dur[p] >= hi[p] * (1.0 - 5e-3):
            by = "knots" if problem.reach[p] < problem.cfg["time"]["durations_s"][name][1] else "bound"
        else:
            by = "bound" if dur[p] <= lo[p] * (1.0 + 5e-3) else "objective"
        report[name] = {"duration_s": round(float(dur[p]), 4), "set_by": by,
                        "steps_ms": [round(1e3 * float(steps[mine].min()), 1), round(1e3 * float(steps[mine].max()), 1)],
                        "one_leg_s": round(float(steps[mine & one_leg].sum()), 3),
                        "min_feedback_headroom_fraction": float(1. - np.max(np.abs(T[mine])) / motor_strength(problem.cfg)),
                        "max_planned_cap_utilization": float(np.max(np.abs(T[mine]) / problem.tau_caps[mine])),
                        "motors_at_cap": [tm.names[j].replace("_joint", "")
                                          for j in np.nonzero(capped[mine].mean(axis=0) >= 0.5)[0]]}
    report["largest_neighbour_ratio"] = round(float(np.max(np.maximum(steps[1:] / steps[:-1], steps[:-1] / steps[1:]))), 2)
    between = {"dynamics_error": {name: round(float(error[p]), 3) for p, name in enumerate(SEGMENTS)},
               "largest_step_cm": {"left_foot": round(float(soles[:, :pf].max()), 1),
                                   "right_foot": round(float(soles[:, pf:].max()), 1), "shot": round(float(shot.max()), 1)},
               "trusted": bool(error.max() <= problem.cfg["selection"]["max_between_knots_error"])}
    return report, between


def _inside(p, pts):
    """How far the 2-D point p lies inside the convex hull of the 2-D points pts, in m (negative:
    outside, by at least that much); for fewer than three points, or points in a line, minus the
    distance to the nearest of them."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    if not len(pts):
        return -math.inf
    if len(pts) >= 3:
        try:
            eq = ConvexHull(pts).equations
            return float(-(eq[:, :2] @ p + eq[:, 2]).max())
        except QhullError:
            pass
    return -float(np.min(np.linalg.norm(pts - p, axis=1)))


def _self_distance(problem, X, t):
    """How close the plan brings two body parts over its knots: the least distance over every pair of
    geoms MuJoCo's physics collides on the robot (self_collision_pairs), and over those of them that no
    collision group covers, so a gap in the groups shows up before a replay finds it. A report only;
    an entry is None when no pair comes within clearance.horizon_m."""
    tm = problem.tm
    m, horizon = tm.m, tm.horizon
    pairs = self_collision_pairs(m, tm.pelvis)
    covered = {(min(ga, gb), max(ga, gb)) for _, A, B, _ in tm.groups for ga, gb in zip(A.tolist(), B.tolist())}
    uncovered = [(a, b) not in covered for a, b in pairs.tolist()]
    a, b = pairs.T
    best = {"all_pairs": None, "pairs_no_group_covers": None}        # (distance, pair, knot)
    fromto = np.zeros(6)
    for k in range(problem.N + 1):
        d = tm.fk(X[k])
        near = np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b], axis=1) - m.geom_rbound[a] - m.geom_rbound[b] < horizon
        for i in np.flatnonzero(near):
            dist = mujoco.mj_geomDistance(m, d, int(a[i]), int(b[i]), horizon, fromto)
            for key in ("all_pairs", "pairs_no_group_covers")[:2 if uncovered[i] else 1]:
                if dist < horizon and (best[key] is None or dist < best[key][0]):
                    best[key] = (dist, i, k)
    body = lambda g: m.body(int(m.geom_bodyid[g])).name
    return {key: None if v is None else {"least_m": round(float(v[0]), 4), "between": [body(a[v[1]]), body(b[v[1]])],
                                         "knot": v[2], "at_s": round(float(t[v[2]]), 3)}
            for key, v in best.items()}


def summarize(problem, z):
    """Plain report of a solution: timing, release, landing, limits, feet and hand usage, the end
    stance, how the capture point stays on the feet and how close body parts come."""
    tm = problem.tm
    X, T, F, L, dur = problem.unpack(z)
    rel = problem.release(X, dur)
    t = problem.times(dur)
    vel = rel["vel"]
    land = rel["land"]
    names = tm.names
    utilization = (np.abs(T) / problem.tau_caps).max(axis=0)
    top = np.argsort(-utilization)[:6]
    speeds = []
    for k in range(1, problem.N + 1):
        speeds.append(np.abs(problem._vel_block(X, dur, k, False)[0]))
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
    end_f = problem.settle(z)[1][:, 2]       # the end stance (at rest, on flat feet: the rest and z rows)
    d = tm.fk(X[problem.N])
    width = problem.stance_width(X[problem.N], [tm.soles.center_world(d, side) for side in ("left", "right")])
    end = {"left_share": round(float(end_f[:problem.per_foot].sum() / max(end_f.sum(), 1e-9)), 3),
           "stance_width_m": round(width, 3),
           "pelvis_tilt_deg": float(np.degrees(np.arccos(np.clip(d.xmat[tm.pelvis][8], -1., 1.)))),
           "trunk_tilt_deg": float(np.degrees(np.arccos(np.clip(d.xmat[tm.torso][8], -1., 1.))))}
    capture = None                           # how well the capture point stays on the feet
    if problem.capture_knots:
        KT = problem._kinematic_terms(X, False)
        inside = []
        for k in problem.capture_knots:      # inside the shrunk soles' vertices within 1 mm of the floor
            S = KT[k]["S"]
            inside.append(_inside(problem.capture_point(k, KT, dur)[0], S[S[:, 2] < 1e-3, :2]))
        tight = problem.capture_knots[int(np.argmin(inside))]
        capture = {"from_s": round(float(t[problem.capture_knots[0]]), 3),
                   "after_release_s": round(float(t[problem.capture_knots[0]] - t[problem.r]), 3),
                   "least_inside_m": round(float(min(inside)), 4), "least_inside_at_s": round(float(t[tight]), 3)}
    phases_timing, between = timing(problem, z)
    return {
        "timing": phases_timing,
        "between_knots": between,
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
        "torque_integral_s": round(problem.torque_integral(T, dur), 4),    # the effort over time, unweighted
        "busiest_motors": {names[j]: round(float(utilization[j]), 3) for j in top},
        "recovery_headroom": {
            "minimum_fraction": float(1. - np.max(np.abs(T[problem.r:])) / motor_strength(problem.cfg)),
            "terminal_minimum_fraction": float(1. - np.max(np.abs(problem.settle(z)[0])) / motor_strength(problem.cfg)),
            "terminal_caps_fraction": dict(zip(names, (problem.settle_tau_frac / motor_strength(problem.cfg)).tolist())),
        },
        "fastest_joints": {names[j]: round(float(speed_frac[j]), 3) for j in np.argsort(-speed_frac)[:6]},
        "palm_force_n": [round(float(v), 1) for v in L[:, tm.palm] * tm.shot_weight],
        "feet_loaded_corners": phases[::max(1, problem.N // 18)],
        "keyframe_gaps": gaps,
        "end": end,
        **({"capture": capture} if capture else {}),
        "self_distance": _self_distance(problem, X, t),
        "objective":{k: round(v, 5) for k, v in problem.objective_terms(z).items()},
        "violations": {k: float(f"{v:.3g}") for k, v in problem.violations(z).items()},
        "contact_feasibility": problem.contact_feasibility(z),
        "clearance_feasibility": problem.clearance_feasibility(z),
    }


def reference_velocities(problem, dur, qpos):
    """The tangent velocities saved in plan.npz and used by playback's joint Hermite spline."""
    tm = problem.tm
    vel = np.zeros((problem.N + 1, NX))
    for k in range(1, problem.N):
        vel[k] = problem._rates(qpos[k - 1], qpos[k], qpos[k + 1], *problem.knot_dt(k, dur)[:2])[0]
    mujoco.mj_differentiatePos(tm.m, tm._diff, problem.steps(dur)[-1], qpos[-2], qpos[-1])
    vel[-1] = tm._diff[tm.dofs]
    return vel


def _pose_spline(problem, X, dur):
    """Hermite joint/base reference using the saved velocities. The pelvis orientation is
    interpolated in unwrapped Euler coordinates, with body-frame angular rates converted
    consistently at knots. This is a reconstructed nominal base path, not a playback command.
    """
    tm = problem.tm
    qpos = np.array([tm.qpos(x) for x in X])
    rates = reference_velocities(problem, dur, qpos)
    for k, x in enumerate(X):
        rates[k, 3:6] = np.linalg.solve(tm.euler_rates(x), rates[k, 3:6])
    return CubicHermiteSpline(problem.times(dur), X, rates)


def _tangent_rates(tm, x, dx, ddx):
    """Convert spline pose derivatives to MuJoCo's velocity/acceleration coordinates."""
    v, a = dx.copy(), ddx.copy()
    E = tm.euler_rates(x)
    # Directional derivative of E along the Euler rate, with a bounded angular perturbation.
    h = 1e-5 / max(1., float(np.linalg.norm(dx[3:6])))
    dE = (tm.euler_rates(x + h * dx) - tm.euler_rates(x - h * dx)) / (2. * h)
    v[3:6] = E @ dx[3:6]
    a[3:6] = E @ ddx[3:6] + dE @ dx[3:6]
    return v, a


def _screening_rank(report):
    """Lexicographic advisory geometric risk for the between-knots portfolio slot."""
    phases = (report.get("screening") or {}).get("phases", {})
    if not report.get("finite") or not phases or any(p.get("nonfinite") for p in phases.values()):
        return (math.inf,) * 4
    def worst(key, transform):
        return max((transform(p[key]["value"]) for p in phases.values() if key in p), default=math.inf)
    return (worst("max_clearance_shortfall_m", lambda v: v),
            worst("min_sole_height_m", lambda v: max(0., -v)),
            worst("max_circle_excess_m", lambda v: v),
            worst("max_joint_speed_ratio", lambda v: max(0., v - 1.)))


def _screen_sample(problem, v, f, k, ts, report):
    """Sample the reconstructed nominal motion, not the actual closed-loop trajectory.

    Use existing clearance groups and carry-phase margins; the shot is not carried after r.
    Load threshold is 2% of reference weight per point (diagnostic only).
    """
    tm = problem.tm
    d = tm.d  # inverse() has already evaluated this sample's position and velocity
    P = tm.corners(d)
    groups, margins = problem._clearance_bounds(k)
    clear, _ = tm.clearances(d, k < problem.r)
    def record(name, value, *, minimum=False, group=None):
        value = float(value)
        if not math.isfinite(value):
            report["nonfinite"] = True
            return
        prev = report.get(name)
        if prev is None or (value < prev["value"] if minimum else value > prev["value"]):
            report[name] = {"value": value, "interval": k, "time_s": ts}
            if group is not None:
                report[name]["group"] = group
    for i, margin in zip(groups, margins):
        name = tm.groups[i][0]
        record("min_clearance_m", clear[i], minimum=True, group=name)
        record("max_clearance_shortfall_m", max(0., margin - clear[i]), group=name)
        if name == "shot-body":
            record("min_carried_shot_clearance_m", clear[i], minimum=True, group=name)
    record("min_sole_height_m", P[:, 2].min(), minimum=True)
    record("max_foot_radius_m", np.linalg.norm(P[:, :2], axis=1).max())
    record("max_circle_excess_m", max(0., np.linalg.norm(P[:, :2], axis=1).max() - math.sqrt(problem.limit_r2)))
    record("max_joint_speed_rad_s", np.max(np.abs(v[6:])))
    record("max_joint_speed_ratio", np.max(np.abs(v[6:]) / tm.v_max))
    for half, body in ((slice(0, problem.per_foot), tm.corner_body[0]),
                       (slice(problem.per_foot, problem.nc), tm.corner_body[problem.per_foot])):
        loaded = f[half, 2] >= 0.02
        if np.any(loaded):
            J = tm.point_jacobians(d, body, P[half][loaded])
            record("max_loaded_point_speed_m_s", np.linalg.norm((J @ v)[:, :2], axis=1).max())


def sampled_dynamics(problem, z):
    """Independent, advisory off-knot residual at quarter/mid/three-quarter samples.

    Joint reference and torque interpolation match PlanFollower's nominal feedforward path;
    the base is reconstructed and contact inputs are linearly interpolated. Never blend
    cradle loads across release: hold the last carried load up to release, then use none.
    The last dynamic torque/ground-force sample is held to the endpoint (as in playback
    for torque). This is not a continuous-time certificate or a closed-loop simulation.
    """
    tm = problem.tm
    X, T, F, L, dur = problem.unpack(z)
    t = problem.times(dur)
    spline = _pose_spline(problem, X, dur)
    errors = {name: {"base": 0., "motors": 0.} for name in SEGMENTS}
    worst = None
    screen = getattr(problem, "cfg", {}).get("selection", {}).get("screen_between_knots", False)
    geometry = {name: {} for name in SEGMENTS} if screen else None
    for k in range(problem.N):
        name = SEGMENTS[problem.seg[k]]
        for u in (0.25, 0.5, 0.75):
            ts = float(t[k] + u * (t[k + 1] - t[k]))
            x = spline(ts)
            v, a = _tangent_rates(tm, x, spline(ts, 1), spline(ts, 2))
            j = min(k + 1, problem.N - 1)
            tau = (1. - u) * T[k] + u * T[j]
            f = (1. - u) * F[k] + u * F[j]
            lam = None if k >= problem.r else (1. - u) * L[k] + u * L[min(k + 1, problem.r - 1)]
            base = tm.inverse(tm.qpos(x), v, a)
            term, _ = tm.contact_terms(f, lam)
            residual = np.abs(tm.scale(base + term, tau))
            if screen:
                _screen_sample(problem, v, f, k, ts, geometry[name])
            if not np.all(np.isfinite(residual)):
                return {"finite": False, "samples_per_interval": 3, "phase_errors": None, "worst": None, "screening": None}
            err_b, err_m = float(residual[:6].max()), float(residual[6:].max())
            errors[name]["base"] = max(errors[name]["base"], err_b)
            errors[name]["motors"] = max(errors[name]["motors"], err_m)
            peak = max(err_b, err_m)
            if worst is None or peak > worst["error"]:
                worst = {"error": peak, "interval": k, "time_s": ts, "phase": name}
    report = {"finite": True, "samples_per_interval": 3, "phase_errors": errors, "worst": worst}
    if screen:
        report["screening"] = {"advisory": True, "loaded_point_fraction": 0.02, "phases": geometry}
    return report


def save_solution(problem, z, out_dir, extra=None):
    """Write plan.npz (everything needed to replay it), summary.json, config.yaml and cradle.json."""
    tm = problem.tm
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X, T, F, L, dur = problem.unpack(z)
    qpos = np.array([tm.qpos(x) for x in X])
    t = problem.times(dur)
    vel = reference_velocities(problem, dur, qpos)
    np.savez(out_dir / "plan.npz", z=z, t=t, qpos=qpos, vel=vel, tau=T * tm.tau_max,
             forces=F * tm.weight, cradle_forces=L * tm.shot_weight, hold_tau=problem.hold(z)[0] * tm.tau_max,
             settle_tau=problem.settle(z)[0] * tm.tau_max,
             release_knot=problem.r, dofs=tm.dofs)
    summary = summarize(problem, z)
    # Advisory only until measured residuals have been calibrated against physics. Keep the
    # existing trusted/acceptance criterion unchanged across the V6 and V7 campaigns.
    summary["between_knots"]["sampled_dynamics"] = sampled_dynamics(problem, z)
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
    z0 = initial_guess(problem, durations)
    run_dir = Path(out_dir) / f"start_{index:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    say(f"{durations}: initial distance {problem.objective_terms(z0)['distance']:.3f} m")
    count, separation = candidate_settings(config)
    bank = run_dir / "candidates"
    if bank.exists():
        raise FileExistsError(f"{bank} already exists; use a fresh output directory for a new solve")
    pool = [] if count > 1 else None
    z, info, history = solve(problem, z0, log_file=str(run_dir / "ipopt"), say=say, step=step,
                             candidate_pool=pool)
    extra = {"start": index, "start_durations_s": durations, "rounds": history}
    summary = save_solution(problem, z, run_dir, extra)
    if pool is not None:
        candidates = _candidate_portfolio(problem, z, pool, count, separation)
        nominal = bank / "candidate_00"
        nominal.mkdir(parents=True)
        for filename in ("plan.npz", "summary.json", "config.yaml", "cradle.json"):
            shutil.copy2(run_dir / filename, nominal / filename)
        entries = [{"id": nominal.name, "iteration": history[-1]["best_iteration"], "reason": "nominal"}]
        for j, (alternative, iteration, reason) in enumerate(candidates, 1):
            folder = bank / f"candidate_{j:02d}"
            alt_history = [dict(h) for h in history]
            terms = problem.objective_terms(alternative)
            alt_history[-1].update(best_iteration=iteration, chosen=f"portfolio: {reason}",
                                   distance_m=round(terms["distance"], 4), objective=round(terms["total"], 5))
            save_solution(problem, alternative, folder, dict(extra, rounds=alt_history))
            entries.append({"id": folder.name, "iteration": iteration, "reason": reason})
        (bank / "manifest.json").write_text(json.dumps({"requested": count, "candidates": entries}, indent=2))
        say(f"retained {len(entries)}/{count} candidate plans for physics-aware replay")
    worst = max(summary["violations"], key=summary["violations"].get)
    phases = ", ".join(f"{name} {summary['timing'][name]['duration_s']:.3f} s ({summary['timing'][name]['set_by']})"
                       for name in SEGMENTS)
    say(f"done: {summary['landing']['distance_past_rim_m']} m past the rim, release at {summary['timing']['release_s']} s "
        f"({phases}), largest violation {summary['violations'][worst]:.1e} ({worst})"
        f"{'' if summary['between_knots']['trusted'] else ', NOT trusted between knots'}; {run_dir}")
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
    sim = load_scene(config)
    keyframe_qpos = [q.tolist() for q in keyframe_poses(sim, keyframe_files(config))]
    starts = starts or [dict(config["initial_guess"]["starts"][0])]
    jobs = [(i, s, config, cradle, keyframe_qpos, str(out_dir)) for i, s in enumerate(starts)]
    workers = workers or min(len(jobs), max(1, (os.cpu_count() or 2) - 1))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"        # the workers multiply many small matrices: threads only add overhead
    with Manager() as manager, ProcessPoolExecutor(max_workers=workers) as pool:
        queue = manager.Queue()
        futures = [pool.submit(_run_start, job + (queue,)) for job in jobs]
        objective = config["objective"]
        _progress_bars(queue, futures, config["rounds"], show_objective=objective["kind"] != "max_distance"
                       or objective["time_to_release"] > 0 or objective["recovery_time"] > 0)
        results = [f.result() for f in futures]
    def score(item):                 # feasible and trusted between knots first; then the farthest throw
        s = item[1]                  # (for a target distance, the least torque effort)
        ok = (max(s["violations"].values()) < config["selection"]["max_violation"]
              and s["between_knots"]["trusted"] and contact_feasibility_ok(config, s)
              and clearance_feasibility_ok(config, s) and terminal_tilt_feasibility_ok(config, s))
        distance = s["landing"]["distance_past_rim_m"]
        objective = config["objective"]
        if objective["kind"] == "target_distance":
            ok = ok and abs(distance - objective["target_distance_m"]) <= objective["target_tolerance_m"] + 1e-9
            return ok, -s["torque_integral_s"]
        return ok, distance
    best = max(results, key=score)
    (out_dir / "best.json").write_text(json.dumps({"best_start": best[0], "selection": "nominal_before_replay",
        "best_plan_valid": bool(score(best)[0]),
        "results": {
        i: {"distance_past_rim_m": s["landing"]["distance_past_rim_m"], "release_s": s["timing"]["release_s"],
            "objective": s["objective"]["total"], "trusted_between_knots": s["between_knots"]["trusted"],
            "torque_integral_s": s["torque_integral_s"], "violations": s["violations"],
            "contact_feasibility": s["contact_feasibility"],
            "clearance_feasibility": s["clearance_feasibility"]}
        for i, s in results}}, indent=2))
    label = "Diagnostic (no valid plan)" if not score(best)[0] else "Best"
    print(f"{label}: start {best[0]}, {best[1]['landing']['distance_past_rim_m']} m past the rim, release at "
          f"{best[1]['timing']['release_s']} s, objective {best[1]['objective']['total']}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description="Whole-body trajectory optimization of the standing put.")
    parser.add_argument("--config", help="config, YAML (default: configs/trajopt/optimization.yaml); with --play / "
                                         "--view, its playback section replaces the run's own")
    solving = parser.add_argument_group("solve")
    solving.add_argument("--out", help="output folder (default: the config's output.dir); "
                                       "with --export, the pose file to write")
    solving.add_argument("--starts", type=int, help="use the first N start timings of the config (default: all)")
    solving.add_argument("--workers", type=int, help="parallel processes (default: one per start, up to cores - 1)")
    solved =parser.add_argument_group("a solved run (src/playback.py)")
    solved.add_argument("--play", metavar="RUN_DIR", help="MuJoCo physics rollout of a solved plan, with pictures")
    solved.add_argument("--play-candidates", metavar="RUN_DIR", help="replay every plan a start kept: the solver's own stays if it passes "
                             "in physics, else the best valid backup takes its place (no filmstrips; each "
                             "replay is filmed: throw.mp4)")
    solved.add_argument("--video", metavar="RUN_DIR", nargs="+",
                        help="film played runs again from their saved rollouts (throw.mp4), simulating nothing")
    solved.add_argument("--view", metavar="RUN_DIR", help="watch the physics rollout (use mjpython on macOS)")
    solved.add_argument("--list", metavar="RUN_DIR", help="print every knot's time, foot spots and loads")
    solved.add_argument("--export", metavar="RUN_DIR", help="write one knot (--knot) as a keyframe pose file (--out)")
    solved.add_argument("--knot", type=int, help="the knot --export writes")
    solved.add_argument("--plant", choices=("right", "left"), default="right", help="the foot the exported file plants")
    solved.add_argument("--no-balance", action="store_true",
                        help="export with balance_solve.on false (an in-motion snapshot)")
    solved.add_argument("--overwrite", action="store_true", help="let --export replace an existing file")
    args = parser.parse_args()
    if args.play_candidates:
        from docs.collect_experiments import replay_start
        from .playback import playback_settings
        settings = playback_settings(load_optimization(args.config), args.config) if args.config else None
        replay_start(Path(args.play_candidates), config=settings)
        return
    if args.video:
        from .playback import playback_settings, save_video
        settings = playback_settings(load_optimization(args.config), args.config) if args.config else None
        for run_dir in args.video:
            try:
                print(save_video(run_dir, settings))
            except Exception as exc:
                print(f"{run_dir}: no video ({type(exc).__name__}: {exc})")
        return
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
    if args.starts is not None and args.starts < 1:
        parser.error("--starts needs N >= 1")
    config = check_config(load_optimization(args.config))
    starts = [dict(t) for t in config["initial_guess"]["starts"][:args.starts]]
    out = args.out or str(repo_path(config["output"]["dir"]))
    optimize(out, starts, config, args.workers)


if __name__ == "__main__":
    main()
