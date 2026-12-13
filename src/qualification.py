"""Shared plan and replay gates. Never infer acceptance from rounded display fields."""

import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline

from .configuration import ROOT, load_config, load_yaml, repo_path
from .inspect_h1 import DEFAULT_FULL_URDF


def row_tolerance(cfg):
    return min(float(cfg["selection"]["max_violation"]),
               float(cfg["solver"]["ipopt"].get("constr_viol_tol", 1e-4)))


def spline_extrema(t, q, v, vmax, lower, upper):
    """Exact scalar extrema on every Hermite interval, including linear degeneracies."""
    h = np.diff(t)[:, None]
    slope = np.diff(q, axis=0) / h
    left, right = v[:-1], v[1:]
    middle = 3*slope - left - right
    # dq/dt = A u² + B u + C with dimensionless u in [0, 1].
    A, B, C = left - 2*middle + right, 2*(middle-left), left

    def ratio(a, b):
        return np.clip(np.divide(a, b, out=np.zeros_like(a), where=b != 0), 0., 1.)

    u = ratio(-B, 2*A)
    peak = np.maximum(np.maximum(abs(left), abs(right)), abs((A*u+B)*u+C)) / vmax
    # Stable quadratic roots. Negative discriminant implies a monotone segment.
    root = -0.5 * (B + np.copysign(np.sqrt(np.maximum(B*B-4*A*C, 0.)), B))
    violation = max(0., float(np.max(q-upper)), float(np.max(lower-q)))
    for u in (ratio(root, A), ratio(C, root)):
        y = q[:-1] + h*u*(C + u*(B/2 + u*A/3))
        violation = max(violation, float(np.max(y-upper)), float(np.max(lower-y)))
    i, j = np.unravel_index(peak.argmax(), peak.shape)
    return {"speed_fraction": float(peak[i, j]), "speed_interval": int(i), "speed_joint": int(j),
            "secant_fraction": float(np.max(abs(slope)/vmax)), "position_violation_rad": violation}


def physical_checks(p, z, profile=None):
    """Independent checks in physical units, also usable on historical vectors."""
    tm = p.tm
    X, _, F, L, dur = p.unpack(z)
    t = p.times(dur)
    h = np.diff(t)
    V = np.zeros_like(X)
    V[-1] = (X[-1]-X[-2])/h[-1]
    kt = p._kinematic_terms(X, False)
    defects, force_errors = [], []
    for k in range(p.N):
        q, v, a = p._motion(X[k-1] if k else None, X[k], X[k+1], *p.knot_dt(k, dur)[:2])
        V[k] = v
        V[k, 3:6] = np.linalg.solve(tm.euler_rates(X[k]), v[3:6])
        if k < p.r:
            tm.inverse(q, v, a)
            acc, _ = p._point_accel(tm.d, a)
            fd = p._accel(kt[k-1]["shot"] if k else None, kt[k]["shot"], kt[k+1]["shot"],
                          h[k-1] if k else None, h[k])
            defects.append(np.linalg.norm(acc-fd) / tm.g)
            push = kt[k]["Rw"] @ tm.normals.T @ L[k] * tm.shot_weight
            force_errors.append(np.linalg.norm(tm.shot_mass*(acc-tm.gravity)-push))
    margin = p.joint_margins()
    result = spline_extrema(t, X[:, 6:], V[:, 6:], p.vlim, tm.q_lo+margin, tm.q_hi-margin)
    # The base is free in playback. Use the planned Euler path as a geometric
    # screen. Only the joint spline extrema above are continuous certificates.
    path = CubicHermiteSpline(t, X, V)
    clearance = math.inf
    for x, time in zip(path(t[:-1]+0.5*h), t[:-1]):
        carry = time < t[p.r]
        gap, _ = tm.clearances(tm.fk(x), carry)
        clearance = min(clearance, float(np.min(gap-tm.group_margin)))
    P = np.array([e["P"] for e in kt])
    fz = np.vstack((F[:, :, 2], np.zeros(p.nc)))
    speed = np.linalg.norm(np.diff(P[:, :, :2], axis=0), axis=2)/h[:, None]
    slip = (fz[:-1]+fz[1:])*speed**2
    loaded = np.maximum(fz[:-1], fz[1:])*tm.weight >= 20.
    drift = np.sum(speed*h[:, None]*loaded, axis=0)
    gap = fz * P[:, :, 2]
    beta_gap = max((float(np.max(z[p.ibeta(k)]*kt[k]["S"][:, 2])) for k in p.capture_knots), default=0.)
    speed_jump = np.max(abs(2*path.c[1, 1:, 6:] -
                            (6*path.c[0, :-1, 6:]*h[:-1, None] + 2*path.c[1, :-1, 6:])))
    cap = tm.caps / tm.shot_weight
    finite = np.isfinite(cap)
    forces = np.vstack((p.hold(z)[2], L))
    utilization = np.max(forces[:, finite]/cap[finite], initial=0.)
    if len(tm.finger_matrix):
        shared = abs(forces @ tm.finger_matrix.T) / p.cfg["hand"]["finger_strength_fraction"]
        utilization = max(utilization, float(np.max(shared)))
    result.update(max_acceleration_jump_rad_s2=float(speed_jump),
                  peak_finger_fraction=float(utilization),
                  min_palm_n=float(np.min(forces[:, tm.palm])*tm.shot_weight),
                  shot_defect_g=float(max(defects)), shot_defect_knot=int(np.argmax(defects)),
                  shot_balance_error_n=float(max(force_errors)), midpoint_clearance_margin_m=clearance,
                  slip_ratio=float(np.max(slip)/p.slip_budget),
                  load_height_m=float(np.max(gap)), capture_height_m=beta_gap,
                  loaded_max_speed_m_s=float(np.max(speed[loaded], initial=0.)),
                  loaded_total_travel_m=float(np.max(drift)),
                  loaded_height_m=float(np.max(P[:, :, 2][fz*tm.weight >= 20.], initial=0.)),
                  airborne_shear_n=float(tm.weight*np.max(np.linalg.norm(F[:, :, :2], axis=2)
                                                        [P[:-1, :, 2] > .02], initial=0.)))
    if profile is not None:
        profile.update(shot_defect_g=defects, shot_balance_error_n=force_errors,
                       palm_force_n=(L[:, tm.palm]*tm.shot_weight).tolist(),
                       slip_ratio_per_interval=(slip.max(axis=1)/p.slip_budget).tolist())
        row, _ = p.jacobianstructure()
        magnitude = np.zeros(p.m_rows)
        np.maximum.at(magnitude, row, abs(p.jacobian(z)))
        profile["gradient_percentiles_50_95_100"] = {
            name: np.percentile(magnitude[rows], [50, 95, 100]).tolist()
            for name, rows in (("gap", p.comp_rows), ("slip", p.slip_rows), ("all", slice(None)))}
    return result


def qualify(p, z, trusted, *, final=True, worst=None, profile=None):
    """Qualification deliberately fails closed. Use raw numbers, never summary rounding."""
    if not np.isfinite(z).all():
        return {"accepted": False, "reasons": ["nonfinite decision vector"]}
    worst = p.worst_violation(z) if worst is None else worst
    checks = physical_checks(p, z, profile)
    reasons = []
    tol = row_tolerance(p.cfg)
    if not final:
        reasons.append("continuation incomplete")
    if not np.isfinite(worst) or worst > tol:
        reasons.append("constraint or variable bound")
    if not trusted:
        reasons.append("between-knot dynamics")
    if not all(math.isfinite(x) for x in checks.values()) or not math.isfinite(p.objective(z)):
        reasons.append("nonfinite evaluation")
    if p.release(*p._x_dur(z))["distance"] <= 0:
        reasons.append("inside circle")
    if checks["speed_fraction"] > 1 + tol or checks["position_violation_rad"] > tol:
        reasons.append("spline limits")
    if checks["midpoint_clearance_margin_m"] < -tol:
        reasons.append("midpoint clearance")
    if checks["shot_defect_g"] > p.cfg["selection"].get("max_shot_defect_g", .25) + 2*tol:
        reasons.append("shot acceleration discrepancy")
    # Rescaling must not relax the physical budgets on lightly loaded fast points.
    if checks["slip_ratio"] > 1.01:
        reasons.append("physical slip")
    if max(checks["capture_height_m"], checks["load_height_m"]) > 1.01*p.round["complementarity"]:
        reasons.append("physical complementarity")
    return {"accepted": not reasons, "reasons": reasons, "checks": checks,
            "max_violation": float(worst) if math.isfinite(worst) else None, "tolerance": tol}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs_hash(cfg):
    """Hash actual source bytes (including uncommitted edits) and resolved inputs."""
    scene = repo_path(cfg["robot"]["scene"])
    root = ET.parse(scene)
    compiler = root.find("compiler")
    meshdir = scene.parent / (compiler.get("meshdir", "") if compiler is not None else "")
    return digest({"config": cfg, "mujoco": mujoco.__version__, "scene": file_hash(scene),
                   "meshes": {e.get("file"): file_hash(meshdir/e.get("file"))
                              for e in root.findall(".//asset/mesh[@file]")},
                   "urdf": file_hash(DEFAULT_FULL_URDF),
                   "poses": [load_config(repo_path(k["file"])) for k in cfg["keyframes"]],
                   "source": {f.name: file_hash(f) for f in (ROOT/"src").glob("*.py")}})


def plan_id(folder, cfg):
    return digest([inputs_hash(cfg), file_hash(folder/"plan.npz"), file_hash(folder/"cradle.json")])


def plan_problem(folder, summary=None, expected=None):
    folder = Path(folder)
    try:
        if summary is None:
            summary = json.loads((folder/"summary.json").read_text())
        gate = summary.get("qualification", {})
        if gate.get("accepted") is not True:
            return ", ".join(gate.get("reasons", [])) or "unqualified or legacy plan"
        cfg = load_yaml(folder/"config.yaml")
        if expected is not None and cfg != expected:
            return "configuration changed"
        if (not summary["between_knots"]["trusted"] or not math.isfinite(gate["max_violation"])
                or gate["max_violation"] > row_tolerance(cfg)):
            return "invalid qualification"
        if not all(math.isfinite(x) for x in (*gate["checks"].values(), *summary["ranking"].values())):
            return "nonfinite qualification"
        if summary.get("plan_id") != plan_id(folder, cfg):
            return "stale plan or inputs"
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ET.ParseError):
        return "missing or invalid plan inputs"
    return None


SECTOR_HALF_ANGLE_DEG = 17.46        # World Athletics: the landing sector is 34.92 deg wide
RELEASE_TIME_TOLERANCE_S = 0.025     # separation time relative to the planned release


def _physics_problem(m, cfg):
    """Why a replay does not count (None when it does)."""
    if m is None:
        return "not replayed"
    if m["error"]:
        return f"error: {m['error']}"
    if "stood" not in m:
        return "replayed before the standing and shot-touch checks: --play it again"
    release = m.get("release")
    if not release:
        return "shot not released"
    reason = m.get("release_reason")
    if reason != "commanded_release":
        return "grip loss" if reason == "grip_loss" else "release was not commanded"
    actual, planned = release.get("time_after_start_s"), release.get("planned_time_s")
    if not all(type(t) in (int, float) and math.isfinite(t) for t in (actual, planned)):
        return "release timing unavailable"
    if not planned - RELEASE_TIME_TOLERANCE_S <= actual <= planned + RELEASE_TIME_TOLERANCE_S:
        return "released outside the timing window"
    if m["shot_touched_robot_after_release"]:
        return "the shot touched the robot after release"

    landing = m.get("landing")
    if landing is None or not landing["measured"]:
        return "shot did not land"
    if m["fell"]:
        return "fell"
    if not m["stood"]:
        return ("ended with more than its soles on the floor" if m["end"]["floor_touched_by"]
                else "not still at the end")
    if not m["feet_inside_circle"]:
        return "a foot outside the circle"
    distance = landing["distance_past_rim_m"]
    if not math.isfinite(distance) or distance <= 0:
        return "no positive measured distance"
    if (not math.isfinite(landing["sector_angle_deg"]) or not math.isfinite(m["feet_max_radius_m"])
            or not all(math.isfinite(v) for v in (release["speed_m_s"], release["elevation_deg"], *release["pos_m"]))):
        return "nonfinite replay"
    if m.get("nonfoot_contact"):
        return "non-foot ground contact"
    if m.get("completed") is False:
        return "incomplete replay"
    if cfg and cfg["objective"]["kind"] == "target_distance":
        miss = distance - cfg["objective"]["target_distance_m"]
        if abs(miss) > cfg["selection"]["measured_target_tolerance_m"]:
            return "missed measured target"
    if abs(landing["sector_angle_deg"]) > SECTOR_HALF_ANGLE_DEG:
        return "landed outside the sector"
    return None


def physics_problem(m, cfg=None):
    try:
        return _physics_problem(m, cfg)
    except (KeyError, TypeError, ValueError, AttributeError):
        return "invalid replay metrics"


def replay_problem(folder, summary, metrics, cfg):
    """Check identity before trusting a cached replay, even one that fell."""
    if not metrics:
        return "not replayed"
    try:
        if (metrics["plan_id"] != summary["plan_id"] or metrics["playback"] != cfg["playback"]
                or metrics["rollout_hash"] != file_hash(folder/"rollout.npz")):
            return "stale replay"
        if metrics["metrics_hash"] != digest({k: v for k, v in metrics.items() if k != "metrics_hash"}):
            return "changed metrics"
    except (OSError, KeyError, ValueError, TypeError):
        return "missing or invalid replay inputs"
    return None


def validated_start(run, expected=None):
    """Rank only verified measured outcomes. Return None if none qualified."""
    scores = {}
    for folder in sorted(Path(run).glob("start_*")):
        try:
            summary = json.loads((folder/"summary.json").read_text())
            if plan_problem(folder, summary, expected):
                continue
            cfg = load_yaml(folder/"config.yaml")
            m = json.loads((folder/"metrics.json").read_text())
            if replay_problem(folder, summary, m, cfg) or physics_problem(m, cfg):
                continue
            scores[int(folder.name.split("_")[-1])] = (m["landing"]["distance_past_rim_m"]
                if cfg["objective"]["kind"] == "max_distance" else -summary["ranking"]["total"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return max(scores, key=scores.get, default=None)
