"""
traj_gen.py
-----------
E0: trajectory generation for a put by the right arm alone (E1/E2 are the whole-body optimization,
src/traj_opt.py). The pelvis is welded to the world, the legs, torso and left arm are held by
equality constraints, and only the 7 right-arm motors and the 12 right-finger motors act. The 4 kg /
110 mm shot is a free body held by contact; the scene, motor limits, contact model, release detection
and landing rule are those of the whole-body playback (src/playback.py).

For each commanded launch angle in configs/trajgen/arm_only.yaml (angles:):
  grasp      the keyframe arm_only_start.json, held still for settle_s; that physical state starts
             every angle
  path       the cradle centre (the shot's centre in the hand) runs from its start to a release
             point, leaving it along the launch direction, then follows through while the hand
             retreats (back, down and out); the palm's support axis tilts along a profile
  IK         bounded damped least squares every ik.spacing_m of path, then a C2 spline q(s)
  timing     a linear program for the path speed: the fastest release within the URDF joint speeds
             and the path's acceleration limits
  preflight  joint ranges, IK error, collision gaps and joint speeds along the whole motion
  throw      computed torque (arm inertia and bias, and the shot's weight and inertia through the
             cradle Jacobian) plus PD, clipped to the motor limits; the fingers open just before the
             planned release and the thumb moves clear after the shot leaves

Run from the repository root:
  python -m src.traj_gen                                        # every angle, ~10 s each
  python -m src.traj_gen --angle 35 --out docs/runs/e0_35       # one angle
  python -m src.traj_gen --preflight-only --out docs/runs/e0_check
  mjpython -m src.traj_gen --view docs/runs/e0_arm_only/angle_35deg

A run folder holds config.yaml (these settings) and base_config.yaml (the optimization.yaml it used),
preflight.json, status.json, e0.csv, e0_results.png/pdf, e0_torques.png/pdf, and per angle
angle_XXdeg/: reference.npz, metrics.json, trace.csv, rollout.npz (and filmstrip.png and throw.mp4
with --pictures).
"""

import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import linprog, lsq_linear

from .configuration import dump_yaml, load_optimization, load_yaml, repo_path
from .controller import ThrowTrajectoryParams, WholeBodyShotPutController
from .dynamics import urdf_velocity_limits
from .shot import ballistic_flight
from .traj_opt import load_scene, scene_path
from .utils import azimuth_deg, elevation_deg

CONFIG = "configs/trajgen/arm_only.yaml"
SHAPE_KEYS = {"release_offset_m", "terminal_line_fraction", "entry_drop_deg", "palm_tilt_deg",
              "support_pulse_deg", "terminal_tilt_deg", "max_delivery_accel_m_s2"}


class Infeasible(ValueError):
    """A path that fails its IK, its timing or a preflight check."""


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_settings(cfg):
    """The per-angle path shapes. (A variant's misspelt key is already an error in load_yaml.)"""
    if not cfg["angles"] or not all(isinstance(a, int) and 0 <= a < 90 for a in cfg["angles"]):
        raise ValueError("angles: needs integer launch angles in [0, 90) degrees")
    for angle, shape in cfg["angles"].items():
        where = f"angles.{angle}"
        if set(shape) != SHAPE_KEYS:
            raise ValueError(f"{where} needs exactly the keys {sorted(SHAPE_KEYS)}")
        offset = shape["release_offset_m"]
        if offset is not None and (len(offset) != 3 or not offset[0] > 0):
            raise ValueError(f"{where}.release_offset_m: [forward, lateral, up] m with forward > 0, or null")
        if not 0 <= shape["terminal_line_fraction"] <= 0.5 or (shape["terminal_line_fraction"] and offset is None):
            raise ValueError(f"{where}.terminal_line_fraction: in [0, 0.5], and above 0 only with a release_offset_m")
        if not 0 <= shape["entry_drop_deg"] <= 45 or (shape["entry_drop_deg"] and offset is not None):
            raise ValueError(f"{where}.entry_drop_deg: in [0, 45], and above 0 only without a release_offset_m")
        terminal = shape["terminal_tilt_deg"]
        if abs(shape["palm_tilt_deg"]) > 30 or not 0 <= shape["support_pulse_deg"] <= 30 or (
                terminal is not None and abs(terminal) > 30):
            raise ValueError(f"{where}: palm_tilt_deg and terminal_tilt_deg within 30 deg, support_pulse_deg in [0, 30]")
        if not shape["max_delivery_accel_m_s2"] > 0:
            raise ValueError(f"{where}.max_delivery_accel_m_s2 must be positive")
    palm = cfg["palm"]
    if not 0 < palm["pulse_rise_u"] < palm["pulse_fall_u"] < 1 or not 0 < palm["terminal_start_u"] < 1:
        raise ValueError("palm: needs 0 < pulse_rise_u < pulse_fall_u < 1 and 0 < terminal_start_u < 1")
    return cfg


# --------------------------------------------------------------------------- the fixed base
def active_names(model):
    """Motor names, and the indices of the 7 right-arm, 12 right-finger and 32 held motors."""
    names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    arm = np.array([i for i, n in enumerate(names) if n.startswith("right_") and
                    any(x in n for x in ("shoulder", "elbow", "wrist"))], dtype=int)
    fingers = np.array([i for i, n in enumerate(names) if n.startswith("R_")], dtype=int)
    if len(arm) != 7 or len(fingers) != 12 or len(names) != 51:
        raise ValueError("E0 needs the repository's H1-2 (7 right-arm and 12 right-finger motors)")
    held = np.array(sorted(set(range(len(names))) - set(arm) - set(fingers)), dtype=int)
    return names, arm, fingers, held


def make_model(base, solref_s):
    """The scene plus inactive equality constraints: a weld on the pelvis and one per held joint.
    The XML is a temporary copy; the shot stays a free body."""
    path = Path(scene_path(base)).resolve()
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    for attr in ("meshdir", "texturedir", "assetdir"):
        if compiler.get(attr):
            compiler.set(attr, str((path.parent / compiler.get(attr)).resolve()))
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    common = dict(active="false", solref=f"{solref_s} 1", solimp="0.99 0.9999 0.001 0.5 2")
    ET.SubElement(equality, "weld", name="e0_pelvis", body1="pelvis", **common)
    for motor in root.find("actuator").findall("motor"):
        name = motor.get("joint")
        if name.startswith("R_") or (name.startswith("right_") and any(x in name for x in ("shoulder", "elbow", "wrist"))):
            continue
        ET.SubElement(equality, "joint", name="e0_" + name, joint1=name, polycoef="0 0 0 0 0", **common)
    cfg = deepcopy(base)
    with TemporaryDirectory(prefix="shotputter-e0-") as tmp:
        target = Path(tmp) / "scene.xml"
        ET.ElementTree(root).write(target, encoding="unicode")
        cfg["robot"]["scene"] = str(target)
        return load_scene(cfg)


def activate_fixture(model, data, kin, names, held):
    """Switch the constraints on at the current pose (not the MJCF default pose).

    MuJoCo weld data: anchor in body2 (world), anchor in body1 (pelvis), quaternion of body2
    relative to body1, torque scale. A joint equality's constant is relative to the joint's qpos0.
    """
    mujoco.mj_forward(model, data)
    w = model.equality("e0_pelvis").id
    p = data.xpos[kin.pelvis_id].copy()
    quat = data.xquat[kin.pelvis_id].copy()
    model.eq_data[w, :3] = p
    model.eq_data[w, 3:6] = 0
    model.eq_data[w, 6:10] = quat * np.array([1, -1, -1, -1])
    model.eq_data[w, 10] = 1.0
    ids = [w]
    for a in held:
        j = model.equality("e0_" + names[a]).id
        adr = kin.act_qpos_adr[a]
        model.eq_data[j, :5] = [data.qpos[adr] - model.qpos0[adr], 0, 0, 0, 0]
        ids.append(j)
    data.eq_active[ids] = True
    model.eq_active0[ids] = True
    mujoco.mj_forward(model, data)
    is_eq = (data.efc_type[:data.nefc] == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY))
    rows = is_eq & np.isin(data.efc_id[:data.nefc], ids)
    if np.count_nonzero(rows) != 6 + len(held) or np.max(np.abs(data.efc_pos[:data.nefc][rows])) > 1e-6:
        raise RuntimeError("E0 fixture is not satisfied at initialization; refusing to step")
    return data.qpos.copy()


def fixture_drift(data, reference, kin, held):
    """Pelvis translation (m), pelvis rotation (deg) and the largest held-joint change (rad)."""
    q = data.qpos
    cos_half = np.clip(abs(float(q[3:7] @ reference[3:7])), 0, 1)
    return np.array([np.linalg.norm(q[:3] - reference[:3]), np.degrees(2 * np.arccos(cos_half)),
                     np.max(np.abs(q[kin.act_qpos_adr[held]] - reference[kin.act_qpos_adr[held]]))])


# --------------------------------------------------------------------------- the cradle path
def direction(elevation_deg):
    """Unit launch direction in the x-z plane (the sector is along +x)."""
    e = np.deg2rad(elevation_deg)
    return np.array([np.cos(e), 0.0, np.sin(e)])


def smooth(u):
    """Quintic smoothstep 10u^3 - 15u^4 + 6u^5 of u clipped to [0, 1], and its derivative."""
    u = float(np.clip(u, 0., 1.))
    return u**3 * (10. - 15. * u + 6. * u * u), 30. * u * u * (1. - u)**2


class CradlePath:
    """The cradle centre's offset from its settled position as a function of the path coordinate s
    (metres, not exactly arc length): the delivery on 0 <= s <= L releases at s = L along the launch
    direction d; the follow-through runs on to L + follow_through_m while the hand retreats. Also
    the forward tilt of the palm's support axis along s. Geometry only, no time.

    The delivery has one of three shapes (an angle's entry in angles:):
      release_offset_m null     a curved entry: the tangent blends from entry_drop_deg below d to d
      release_offset_m set      a quintic Hermite curve to that release point, leaving along d
      + terminal_line_fraction  a tangent blend to that point whose last share of s is straight
    Position, tangent and curvature are continuous at every join, and the retreat starts with zero
    offset, slope and curvature at release.
    """

    def __init__(self, angle, cfg):
        shape, path, palm = cfg["angles"][angle], cfg["path"], cfg["palm"]
        self.d = d = direction(angle)
        self.L = L = path["stroke_m"]
        self.follow = path["follow_through_m"]
        self.total = L + self.follow
        self.retreat = path["retreat_fraction"] * self.follow * d + np.array([0., path["withdraw_out_m"],
                                                                             path["withdraw_down_m"]])
        self.no_retreat = not (path["retreat_fraction"] or path["withdraw_out_m"] or path["withdraw_down_m"])
        self.offset = None if shape["release_offset_m"] is None else np.asarray(shape["release_offset_m"], dtype=float)
        self.line = shape["terminal_line_fraction"]
        self.drop = shape["entry_drop_deg"]
        if self.offset is None and self.drop:
            elev = np.rad2deg(np.arctan2(d[2], np.linalg.norm(d[:2])))
            self.delta = direction(max(0., elev - self.drop * min(1., (max(0., elev) / 55.)**2))) - d
        elif self.offset is not None and self.line:
            self.prefix = L * (1. - self.line)
            entry = d + 2. * (self.offset - L * d) / self.prefix
            self.entry, self.delta = entry, d - entry
        elif self.offset is not None:
            m0, m1 = L * self.offset / np.linalg.norm(self.offset), L * d
            E = self.offset
            self.hermite = (m0, 10 * E - 6 * m0 - 4 * m1, -15 * E + 8 * m0 + 7 * m1, 6 * E - 3 * m0 - 3 * m1)
        self.tilt_deg, self.pulse = shape["palm_tilt_deg"], shape["support_pulse_deg"]
        self.rise_u, self.fall_u = palm["pulse_rise_u"], palm["pulse_fall_u"]
        self.terminal = None if shape["terminal_tilt_deg"] is None else np.deg2rad(shape["terminal_tilt_deg"])
        self.terminal_u = palm["terminal_start_u"]

    def straight(self, s):
        """Along d, minus the retreat after release (a quintic in the follow-through's share)."""
        d = self.d
        p = s * d
        if s <= self.L or self.no_retreat:
            return p, d.copy(), np.zeros(3)
        extra = self.follow
        b = np.clip((s - self.L) / extra, 0., 1.)
        f = b**3 * (10. - 15. * b + 6. * b * b)
        df = 30. * b * b * (1. - b)**2 / extra
        ddf = 60. * b * (1. - b) * (1. - 2. * b) / extra**2
        return p - f * self.retreat, d - df * self.retreat, -ddf * self.retreat

    def geometry(self, s):
        """Offset from the settled cradle centre, tangent dp/ds and curvature d2p/ds2 at s."""
        L, d = self.L, self.d
        if self.offset is not None:
            if s >= L:
                p, v, a = self.straight(s)
                return p + self.offset - L * d, v, a
            if self.line:
                if s >= self.prefix:
                    return self.offset + (s - L) * d, d.copy(), np.zeros(3)
                u = float(np.clip(s / self.prefix, 0., 1.))
                f = u**3 * (10. - 15. * u + 6. * u * u)
                integral = u**4 * (2.5 - 3. * u + u * u)
                return (self.prefix * (u * self.entry + integral * self.delta), self.entry + f * self.delta,
                        30. * u * u * (1. - u)**2 / self.prefix * self.delta)
            u = float(np.clip(s / L, 0., 1.))
            m0, A, B, C = self.hermite
            return (u * m0 + u**3 * (A + u * (B + u * C)), (m0 + u * u * (3 * A + u * (4 * B + 5 * u * C))) / L,
                    u * (6 * A + u * (12 * B + 20 * u * C)) / L**2)
        p, v, a = self.straight(s)
        if self.drop == 0:
            return p, v, a
        u = float(np.clip(s / L, 0., 1.))
        f = u**3 * (10. - 15. * u + 6. * u * u)
        integral = u**4 * (2.5 - 3. * u + u * u)
        p = p + L * (u - integral) * self.delta
        if s < L:
            v = v + (1. - f) * self.delta
            a = a - 30. * u * u * (1. - u)**2 / L * self.delta
        return p, v, a

    def tilt(self, s):
        """Forward tilt (rad) of the palm's support axis from vertical, and its derivative in s: the
        palm tilt over the stroke, plus a pulse that rises early and fades before release, then the
        terminal tilt (if set) blended in from terminal_start_u."""
        L = self.L
        u = float(np.clip(s / L, 0., 1.))
        if self.pulse == 0.:
            a = np.deg2rad(self.tilt_deg) * u**3 * (10. - 15. * u + 6. * u * u)
            da = np.deg2rad(self.tilt_deg) * 30 * u * u * (1 - u)**2 / L
        else:
            f, df = smooth(u)
            rise, dr = smooth(u / self.rise_u)
            fall, dd = smooth((u - self.fall_u) / (1. - self.fall_u))
            pulse = rise * (1. - fall)
            dp = dr / self.rise_u * (1. - fall) - rise * dd / (1. - self.fall_u)
            a, da = (np.deg2rad(self.tilt_deg * f + self.pulse * pulse),
                     np.deg2rad(self.tilt_deg * df + self.pulse * dp) / L)
        if self.terminal is not None:
            w, dw = smooth((u - self.terminal_u) / (1. - self.terminal_u))
            dw /= L * (1. - self.terminal_u)
            a, da = a + w * (self.terminal - a), da * (1 - w) + dw * (self.terminal - a)
        return a, da


def axis_rotation_error(current, target):
    """Shortest rotation vector taking one unit axis onto another (the twist about it is free)."""
    a, b = np.asarray(current, dtype=float), np.asarray(target, dtype=float)
    cross = np.cross(a, b)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(a @ b, -1., 1.))
    if sine > 1e-12:
        return cross * (np.arctan2(sine, cosine) / sine)
    if cosine >= 0.:
        return np.zeros(3)
    basis = np.eye(3)[int(np.argmin(np.abs(a)))]   # antiparallel: a fixed perpendicular axis
    cross = np.cross(a, basis)
    return np.pi * cross / np.linalg.norm(cross)


# --------------------------------------------------------------------------- the path timing
class TimingGrid:
    """Spatial collocation of the timing LP: xi(s) = sdot^2 is a cubic B-spline on the delivery
    (rows X, with sddot = xi'/2 in rows U and its slope in G); the follow-through is the release
    speed v braked with the cubic velocity law v (1 - 3w^2 + 2w^3), so its rows are multiples of
    the release row."""

    def __init__(self, L, extra, spacing):
        n = max(8, int(np.ceil(L / spacing)))
        self.knots = np.r_[np.zeros(3), np.linspace(0, L, n + 1), np.full(3, L)]
        basis = BSpline(self.knots, np.eye(len(self.knots) - 4), 3, extrapolate=False)
        s = np.linspace(0, L, 4 * n + 1)       # four checks per control interval
        X, U = basis(s), .5 * basis(s, 1)
        self.release = basis(L)
        w = np.linspace(0, 1, max(101, int(np.ceil(extra / spacing)) * 8 + 1))
        r = 1 - 3 * w * w + 2 * w**3
        a = (-6 * w + 6 * w * w) / (2 * extra)
        sb = L + 2 * extra * (w - w**3 + .5 * w**4)
        self.s = np.r_[s, sb]
        self.X = np.vstack([X, r[:, None]**2 * self.release])
        self.U = np.vstack([U, a[:, None] * self.release])
        self.G = .5 * basis(s, 2)
        self.carrying = np.r_[np.ones(len(s), dtype=bool), np.zeros(len(sb), dtype=bool)]
        self.L, self.extra = L, extra


class PathTiming:
    """s(t), sdot(t), sddot(t) from the LP's xi(s); duration is the release time, end the time the
    follow-through comes to rest."""

    def __init__(self, grid, coeff):
        self.L, self.extra = grid.L, grid.extra
        self.x = BSpline(grid.knots, np.asarray(coeff, dtype=float), 3, extrapolate=False)
        self.nominal_speed = float(np.sqrt(self.x(self.L)))
        u = np.linspace(0, 1, 8193)
        s = self.L * u * u                      # s = L u^2 removes the integrable 1/sdot at the start
        x = self.x(s)
        if self.x(0., 1) <= 0 or np.any(x[1:] <= 0):
            raise Infeasible("path timing: nonpositive path speed inside the delivery")
        dtdu = np.empty_like(u)
        dtdu[0] = 2 * np.sqrt(self.L / self.x(0., 1))
        dtdu[1:] = 2 * self.L * u[1:] / np.sqrt(x[1:])
        t = cumulative_trapezoid(dtdu, u, initial=0.)
        self.duration = float(t[-1])
        self.brake = 2 * self.extra / self.nominal_speed
        self.end = self.duration + self.brake
        self._inverse = PchipInterpolator(t, u, extrapolate=False)

    def state(self, t):
        if t < 0:
            return 0., 0., 0.
        if t < self.duration:
            s = float(np.clip(self.L * self._inverse(t)**2, 0, self.L))
            return s, float(np.sqrt(max(0., self.x(s)))), float(.5 * self.x(s, 1))
        if t >= self.end:
            return self.L + self.extra, 0., 0.
        w, v = (t - self.duration) / self.brake, self.nominal_speed
        return (self.L + 2 * self.extra * (w - w**3 + .5 * w**4),
                v * (1 - 3 * w * w + 2 * w**3), v / self.brake * (-6 * w + 6 * w * w))


def solve_timing(grid, qs, speed_caps, timing, max_accel):
    """The LP: maximize the release speed squared (plus 2 % of the mean delivery xi) subject to
    speed_fraction x the URDF joint speeds (qs: dq/ds at grid.s), a path speed cap that stays at
    early_speed_m_s for the first 35 % of the stroke and opens smoothly to max_speed_m_s by 70 %,
    |sddot| <= max_accel (delivery) and max_brake_accel_m_s2 (follow-through), |d sddot/ds| <=
    max_accel_slope_s2, a starting sddot of at most 1.5, and xi(0) = 0, xi'(L) = 0."""
    X, U, n = grid.X, grid.U, grid.X.shape[1]
    max_speed, early = timing["max_speed_m_s"], timing["early_speed_m_s"]
    cap = np.full(len(grid.s), max_speed)
    z = np.clip((grid.s / grid.L - .35) / .35, 0, 1)
    cap = np.minimum(cap, early + (max_speed - early) * z * z * (3 - 2 * z))
    q = np.abs(np.asarray(qs))
    limits = timing["speed_fraction"] * np.asarray(speed_caps)
    if not np.all(np.isfinite(q)):
        raise Infeasible("path timing: nonfinite dq/ds")
    cap = np.minimum(cap, np.min(limits / np.maximum(q, 1e-12), axis=1))
    accel = np.where(grid.carrying, max_accel, timing["max_brake_accel_m_s2"])
    slope = timing["max_accel_slope_s2"]
    A = np.vstack([X, U, -U, grid.G, -grid.G, U[:1]])
    b = np.concatenate([cap**2, accel, accel, np.full(2 * len(grid.G), slope), [min(1.5, max_accel)]])
    eq = np.vstack([X[0], U[np.flatnonzero(grid.carrying)[-1]]])
    bounds = [(0., 0.)] + [(.0025, max_speed**2)] * (n - 1)
    objective = -grid.release - .02 * X[grid.carrying].mean(axis=0)
    result = linprog(objective, A_ub=A, b_ub=b, A_eq=eq, b_eq=np.zeros(2), bounds=bounds, method="highs")
    if not result.success:
        raise Infeasible(f"path timing LP: {result.message}")
    path_timing = PathTiming(grid, result.x)
    speed = np.sqrt(np.maximum(0, X @ result.x))
    path_timing.speed_ratio = float(np.max(q * speed[:, None] / np.asarray(speed_caps)))
    return path_timing


# --------------------------------------------------------------------------- the arm joints
class ArmPath:
    """The seven arm joints along the cradle path: IK every ik.spacing_m, a C2 spline q(s), and,
    once timed, the references q(t), dq(t), ddq(t) and the cradle's acceleration."""

    def __init__(self, ctrl, arm, start, center, angle, cfg):
        m, kin = ctrl.model, ctrl.kinematics
        ik = cfg["ik"]
        self.m, self.arm, self.center, self.cfg, self.angle = m, arm, np.array(center), cfg, angle
        self.adr, self.dofs = kin.act_qpos_adr[arm], kin.act_dof_adr[arm]
        self.wrist = kin.right_wrist_body_id
        self.start = start.copy()
        self.d = mujoco.MjData(m)               # IK's scratch state, never the physics state
        self.d.qpos[:] = start
        mujoco.mj_kinematics(m, self.d)
        self.p0 = self.point().copy()
        # The support axis: the wrist-frame direction that is world up in the settled grasp.
        self.local_up = self.d.xmat[self.wrist].reshape(3, 3).T @ np.array([0., 0., 1.])
        self.path = path = CradlePath(angle, cfg)
        self.direction = path.d
        self.timing = None
        ids = kin.act_joint_ids[arm]
        q0 = start[self.adr]
        hard_lo, hard_hi = m.jnt_range[ids, 0], m.jnt_range[ids, 1]
        excess = np.maximum(hard_lo - q0, q0 - hard_hi)
        if np.max(excess) > 1e-6:
            j = int(np.argmax(excess))
            raise Infeasible(f"settled arm outside its joint range: {m.joint(int(ids[j])).name} "
                             f"q={q0[j]:.6f}, limits [{hard_lo[j]:.6f}, {hard_hi[j]:.6f}]")
        # Keep joint_margin_rad from the limits, except where the settled pose already sits closer.
        self.lo = np.maximum(hard_lo, np.minimum(q0, hard_lo + ik["joint_margin_rad"]))
        self.hi = np.minimum(hard_hi, np.maximum(q0, hard_hi - ik["joint_margin_rad"]))
        self.jp, self.jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.joint_names = [m.joint(int(j)).name for j in ids]
        self.speed_caps = urdf_velocity_limits(m, kin)[arm]
        # IK knots every spacing_m, in segments that each end exactly on a join of the path.
        L, spacing = path.L, ik["spacing_m"]
        joins = [0.] + ([L * (1. - path.line)] if path.line else []) + [L, path.total]
        s = np.concatenate([np.linspace(a, b, max(3, int(np.ceil((b - a) / spacing)) + 1))[:-1]
                            for a, b in zip(joins[:-1], joins[1:])] + [np.array([path.total])])
        qs = [q0.copy()]
        for arc in s[1:]:
            qs.append(self.solve(qs[-1], self.p0 + path.geometry(arc)[0], arc))
        raw = PchipInterpolator(s, np.array(qs), axis=0)
        # Smooth with a C2 cubic B-spline whose control points are samples of raw at the Greville
        # abscissae (clamped ends, so q(0) and q(total) are exact; within raw's bounds); every IK
        # check below is redone on this spline, not on the IK knots alone.
        n = max(1, int(np.ceil(path.total / ik["spline_spacing_m"])))
        knots = np.r_[np.zeros(3), np.linspace(0., path.total, n + 1), np.full(3, path.total)]
        greville = np.array([np.mean(knots[i + 1:i + 4]) for i in range(len(knots) - 4)])
        self.spline = BSpline(knots, raw(greville), 3, extrapolate=False)
        self.check_nodes = np.unique(np.r_[s, self.spline.t, L])

    def point(self):
        return self.d.xpos[self.wrist] + self.d.xmat[self.wrist].reshape(3, 3) @ self.center

    def evaluate(self, q, target, jacobian=False, arc=0.):
        """IK error [cradle position; weight x support-axis rotation] at q, and its Jacobian."""
        d, m, w = self.d, self.m, self.wrist
        d.qpos[self.adr] = q
        mujoco.mj_kinematics(m, d)
        p = self.point()
        R = d.xmat[w].reshape(3, 3)
        n = R @ self.local_up
        tilt, _ = self.path.tilt(arc)
        er = axis_rotation_error(n, np.array([np.sin(tilt), 0., np.cos(tilt)]))
        weight = self.cfg["ik"]["orientation_weight_m"]
        err = np.r_[target - p, weight * er]
        if not jacobian:
            return err
        mujoco.mj_comPos(m, d)
        mujoco.mj_jac(m, d, self.jp, self.jr, p, w)
        projector = np.eye(3) - np.outer(n, n)          # no twist about the support axis
        return err, np.vstack((self.jp[:, self.dofs], weight * projector @ self.jr[:, self.dofs]))

    def converged(self, err):
        ik = self.cfg["ik"]
        return (np.linalg.norm(err[:3]) <= ik["position_tol_m"] and
                np.linalg.norm(err[3:]) / ik["orientation_weight_m"] <= np.deg2rad(ik["orientation_tol_deg"]))

    def solve(self, seed, target, arc):
        """Bounded damped least squares from seed, with a backtracking step."""
        ik = self.cfg["ik"]
        q = np.clip(seed, self.lo, self.hi)
        for _ in range(ik["max_iterations"]):
            err, J = self.evaluate(q, target, True, arc=arc)
            if np.linalg.norm(err) < 2e-5:      # tighter than the tolerance: a smoother q(s)
                return q
            lo, hi = np.maximum(self.lo - q, -0.12), np.minimum(self.hi - q, 0.12)
            delta = lsq_linear(np.vstack((J, ik["damping"] * np.eye(len(q)))), np.r_[err, np.zeros(len(q))],
                               bounds=(lo, hi), lsmr_tol="auto").x
            norm = np.linalg.norm(err)
            for scale in (1., 0.5, 0.25, 0.125):
                nxt = np.clip(q + scale * delta, self.lo, self.hi)
                if np.linalg.norm(self.evaluate(nxt, target, arc=arc)) < norm - 1e-9:
                    q = nxt
                    break
            else:
                break
        err = self.evaluate(q, target, arc=arc)
        if self.converged(err):
            return q
        at_limit = np.flatnonzero((q - self.lo < 0.005) | (self.hi - q < 0.005))
        raise Infeasible(f"IK residual at s = {arc:.4f} m: position {np.linalg.norm(err[:3]) * 1000:.2f} mm, "
                         f"support axis {np.rad2deg(np.linalg.norm(err[3:]) / ik['orientation_weight_m']):.2f} deg; "
                         f"joints near limits {[self.joint_names[j] for j in at_limit]}")

    def time(self, cfg):
        """Solve the timing LP for this path and take its clock."""
        path, timing = self.path, cfg["timing"]
        grid = TimingGrid(path.L, path.follow, timing["grid_m"])
        qs = self.spline(np.clip(grid.s, 0., path.total), 1)
        self.timing = solve_timing(grid, qs, self.speed_caps, timing,
                                   cfg["angles"][self.angle]["max_delivery_accel_m_s2"])
        self.duration, self.brake, self.end = self.timing.duration, self.timing.brake, self.timing.end
        self.nominal_speed = self.timing.nominal_speed
        if self.duration <= cfg["release"]["open_lead_s"]:
            raise Infeasible("the timed delivery is shorter than the finger-opening lead")

    def arc_state(self, t):
        s, ds, dds = self.timing.state(t)
        return float(np.clip(s, 0., self.path.total)), ds, dds

    def cartesian_reference(self, t):
        s, ds, dds = self.arc_state(t)
        p, tangent, curvature = self.path.geometry(s)
        return p, tangent * ds, tangent * dds + curvature * ds**2

    def reference(self, t):
        s, ds, dds = self.arc_state(t)
        q = self.spline(s)
        dq = self.spline(s, 1) * ds
        ddq = self.spline(s, 2) * ds**2 + self.spline(s, 1) * dds
        _, tangent, curvature = self.path.geometry(s)
        return q, dq, ddq, tangent * dds + curvature * ds**2

    def check(self, ctrl):
        """Preflight on the spline (knots and midpoints): joint range, IK error, no new collision
        (the stance model's groups, carrying the shot); then the joint speeds at every physics step.
        Returns the path's diagnostics."""
        checks, m, d = self.cfg["checks"], self.m, self.d
        sm = ctrl.statics
        sm.center = self.center.copy()
        d.qpos[:] = self.start
        mujoco.mj_kinematics(m, d)
        initial, _ = sm.clearances(d, True)
        names = [g[0] for g in sm.groups]
        if np.min(initial) < -checks["max_initial_penetration_m"]:
            raise Infeasible(f"initial collision: {names[int(np.argmin(initial))]} ({np.min(initial):.4f} m)")
        threshold = np.minimum(initial, checks["collision_margin_m"]) - 1e-4
        max_err = max_rot = 0.0
        min_gap = float("inf")
        s = self.check_nodes
        for arc in np.sort(np.r_[s, (s[1:] + s[:-1]) / 2]):
            q = self.spline(arc)
            violation = np.maximum(np.maximum(self.lo - q, q - self.hi), 0.0)
            if np.max(violation) > 1e-6:
                j = int(np.argmax(violation))
                raise Infeasible(f"spline leaves the joint range: {self.joint_names[j]} at s = {arc:.4f} m "
                                 f"by {violation[j]:.6f} rad")
            err = self.evaluate(q, self.p0 + self.path.geometry(arc)[0], arc=arc)
            if not self.converged(err):
                raise Infeasible(f"spline misses the cradle path or support axis at s = {arc:.4f} m")
            max_err = max(max_err, float(np.linalg.norm(err[:3])))
            max_rot = max(max_rot, float(np.rad2deg(np.linalg.norm(err[3:]) / self.cfg["ik"]["orientation_weight_m"])))
            gaps, witnesses = sm.clearances(d, True)
            min_gap = min(min_gap, float(np.min(gaps)))
            if np.any(gaps < threshold):
                i = int(np.argmin(gaps - threshold))
                bodies = ("unknown" if witnesses[i] is None else
                          f"{m.body(int(witnesses[i][1])).name} / {m.body(int(witnesses[i][4])).name}")
                raise Infeasible(f"clearance worsens at {names[i]} ({bodies}): {gaps[i] * 1000:.2f} mm < "
                                 f"{threshold[i] * 1000:.2f} mm at s = {arc:.3f} m "
                                 f"({'delivery' if arc <= self.path.L else 'follow-through'})")
        times = np.unique(np.r_[np.linspace(0, self.end, int(np.ceil(self.end / m.opt.timestep)) + 1), self.duration])
        ratios = np.abs(np.array([self.reference(t)[1] for t in times])) / self.speed_caps
        k, j = np.unravel_index(np.argmax(ratios), ratios.shape)
        if ratios[k, j] > 1:
            raise Infeasible(f"URDF speed limit: {self.joint_names[j]} at {ratios[k, j]:.2f} x its limit, "
                             f"t = {times[k]:.4f} s")
        nodes = np.linspace(0, self.path.L, 401)
        tangent = np.array([np.linalg.norm(self.path.geometry(x)[1]) for x in nodes])
        return dict(delivery_s=self.duration, brake_s=self.brake, nominal_release_speed_m_s=self.nominal_speed,
                    nominal_release_position_m=(self.p0 + self.path.geometry(self.path.L)[0]).tolist(),
                    delivery_path_length_m=float(np.sum((tangent[1:] + tangent[:-1]) * np.diff(nodes) / 2)),
                    timing_speed_ratio=self.timing.speed_ratio, max_reference_speed_ratio=float(ratios[k, j]),
                    peak_reference_speed_joint=self.joint_names[j], peak_reference_speed_time_s=float(times[k]),
                    max_position_error_m=max_err, max_orientation_error_deg=max_rot, min_clearance_m=min_gap)


# --------------------------------------------------------------------------- the throws
def contact_bookkeeping(ctrl):
    """The controller's contact state after restoring a saved physical state, as reset() leaves it
    (without moving the shot or solving a stance); every step after it is apply_torques()."""
    info = ctrl.shot_contact.summary()
    ctrl.shot_contact.check(info)
    ctrl.contact_info = info
    ctrl.released = ctrl.release_requested = False
    ctrl.release_command_time_s = ctrl.release_reason = ctrl.release_state = ctrl.physics_error = None
    ctrl.max_shot_penetration_m = info["max_penetration_m"]
    ctrl.max_shot_robot_penetration_m = info["robot_penetration_m"]
    ctrl.post_release_robot_contact = False
    ctrl.max_contact_substeps = 1
    ctrl.step_shot_penetration_m = ctrl.step_shot_robot_penetration_m = 0.0
    ctrl._was_carrying_shot = info["hand_normal_force_n"] > 1e-3
    ctrl._last_hand_contact_s = float(ctrl.data.time) if ctrl._was_carrying_shot else None
    ctrl.prev_wb_com = None


def normalized_effort(torque, caps, dt):
    """dt x the sum of squared torques in shares of their limits (s)."""
    return float(np.sum((np.asarray(torque) / np.asarray(caps))**2) * dt)


class Experiment:
    """The fixed-base model, the settled grasp, the preflight of every angle and their throws."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.base = load_optimization()
        self.base["robot"].update(shot_mass_kg=cfg["shot_mass_kg"], shot_diameter_m=cfg["shot_diameter_m"],
                                  motor_strength=1.0)
        self.playback = self.base["playback"]
        self.model = m = make_model(self.base, cfg["fixture"]["solref_s"])
        self.data = d = mujoco.MjData(m)
        self.ctrl = ctrl = WholeBodyShotPutController(m, d)
        self.kin = kin = ctrl.kinematics
        self.names, self.arm, self.fingers, self.held_motors = active_names(m)
        self.adr, self.dofs = kin.act_qpos_adr[self.arm], kin.act_dof_adr[self.arm]
        self.finger_adr, self.finger_dofs = kin.act_qpos_adr[self.fingers], kin.act_dof_adr[self.fingers]
        self.wrist = kin.right_wrist_body_id
        self.dt = float(m.opt.timestep)
        self.caps = np.abs(m.actuator_ctrlrange[self.arm, 1]).copy()
        if np.any(self.caps <= 0) or not np.allclose(m.actuator_ctrlrange[self.arm, 0], -self.caps):
            raise ValueError("E0 needs the symmetric H1-2 motor torque limits")
        self.speed_caps = urdf_velocity_limits(m, kin)[self.arm]
        keyframe = repo_path(cfg["start_keyframe"])
        params = ThrowTrajectoryParams.from_config(keyframe)
        if not params.settings["start_pose"]["holding_shot"] or params.settings["balance_solve"]["on"]:
            raise ValueError("the E0 keyframe must hold the shot and switch its balance solve off")
        ctrl.reset(params)
        dz = -ctrl.soles.lowest(m, d)           # stand the sole meshes on the floor, shot and all
        d.qpos[2] += dz
        d.qpos[kin.shot_qpos_adr + 2] += dz
        mujoco.mj_forward(m, d)
        self.check_forward_pose()
        contact_bookkeeping(ctrl)
        self.fixture = activate_fixture(m, d, kin, self.names, self.held_motors)
        fixture = cfg["fixture"]
        self.drift_limits = np.array([fixture["max_translation_m"], fixture["max_rotation_deg"], fixture["max_joint_rad"]])
        self.kp, self.kd = ctrl.kp.copy(), ctrl.kd.copy()
        self.kp[self.arm] *= cfg["pd_gain_scale"]
        self.kd[self.arm] *= cfg["pd_gain_scale"]
        self.held = np.zeros(m.nu)
        ctrl._set_cupped_finger_angles(self.held)
        self.open = self.held.copy()
        ctrl._apply_named_pose(self.open, ctrl.control_settings["posture_defaults"]["right_fingers_open"])
        thumb = self.open.copy()                # the open hand with the thumb further away
        ctrl._apply_named_pose(thumb, cfg["release"]["thumb_clear_pose"], label="E0 thumb clearance", check_limits=True)
        self.thumb_delta = (thumb - self.open)[self.fingers]
        self.center = self.cradle_center()
        self.jac = np.zeros((3, m.nv))
        self.acc = np.zeros(m.nv)
        self.mass_acc = np.zeros(m.nv)
        self.initial_drift = np.zeros(3)
        self.settle()
        self.check_forward_pose()

    def check_forward_pose(self):
        """The pelvis and torso stand upright, facing +x (before and after settling)."""
        d, m = self.data, self.model
        for name in ("pelvis", "torso_link"):
            rot = d.xmat[m.body(name).id].reshape(3, 3)
            yaw = np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))
            tilt = np.degrees(np.arccos(np.clip(rot[2, 2], -1, 1)))
            if abs(yaw) > 2 or tilt > 2:
                raise RuntimeError(f"E0 {name} is not upright and facing +x: yaw={yaw:.2f}, tilt={tilt:.2f} deg")

    def cradle_center(self):
        """The shot's centre in the wrist frame."""
        d, kin = self.data, self.kin
        pos, _ = kin.get_shot_state()
        return d.xmat[self.wrist].reshape(3, 3).T @ (pos - d.xpos[self.wrist])

    def torques(self, qref, dqref, ddqref, cart_acc, finger_target, finger_speed, carrying):
        """Arm: M ddq_ref + bias - passive at the actual state, plus (while carrying) the shot's
        weight and inertia J^T m_s (a_ref - g) at the cradle centre, plus PD. Fingers: PD. The shot
        term is only in the command; no force acts on the free shot. Held motors get 0."""
        m, d, kin = self.model, self.data, self.kin
        self.acc.fill(0)
        self.acc[self.dofs] = ddqref
        mujoco.mj_mulM(m, d, self.mass_acc, self.acc)
        ff = self.mass_acc + d.qfrc_bias - d.qfrc_passive
        if carrying:
            p = d.xpos[self.wrist] + d.xmat[self.wrist].reshape(3, 3) @ self.center
            mujoco.mj_jac(m, d, self.jac, None, p, self.wrist)
            ff = ff + self.jac.T @ (kin.SHOT_MASS_KG * (cart_acc - m.opt.gravity))
        tau = np.zeros(m.nu)
        tau[self.arm] = (ff[self.dofs] + self.kp[self.arm] * (qref - d.qpos[self.adr])
                         + self.kd[self.arm] * (dqref - d.qvel[self.dofs]))
        tau[self.fingers] = (self.kp[self.fingers] * (finger_target - d.qpos[self.finger_adr])
                             + self.kd[self.fingers] * (finger_speed - d.qvel[self.finger_dofs]))
        return tau

    def settle(self):
        """Hold the grasp still for settle_s, then keep that physical state as every throw's start."""
        ctrl, d, cfg = self.ctrl, self.data, self.cfg
        q = d.qpos[self.adr].copy()
        zero = np.zeros(len(self.arm))
        for _ in range(int(np.ceil(cfg["settle_s"] / self.dt))):
            tau = self.torques(q, zero, zero, np.zeros(3), self.held[self.fingers], np.zeros(len(self.fingers)), True)
            ctrl.apply_torques(tau)
            self.initial_drift = np.maximum(self.initial_drift, fixture_drift(d, self.fixture, self.kin, self.held_motors))
            if ctrl.released or ctrl.contact_info["floor_contact"]:
                raise RuntimeError("the shot was lost while settling the grasp")
        _, vel = self.kin.get_shot_state()
        if (ctrl.contact_info["hand_normal_force_n"] <= 1e-3
                or np.linalg.norm(vel) > cfg["checks"]["initial_shot_max_speed_m_s"]):
            raise RuntimeError("the grasp has not settled into physical contact")
        if np.any(self.initial_drift > self.drift_limits):
            raise RuntimeError(f"fixture drift while settling: {self.initial_drift.tolist()} exceeds {self.drift_limits.tolist()}")
        d.time = 0.0                            # the clock is the only thing reset
        self.center = self.cradle_center()
        contact_bookkeeping(ctrl)
        self.start = d.qpos.copy()
        self.snapshot = mujoco.MjData(self.model)
        mujoco.mj_copyData(self.snapshot, self.model, d)

    def preflight(self):
        """Each angle's path, timed and checked. Returns {angle: ArmPath} and {angle: diagnostics or
        the reason it failed}."""
        paths, report = {}, {}
        for angle in self.cfg["angles"]:
            try:
                path = ArmPath(self.ctrl, self.arm, self.start, self.center, angle, self.cfg)
                path.time(self.cfg)
                report[angle] = path.check(self.ctrl)
                paths[angle] = path
                print(f"[preflight] {angle} deg: passed; release speed {path.nominal_speed:.3f} m/s, "
                      f"delivery {path.duration:.3f} s, peak joint speed {report[angle]['max_reference_speed_ratio']:.3f} "
                      f"x URDF", flush=True)
            except Infeasible as exc:
                report[angle] = dict(failed=str(exc))
                print(f"[preflight] {angle} deg: FAILED: {exc}", flush=True)
        return paths, report

    def contact_bodies(self):
        """Names of the robot bodies touching the shot now."""
        m, d, sc = self.model, self.data, self.ctrl.shot_contact
        bodies = set()
        for i in range(d.ncon):
            con = d.contact[i]
            a, b = int(con.geom1), int(con.geom2)
            if sc.geom_id not in (a, b) or con.efc_address < 0:
                continue
            other = b if a == sc.geom_id else a
            if other in sc.robot_geom_set:
                bodies.add(m.body(int(m.geom_bodyid[other])).name)
        return sorted(bodies)

    def run(self, angle, path, out):
        """One throw from the settled snapshot; writes metrics.json, trace.csv and rollout.npz."""
        m, d, ctrl, kin, cfg, dt = self.model, self.data, self.ctrl, self.kin, self.cfg, self.dt
        release_cfg = cfg["release"]
        mujoco.mj_copyData(d, m, self.snapshot)
        contact_bookkeeping(ctrl)
        t_release, end = path.duration, path.end
        open_start, open_s = t_release - release_cfg["open_lead_s"], release_cfg["open_s"]
        open_done = open_start + open_s
        if open_start <= 0 or open_done > end + 1e-9:
            raise ValueError("the fingers must start opening after the delivery starts and finish by its end")
        held, opened = self.held[self.fingers], self.open[self.fingers]
        rows, frames, times = [], [d.qpos.copy()], [0.0]
        drift = self.initial_drift.copy()
        landing = first_floor = error = first_recontact = None
        peak, saturation, delivery_saturation, max_track = (np.zeros(len(self.arm)) for _ in range(4))
        speed_ratio = effort = effort_to_release = effort_delivery = preopen_max_slip = 0.0
        pre_release_floor = post_release_robot_contact = False
        for step in range(int(np.ceil((end + cfg["max_flight_s"]) / dt))):
            t = float(d.time)
            qref, dqref, ddqref, cart_acc = path.reference(t)
            u = float(np.clip((t - open_start) / open_s, 0., 1.))      # the fingers' opening (min jerk)
            blend = 10. * u**3 - 15. * u**4 + 6. * u**5
            rate = (30. * u**2 - 60. * u**3 + 30. * u**4) / max(open_s, 1e-4)
            finger_target, finger_speed = (1 - blend) * held + blend * opened, rate * (opened - held)
            if ctrl.released and ctrl.release_state is not None:    # the thumb clears after separation
                thumb, thumb_rate = smooth((t - max(ctrl.release_state.time_s, open_done)) / release_cfg["thumb_clear_s"])
                finger_target += thumb * self.thumb_delta
                finger_speed += thumb_rate / release_cfg["thumb_clear_s"] * self.thumb_delta
            if t + 1e-10 >= open_start and not ctrl.release_requested:
                ctrl.release_requested = True
                ctrl.release_command_time_s = t
            # The shot's weight and inertia are commanded only until the planned release; a shot
            # still touching the hand after it remains a real contact load on the arm.
            carrying = not ctrl.released and t + 1e-10 < t_release
            tau = self.torques(qref, dqref, ddqref, cart_acc, finger_target, finger_speed, carrying)
            try:
                ctrl.apply_torques(tau)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                break
            elapsed = float(d.time) - t
            pos, vel = kin.get_shot_state()
            actual = d.qfrc_actuator[self.dofs].copy()
            actual_q, actual_dq = d.qpos[self.adr].copy(), d.qvel[self.dofs].copy()
            ref_now = path.reference(float(d.time))[0]
            drift = np.maximum(drift, fixture_drift(d, self.fixture, kin, self.held_motors))
            if t < end:
                width = min(elapsed, end - t)
                effort += normalized_effort(actual, self.caps, width)
                peak = np.maximum(peak, np.abs(actual))
                saturation += width * (np.abs(actual) >= .99 * self.caps)
                max_track = np.maximum(max_track, np.abs(actual_q - ref_now))
                speed_ratio = max(speed_ratio, float(np.max(np.abs(actual_dq) / self.speed_caps)))
            if t < t_release:
                delivery_width = min(elapsed, t_release - t)
                effort_delivery += normalized_effort(actual, self.caps, delivery_width)
                delivery_saturation += delivery_width * (np.abs(actual) >= .99 * self.caps)
            R = d.xmat[self.wrist].reshape(3, 3)
            slip = float(np.linalg.norm(R.T @ (pos - (d.xpos[self.wrist] + R @ self.center))))
            if float(d.time) <= open_start and blend == 0.:
                preopen_max_slip = max(preopen_max_slip, slip)
            if first_recontact is None and ctrl.post_release_robot_contact:
                # A substep can see a touch that is gone by this outer step (then no bodies).
                first_recontact = (float(d.time), self.contact_bodies())
            cutoff = end if ctrl.release_state is None else min(end, ctrl.release_state.time_s)
            if t < cutoff:
                effort_to_release += normalized_effort(actual, self.caps, min(elapsed, cutoff - t))
            rows.append([float(d.time), *pos, *vel, *actual_q, *actual_dq, *ref_now, *actual, *tau[self.arm],
                         ctrl.contact_info["hand_normal_force_n"], ctrl.contact_info["robot_contact_count"],
                         int(ctrl.released), slip, blend])
            if step % self.playback["recording"]["every_steps"] == 0:
                frames.append(d.qpos.copy())
                times.append(float(d.time))
            if not ctrl.released and ctrl.contact_info["floor_contact"]:
                pre_release_floor = True
            if ctrl.released and landing is None and pos[2] <= ctrl.shot_contact.radius_m + self.playback["judging"]["landing_height_m"]:
                landing = (pos[:2].copy(), float(d.time))     # the landing rule of src/playback.py
            if ctrl.released and first_floor is None and ctrl.contact_info["floor_contact"]:
                first_floor = (pos[:2].copy(), float(d.time))
            if ctrl.post_release_robot_contact and first_floor is None:
                post_release_robot_contact = True
            if np.any(drift > self.drift_limits):
                error = "fixture drift exceeds its tolerance"
                break
            if float(d.time) >= end and first_floor is not None:
                break
            if float(d.time) >= end + 0.2 and not ctrl.released:   # the open hand had its chance
                break
        if times[-1] < float(d.time) - 1e-10:
            frames.append(d.qpos.copy())
            times.append(float(d.time))
        rel = ctrl.release_state
        release = ballistic = landing_out = None
        circle = float(m.geom_size[m.geom("throwing_circle").id, 0])
        if rel is not None:
            p, v = np.asarray(rel.pos_m), np.asarray(rel.vel_m_s)
            speed = float(np.linalg.norm(v))
            horizontal = path.direction[:2] / np.linalg.norm(path.direction[:2])
            direction_error = (float(np.rad2deg(np.arccos(np.clip(v @ path.direction / speed, -1., 1.))))
                               if speed > 1e-9 else None)
            release = dict(time_s=float(rel.time_s), timing_error_s=float(rel.time_s - t_release),
                           pos_m=p.tolist(), vel_m_s=v.tolist(), speed_m_s=speed,
                           elevation_deg=elevation_deg(v), azimuth_deg=azimuth_deg(v), height_m=float(p[2]),
                           forward_speed_m_s=float(v[:2] @ horizontal), direction_error_deg=direction_error)
            flight, xy = ballistic_flight(p, v, abs(float(m.opt.gravity[2])), ctrl.shot_contact.radius_m)
            ballistic = dict(flight_s=float(flight), xy_m=xy.tolist(), distance_past_rim_m=float(np.linalg.norm(xy) - circle),
                             horizontal_range_m=float(np.linalg.norm(xy - p[:2])))
            if landing is not None:
                xy, lt = landing
                sector = azimuth_deg(xy)
                landing_out = dict(xy_m=xy.tolist(), time_s=lt, distance_past_rim_m=float(np.linalg.norm(xy) - circle),
                                   horizontal_range_m=float(np.linalg.norm(xy - p[:2])), sector_angle_deg=sector,
                                   inside_sector=bool(abs(sector) <= self.base["rules"]["sector_half_angle_deg"]),
                                   beyond_rim=bool(np.linalg.norm(xy) > circle))
        reasons = []
        if error:
            reasons.append(error)
        if rel is None:
            reasons.append("no physical separation")
        elif ctrl.release_reason != "commanded_release":
            reasons.append("premature grip loss")
        elif abs(release["timing_error_s"]) > release_cfg["tolerance_s"]:
            reasons.append("release outside the timing window")
        if release is not None:
            if release["forward_speed_m_s"] <= 0:
                reasons.append("not a forward launch")
            if angle > 0 and release["vel_m_s"][2] <= 0:
                reasons.append("not an upward launch")
        if pre_release_floor:
            reasons.append("floor contact before release")
        if landing is None or first_floor is None:
            reasons.append("no measured landing with floor contact")
        if post_release_robot_contact or ctrl.post_release_robot_contact:
            reasons.append("post-release robot contact")
        if float(d.time) < end - 1e-9:
            reasons.append("motion window incomplete")
        if speed_ratio > 1.01:
            reasons.append("arm speed above the URDF limit by more than 1 %")
        joints = [self.names[a] for a in self.arm]
        matched = bool(release is not None and release["direction_error_deg"] is not None
                       and release["direction_error_deg"] <= release_cfg["direction_tolerance_deg"])
        metrics = dict(angle_deg=angle, valid=not reasons, invalid_reasons=reasons, direction_matched=matched,
                       release=release, landing=landing_out, ballistic=ballistic,
                       release_reason=ctrl.release_reason, release_command_time_s=ctrl.release_command_time_s,
                       nominal_release_speed_m_s=path.nominal_speed, delivery_s=path.duration, brake_s=path.brake,
                       effort_arm_s=effort, effort_delivery_arm_s=effort_delivery, effort_to_release_arm_s=effort_to_release,
                       motion_window_complete=bool(float(d.time) >= end - 1e-9),
                       peak_torque_nm=dict(zip(joints, peak.tolist())), peak_normalized_torque=float(np.max(peak / self.caps)),
                       saturation_s=dict(zip(joints, saturation.tolist())),
                       delivery_saturation_s=dict(zip(joints, delivery_saturation.tolist())),
                       max_tracking_error_rad=dict(zip(joints, max_track.tolist())), actual_max_speed_ratio=speed_ratio,
                       fixture_max_translation_m=float(drift[0]), fixture_max_rotation_deg=float(drift[1]),
                       fixture_max_joint_rad=float(drift[2]), preopen_max_slip_m=preopen_max_slip,
                       first_recontact_time_s=None if first_recontact is None else first_recontact[0],
                       first_recontact_bodies=[] if first_recontact is None else first_recontact[1],
                       max_shot_penetration_m=float(ctrl.max_shot_penetration_m), elapsed_s=float(d.time))
        write_json(out / "metrics.json", metrics)
        fields = ["time_s", *[f"shot_{x}_m" for x in "xyz"], *[f"shot_v{x}_m_s" for x in "xyz"]]
        for kind in ("q_rad", "dq_rad_s", "q_ref_rad", "torque_nm", "torque_requested_nm"):
            fields += [f"{n}:{kind}" for n in joints]
        fields += ["hand_normal_force_n", "robot_contact_count", "released", "slip_m", "finger_open_fraction"]
        with (out / "trace.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            writer.writerows(rows)
        np.savez_compressed(out / "rollout.npz", qpos=np.asarray(frames), times=np.asarray(times),
                            landing_xy=np.full(2, np.nan) if landing is None else landing[0],
                            landing_time=np.nan if landing is None else landing[1],
                            arm_names=np.asarray(joints), torque_caps_nm=self.caps)
        return metrics

    def pictures(self, path, out, metrics):
        """filmstrip.png and throw.mp4 (playback.video) through the whole-body playback's renderer."""
        from .playback import film, save_pictures
        with np.load(out / "rollout.npz") as roll:
            frames, times = roll["qpos"], roll["times"]
        land = metrics["landing"]
        follower = SimpleNamespace(model=self.model, config=self.playback, times=times, frames=frames, hold_s=0.,
                                   t_release=path.duration if metrics["release"] is None else metrics["release"]["time_s"],
                                   t_end=path.end, landing=None if land is None else np.asarray(land["xy_m"]),
                                   landing_time=None if land is None else land["time_s"])
        status = ("no release" if metrics["release"] is None else "invalid" if not metrics["valid"]
                  else "valid" + ("" if metrics["direction_matched"] else ", off direction"))
        label = f"E0: {metrics['angle_deg']} deg commanded, right arm only ({status})"
        save_pictures(follower, out, label=label)
        if not self.playback.get("video"):
            return
        release = metrics["release"]
        t_rel = np.inf if release is None else release["time_s"]
        t_land = np.nan if land is None else land["time_s"]
        result = ("no release" if release is None else "the shot did not land"
                  if land is None or land.get("distance_past_rim_m") is None
                  else f"{land['distance_past_rim_m']:.2f} m past the rim")

        def words(t):
            phase = "delivery" if t < t_rel else "landed" if t >= t_land else "the shot in flight"
            return label, f"t = {t:+.2f} s   {phase}", result if t >= t_rel else None   # E0 ends at the landing

        film(self.model, times, frames, out / "throw.mp4", self.playback["video"], words, t_rel, t_land,
             follower.landing)


# --------------------------------------------------------------------------- results
def csv_row(m):
    r, l, b = m["release"] or {}, m["landing"] or {}, m["ballistic"] or {}
    return dict(angle_deg=m["angle_deg"], valid=m["valid"], invalid_reasons="; ".join(m["invalid_reasons"]),
                direction_matched=m["direction_matched"], distance_past_rim_m=l.get("distance_past_rim_m"),
                flight_range_m=l.get("horizontal_range_m"), ballistic_distance_past_rim_m=b.get("distance_past_rim_m"),
                inside_sector=l.get("inside_sector"), beyond_rim=l.get("beyond_rim"),
                release_speed_m_s=r.get("speed_m_s"), nominal_speed_m_s=m["nominal_release_speed_m_s"],
                release_elevation_deg=r.get("elevation_deg"), direction_error_deg=r.get("direction_error_deg"),
                release_height_m=r.get("height_m"), release_timing_error_s=r.get("timing_error_s"),
                delivery_s=m["delivery_s"], brake_s=m["brake_s"], effort_arm_s=m["effort_arm_s"],
                effort_delivery_arm_s=m["effort_delivery_arm_s"], peak_normalized_torque=m["peak_normalized_torque"],
                max_delivery_saturation_s=max(m["delivery_saturation_s"].values()),
                actual_max_speed_ratio=m["actual_max_speed_ratio"],
                max_tracking_error_rad=max(m["max_tracking_error_rad"].values()),
                preopen_max_slip_m=m["preopen_max_slip_m"], first_recontact_time_s=m["first_recontact_time_s"])


def write_results(out, metrics):
    rows = [csv_row(m) for m in metrics]
    with (out / "e0.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(out, metrics):
    """e0_results: distance, release speed, elevation and effort per angle (x: invalid);
    e0_torques: each arm motor's torque over its limit along each throw."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    angles = [m["angle_deg"] for m in metrics]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for i, m in enumerate(metrics):
        r, l, b = m["release"], m["landing"], m["ballistic"]
        color, marker = f"C{i}", "o" if m["valid"] else "x"
        if l is not None:
            axes[0, 0].scatter(m["angle_deg"], l["distance_past_rim_m"], marker=marker, color=color)
        if b is not None:
            axes[0, 0].scatter(m["angle_deg"], b["distance_past_rim_m"], marker="D", facecolors="none", edgecolors=color)
        if r is not None:
            axes[0, 1].scatter(m["angle_deg"], r["speed_m_s"], marker=marker, color=color)
            axes[1, 0].scatter(m["angle_deg"], r["elevation_deg"], marker=marker, color=color)
        if m["motion_window_complete"]:
            axes[1, 1].scatter(m["angle_deg"], m["effort_arm_s"], marker=marker, color=color)
        axes[0, 0].plot([], [], color=color, marker=marker, linestyle="none",
                        label=f"{m['angle_deg']} deg" + ("" if m["valid"] else " (invalid)"))
    axes[0, 0].plot([], [], color="black", marker="D", markerfacecolor="none", linestyle="none", label="Ballistic prediction")
    axes[0, 0].axhline(0, color="0.5", lw=.8)
    axes[0, 1].plot(angles, [m["nominal_release_speed_m_s"] for m in metrics], "--o", color="0.5", label="Planned")
    axes[1, 0].plot([min(angles), max(angles)], [min(angles), max(angles)], "--", color="0.5", label="Commanded")
    for ax, y in zip(axes.flat, ["Distance past rim (m)", "Release speed (m/s)", "Release elevation (deg)",
                                 "Arm torque effort (s)"]):
        ax.set(xlabel="Commanded launch angle (deg)", ylabel=y, xticks=angles)
        ax.grid(alpha=.2)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.legend(fontsize=8)
    fig.savefig(out / "e0_results.pdf")
    fig.savefig(out / "e0_results.png", dpi=160)
    plt.close(fig)
    fig, axs = plt.subplots(len(metrics), 1, figsize=(9, 3 * len(metrics)), sharex=True, squeeze=False,
                            constrained_layout=True)
    for ax, m in zip(axs[:, 0], metrics):
        folder = out / f"angle_{m['angle_deg']}deg"
        with np.load(folder / "rollout.npz") as roll:
            names, caps = roll["arm_names"].tolist(), roll["torque_caps_nm"]
        with (folder / "trace.csv").open() as f:
            rows = list(csv.DictReader(f))
        t = np.array([float(row["time_s"]) for row in rows])
        for n, cap in zip(names, caps):
            ax.plot(t, [float(row[n + ":torque_nm"]) / cap for row in rows],
                    label=n.removeprefix("right_").removesuffix("_joint"))
        ax.axhline(1, color="0.5", ls="--")
        ax.axhline(-1, color="0.5", ls="--")
        ax.axvline(m["delivery_s"], color="0.5", ls=":", label="Planned release")
        if m["release"] is not None:
            ax.axvline(m["release"]["time_s"], color="black", ls="--", label="Physical release")
        ax.set(title=f"{m['angle_deg']} deg" + ("" if m["valid"] else " (invalid)"), ylabel="Torque / limit",
               xlim=(0, m["delivery_s"] + m["brake_s"]))
        ax.grid(alpha=.15)
    axs[0, 0].legend(ncol=3, fontsize=7)
    axs[-1, 0].set_xlabel("Time (s)")
    fig.savefig(out / "e0_torques.pdf")
    fig.savefig(out / "e0_torques.png", dpi=160)
    plt.close(fig)


def view(angle_dir):
    """Loop an angle's physics rollout in MuJoCo's viewer (mjpython on macOS)."""
    from .playback import replay
    angle_dir = Path(angle_dir)
    base = load_yaml(angle_dir.parent / "base_config.yaml")
    with np.load(angle_dir / "rollout.npz") as roll:
        frames, times, xy, landing_time = roll["qpos"], roll["times"], roll["landing_xy"], float(roll["landing_time"])
    replay(load_scene(base), frames, times, base["playback"]["viewer"],
           None if not np.isfinite(landing_time) else (xy, landing_time))


# --------------------------------------------------------------------------- command line
def main(argv=None):
    parser = argparse.ArgumentParser(description="E0: the right arm alone puts the shot (see the module docstring).")
    parser.add_argument("--config", type=Path, default=repo_path(CONFIG), help=f"settings (default {CONFIG})")
    parser.add_argument("--angle", type=int, help="run only this angle of the config's angles:")
    parser.add_argument("--out", type=Path, help="a new run folder (default: the config's output_dir)")
    parser.add_argument("--preflight-only", action="store_true", help="plan and check every angle, but do not throw")
    parser.add_argument("--pictures", action="store_true", help="also render filmstrip.png and throw.mp4 per angle")
    parser.add_argument("--view", metavar="ANGLE_DIR", help="watch a run's angle_XXdeg rollout (mjpython on macOS)")
    args = parser.parse_args(argv)
    if args.view:
        view(args.view)
        return 0
    cfg = check_settings(load_yaml(args.config))
    if args.angle is not None:
        if args.angle not in cfg["angles"]:
            parser.error(f"--angle {args.angle} is not in the config's angles: {list(cfg['angles'])}")
        cfg["angles"] = {args.angle: cfg["angles"][args.angle]}
    out = (args.out or repo_path(cfg["output_dir"])).resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} already holds a run; pass a new --out")
    out.mkdir(parents=True, exist_ok=True)
    dump_yaml(cfg, out / "config.yaml")
    write_json(out / "status.json", dict(state="settling"))
    try:
        exp = Experiment(cfg)
        dump_yaml(exp.base, out / "base_config.yaml")
        print(f"Grasp settled ({cfg['start_keyframe']}).", flush=True)
        paths, report = exp.preflight()
        write_json(out / "preflight.json", {str(a): r for a, r in report.items()})
        if len(paths) < len(cfg["angles"]):
            raise RuntimeError(f"preflight failed for {sorted(set(cfg['angles']) - set(paths))} deg; see {out / 'preflight.json'}")
        for angle, path in paths.items():
            folder = out / f"angle_{angle}deg"
            folder.mkdir()
            t = np.unique(np.r_[np.linspace(0, path.end, int(np.ceil(path.end / exp.dt)) + 1), path.duration])
            refs = [path.reference(x) for x in t]
            np.savez_compressed(folder / "reference.npz", t=t, q=np.array([x[0] for x in refs]),
                                dq=np.array([x[1] for x in refs]), ddq=np.array([x[2] for x in refs]),
                                cradle_pos_ref=path.p0 + np.array([path.cartesian_reference(x)[0] for x in t]),
                                cradle_vel_ref=np.array([path.cartesian_reference(x)[1] for x in t]),
                                support_tilt_ref_rad=np.array([path.path.tilt(path.arc_state(x)[0])[0] for x in t]),
                                direction=path.direction, arm_names=np.asarray(path.joint_names))
        if args.preflight_only:
            write_json(out / "status.json", dict(state="preflight_complete"))
            return 0
        metrics = []
        for angle, path in paths.items():
            folder = out / f"angle_{angle}deg"
            print(f"Throwing {angle} deg ...", flush=True)
            m = exp.run(angle, path, folder)
            metrics.append(m)
            write_results(out, metrics)
            r, l = m["release"] or {}, m["landing"] or {}
            print(f"  {'valid' if m['valid'] else 'INVALID: ' + '; '.join(m['invalid_reasons'])}; "
                  f"{l.get('distance_past_rim_m', float('nan')):.3f} m past the rim, release "
                  f"{r.get('speed_m_s', float('nan')):.2f} m/s at {r.get('elevation_deg', float('nan')):.1f} deg", flush=True)
            if args.pictures:
                try:
                    exp.pictures(path, folder, m)
                except Exception as exc:
                    write_json(folder / "render_error.json", dict(error=f"{type(exc).__name__}: {exc}"))
                    print(f"  rendering failed: {exc}", flush=True)
        plot_results(out, metrics)
        valid = sum(m["valid"] for m in metrics)
        write_json(out / "status.json", dict(state="complete", valid=valid, angles=len(metrics)))
        print(f"E0: {valid}/{len(metrics)} valid throws; results in {out}", flush=True)
        return 0 if valid == len(metrics) else 2
    except Exception as exc:
        write_json(out / "status.json", dict(state="failed", error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
