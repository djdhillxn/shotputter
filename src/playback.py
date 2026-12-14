"""
playback.py
-----------
Everything done with a solved throw (a RUN_DIR of src/traj_opt.py): run it in full MuJoCo physics
and look at it, list its knots, and write one knot as a keyframe pose file.

The robot is the plan's: every body motor gives at most robot.motor_strength of its URDF torque
limit (E1's weaker robots; the plan used a share of that). It starts in the plan's start stance
with the free shot settled in its hand, holds still for a moment, then follows the plan: the
planned joint torques as feedforward plus feedback toward the planned angles and speeds, the
robot's planned centre of mass (through the ankles) and the
planned pelvis heading (through the hips), each foot only along the directions its planned load
lets it push (an ankle on the front edge of its sole cannot move the centre of pressure fore and
aft, it would only tip the foot). The right fingers and thumb push the shot as the plan has them
push it (its cradle forces, through their motors) and open at the planned release; the shot leaves
the hand by itself. Nothing holds or launches the shot; the simulator decides. After release, while
one foot carries the robot, the stance hip turns the pelvis back toward the plan's tilt and the other
foot reaches for its landing spot (moved by the capture-point error); where it touches down it stays,
on the floor, without pushing into it. No loaded foot's ankles ask for more than its sole can carry:
a centre of pressure past its edge would only tip the foot and roll it. Once both feet are
flat and loaded after release and the centre of mass has slowed (or when the plan ends), whole-body
balance takes over: the end stance is solved again for where the feet actually are and the robot
eases into it and stands, its centre of mass pulled back over the stance's and its spin braked, as
fast as its soles allow. Where the shot first lands is its mark: the throw is measured from it,
and the pictures and the viewer show it (a red disk on the floor) from then on, while the shot hops
and rolls on over the landing ground (the scene's shot-floor contact) until it stops. The run goes
on until after_s after the plan ends and the shot has stopped. metrics.json says whether the robot
stood (it never fell, and over the last judging.still_window_s only its soles touched the floor and
its centre of mass was still), whether the released shot touched the robot again, and how hard the
robot pressed on itself (self_contact: two of its bodies, one hand's fingers among themselves aside),
while it held the shot and after.

Every number (timing, gains, the finish, what counts as landed or fallen, pictures) is
in the playback section of the run's config.yaml (from configs/trajopt/optimization.yaml or the
variant it was solved with), and each play writes the settings it used back there; the plan's own
model (scene, start keyframe, sole points, the hand's cradle) comes from the rest of that file and
cradle.json.

    python -m src.traj_opt --play RUN_DIR       # rollout -> metrics.json, throw.mp4, filmstrip.png
    python -m src.traj_opt --video RUN_DIR ...  # film played runs again (throw.mp4), simulating nothing
    mjpython -m src.traj_opt --view RUN_DIR     # watch the rollout (loops)
    ... --config FILE                           # with FILE's playback section instead

A knot of the plan becomes a keyframe pose file in the pose-file schema (configs/README.md): the
planted foot's ankle point and heading as the plan has them, all 51 joint angles of that knot,
holding_shot true before the release knot and false from it on, and balance_solve on with the
plan's own left-foot share at that knot, so the pose is settled into a stance that can stand still
(turn it off in the file for an in-motion snapshot). It never overwrites a file unless asked to.

    python -m src.traj_opt --list RUN_DIR       # every knot: time, feet, loads
    python -m src.traj_opt --export RUN_DIR --knot 10 --out configs/waypoints/MY_POSE.json
"""

import json
import math
import os
from collections import namedtuple
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import lsq_linear
from scipy.spatial import ConvexHull, QhullError

from .configuration import CONFIG_DIR, dump_yaml, load_optimization, merge_config
from .controller import ThrowTrajectoryParams, WholeBodyShotPutController
from .kinematics import H1Kinematics
from .shot import ballistic_flight
from .stance import (ANKLES, SIDES, Soles, StanceModel, ankle_feedback, foot_targets, hold_torques,
                     self_collision_pairs, solve_stance)
from .traj_opt import keyframe_files, load_run, load_scene, motor_strength
from .utils import azimuth_deg, elevation_deg, heading, min_jerk, quat_to_euler, render_frames, world_vertices

BODY = 27                 # actuators 0..26: legs, torso, arms (then the fingers)
CONTACT_MODEL = "measured force, sole geometry"   # metrics.json: how playback sees each foot's support


def playback_settings(config, where):
    """The playback section of a full config: a configs/trajopt YAML, or a run's config.yaml,
    with any newer default playback keys filled in from optimization.yaml."""
    if "playback" not in config:
        raise ValueError(f"{where} has no playback section; play the run once with --config "
                         "configs/trajopt/optimization.yaml, which also writes those settings into its config.yaml")
    return merge_config(load_optimization()["playback"], config["playback"])


def show_landing_mark(model, xy):
    """Put the scene's landing mark (a red disk on the floor) at xy; xy None hides it."""
    site = model.site("landing_mark").id
    model.site_rgba[site, 3] = 0.0 if xy is None else 1.0
    if xy is not None:
        model.site_pos[site, :2] = xy


def _marking(model, landing, times):
    """render_frames' before(i): the landing mark shows on the frames from the landing on.
    landing: (xy, time) or None; times: each frame's simulation time."""
    return lambda i: show_landing_mark(model, landing[0] if landing is not None and times[i] >= landing[1] else None)


def still_at_end(samples, end_s, window_s, max_speed_m_s):
    """Over the last window_s before end_s: the top speed of the robot's centre of mass, the bodies
    other than its feet that touched the floor (sorted ids), and whether it was still: slower than
    max_speed_m_s throughout, nothing but its soles on the floor. A robot lying on the floor is still
    too, hence the floor. samples: (time, CoM speed, ids of the bodies on the floor) in time order."""
    last = [(speed, bodies) for t, speed, bodies in samples if t >= end_s - window_s]
    top = max((speed for speed, _ in last), default=None)
    touched = sorted(set().union(*(bodies for _, bodies in last)))
    return top, touched, bool(top is not None and top <= max_speed_m_s and not touched)


def toward(origin, p, normal, limit):
    """p if it satisfies normal @ p <= limit (a convex polygon's edges: outward normals, limits);
    else the point where the segment from origin (which satisfies it) to p meets that limit, or p
    itself if no edge's normal grows along the segment (origin then off a limit by rounding only)."""
    if (normal @ p <= limit).all():
        return p
    step = normal @ (p - origin)
    out = step > 0.0
    if not out.any():
        return p
    s = float(np.min((limit[out] - normal[out] @ origin) / step[out]))
    return origin + min(max(s, 0.0), 1.0) * (p - origin)


class FootSupport(namedtuple("FootSupport", "points force cop loaded established span has_area", defaults=(False,))):
    """One foot's floor support (world frame, SI units). force, cop, loaded and established come from
    MuJoCo's floor contacts on the foot; points (its sole points touching the floor, world) and span
    and has_area (of its sole points near the floor, foot-local xy) from the sole model."""
    __slots__ = ()

    @property
    def load(self):
        return float(self.force[2])


class FootContactEstimator:
    """Each foot's floor support, shared by tracking, handover, the ankle limit and TSID.

    MuJoCo measures the force: the active floor-foot contacts with positive normal force give each
    foot's total force, its centre of pressure (contact moments included) and, through Schmitt
    thresholds (enter_load_n, exit_load_n) and a dwell (min_contact_duration_s), whether it is loaded
    and established. Not the geometry: on the mesh foot MuJoCo keeps one to four contacts, which on a
    flat loaded sole often lie on a line or in a sliver of a few cm^2 (the sole is about 200 cm^2), so
    they do not show where the foot can push. The sole model does: while the floor pushes a foot, its
    sole points (Soles) within touch_height_m of the floor touch it (the TSID's contact points), and
    those within support_height_m span its support (the ankle directions of _actual_support). The
    controller calls mj_forward after every accepted physics substep, so these are the current solved
    contacts.
    """

    def __init__(self, model, data, soles, floor_geom, settings):
        self.m, self.d, self.soles = model, data, soles
        self.floor = floor_geom
        self.side_of = {geom: side for side, geom in soles.geom.items()}
        self.enter = float(settings["enter_load_n"])
        self.exit = float(settings["exit_load_n"])
        self.dwell = float(settings["min_contact_duration_s"])
        self.touch = float(settings["touch_height_m"])
        self.near = float(settings["support_height_m"])
        if (not np.isfinite([self.enter, self.exit, self.dwell, self.touch, self.near]).all()
                or not 0.0 < self.exit <= self.enter or self.dwell < 0.0 or not 0.0 < self.touch <= self.near):
            raise ValueError("Invalid playback contact thresholds, dwell or sole heights")
        self.reset()

    def reset(self):
        self.since = {side: None for side in SIDES}
        self.last_time = -np.inf

    def sample(self):
        m, d = self.m, self.d
        now = float(d.time)
        if now < self.last_time:
            self.reset()
        self.last_time = now
        points = {side: [] for side in SIDES}
        forces = {side: np.zeros(3) for side in SIDES}
        moments = {side: np.zeros(3) for side in SIDES}
        wrench = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if con.efc_address < 0 or self.floor not in (g1, g2):
                continue
            side = self.side_of.get(g2 if g1 == self.floor else g1)
            if side is None:
                continue
            wrench.fill(0.0)
            mujoco.mj_contactForce(m, d, i, wrench)
            if not np.isfinite(wrench).all():
                raise ValueError("Non-finite foot contact wrench")
            if wrench[0] <= 1e-6:
                continue
            # MuJoCo's contact frame is row-major; force acts on geom2 from geom1.
            rot = con.frame.reshape(3, 3).T
            sign = 1.0 if g1 == self.floor else -1.0
            force = sign * (rot @ wrench[:3])
            if force[2] <= 0.0:
                continue
            point = np.array(con.pos, dtype=float, copy=True)
            if not np.isfinite(point).all() or not np.isfinite(force).all():
                raise ValueError("Non-finite foot contact position or force")
            points[side].append(point)
            forces[side] += force
            moments[side] += np.cross(point, force) + sign * (rot @ wrench[3:])
        sole = self.soles.points_world(d)
        per = self.soles.per_foot
        out = {}
        for i, side in enumerate(SIDES):
            pushed = len(points[side]) > 0
            F = forces[side]
            load = float(F[2])
            since = self.since[side]
            # Liftoff/zero force resets immediately, even inside the dwell window.
            if not pushed or load < self.exit:
                since = None
            elif since is None and load >= self.enter:
                since = now
            self.since[side] = since
            mine = sole[i * per:(i + 1) * per] if pushed else np.zeros((0, 3))
            near = mine[mine[:, 2] < self.near]
            body = self.soles.body[side]
            local = (near - d.xpos[body]) @ d.xmat[body].reshape(3, 3)
            span = np.ptp(local[:, :2], axis=0) if len(near) else np.zeros(2)
            has_area = bool(len(near) >= 3 and np.linalg.matrix_rank(local[:, :2] - local[0, :2], tol=1e-4) == 2)
            # Wrench CoP on the scene's horizontal z=0 floor (including contact moments).
            cop = np.array([-moments[side][1], moments[side][0]]) / load if load > 0.0 else None
            out[side] = FootSupport(mine[mine[:, 2] < self.touch], F, cop, since is not None,
                                    since is not None and now - since + 1e-12 >= self.dwell, span, has_area)
        return out


def support_boundary(points, margin=0.0):
    """Convex support vertices of horizontal (xy) support points, conservatively inset about their
    centroid. For a point or line, a positive interior margin is impossible; keep only that
    geometry. A tiny polygon's inset may collapse to its centre, never expand it."""
    points = np.unique(np.asarray(points, dtype=float), axis=0)
    if len(points) <= 2:
        return points
    try:
        hull = ConvexHull(points)
    except QhullError:
        i, j = np.unravel_index(np.argmax(np.sum((points[:, None] - points[None, :])**2, axis=2)),
                               (len(points), len(points)))
        return points[[i, j]]
    poly = points[hull.vertices]
    center = poly.mean(axis=0)
    if margin > 0.0:
        radius = float(np.min(-hull.equations[:, 2] - hull.equations[:, :2] @ center))
        scale = max(0.0, 1.0 - margin / radius) if radius > 0.0 else 0.0
        poly = center + scale * (poly - center)
    return poly


def project_support(p, points):
    """Euclidean projection onto a measured convex set, including rank-deficient sets.

    Also used in torque space: projecting there avoids inverting a nearly singular ankle
    lever matrix. No arbitrary inverse or full-sole fallback is needed.
    """
    poly = support_boundary(points)
    if not len(poly):
        raise ValueError("Cannot project onto empty support")
    if len(poly) == 1:
        return poly[0].copy()
    edge = np.roll(poly, -1, axis=0) - poly
    delta = p - poly
    if len(poly) >= 3 and np.all(edge[:, 0] * delta[:, 1] - edge[:, 1] * delta[:, 0] >= 0.0):
        return p.copy()
    norm2 = np.sum(edge * edge, axis=1)
    u = np.clip(np.divide(np.sum(delta * edge, axis=1), norm2,
                          out=np.zeros(len(edge)), where=norm2 > 0.0), 0.0, 1.0)
    near = poly + u[:, None] * edge
    return near[np.argmin(np.sum((near - p)**2, axis=1))]


def contact_acceleration(velocity, established, gain, max_correction):
    """Bounded tangential damping only; leave normal contact acceleration at zero."""
    out = np.zeros(3)
    if established:
        out[:2] = -gain * np.asarray(velocity)[:2]
        norm = float(np.linalg.norm(out[:2]))
        if norm > max_correction:
            out[:2] *= max_correction / norm
    return out


class BalanceFinisher:
    """Post-release task-space inverse-dynamics (TSID) balance controller that eases the robot from
    its current state at handover time t0 into a re-solved static stance (q_target, tau_static) over
    ease_s (braking initial drift velocity exponentially over brake_s), then holds it at rest.

    At each control step, builds least-squares tasks in the whole-body acceleration a
    (33: pelvis + 27 joints) and each touching sole point's force as nonnegative weights on its
    friction-pyramid edges, f_c = sum_i beta_ci (n + mu t_i), beta >= 0:

        floating base:  M_b a + h_b - J_cb^T f = 0                                  (physics)
        touching points:  J_c a + Jdot_c v = a_contact*                            (slip damping)
        centroidal momentum:  sum_c f_c,xy = m cdd*,  sum_c (p_c - c) x f_c = hdot*  (balance)
        ease path:  a = a_ref + Kp (q_ref - q) + Kd (v_ref - v)                     (pelvis + joints)
        static torque prior:  tau = tau_static                                      (feedforward)

    The balance rows (_centroidal_rows) bring the robot's CoM c over the stance's along the posture's
    ease curve c_ref, cdd* = cdd_ref + Kp_com (c_ref - c) + Kd_com (cdot_ref - cdot) (horizontal), and
    brake its angular momentum h about c, hdot* = -h / brake_s, the CoM first: where the two would
    ask for a centre of pressure within cop_margin_m of the touching points' outline, the horizontal
    angular momentum rate gives way (down to swinging the trunk and arms, the hip strategy). While
    they lead the CoM the pelvis tracks only its height and orientation. The reduced_bvls solver
    eliminates acceleration using the reduced equations of motion, solving directly for bounded
    motor torques and nonnegative contact coefficients. Contact acceleration remains a soft task.
    legacy_bvls retains the original acceleration-space solve with soft dynamics and torque pinning.
    Gains and weights come from the playback config's "tsid" section."""

    def __init__(self, model, data, kin, soles, settings, q_target, tau_static, t0, ease_s, brake_s=0.25, contact_estimator=None):
        w = settings["weights"]
        self.KP = np.r_[np.full(6, settings["kp_pelvis"]), np.full(BODY, settings["kp_joints"])]   # 1/s^2
        self.KD = 2.0 * settings["damping_ratio"] * np.sqrt(self.KP)
        self.MU = settings["friction"]
        self.W_BASE, self.W_CONTACT = w["base"], w["contact"]
        self.W_TRACK = np.r_[np.full(6, w["track_pelvis"]), np.full(BODY, w["track_joints"])]
        self.W_LIMIT, self.W_FF = w["limit"], w["feedforward"]
        self.contact_velocity_gain = float(settings.get("contact_velocity_gain", 20.0))
        self.max_contact_correction = float(settings.get("max_contact_correction_m_s2", 3.0))
        if (not np.isfinite([self.contact_velocity_gain, self.max_contact_correction]).all()
                or self.contact_velocity_gain < 0.0 or self.max_contact_correction < 0.0):
            raise ValueError("Invalid TSID contact velocity stabilization settings")
        self.contact_estimator = (contact_estimator if contact_estimator is not None else
                                  FootContactEstimator(model, data, soles, model.geom("floor").id,
                                                       load_optimization()["playback"]["contact"]))
        self.m, self.d, self.soles = model, data, soles
        self.dofs = np.r_[np.arange(6), kin.act_dof_adr[:BODY]]
        self.mass = float(model.body_subtreemass[kin.pelvis_id])
        self.tau_min = model.actuator_ctrlrange[:BODY, 0].copy()
        self.tau_max = model.actuator_ctrlrange[:BODY, 1].copy()
        self.solver = settings.get("solver", "legacy_bvls")
        self.solver_tol = float(settings.get("solver_tol", 1e-8))
        self.solver_max_iter = int(settings.get("solver_max_iter", 300))
        if self.solver not in ("legacy_bvls", "reduced_bvls"):
            raise ValueError(f"Unknown TSID solver: {self.solver}")
        if self.solver == "reduced_bvls":
            # The reduced model assumes the 27 controls are direct joint torques,
            # in the same order as the actuated rows of M and Jt_G.
            body = slice(0, BODY)
            joints = kin.act_joint_ids[:BODY]
            if (not np.all(model.actuator_trntype[body] == mujoco.mjtTrn.mjTRN_JOINT)
                    or not np.all(model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE)
                    or len(np.unique(self.dofs)) != 6 + BODY
                    or not np.allclose(model.actuator_gear[body, 0], 1.0)
                    or not np.all(model.actuator_dyntype[body] == mujoco.mjtDyn.mjDYN_NONE)
                    or not np.all(model.actuator_gaintype[body] == mujoco.mjtGain.mjGAIN_FIXED)
                    or not np.allclose(model.actuator_gainprm[body, 0], 1.0)
                    or not np.all(model.actuator_biastype[body] == mujoco.mjtBias.mjBIAS_NONE)):
                raise ValueError("reduced_bvls requires direct unit-gain, unit-gear body motors")
            if (not np.isfinite(self.solver_tol) or self.solver_tol <= 0.0
                    or self.solver_max_iter < 1):
                raise ValueError("Invalid reduced_bvls solver tolerance or iteration limit")
        edges = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
        self.pyramid = np.array([[self.MU * e[0], self.MU * e[1], 1.0] for e in edges]).T   # (3, 4)
        self._M = np.zeros((model.nv, model.nv))
        self._diff = np.zeros(model.nv)
        mujoco.mj_differentiatePos(model, self._diff, 1.0, data.qpos, q_target)
        self.q0 = data.qpos.copy()
        self.v0 = data.qvel[self.dofs].copy()
        self.delta = self._diff[self.dofs].copy()
        self.t0 = float(t0)
        self.T = max(float(ease_s), 1e-3)
        self.tau_b = max(min(float(brake_s), 0.5 * self.T), 1e-3)
        self.tau_static = np.asarray(tau_static, dtype=float).copy()
        self.body = kin.pelvis_id                  # the robot's own bodies (the shot is not among them)
        self.KP_COM = settings["kp_com"]
        self.KD_COM = 2.0 * settings["damping_ratio"] * math.sqrt(self.KP_COM)
        self.W_COM, self.W_H = w["track_com"], w["track_angular_momentum"]
        self.COP_MARGIN = settings["cop_margin_m"]
        if self.W_COM > 0.0:
            self.W_TRACK[:2] = 0.0                 # the CoM, not the pelvis, leads the horizontal motion
        stance = mujoco.MjData(model)
        stance.qpos[:] = q_target
        mujoco.mj_kinematics(model, stance)
        mujoco.mj_comPos(model, stance)
        self.com_target = stance.subtree_com[self.body].copy()     # c*, the stance's CoM
        self.com0, self.vcom0 = np.zeros(2), np.zeros(2)            # the CoM's horizontal start, and speed
        if self.W_COM > 0.0:
            mujoco.mj_subtreeVel(model, data)
            self.com0 = data.subtree_com[self.body][:2].copy()
            self.vcom0 = data.subtree_linvel[self.body][:2].copy()

    @staticmethod
    def _ease_curve(s, T, tau_b, v0, delta):
        """Ease to (delta, 0, 0), exponentially braking initial drift v0 over tau_b.
        The extension by a constant after T is C^2; the initial acceleration is not prescribed."""
        if s >= T:
            z = np.zeros_like(delta)
            return delta.copy(), z, z
        s = max(float(s), 0.0)
        u = s / T
        om = 1.0 - u
        eb = math.exp(-s / tau_b)
        one_minus_eb = -math.expm1(-s / tau_b)
        f = tau_b * one_minus_eb * om ** 3
        df = eb * om ** 3 - 3.0 * tau_b / T * one_minus_eb * om ** 2
        ddf = (-eb / tau_b * om ** 3 - 6.0 / T * eb * om ** 2
               + 6.0 * tau_b / T ** 2 * one_minus_eb * om)
        b = u ** 3 * (10.0 - 15.0 * u + 6.0 * u ** 2)
        db = 30.0 * u ** 2 * om ** 2 / T
        ddb = 60.0 * u * om * (1.0 - 2.0 * u) / T ** 2
        p, v, a = f * v0 + b * delta, df * v0 + db * delta, ddf * v0 + ddb * delta
        return p, v, a

    def reference(self, t):
        """Ease-path qpos, tangent velocity and acceleration at plan time t."""
        p, v, a = self._ease_curve(t - self.t0, self.T, self.tau_b, self.v0, self.delta)
        full = np.zeros(self.m.nv)
        full[self.dofs] = p
        q = self.q0.copy()
        mujoco.mj_integratePos(self.m, q, full, 1.0)
        return q, v, a

    def _centroidal_rows(self, points, n, t):
        """The balance rows in (a, beta) at plan time t: the rate of the robot's centroidal momentum
        (the shot not counted) that the touching points' forces give (points: their world positions,
        in beta's order), set to what balance asks of it. Gravity acts at the CoM c, so
            m cdd = sum_c f_c (horizontal),  cdd* = cdd_ref + Kp_com (c_ref - c) + Kd_com (cdot_ref - cdot)
            hdot = sum_c (p_c - c) x f_c,    hdot* = -h / brake_s
        with c_ref the CoM's path on the posture's ease curve (from where it was at t0, at its speed
        then, braking that drift over brake_s and easing into the stance's CoM c* over ease_s, so a
        robot at rest is never jerked toward c*) and h the angular momentum about c; the equations of
        motion tie the forces to the motion. Both move the centre of pressure,
            p = c_xy - (z/g) (cdd_xy + (hdot_y, -hdot_x) / (m z))       (z the CoM's height),
        so the angular rows are hdot / (m z), in m/s^2 like the CoM's. With cop_margin_m, what they ask
        keeps p that far inside the touching points' convex hull, the CoM first (as in momentum-based
        balance control): its request stays as asked, and if the p of both lies outside, p moves
        toward the hull's centre until inside and the horizontal angular momentum rate becomes what
        puts p there (less braking of the robot's tilt, or even the trunk and arms swinging to make
        the moment the soles cannot: the hip strategy). The vertical part, the floor's twist on the
        soles, stays as asked. Returns the rows and right-hand sides of the tasks that are on."""
        m, d = self.m, self.d
        mujoco.mj_subtreeVel(m, d)
        c = d.subtree_com[self.body].copy()
        z, g = float(c[2]), float(-m.opt.gravity[2])
        acc = np.zeros(2)
        if self.W_COM > 0.0:
            ref, vref, aref = self._ease_curve(t - self.t0, self.T, self.tau_b, self.vcom0,
                                               self.com_target[:2] - self.com0)
            acc = (aref + self.KP_COM * (self.com0 + ref - c[:2])
                   + self.KD_COM * (vref - d.subtree_linvel[self.body][:2]))
        hdot = -d.subtree_angmom[self.body] / self.tau_b
        if self.COP_MARGIN is not None and len(points):
            # Preserve the original radial CoP adjustment for a polygon with room for the
            # requested margin; point/edge support must not silently use an unconstrained CoP.
            try:
                hull = ConvexHull(points[:, :2]) if len(points) >= 3 else None
            except QhullError:
                hull = None
            k = z / g
            tilt = np.array([hdot[1], -hdot[0]]) / (self.mass * z)
            requested = c[:2] - k * (acc + tilt)
            if hull is not None:
                normal, limit = hull.equations[:, :2], -hull.equations[:, 2] - self.COP_MARGIN
                center = points[hull.vertices, :2].mean(axis=0)
                if (normal @ center <= limit).all():
                    cop = toward(center, requested, normal, limit)
                else:
                    cop = project_support(requested, support_boundary(points[:, :2], self.COP_MARGIN))
            else:
                cop = project_support(requested, points[:, :2])
            tilt = (c[:2] - cop) / k - acc
            hdot[:2] = self.mass * z * np.array([-tilt[1], tilt[0]])
        lin = np.zeros((2, n + 4 * len(points)))
        ang = np.zeros((3, n + 4 * len(points)))
        for i, p in enumerate(points):
            lin[:, n + 4 * i:n + 4 * i + 4] = self.pyramid[:2]
            ang[:, n + 4 * i:n + 4 * i + 4] = np.cross(p - c, self.pyramid.T).T     # (p - c) x each edge
        rows_a, rows_b = [], []
        if self.W_COM > 0.0:
            rows_a.append(self.W_COM / self.mass * lin)
            rows_b.append(self.W_COM * acc)
        if self.W_H > 0.0:
            rows_a.append(self.W_H / (self.mass * z) * ang)
            rows_b.append(self.W_H / (self.mass * z) * hdot)
        return rows_a, rows_b

    def _solve_reduced(self, M, h, Jt_G, rows_a, rows_b):
        """Solve the existing (a, beta) tasks over bounded torques instead.

        M a + h = [0; tau] + Jt_G beta is exact for this reduced model;
        contact accelerations and all balance/tracking tasks remain soft.
        Returns (tau, a, beta) for independent residual checks.
        """
        n, nb = Jt_G.shape
        tau_scale = np.maximum(np.abs(self.tau_min), np.abs(self.tau_max))
        force_scale = self.mass * abs(float(self.m.opt.gravity[2]))
        if (not np.all(np.isfinite(tau_scale)) or np.any(tau_scale <= 0.0)
                or not np.all(self.tau_min < self.tau_max)
                or not np.isfinite(force_scale) or force_scale <= 0.0):
            raise ValueError("reduced_bvls requires finite, nondegenerate motor bounds and positive weight")

        # y = [tau / tau_scale; beta / force_scale]. Solve all right-hand sides
        # together (no explicit inverse of the mass matrix).
        S = np.zeros((n, BODY))
        S[6:] = np.diag(tau_scale)
        mapped = np.linalg.solve(M, np.column_stack((-h, S, force_scale * Jt_G)))
        x0 = np.r_[mapped[:, 0], np.zeros(nb)]
        transform = np.vstack((mapped[:, 1:],
                               np.c_[np.zeros((nb, BODY)), force_scale * np.eye(nb)]))
        A, b = np.vstack(rows_a), np.concatenate(rows_b)
        lo = np.r_[self.tau_min / tau_scale, np.zeros(nb)]
        hi = np.r_[self.tau_max / tau_scale, np.full(nb, np.inf)]
        result = lsq_linear(A @ transform, b - A @ x0, bounds=(lo, hi), method="bvls",
                            tol=self.solver_tol, max_iter=self.solver_max_iter)
        if not result.success:
            raise RuntimeError(f"Reduced balance solve failed: {result.message}")
        if (not np.all(np.isfinite(result.x)) or np.any(result.x < lo - 1e-9)
                or np.any(result.x > hi + 1e-9)):
            raise RuntimeError("Reduced balance solve returned a non-finite or out-of-bounds solution")
        # Roundoff only, before reconstructing the acceleration, not post-hoc
        # torque clipping that would invalidate the equations of motion.
        y = np.clip(result.x, lo, hi)
        tau = np.clip(tau_scale * y[:BODY], self.tau_min, self.tau_max)
        y[:BODY] = tau / tau_scale
        x = x0 + transform @ y
        if not np.all(np.isfinite(x)):
            raise RuntimeError("Reduced balance solve returned non-finite accelerations or contact forces")
        return tau, x[:n], x[n:]

    def torques(self, t, measured=None):
        m, d = self.m, self.d
        if measured is None:
            measured = self.contact_estimator.sample()
        q_ref, v_ref, a_ref = self.reference(t)
        mujoco.mj_differentiatePos(m, self._diff, 1.0, d.qpos, q_ref)
        err_q = self._diff[self.dofs].copy()
        err_v = v_ref - d.qvel[self.dofs]
        a_des = a_ref + self.KP * err_q + self.KD * err_v
        mujoco.mj_fullM(m, d, self._M)
        M = self._M[np.ix_(self.dofs, self.dofs)]
        h = (d.qfrc_bias - d.qfrc_passive)[self.dofs]
        points = self.soles.points_world(d)
        per = self.soles.per_foot
        jac, contact_rhs, touching = [], [], []
        for side in SIDES:
            support = measured[side]
            for point in support.points:
                body = self.soles.body[side]
                jp, jd = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, jp, None, point, body)
                mujoco.mj_jacDot(m, d, jd, None, point, body)
                a_contact = contact_acceleration(jp @ d.qvel, support.established,
                                                 self.contact_velocity_gain, self.max_contact_correction)
                touching.append(point)
                jac.append(jp[:, self.dofs])
                contact_rhs.append(a_contact - jd @ d.qvel)
        n = 6 + BODY
        nb = 4 * len(jac)
        Jt_G = np.zeros((n, nb))
        for c, j in enumerate(jac):
            Jt_G[:, 4 * c:4 * c + 4] = j.T @ self.pyramid
        scale = 1.0 / self.mass
        rows_a, rows_b = [np.c_[np.diag(self.W_TRACK), np.zeros((n, nb))]], [self.W_TRACK * a_des]
        if self.solver == "legacy_bvls":
            rows_a.append(self.W_BASE * scale * np.c_[M[:6], -Jt_G[:6]])
            rows_b.append(-self.W_BASE * scale * h[:6])
        for foot_idx in (0, 1):                    # bring any lifted foot gently down onto z = 0
            if len(measured[SIDES[foot_idx]].points):
                continue
            sl = slice(foot_idx * per, (foot_idx + 1) * per)
            body = self.soles.point_body[sl.start]
            pt = points[sl].mean(axis=0)
            jp, jd = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, None, pt, body)
            mujoco.mj_jacDot(m, d, jd, None, pt, body)
            az_des = -200.0 * pt[2] - 28.0 * float(jp[2] @ d.qvel) - float(jd[2] @ d.qvel)
            rows_a.append(25.0 * np.r_[jp[2, self.dofs], np.zeros(nb)][None])
            rows_b.append(np.array([25.0 * az_des]))
        if jac:
            Jc = np.vstack(jac)
            rows_a.append(self.W_CONTACT * np.c_[Jc, np.zeros((len(Jc), nb))])
            rows_b.append(self.W_CONTACT * np.concatenate(contact_rhs))
            if self.W_COM > 0.0 or self.W_H > 0.0:         # balance: the centroidal momentum rate
                more_a, more_b = self._centroidal_rows(np.asarray(touching), n, t)
                rows_a += more_a
                rows_b += more_b
        lo = np.r_[np.full(n, -np.inf), np.zeros(nb)]
        torque_rows = np.c_[M[6:], -Jt_G[6:]]            # tau = torque_rows @ [a; beta] + h
        rows_a.append(self.W_FF * torque_rows / self.tau_max[:, None])
        rows_b.append(self.W_FF * (self.tau_static - h[6:]) / self.tau_max)
        if self.solver == "reduced_bvls":
            tau, _, _ = self._solve_reduced(M, h, Jt_G, rows_a, rows_b)
            return tau
        pinned = {}
        for _ in range(4):                                # active set on the torque limits
            A, b = np.vstack(rows_a), np.concatenate(rows_b)
            if pinned:
                idx = np.array(sorted(pinned))
                A = np.vstack([A, self.W_LIMIT * torque_rows[idx] / self.tau_max[idx, None]])
                b = np.r_[b, self.W_LIMIT * (np.array([pinned[j] for j in idx]) - h[6:][idx]) / self.tau_max[idx]]
            sol = (lsq_linear(A, b, bounds=(lo, np.full(n + nb, np.inf)), method="bvls").x if nb
                   else np.linalg.lstsq(A, b, rcond=None)[0])
            tau = torque_rows @ sol + h[6:]
            over = [j for j in np.nonzero(np.abs(tau) > self.tau_max * 1.001)[0] if j not in pinned]
            if not over:
                break
            for j in over:                                # hold this motor at its limit, re-solve
                pinned[j] = float(np.sign(tau[j]) * self.tau_max[j])
        return np.clip(tau, -self.tau_max, self.tau_max)


class PlanFollower:
    """Tracking of a plan in the full contact simulation: the planned torques plus joint feedback,
    centre-of-mass feedback through the ankles and heading feedback through the hips. While the
    plan carries the shot, the right fingers push it with the plan's own wall forces. After release,
    while one foot is down: pelvis tilt feedback through its hip, and the other foot's step toward
    the capture point with a soft touchdown; every loaded foot's ankles within what its sole can
    carry (pd.sole_margin_m). Once both feet are flat and loaded after release and the CoM has
    slowed (or when the plan ends), whole-body balance (BalanceFinisher) takes over toward the end
    stance solved again for where the feet actually are. config: the playback settings (default:
    the playback section of the run's config.yaml); the scene, start keyframe and sole points are
    the plan's own."""

    def __init__(self, run_dir, config=None):
        run_dir = Path(run_dir)
        self.plan_config, cradle = load_run(run_dir)
        self.config = config = (merge_config(load_optimization()["playback"], config) if config is not None
                                else playback_settings(self.plan_config, run_dir / "config.yaml"))
        plan = np.load(run_dir / "plan.npz")
        self.run_dir, self.hold_s, self.open_lead_s = run_dir, config["hold_s"], config["release"]["open_lead_s"]
        self.finger_open_s = config["release"]["finger_open_s"]
        self.grip_fade_s = config["release"].get("grip_fade_s", 0.01)
        for name, value, positive in (("finger_open_s", self.finger_open_s, True),
                                      ("open_lead_s", self.open_lead_s, False),
                                      ("grip_fade_s", self.grip_fade_s, False)):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
                raise ValueError(f"playback.release.{name}: invalid duration")
        if self.grip_fade_s > self.finger_open_s:
            raise ValueError("playback.release.grip_fade_s cannot exceed finger_open_s")
        self.model = load_scene(self.plan_config)
        self.motor_strength = motor_strength(self.plan_config)        # the plan's robot: every body motor at
        self.model.actuator_ctrlrange[:BODY] *= self.motor_strength   # that share of its URDF limit, for the
        self.data = mujoco.MjData(self.model)                         # controller, the finish and the physics
        self.ctrl = WholeBodyShotPutController(self.model, self.data)
        kin = self.kin = self.ctrl.kinematics
        self.ctrl.reset(ThrowTrajectoryParams.from_config(keyframe_files(self.plan_config)[0]))
                                                 # contact bookkeeping; the state is replaced below
        self.soles = Soles(self.model, kin, self.plan_config["feet"]["points"])
        self.statics = StanceModel(self.model)             # the finish's stance solve
        self.plan = {k: plan[k] for k in plan.files}
        self.center = np.array(cradle["center_in_wrist_m"])
        self.circle_r = float(self.model.geom_size[self.model.geom("throwing_circle").id, 0])
        self.floor_geom = self.model.geom("floor").id
        self.foot_geoms = {"left": kin.left_foot_geom_id, "right": kin.right_foot_geom_id}
        self.contact_estimator = FootContactEstimator(self.model, self.data, self.soles, self.floor_geom,
                                                      config["contact"])
        pairs = self_collision_pairs(self.model, kin.pelvis_id)    # the robot's own pairs (_self_contact)
        self.self_pair = np.zeros((self.model.ngeom, self.model.ngeom), dtype=bool)
        self.self_pair[pairs[:, 0], pairs[:, 1]] = self.self_pair[pairs[:, 1], pairs[:, 0]] = True
        self._force = np.zeros(6)
        t = self.plan["t"]
        self.t_end = float(t[-1])
        self.t_release = float(t[int(self.plan["release_knot"])])
        qadr = kin.act_qpos_adr[:BODY]
        self.ref = CubicHermiteSpline(t, self.plan["qpos"][:, qadr], self.plan["vel"][:, 6:])
        self.tau_t, self.tau = t[:-1], self.plan["tau"]
        self.kp = self.ctrl.kp.copy()
        self.kd = self.ctrl.kd.copy()
        self.kp[:BODY] *= config["pd"]["gain_scale"]
        self.kd[:BODY] *= config["pd"]["gain_scale"]
        postures = self.ctrl.control_settings["posture_defaults"]
        self.fingers_held = np.zeros(self.model.nu)
        self.ctrl._set_cupped_finger_angles(self.fingers_held)
        self.fingers_open = self.fingers_held.copy()
        self.ctrl._apply_named_pose(self.fingers_open, postures["right_fingers_open"])
        self.balance = config["pd"]["com_feedback"]
        self.heading = config["pd"]["heading_feedback"]
        self.hip_balance = config["pd"]["hip_balance_gain"]
        self.step_gain = config["pd"]["step_gain"]
        self.step_damping = config["pd"]["step_ik_damping"]
        self.step_filter_s = config["pd"].get("step_reference_filter_s", 0.025)
        self.step_rate = config["pd"].get("step_reference_rate_rad_s", 4.0)
        for name, value in (("step_reference_filter_s", self.step_filter_s),
                            ("step_reference_rate_rad_s", self.step_rate)):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"playback.pd.{name}: finite positive number required")
        self._reset_step_reference()
        self.sole_margin = config["pd"]["sole_margin_m"]
        self.tilt_gains = config["pd"]["pelvis_tilt_gains"]
        self.spot = {side: None for side in SIDES}     # where each foot touched the floor (_swing_step_delta)
        self.sole_edges = {}                           # each sole's outline: outward edge normals and offsets
        for side in SIDES:
            poly = self.soles.outline[side][:, :2]     # counter-clockwise, as a 2-D convex hull lists it
            edge = np.roll(poly, -1, axis=0) - poly
            normal = np.c_[edge[:, 1], -edge[:, 0]] / np.linalg.norm(edge, axis=1)[:, None]
            self.sole_edges[side] = (normal, np.einsum("ij,ij->i", normal, poly))
        names = [self.model.joint(int(j)).name for j in kin.act_joint_ids[:BODY]]
        self.hip_yaw = (names.index("left_hip_yaw_joint"), names.index("right_hip_yaw_joint"))
        self.hip_pitch = (names.index("left_hip_pitch_joint"), names.index("right_hip_pitch_joint"))
        self.hip_roll = (names.index("left_hip_roll_joint"), names.index("right_hip_roll_joint"))
        self.leg_slices = {"left": slice(0, 6), "right": slice(6, 12)}
        self.leg_dofs = {"left": kin.act_dof_adr[0:6], "right": kin.act_dof_adr[6:12]}
        ids = kin.act_joint_ids[:BODY]
        self.q_lo, self.q_hi = self.model.jnt_range[ids, 0].copy(), self.model.jnt_range[ids, 1].copy()
        self.control_every = config["tsid"]["control_every_steps"]
        self._plan_references(t)
        self.finisher = None                      # the finish's whole-body balance (_begin_balance)
        self._grip_walls(cradle)
        self.finish = config["finish"]
        if self.finish["after_release_s"] < 0:
            raise ValueError("playback finish.after_release_s must be >= 0")
        self.finish_report = None
        self._held = None
        self._held_contacts = None
        self._steps = 0
        self._sim_steps = 0
        self._start_state()

    def _grip_walls(self, cradle):
        """The plan's grip: each finger or thumb wall of the plan's cradle (the palm, wall 0, has no
        motor) with its body, push direction in the wrist frame and the motors
        of its finger joints; and the right fingers' angles in the measured hold, where they touch
        the shot (the plan's hand has them there)."""
        m, kin = self.model, self.kin
        motor_of = {int(m.jnt_dofadr[m.actuator_trnid[a, 0]]): a for a in range(m.nu)}
        self.walls = []
        for i, wall in enumerate(cradle["walls"][1:], start=1):
            body = b = m.body(wall["body"]).id
            dofs = []
            while b != kin.right_wrist_body_id:
                dofs += [int(m.jnt_dofadr[j]) for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])]
                b = int(m.body_parentid[b])
            self.walls.append((i, body, np.array(wall["normal"]), dofs, [motor_of[dof] for dof in dofs]))
        self.fingers_touch = self.fingers_held.copy()
        for name, angle in cradle["finger_qpos"].items():
            self.fingers_touch[m.actuator(name).id] = angle
        self.shot_radius = float(m.geom_size[m.geom("shot_geom").id, 0])
        self._jac = np.zeros((3, m.nv))

    def _grip_torques(self, t):
        """The motor torques with which each finger and the thumb push the shot as the plan has
        them push it (its cradle forces at plan time t): tau = J^T f, J the
        Jacobian of the wall's contact point on the shot (the shot's centre less one radius along
        the wall's push direction)."""
        m, d, kin = self.model, self.data, self.kin
        forces = self.plan["cradle_forces"]
        rot = d.xmat[kin.right_wrist_body_id].reshape(3, 3)
        shot = d.qpos[kin.shot_qpos_adr:kin.shot_qpos_adr + 3]
        out = np.zeros(m.nu)
        for i, body, normal, dofs, motors in self.walls:
            push = float(np.interp(t, self.plan["t"][:len(forces)], forces[:, i])) * (rot @ normal)
            mujoco.mj_jac(m, d, self._jac, None, shot - self.shot_radius * (rot @ normal), body)
            out[motors] += self._jac[:, dofs].T @ push
        return out

    def _release_time(self):
        """Recovery starts no earlier than both planned release and measured separation."""
        if not self.ctrl.released:
            return math.inf
        state = self.ctrl.release_state
        return max(self.t_release, state.time_s - self.hold_s) if state is not None else self.t_release

    def _finger_reference(self, t):
        """Continuous opening reference from the measured cradle pose, with a bounded grip fade.

        The command timestamp is independent of the measured separation. Never push after
        separation, and never label an already recorded grip loss as a commanded release.
        """
        opening_start = self.t_release - self.open_lead_s
        separated = self.ctrl.released
        if separated and self.ctrl.release_state is not None:
            opening_start = min(opening_start, self.ctrl.release_state.time_s - self.hold_s)
        if t >= self.t_release - self.open_lead_s and not separated and not self.ctrl.release_requested:
            self.ctrl.release_requested = True
            self.ctrl.release_command_time_s = float(self.data.time)
        opening = t - opening_start
        if opening < 0.0:
            pose = self.fingers_held if t < 0.0 else self.fingers_touch
            return pose.copy(), np.zeros_like(pose), float(t >= 0.0 and not separated)
        blend, slope = min_jerk(opening / self.finger_open_s)
        rate = slope / self.finger_open_s
        delta = self.fingers_open - self.fingers_touch
        weight = (1.0 - min_jerk(opening / self.grip_fade_s)[0]
                  if self.grip_fade_s > 0.0 else 0.0)
        # The force plan ends at release; np.interp holds its last value during the short fade.
        return self.fingers_touch + blend * delta, rate * delta, float(weight if not separated and t >= 0 else 0.)

    def _stance_where_the_feet_are(self):
        """The end stance for the feet where they are now (solve_stance, the static model of the plan's
        own end stance): each foot flat at its spot and heading (its toe where it is), weight share
        within finish.left_share_band pulled toward finish.left_share, the trunk within
        finish.max_trunk_tilt_deg of upright, and the plan's last joint angles as the prior (the legs,
        pelvis and upper body adjust as needed). Falls back to a relaxed solve and then hold_torques
        at the current pose if IPOPT cannot converge. Returns (qpos, static torques of the body, solved)."""
        d, kin = self.data, self.kin
        prior = d.qpos.copy()
        prior[kin.act_qpos_adr[:BODY]] = self.plan["qpos"][-1][kin.act_qpos_adr[:BODY]]
        feet = foot_targets(self.soles, d)
        band = self.finish.get("left_share_band")
        share_band = tuple(band) if band is not None else None
        solution = solve_stance(self.statics, prior, share=self.finish["left_share"], with_shot=False,
                                feet=feet, max_tilt_deg=self.finish["max_trunk_tilt_deg"],
                                start=d.qpos.copy(), share_band=share_band, free_upper=True)
        if not solution.success:
            solution = solve_stance(self.statics, prior, share=self.finish["left_share"], with_shot=False,
                                    feet=feet, max_tilt_deg=30.0, leg_margin=0.02, torque_fraction=0.95,
                                    start=d.qpos.copy(), share_band=(0.1, 0.9), free_upper=True)
        if solution.success:
            q = d.qpos.copy()
            q[0:7] = solution.base_qpos
            q[kin.act_qpos_adr] = solution.q
            return q, solution.tau, True
        _, tau_all = hold_torques(self.statics, self.model, d, False)
        tau_max = self.model.actuator_ctrlrange[:BODY, 1]
        return d.qpos.copy(), np.clip(tau_all[:BODY], -0.85 * tau_max, 0.85 * tau_max), False

    def _begin_balance(self, t):
        """The finish: from plan time t whole-body balance (BalanceFinisher, the tsid settings)
        moves the robot into the end stance solved for where its feet are, over finish.ease_s, and
        holds it there."""
        q, tau, solved = self._stance_where_the_feet_are()
        self.finisher = BalanceFinisher(self.model, self.data, self.kin, self.soles, self.config["tsid"],
                                        q, tau, t, self.finish["ease_s"], self.finish["brake_s"],
                                        contact_estimator=self.contact_estimator)
        self._held = None
        self.finish_report = {"mode": "balance", "from_s": round(float(t), 4), "stance_solved": bool(solved),
                              "solver": self.finisher.solver, "contact_model": CONTACT_MODEL,
                              "contact_velocity_gain": self.finisher.contact_velocity_gain}

    def _plan_references(self, t):
        """The plan's centre of mass of the robot (the shot never counted, before the release or after,
        as _balance_torques measures it), its pelvis heading, the pelvis's up axis and world angular
        velocity, each sole's planned world centre and normal over the plan's time, and at each knot
        what each foot stands on in the plan."""
        m, kin, pd = self.model, self.kin, self.config["pd"]
        d = mujoco.MjData(m)
        com, yaw, yaw_rate, up, spin = [], [], [], [], []
        sole_pos = {s: [] for s in SIDES}
        sole_nrm = {s: [] for s in SIDES}
        for k, q in enumerate(self.plan["qpos"]):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            com.append(d.subtree_com[kin.pelvis_id][:2].copy())
            yaw.append(quat_to_euler(q[3:7])[0])
            yaw_rate.append(self._yaw_rate(q[3:7], self.plan["vel"][k, 3:6]))
            rot = d.xmat[kin.pelvis_id].reshape(3, 3)
            up.append(rot[:, 2].copy())
            spin.append(rot @ self.plan["vel"][k, 3:6])   # the free joint's angular velocity is in the body frame
            for side in SIDES:
                sole_pos[side].append(self.soles.center_world(d, side).copy())
                sole_nrm[side].append(d.xmat[self.soles.body[side]].reshape(3, 3)[:, 2].copy())
        self.com_ref = CubicHermiteSpline(t, np.array(com), np.gradient(np.array(com), t, axis=0))
        self.yaw_ref = CubicHermiteSpline(t, np.unwrap(yaw), np.array(yaw_rate))
        up, spin = np.array(up), np.array(spin)
        self.up_ref = CubicHermiteSpline(t, up, np.cross(spin, up))
        self.spin_ref = CubicHermiteSpline(t, spin, np.gradient(spin, t, axis=0))
        self.sole_ref = {s: CubicHermiteSpline(t, np.array(sole_pos[s]), np.gradient(np.array(sole_pos[s]), t, axis=0))
                         for s in SIDES}
        self.sole_normal_ref = {s: CubicHermiteSpline(t, np.array(sole_nrm[s]),
                                                      np.gradient(np.array(sole_nrm[s]), t, axis=0)) for s in SIDES}
        local = self.soles.point_local
        loads = self.plan["forces"][:, :, 2]
        per = loads.shape[1] // 2                      # sole points per foot, the left foot's first
        self.support_t, self.support = t[:len(loads)], []
        for k in range(len(loads)):
            feet = {}
            for side, foot in (("left", slice(0, per)), ("right", slice(per, 2 * per))):
                on = local[foot][loads[k, foot] > pd["loaded_point_n"], :2]
                span = np.ptp(on, axis=0) if len(on) else np.zeros(2)
                feet[side] = (float(loads[k, foot].sum()), (bool(span[0] >= pd["min_support_span_m"]),
                                                            bool(span[1] >= pd["min_support_span_m"])))
            self.support.append(feet)

    def _plan_support(self, t):
        """What each foot stands on in the plan at time t (the knot before it, _plan_references)."""
        return self.support[int(np.clip(np.searchsorted(self.support_t, t) - 1, 0, len(self.support) - 1))]

    def _actual_support(self, t, measured=None):
        """What each foot stands on at plan time t: (load, (fore-aft, sideways)). The directions are
        those along which its ankle may move its centre of pressure: on a loaded foot, those its sole
        points near the floor span (FootContactEstimator); before release, only those the plan has
        too, with the plan's load. No planned support may authorize feedback for an unloaded foot
        after the first step.
        """
        planned = self._plan_support(t)
        if self._sim_steps == 0:
            return planned
        if measured is None:
            measured = self.contact_estimator.sample()
        span_min = self.config["pd"]["min_support_span_m"]
        feet = {}
        for side in SIDES:
            foot = measured[side]
            can = tuple(bool(foot.loaded and v >= span_min) for v in foot.span)
            if all(can) and not foot.has_area:  # a diagonal edge cannot support independent pitch and roll
                can = (False, False)
            if t < self._release_time():
                load = planned[side][0] if foot.loaded else 0.0
                can = tuple(a and b for a, b in zip(can, planned[side][1]))
            else:
                load = foot.load if foot.loaded else 0.0
            feet[side] = (load, can)
        return feet

    def _ready_for_balance(self, t, support, measured=None):
        """Whether whole-body finish balance should take over after measured separation: once the plan ends, or
        at least finish.after_release_s after the later of planned and measured release once both feet are flat, loaded (>= 80 N),
        with established two-dimensional support, and the horizontal CoM speed is at most
        finish.max_com_speed_m_s."""
        release = self._release_time()
        if not math.isfinite(release) or t < release:
            return False
        if t >= self.t_end:
            return True
        if self._sim_steps == 0 or t < release + self.finish["after_release_s"]:
            return False
        if support["left"][0] < 80.0 or support["right"][0] < 80.0:
            return False
        if measured is None:
            measured = self.contact_estimator.sample()
        if not all(measured[side].established and all(support[side][1]) for side in SIDES):
            return False
        P = self.soles.points_world(self.data)
        per = self.soles.per_foot
        if max(float(P[:per, 2].min()), float(P[per:, 2].min())) >= 0.008 or max(float(P[:per, 2].max()), float(P[per:, 2].max())) >= 0.015:
            return False
        mujoco.mj_subtreeVel(self.model, self.data)
        v_com = float(np.linalg.norm(self.data.subtree_linvel[self.kin.pelvis_id][:2]))
        return v_com <= self.finish["max_com_speed_m_s"]

    def _one_foot_down(self, t, support):
        """After release, while one foot carries the robot (60 N or more) and the other swings or lands
        (less than 120 N): (stance side, swing side, weight), the weight easing in over the first 0.12 s
        after release and out as the swing foot takes up to 120 N. None at other times."""
        if self._sim_steps == 0 or not (self._release_time() < t <= self.t_end):
            return None
        loads = {s: support[s][0] for s in SIDES}
        if min(loads.values()) >= 120.0 or max(loads.values()) < 60.0:
            return None
        swing = "right" if loads["left"] >= loads["right"] else "left"
        stance = "left" if swing == "right" else "right"
        alpha = float(np.clip((t - self._release_time()) / 0.12, 0.0, 1.0))
        fade = float(np.clip(1.0 - loads[swing] / 120.0, 0.0, 1.0))
        return stance, swing, alpha * fade

    def _swing_step_delta(self, t, support, nominal, q):
        """Post-release Cartesian swing-foot grounding and capture-point step adjustment: while one
        foot carries the robot and the other swings or lands (_one_foot_down), shift the landing foot's
        world xy target toward the capture-point error (staying inside the circle and clear of the
        stance foot) and hold its world sole height and levelness to the plan's so pelvis tilt never
        lifts it away from the floor. Where the plan has the foot down, it reaches 2 mm into the floor
        until it touches (the floor pushes it with more than pd.loaded_point_n); from then on, until it
        leaves the floor again, it stays where it touched, level, on the floor: no push into the floor,
        no drag along it."""
        out = np.zeros(BODY)
        if self.step_gain <= 0.0 or self._sim_steps == 0 or not (self._release_time() < t <= self.t_end):
            return out
        m, d, kin = self.model, self.data, self.kin
        for side in SIDES:                             # where each foot touched down; forgotten once it lifts
            if support[side][0] <= 0.0:
                self.spot[side] = None
            elif self.spot[side] is None:
                self.spot[side] = self.soles.center_world(d, side)[:2].copy()
        one = self._one_foot_down(t, support)
        if one is None or one[2] <= 1e-4:
            return out
        planted, swing, gain = one
        mujoco.mj_subtreeVel(m, d)
        com = d.subtree_com[kin.pelvis_id]
        vel = d.subtree_linvel[kin.pelvis_id]
        tc = math.sqrt(max(float(com[2]), 0.3) / self.statics.g)
        cap_err = (com[:2] - self.com_ref(t)) + tc * (vel[:2] - self.com_ref(t, 1))
        p_plan = self.sole_ref[swing](t).copy()
        p_des = p_plan.copy()
        p_des[:2] += np.clip(self.step_gain * cap_err, -0.22, 0.22)
        p_stance = self.soles.center_world(d, planted)[:2]
        rot_st = d.xmat[self.soles.body[planted]].reshape(3, 3)[:2, :2]
        loc = rot_st.T @ (p_des[:2] - p_stance)
        sign = -1.0 if swing == "right" else 1.0
        if abs(loc[0]) < 0.22 and sign * loc[1] < 0.16:
            loc[1] = sign * 0.16
            p_des[:2] = p_stance + rot_st @ loc
        r_lim = self.circle_r - 0.14
        rad = float(np.linalg.norm(p_des[:2]))
        if rad > r_lim:
            p_des[:2] *= r_lim / rad
        if p_plan[2] <= 0.006:                         # the plan has it down:
            if self.spot[swing] is not None:           # it touches: it stays there, on the floor
                p_des = np.r_[self.spot[swing], 0.0]
            else:                                      # it reaches for the floor
                p_des[2] = -0.002
        body = self.soles.body[swing]
        p_cur = self.soles.center_world(d, swing)
        rot_cur = d.xmat[body].reshape(3, 3)
        n_des = self.sole_normal_ref[swing](t)
        n_des = n_des / max(float(np.linalg.norm(n_des)), 1e-9)
        if p_plan[2] <= 0.02:
            n_des = np.array([0.0, 0.0, 1.0])
        e_rot = np.cross(rot_cur[:, 2], n_des)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, jr, p_cur, body)
        dofs = self.leg_dofs[swing]
        J = np.vstack([jp[:, dofs], 0.35 * jr[:2, dofs]])
        err = np.r_[p_des - p_cur, 0.35 * e_rot[:2]]
        dq = J.T @ np.linalg.solve(J @ J.T + (self.step_damping ** 2) * np.eye(5), err)
        sl = self.leg_slices[swing]
        # IK was linearized at the measured pose, not at the nominal reference.
        # Blend the resulting measured-pose target with the plan, once.
        out[sl] = self._step_ik_offset(nominal[sl], q[sl], dq, gain)
        return out

    @staticmethod
    def _step_ik_offset(nominal, actual, dq, gain):
        q_ik = actual + np.clip(dq, -0.35, 0.35)
        return gain * np.clip(q_ik - nominal, -0.35, 0.35)

    def _reset_step_reference(self):
        self._step_time = None
        self._step_offset = np.zeros(BODY)
        self._step_offset_velocity = np.zeros(BODY)

    def _swing_reference(self, t, support, nominal, velocity, q):
        """Track a bounded IK offset with a time-based filter, including its sampled
        derivative in the velocity reference. Decay the offset on touchdown or when
        the swing task deactivates; do not jump back to the uncorrected plan."""
        lo, hi = self.q_lo + 0.02, self.q_hi - 0.02
        base = np.clip(nominal, lo, hi)
        base_speed = np.where((nominal < lo) | (nominal > hi), 0.0, velocity)
        desired = self._swing_step_delta(t, support, base, q)
        if self._step_time is None or t < self._step_time:
            self._reset_step_reference()
            self._step_time = t
        dt = t - self._step_time
        if dt > 0.0:
            old = self._step_offset.copy()
            blend = -math.expm1(-dt / self.step_filter_s)
            change = np.clip(blend * (desired - old), -self.step_rate * dt, self.step_rate * dt)
            # Project the actual applied offset, not an invisible windup state.
            self._step_offset = np.clip(base + old + change, lo, hi) - base
            self._step_offset_velocity = (self._step_offset - old) / dt
            self._step_time = t
        target = np.clip(base + self._step_offset, lo, hi)
        speed = base_speed + self._step_offset_velocity
        # While saturated the projected position is stationary at the margin, not
        # continuing along the unconstrained spline. Projection can override the
        # offset rate cap when the moving nominal reference hits a limit.
        speed = np.where((target <= lo) | (target >= hi), 0.0, speed)
        return target, speed

    def _balance_torques(self, t, support):
        """CoM feedback through the ankles (ankle_feedback, as the stance controller holds a stance),
        plus post-release trunk rate damping through the hips when both feet share support."""
        kin, d, m = self.kin, self.data, self.model
        mujoco.mj_subtreeVel(m, d)
        com, vel = d.subtree_com[kin.pelvis_id][:2], d.subtree_linvel[kin.pelvis_id][:2]
        total = support["left"][0] + support["right"][0] + 1e-9
        shares = {side: support[side][0] / total for side in support}
        out = ankle_feedback(d, self.soles, com - self.com_ref(t), vel - self.com_ref(t, 1), shares,
                             self.ctrl.control_settings["balance"], np.zeros(BODY),
                             {side: support[side][1] for side in support})
        if (self.hip_balance > 0.0 and self._sim_steps > 0 and t >= self._release_time()
                and support["left"][0] >= 40.0 and support["right"][0] >= 40.0):
            omega_body = d.qvel[3:6]               # body-frame angular velocity [wx (roll), wy (pitch), wz (yaw)]
            kd_h = 0.25 * self.hip_balance
            for i, side in enumerate(SIDES):
                out[self.hip_pitch[i]] += shares[side] * kd_h * omega_body[1]
                out[self.hip_roll[i]] += shares[side] * kd_h * omega_body[0]
        return out

    @staticmethod
    def _yaw_rate(quat, omega):
        """How fast a body turns about the vertical: the world z of its angular velocity (omega in
        the body frame, as MuJoCo's free joint has it)."""
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=float))
        return float(rot.reshape(3, 3)[2] @ omega)

    def _heading_torques(self, t, support):
        """Heading feedback (pd.heading_feedback): the joints follow the plan, but the pelvis's
        heading comes from the floor, so joint feedback cannot see the body turn less than planned.
        The hip yaw of each foot the plan stands on an area of its sole (support both ways),
        which holds against the floor, turns the pelvis back toward the planned heading, with
        heading_feedback times that joint's own PD gains."""
        d = self.data
        yaw = quat_to_euler(d.qpos[3:7])[0]
        rate = self._yaw_rate(d.qpos[3:7], d.qvel[3:6])
        err = (float(self.yaw_ref(t)) - yaw + math.pi) % (2 * math.pi) - math.pi
        err_v = float(self.yaw_ref(t, 1)) - rate
        out = np.zeros(BODY)
        for side, j in (("left", self.hip_yaw[0]), ("right", self.hip_yaw[1])):
            if all(support[side][1]):
                out[j] -= self.heading * (self.kp[j] * err + self.kd[j] * err_v)
        return out

    def _tilt_torques(self, t, stance, weight):
        """Pelvis tilt feedback (pd.pelvis_tilt_gains [kp, kd]) while one foot carries the robot after
        release (_one_foot_down: its stance side and weight). Joint feedback holds the hip angles, not
        the pelvis's tilt in the world, which follows the stance foot and ankle. The stance hip's pitch
        and roll put on the pelvis the horizontal torque -weight (kp e + kd de) that turns it back
        toward the plan's tilt: e the rotation from the plan's pelvis up axis to the actual one, de its
        angular velocity relative to the plan's (a hip torque tau turns the pelvis, the joint's parent
        side, by -tau times the joint axis). Yaw is the heading feedback's."""
        out = np.zeros(BODY)
        kp, kd = self.tilt_gains
        if weight <= 0.0 or (kp == 0.0 and kd == 0.0):
            return out
        d, kin = self.data, self.kin
        rot = d.xmat[kin.pelvis_id].reshape(3, 3)
        up = self.up_ref(t)
        err = np.cross(up / np.linalg.norm(up), rot[:, 2])
        err_v = rot @ d.qvel[3:6] - self.spin_ref(t)
        want = -weight * (kp * err[:2] + kd * err_v[:2])
        i = SIDES.index(stance)
        joints = [self.hip_pitch[i], self.hip_roll[i]]
        axes = np.array([d.xaxis[int(kin.act_joint_ids[j])][:2] for j in joints]).T
        out[joints] = np.linalg.lstsq(-axes, want, rcond=None)[0]
        return out

    def _sole_limit(self, tau, measured=None):
        """pd.sole_margin_m: each loaded foot (FootContactEstimator) gets at most the ankle torques its
        sole can carry with sole_margin_m to spare. On a foot at rest on the floor (its own mass and
        motion small) the floor's measured force F at the centre of pressure p and the ankle's pitch
        and roll torques balance about each ankle axis j: tau_j = -(p - o_j) . (F x a_j), o_j and a_j the
        joint's anchor and axis, p on the sole. Torques that call for p beyond the sole's outline cannot
        be carried: they tip the foot onto its edge, where it rolls (and the CoM feedback pushes harder).
        Such a p moves toward the sole's centre until it is sole_margin_m inside the outline, and the
        ankle gets the torques of that p. The outline, not where MuJoCo's contacts happen to be: a foot
        on an edge may still turn back flat. Changes tau (the actuators' torques) in place."""
        if measured is None:
            measured = self.contact_estimator.sample()
        d, kin = self.data, self.kin
        for side in SIDES:
            if not measured[side].loaded:
                continue
            F = measured[side].force
            body = self.soles.body[side]
            rot = d.xmat[body].reshape(3, 3)
            under = d.xpos[body] + self.soles.center[side][2] * rot[:, 2]   # the sole plane below the ankle
            joints = ANKLES[side]
            arms = [np.cross(F, d.xaxis[int(kin.act_joint_ids[j])]) for j in joints]
            off = np.array([(under - d.xanchor[int(kin.act_joint_ids[j])]) @ arm for j, arm in zip(joints, arms)])
            lever = np.array([[rot[:, 0] @ arm, rot[:, 1] @ arm] for arm in arms])   # tau = -(lever @ p + off)
            p = np.linalg.solve(lever, -tau[list(joints)] - off)                    # in the foot frame
            inside = self._inside_sole(side, p)
            if inside is not None:
                tau[list(joints)] = -(lever @ inside + off)
        return tau

    def _inside_sole(self, side, p):
        """None if the foot-frame point p is at least pd.sole_margin_m inside the side's sole outline;
        else where the line from the sole's centre to p enters that margin."""
        normal, offset = self.sole_edges[side]
        limit = offset - self.sole_margin
        if (normal @ p <= limit).all():
            return None
        return toward(self.soles.center[side][:2], p, normal, limit)

    def _start_state(self):
        """The plan's first pose, soles on the floor, the shot at its cradle spot in the hand."""
        m, d, kin = self.model, self.data, self.kin
        d.qpos[:] = self.plan["qpos"][0]
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        d.qpos[2] -= self.soles.lowest(m, d)
        mujoco.mj_kinematics(m, d)
        w = kin.right_wrist_body_id
        a = kin.shot_qpos_adr
        d.qpos[a:a + 3] = d.xpos[w] + d.xmat[w].reshape(3, 3) @ self.center
        d.qpos[a + 3:a + 7] = d.xquat[w]
        d.time = 0.0
        mujoco.mj_forward(m, d)
        self.ctrl.contact_info = self.ctrl.shot_contact.summary()
        self.ctrl.shot_contact.check(self.ctrl.contact_info)
        self.ctrl.released = self.ctrl.release_requested = False
        self.ctrl.release_state = None
        self.ctrl.release_command_time_s = None
        self.ctrl.release_reason = None
        self.ctrl.physics_error = None
        self._sim_steps = 0
        self.contact_estimator.reset()
        self.spot = {side: None for side in SIDES}
        self._reset_step_reference()

    def plan_time(self):
        return float(self.data.time) - self.hold_s

    def torques(self):
        """Feedforward + joint feedback for the body (whole-body balance once the finish takes
        over); the right fingers hold the shot (with the plan's push), then open."""
        t = self.plan_time()
        measured = self.contact_estimator.sample()
        if self.finish_report is None:
            support = self._actual_support(min(t, self.t_end), measured) if t >= 0.0 else self._plan_support(0.0)
            if self._ready_for_balance(t, support, measured):
                self._begin_balance(t)
        q, dq = self.kin.get_actuated_q_dq()
        target, speed = self.fingers_held.copy(), np.zeros(self.model.nu)
        if self.finish_report is None:
            if t < 0.0:                               # the start stance's own torques (with its walls)
                target[:BODY], ff = self.ref(0.0), self.plan.get("hold_tau", self.tau[0])
            elif t >= self.t_end:                      # no measured release yet: do not extrapolate the spline
                target[:BODY], ff = self.ref(self.t_end), self.plan.get("settle_tau", self.tau[-1])
            else:
                target[:BODY], speed[:BODY] = self._swing_reference(
                    t, support, self.ref(t), self.ref(t, 1), q[:BODY])
                ff = np.array([np.interp(t, self.tau_t, self.tau[:, j]) for j in range(BODY)])
        finger_pose, finger_speed, grip_weight = self._finger_reference(t)
        target[BODY:], speed[BODY:] = finger_pose[BODY:], finger_speed[BODY:]
        tau = self.kp * (target - q) + self.kd * (speed - dq)
        if grip_weight > 0.0:
            tau += grip_weight * self._grip_torques(t)
        if self.finish_report is not None:
            topology = tuple(len(measured[side].points) for side in SIDES)
            if self._held is None or topology != self._held_contacts or self._steps % self.control_every == 0:
                self._held = self.finisher.torques(t, measured)
                self._held_contacts = topology
            self._steps += 1
            tau[:BODY] = self._held
            return tau
        tau[:BODY] += ff
        if 0.0 <= t <= self.t_end:
            if self.balance:
                tau[:BODY] += self._balance_torques(t, support)
            if self.heading:
                tau[:BODY] += self._heading_torques(t, support)
            one = self._one_foot_down(t, support)
            if one is not None:
                tau[:BODY] += self._tilt_torques(t, one[0], one[2])
            if self.sole_margin is not None and t > self._release_time() and self._sim_steps > 0:
                self._sole_limit(tau, measured)
        return tau

    def run(self, after_s=None, until_landing=True, max_s=None):
        """Simulate; record frames; return the measurements (after_s, max_s default to the config's)."""
        m, d, kin = self.model, self.data, self.kin
        cfg, judging = self.config, self.config["judging"]
        after_s = cfg["after_s"] if after_s is None else after_s
        max_s = cfg["max_s"] if max_s is None else max_s
        frames, times, shot_path, tracking, feet_r, pelvis_z = [], [], [], [], [], []
        samples = []                                  # per frame: time, CoM speed, bodies on the floor but the feet
        landing, error, touched_at = None, None, None
        self_hit = {"carry": (0.0, None, None), "after_release": (0.0, None, None)}   # (force, bodies, time)
        self.landing = self.landing_time = None
        stop = self.hold_s + self.t_end + after_s
        step = 0
        while d.time < max_s:
            try:
                self.ctrl.apply_torques(self.torques())
            except Exception as exc:                 # a rejected contact step: report, stop
                error = f"{type(exc).__name__}: {exc}"
                break
            step += 1
            self._sim_steps = step
            force, bodies = self._self_contact()     # the shot in the hand (carry) or gone (after release)
            phase = "after_release" if self.ctrl.released else "carry"
            if force > self_hit[phase][0]:
                self_hit[phase] = (force, bodies, float(d.time))
            if touched_at is None and self.ctrl.post_release_robot_contact:
                touched_at = float(d.time)            # the released shot touched the robot again
            t = self.plan_time()
            shot = d.qpos[kin.shot_qpos_adr:kin.shot_qpos_adr + 3].copy()
            if step % cfg["recording"]["every_steps"] == 0:
                frames.append(d.qpos.copy())
                times.append(float(d.time))
                shot_path.append(shot)
                pelvis_z.append(float(d.qpos[2]))
                feet_r.append(max(self._foot_reach(g) for g in (kin.left_foot_geom_id, kin.right_foot_geom_id)))
                samples.append((float(d.time), self._com_speed(), self._floor_touches()))
                if 0.0 <= t <= self.t_end:
                    q, _ = kin.get_actuated_q_dq()
                    tracking.append(np.abs(q[:BODY] - self.ref(t)))
            if self.ctrl.released and landing is None and self._landing(shot):
                landing, self.landing_time = shot[:2].copy(), float(d.time)
            if d.time >= stop and (not until_landing or not self.ctrl.released or (
                    landing is not None and np.linalg.norm(kin.get_shot_state()[1]) < judging["shot_rest_speed_m_s"])):
                break
        self.landing = landing
        rel = self.ctrl.release_state
        out = {"error": error, "release_reason": self.ctrl.release_reason, "motor_strength": self.motor_strength,
               "contact_model": CONTACT_MODEL,
               "release_control": {"finger_open_s": self.finger_open_s, "open_lead_s": self.open_lead_s,
                                   "grip_fade_s": self.grip_fade_s,
                                   "command_time_after_start_s": (None if self.ctrl.release_command_time_s is None
                                       else self.ctrl.release_command_time_s - self.hold_s)}}
        if rel is not None:
            vel = np.asarray(rel.vel_m_s)
            out["release"] = {
                "time_after_start_s": round(rel.time_s - self.hold_s, 4),
                "planned_time_s": round(self.t_release, 4),
                "pos_m": np.round(rel.pos_m, 3).tolist(), "vel_m_s": np.round(vel, 3).tolist(),
                "speed_m_s": round(float(np.linalg.norm(vel)), 3),
                "elevation_deg": round(elevation_deg(vel), 1),
                "azimuth_deg": round(azimuth_deg(vel), 1)}
            land = (landing if landing is not None
                    else ballistic_flight(rel.pos_m, vel, self.statics.g, self.shot_radius)[1])
            out["landing"] = {"measured": landing is not None, "xy_m": np.round(land, 3).tolist(),
                              "sector_angle_deg": round(azimuth_deg(land), 2),
                              "distance_past_rim_m": round(float(np.linalg.norm(land) - self.circle_r), 3)}
            if landing is not None:                   # where the shot rolled on to by the end of the run
                end = d.qpos[kin.shot_qpos_adr:kin.shot_qpos_adr + 2]
                out["landing"].update(time_after_start_s=round(self.landing_time - self.hold_s, 4),
                                      rolled_to_xy_m=np.round(end, 3).tolist(),
                                      rolled_m=round(float(np.linalg.norm(end - landing)), 3))
        out["shot_touched_robot_after_release"] = touched_at is not None
        out["shot_touched_robot_time_after_start_s"] = None if touched_at is None else round(touched_at - self.hold_s, 4)
        out["self_contact"] = {phase: {"peak_n": round(force, 1),        # the hardest the robot pressed on itself
                                       "bodies": None if bodies is None else [m.body(b).name for b in bodies],
                                       "time_after_start_s": None if at is None else round(at - self.hold_s, 4)}
                               for phase, (force, bodies, at) in self_hit.items()}
        if tracking:
            err = np.array(tracking)
            names = [m.joint(int(j)).name for j in kin.act_joint_ids[:BODY]]
            worst = np.argsort(-err.max(axis=0))[:5]
            out["tracking_error_rad"] = {names[j]: round(float(err[:, j].max()), 3) for j in worst}
        if self.finish_report is not None:
            out["finish"] = self.finish_report
        out["lowest_pelvis_m"] = round(min(pelvis_z), 3) if pelvis_z else None
        out["fell"] = bool(pelvis_z) and min(pelvis_z) < judging["fallen_pelvis_height_m"]
        top, touched, still = still_at_end(samples, float(d.time), judging["still_window_s"],
                                           judging["still_com_speed_m_s"])
        out["end"] = {"window_s": judging["still_window_s"],
                      "max_com_speed_m_s": None if top is None else round(top, 4),
                      "floor_touched_by": [m.body(b).name for b in touched], "still": still}
        out["stood"] = error is None and not out["fell"] and still
        out["feet_max_radius_m"] = round(max(feet_r), 3) if feet_r else None
        out["feet_inside_circle"] = bool(feet_r) and max(feet_r) <= self.circle_r
        self.frames, self.times, self.shot_path = np.array(frames), np.array(times), np.array(shot_path)
        return out

    def _landing(self, shot):
        """Whether the released shot has landed: its centre is within judging.landing_height_m of
        resting on the floor."""
        return shot[2] <= self.ctrl.shot_contact.radius_m + self.config["judging"]["landing_height_m"]

    def _com_speed(self):
        """How fast the robot's centre of mass (the shot not counted) moves now, in m/s."""
        mujoco.mj_subtreeVel(self.model, self.data)
        return float(np.linalg.norm(self.data.subtree_linvel[self.kin.pelvis_id]))

    def _floor_touches(self):
        """The ids of the robot's bodies other than its feet that touch the floor now."""
        m, d = self.model, self.data
        robot, feet = self.ctrl.shot_contact.robot_geom_set, set(self.foot_geoms.values())
        out = set()
        for i in range(d.ncon):
            g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
            other = g2 if g1 == self.floor_geom else g1 if g2 == self.floor_geom else None
            if other in robot and other not in feet:
                out.add(int(m.geom_bodyid[other]))
        return out

    def _self_contact(self):
        """How hard the robot presses on itself now: the largest normal force (N), summed over the
        contacts between two of its bodies (the pairs of self_collision_pairs: one hand's fingers
        among themselves aside), and those two bodies' ids; (0.0, None) when none touches another."""
        m, d = self.model, self.data
        geoms = d.contact.geom
        totals = {}
        for i in np.flatnonzero(self.self_pair[geoms[:, 0], geoms[:, 1]]):
            mujoco.mj_contactForce(m, d, int(i), self._force)
            pair = tuple(sorted(int(m.geom_bodyid[g]) for g in geoms[i]))
            totals[pair] = totals.get(pair, 0.0) + float(self._force[0])
        if not totals:
            return 0.0, None
        pair = max(totals, key=totals.get)
        return totals[pair], pair

    def _foot_reach(self, geom):
        world = world_vertices(self.model, self.data, geom)
        low = world[world[:, 2] < self.config["judging"]["foot_floor_height_m"]]
        return float(np.linalg.norm(low[:, :2], axis=1).max()) if len(low) else 0.0


# ------------------------------------------------------------------------------ pictures
def save_pictures(follower, out_dir, label="MuJoCo physics"):
    """filmstrip.png: still frames with times, the last one from pictures.landing_camera, which takes
    in the landing mark (the whole rollout is save_video's throw.mp4)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    pics = follower.config["pictures"]
    times, frames = follower.times - follower.hold_s, follower.frames
    t_rel = follower.t_release
    landing = None if follower.landing is None else (follower.landing, follower.landing_time)
    mark = lambda sel: _marking(follower.model, landing, follower.times[sel])
    picks = [0.0, 0.33 * t_rel, 0.66 * t_rel, 0.85 * t_rel, t_rel, t_rel + 0.08, follower.t_end, times[-1]]
    idx = [int(np.argmin(np.abs(times - p))) for p in picks]
    size = tuple(pics["still_size"])
    images = (render_frames(follower.model, frames[idx[:-1]], size, **pics["camera"], before=mark(idx[:-1]))
              + render_frames(follower.model, frames[idx[-1:]], size, **pics["landing_camera"], before=mark(idx[-1:])))
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.4), dpi=110)
    for k, (ax, i, img) in enumerate(zip(axes.flat, idx, images)):
        ax.imshow(img)
        ax.set_title(f"t = {times[i]:+.3f} s" + ("  (release)" if abs(times[i] - t_rel) < 0.003 else "")
                     + ("  (wide: the landing mark)" if k == len(idx) - 1 else ""), fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{label}: start (t=0) to after release; the sector is to the right (+x)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "filmstrip.png")
    plt.close(fig)


VIDEO_TRAIL_RGBA = np.array([1.0, 0.85, 0.3, 0.9], np.float32)    # the shot's flight in throw.mp4


def film(model, times, frames, out, video, words, t_rel=math.inf, t_land=math.nan, landing_xy=None):
    """Film recorded qpos frames (at times) into the mp4 out, simulating nothing, with playback.video's
    camera, size, fps and speed: the shot's flight from t_rel to t_land drawn as a line, the landing
    mark at landing_xy from t_land on, and words(t) -> (title, status, outcome or None) written on the
    frames. Needs ffmpeg on the PATH. Returns out."""
    import shutil
    import subprocess
    from PIL import Image, ImageDraw, ImageFont
    from .utils import camera
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("no ffmpeg on the PATH")
    out = Path(out)
    part = out.with_name(out.name + ".part")
    (w, h), fps = video["size"], video["fps"]
    model.vis.global_.offwidth = max(w, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(h, model.vis.global_.offheight)
    shot = int(model.jnt_qposadr[model.joint("shot_free_joint").id])
    every = max(1, int(round(0.01 / (times[1] - times[0])))) if len(times) > 1 else 1    # the flight every 10 ms
    flying = (times >= t_rel) & (times <= (t_land if np.isfinite(t_land) else times[-1]))
    path_t = times[flying][::every]
    path = np.ascontiguousarray(frames[flying][::every, shot:shot + 3])
    big, small = ImageFont.load_default(size=max(12, h // 24)), ImageFont.load_default(size=max(10, h // 34))
    ink = dict(fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    step = video["speed"] / fps
    clock = np.append(np.arange(times[0], times[-1], step), times[-1])   # it ends on the last recorded state
    idx = np.minimum(np.searchsorted(times, clock), len(times) - 1)
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(part)]
    data, cam = mujoco.MjData(model), camera(**video["camera"])
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc, mujoco.Renderer(model, height=h, width=w) as renderer:
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0    # the floor's faint mirror: a third
            for t, k in zip(clock, idx):                                     # of the rendering time
                show_landing_mark(model, landing_xy if t >= t_land else None)
                data.qpos[:] = frames[k]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                scene, trail = renderer.scene, path[path_t <= t]
                for p0, p1 in zip(trail[:-1], trail[1:]):
                    if scene.ngeom >= scene.maxgeom:
                        break
                    g = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                        VIDEO_TRAIL_RGBA)
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.008, p0, p1)
                    scene.ngeom += 1
                img = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(img)
                title, status, outcome = words(t)
                draw.text((14, 10), title, font=small, **ink)
                draw.text((14, 18 + h // 34), status, font=big, **ink)
                if outcome:
                    draw.text((14, h - 20 - h // 24), outcome, font=big, **ink)
                enc.stdin.write(img.tobytes())
            enc.stdin.close()
            enc.wait()
        if enc.returncode:
            raise RuntimeError(f"ffmpeg exited with {enc.returncode}")
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)
        show_landing_mark(model, None)
    return out


def save_video(run_dir, config=None):
    """throw.mp4 of a played run, filmed from its rollout.npz (nothing is simulated again) by
    playback.video's camera, side on: the circle at the left, the sector to the right. On the frames:
    the task, the motors and the run, the time since the throw's start with its phase, and the outcome.
    Returns the file."""
    run_dir = Path(run_dir)
    plan_config = load_run(run_dir)[0]
    video = (config or playback_settings(plan_config, run_dir / "config.yaml"))["video"]
    roll = np.load(run_dir / "rollout.npz")
    m = json.loads((run_dir / "metrics.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    times, hold = roll["times"], float(roll["hold_s"])
    t_land = float(roll["landing_time"])                          # nan: the shot never landed
    release = m.get("release") or {}
    t_rel = hold + release["time_after_start_s"] if release.get("time_after_start_s") is not None else math.inf
    t_turn = hold + summary["timing"]["turn"]["duration_s"] if "timing" in summary else -math.inf
    objective = plan_config.get("objective", {})
    task = (f"target {objective['target_distance_m']:g} m" if objective.get("kind") == "target_distance"
            else "max distance")
    name = f"{run_dir.parent.parent.name} {run_dir.name}" if run_dir.parent.name == "candidates" else run_dir.name
    title = f"{task}, motors at {100 * motor_strength(plan_config):.0f} %  |  {name}"
    planned = (summary.get("landing") or {}).get("distance_past_rim_m")
    landed = (m.get("landing") or {}).get("distance_past_rim_m")
    grip = m.get("release_reason") == "grip_loss"
    result = ("grip loss: " if grip else "") + (
        "the shot did not land" if not np.isfinite(t_land) or landed is None
        else f"{landed:.2f} m past the rim" + ("" if planned is None else f" (plan {planned:.2f} m)"))
    end = ("the robot fell" if m.get("fell") else "the robot stood" if m.get("stood")
           else "the robot was not still at the end")

    def words(t):
        phase = ("start stance" if t < hold else "turn" if t < t_turn else "strike" if t < t_rel
                 else "landed" if t >= t_land else "grip loss: the shot slipped" if grip else "the shot in flight")
        last = t >= times[-1] - 1.0                               # the last second: how it ended
        return (title, f"t = {t - hold:+.2f} s   {phase}",
                f"{result}  |  {end}" if last else result if t >= t_land else None)

    return film(load_scene(plan_config), times, roll["qpos"], run_dir / "throw.mp4", video, words,
                t_rel, t_land, roll["landing_xy"])


def render_plan(run_dir, out_name="plan_filmstrip.png", config=None):
    """The optimized plan itself (poses set directly, shot in the hand then on its ballistic path)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run_dir = Path(run_dir)
    plan = np.load(run_dir / "plan.npz")
    plan_config, cradle = load_run(run_dir)
    pics = (config or playback_settings(plan_config, run_dir / "config.yaml"))["pictures"]
    model = load_scene(plan_config)
    data = mujoco.MjData(model)
    kin_shot = model.jnt_qposadr[model.joint("shot_free_joint").id]
    wrist = model.body("right_wrist_yaw_link").id
    center = np.array(cradle["center_in_wrist_m"])
    t, qpos, r = plan["t"], plan["qpos"].copy(), int(plan["release_knot"])
    shot = []
    for k, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        shot.append(data.xpos[wrist] + data.xmat[wrist].reshape(3, 3) @ center)
    shot = np.array(shot)
    h = float(t[r] - t[r - 1])
    vel = (shot[r] - shot[r - 1]) / h + 0.5 * h * model.opt.gravity   # matches ThrowProblem.release()
    for k in range(r + 1, len(t)):
        tau = t[k] - t[r]
        shot[k] = shot[r] + vel * tau + 0.5 * model.opt.gravity * tau ** 2
    for k in range(len(t)):
        qpos[k, kin_shot:kin_shot + 3] = shot[k]
    idx = np.linspace(0, len(t) - 1, 8).round().astype(int)
    images = render_frames(model, qpos[idx], tuple(pics["still_size"]), **pics["camera"])
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.4), dpi=110)
    for ax, i, img in zip(axes.flat, idx, images):
        ax.imshow(img)
        ax.set_title(f"knot {i}, t = {t[i]:.3f} s" + ("  (release)" if i == r else ""), fontsize=10)
        ax.axis("off")
    fig.suptitle("Optimized plan (poses as planned, no physics)", fontsize=12)
    fig.tight_layout()
    fig.savefig(run_dir / out_name)
    plt.close(fig)


# ------------------------------------------------------------------------------ entry points
def play(run_dir, config=None, pictures=True):
    """Physics rollout of RUN_DIR's plan: metrics.json and rollout.npz, throw.mp4 (playback.video), with
    pictures also the filmstrips, and the playback settings used written into the run's config.yaml
    (config: those settings; default: the ones already there)."""
    follower = PlanFollower(run_dir, config)
    config = follower.config
    metrics = follower.run()
    summary_path = Path(run_dir) / "summary.json"
    if summary_path.exists():
        planned = json.loads(summary_path.read_text())
        metrics["planned"] = {"release": planned.get("release"), "landing": planned.get("landing")}
    (Path(run_dir) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    landed = follower.landing is not None
    np.savez(Path(run_dir) / "rollout.npz", times=follower.times, qpos=follower.frames, shot=follower.shot_path,
             hold_s=follower.hold_s, landing_xy=follower.landing if landed else np.full(2, np.nan),
             landing_time=follower.landing_time if landed else np.nan)
    dump_yaml(dict(follower.plan_config, playback=config), Path(run_dir) / "config.yaml")
    (Path(run_dir) / "throw.mp4").unlink(missing_ok=True)      # an earlier replay's
    if config["video"]:
        try:
            save_video(run_dir, config)
        except Exception as exc:     # a convenience: the replay and its numbers stand without it
            print(f"no throw.mp4 ({type(exc).__name__}: {exc})", flush=True)
    if pictures:
        save_pictures(follower, run_dir)
        render_plan(run_dir, config=config)
    print(json.dumps(metrics, indent=2))
    return metrics


def view(run_dir, config=None):
    """Replay the saved physics rollout (made by --play, or now) in MuJoCo's viewer, looping."""
    run_dir = Path(run_dir)
    config = config or playback_settings(load_run(run_dir)[0], run_dir / "config.yaml")
    if not (run_dir / "rollout.npz").exists():
        play(run_dir, config, pictures=False)
    roll = np.load(run_dir / "rollout.npz")
    landing = None                                # a rollout made before the landing mark has none
    if "landing_time" in roll.files and np.isfinite(roll["landing_time"]):
        landing = (roll["landing_xy"], float(roll["landing_time"]))
    replay(load_scene(load_run(run_dir)[0]), roll["qpos"], roll["times"], config["viewer"], landing)


def replay(model, frames, times, viewer_config, landing=None):
    """Loop frames (qpos at times) in MuJoCo's viewer with viewer_config's speed and camera; the
    landing mark shows from landing = (xy, time) on. Also src/traj_gen.py's --view."""
    import time
    import mujoco.viewer
    speed, camera = viewer_config["speed"], viewer_config["camera"]
    data = mujoco.MjData(model)
    mark = _marking(model, landing, times)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = camera["lookat"]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = (
                camera["distance"], camera["azimuth"], camera["elevation"])
        while viewer.is_running():
            start = time.perf_counter()
            for i in range(len(frames)):
                if not viewer.is_running():
                    break
                data.qpos[:] = frames[i]
                mark(i)
                mujoco.mj_forward(model, data)
                viewer.sync()
                if i + 1 < len(frames):
                    wait = (times[i + 1] - times[0]) / speed - (time.perf_counter() - start)
                    if wait > 0:
                        time.sleep(wait)
            time.sleep(1.0)


# ------------------------------------------------------------------------- a knot as a pose file
class PlanMoments:
    """The knots of a solved run, as the pose-file schema sees them."""

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.plan = np.load(self.run_dir / "plan.npz")
        self.config, _ = load_run(self.run_dir)
        self.model = load_scene(self.config)
        self.data = mujoco.MjData(self.model)
        self.kin = H1Kinematics(self.model, self.data)
        self.soles = Soles(self.model, self.kin, self.config["feet"]["points"])
        self.t = self.plan["t"]
        self.release_knot = int(self.plan["release_knot"])

    def at(self, k):
        """Knot k: time, each foot's ankle point, heading, tilt, sole height and planned load."""
        self.data.qpos[:] = self.plan["qpos"][k]
        mujoco.mj_kinematics(self.model, self.data)
        forces = self.plan["forces"][min(k, len(self.plan["forces"]) - 1)]
        pts = self.soles.points_world(self.data)
        out = {"knot": k, "t": float(self.t[k]),
               "pelvis_yaw_deg": math.degrees(heading(self.data.xmat[self.kin.pelvis_id].reshape(3, 3)))}
        for side, sl in zip(SIDES, self.soles.feet()):
            body = self.soles.body[side]
            rot = self.data.xmat[body].reshape(3, 3)
            out[side] = {
                "ankle_xy": self.data.xpos[body][:2].copy(),
                "heading_deg": math.degrees(heading(rot)),
                "tilt_deg": math.degrees(math.acos(min(1.0, rot[2, 2]))),
                "lowest_mm": 1000 * float(pts[sl, 2].min()), "highest_mm": 1000 * float(pts[sl, 2].max()),
                "load_n": float(forces[sl, 2].sum()),
            }
        total = out["left"]["load_n"] + out["right"]["load_n"]
        out["left_share"] = out["left"]["load_n"] / total if total > 1e-9 else 0.5
        return out

    def table(self):
        lines = [f"{self.run_dir}: knots 0..{len(self.t) - 1}, release at knot {self.release_knot}",
                 "knot     t   pelvis |  left ankle xy   head  tilt  sole z (mm)   load |"
                 "  right ankle xy   head  tilt  sole z (mm)   load | left share"]
        for k in range(len(self.t)):
            m = self.at(k)
            row = f"{k:4d} {m['t']:5.3f} {m['pelvis_yaw_deg']:7.1f} |"
            for side in ("left", "right"):
                f = m[side]
                row += (f" ({f['ankle_xy'][0]:+.3f},{f['ankle_xy'][1]:+.3f}) {f['heading_deg']:6.1f} {f['tilt_deg']:5.1f}"
                        f" {f['lowest_mm']:5.0f}..{f['highest_mm']:<5.0f} {f['load_n']:6.0f} |")
            lines.append(row + f" {m['left_share']:5.2f}" + ("   <- release" if k == self.release_knot else ""))
        return "\n".join(lines)

    def pose_file(self, k, plant="right", balance=True, extends=None):
        """The keyframe config dict of knot k, planted on one foot (see the module docstring)."""
        m = self.at(k)
        foot = m[plant]
        names = [self.model.joint(int(j)).name for j in self.kin.act_joint_ids]
        qpos = self.plan["qpos"][k]
        posture = {name: round(float(qpos[self.model.jnt_qposadr[self.model.joint(name).id]]), 4) for name in names}
        config = {
            "extends": extends or "../base.json",
            "description": (f"Knot {k} (t = {m['t']:.3f} s) of the solved throw in {self.run_dir}, planted on the "
                            f"{plant} foot; written by python -m src.traj_opt --export."),
            "start_pose": {
                "planted_foot": plant,
                "planted_foot_xy_m": [round(float(v), 4) for v in foot["ankle_xy"]],
                "planted_foot_heading_deg": round(foot["heading_deg"], 2),
                "other_foot": "free",
                "holding_shot": bool(k < self.release_knot),
            },
            "balance_solve": {"on": bool(balance), "left_foot_weight": round(m["left_share"], 3)},
            "waypoints": [{"name": f"plan_knot_{k}", "hold_duration_s": 1.0, "posture": posture}],
        }
        return config, m


def export_pose(run_dir, knot, out, plant="right", balance=True, overwrite=False):
    """Write knot `knot` of RUN_DIR's plan as the pose file `out`, planted on `plant`."""
    out = Path(out)
    if out.exists() and not overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    extends = os.path.relpath(CONFIG_DIR / "base.json", out.resolve().parent)
    config, m = PlanMoments(run_dir).pose_file(knot, plant, balance, extends)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(config, indent=2) + "\n")
    foot = m[plant]
    print(f"Wrote {out}: knot {knot} at t = {m['t']:.3f} s, {plant} foot planted at "
          f"({foot['ankle_xy'][0]:+.3f}, {foot['ankle_xy'][1]:+.3f}) heading {foot['heading_deg']:.1f} deg, "
          f"holding_shot {config['start_pose']['holding_shot']}, balance_solve "
          f"{'on' if config['balance_solve']['on'] else 'off'} at {config['balance_solve']['left_foot_weight']:.2f} left")
    if foot["tilt_deg"] > 1.0 or foot["lowest_mm"] > 3.0:
        print(f"  note: in the plan this foot is not flat on the floor (tilt {foot['tilt_deg']:.1f} deg, sole "
              f"{foot['lowest_mm']:.0f}..{foot['highest_mm']:.0f} mm); the file puts it flat, so the body turns with it")
