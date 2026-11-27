"""
playback.py
-----------
Everything done with a solved throw (a RUN_DIR of src/traj_opt.py): run it in full MuJoCo physics
and look at it, list its knots, and write one knot as a keyframe pose file.

The robot starts in the plan's start stance with the free shot settled in its hand, holds still
for a moment, then follows the plan: the planned joint torques as feedforward plus feedback toward
the planned angles and speeds, the robot's planned centre of mass (through the ankles) and the
planned pelvis heading (through the hips), each foot only along the directions its planned load
lets it push (an ankle on the front edge of its sole cannot move the centre of pressure fore and
aft, it would only tip the foot). The right fingers and thumb push the shot as the plan has them
push it (its cradle forces, through their motors) and open at the planned release; the shot leaves
the hand by itself. Nothing holds or launches the shot; the simulator decides. At the end of the
plan whole-body balance takes over: the end stance is solved again for where the feet actually are
and the robot eases into it and stands. Where the shot first lands is its mark: the throw is
measured from it, and the pictures and the viewer show it (a red disk on the floor) from then on,
while the shot hops and rolls on over the landing ground (the scene's shot-floor contact) until it
stops. The run goes on until after_s after the plan ends and the shot has stopped.

Every number (timing, gains, the tracker, the finish, what counts as landed or fallen, pictures) is
in the playback section of the run's config.yaml (from configs/throw/optimization.yaml or the
variant it was solved with), and each play writes the settings it used back there; the plan's own
model (scene, start keyframe, sole points, the hand's cradle) comes from the rest of that file and
cradle.json.

    python -m src.traj_opt --play RUN_DIR       # rollout -> metrics.json, filmstrip.png, throw.gif
    mjpython -m src.traj_opt --view RUN_DIR     # watch the rollout (loops)
    ... --config FILE                           # with FILE's playback section instead
    ... --bucky                                 # the Bucky Badger logo on the chest (src/looks.py;
                                                # pictures and viewer only, never the physics)

A knot of the plan becomes a keyframe pose file in the pose-file schema (configs/README.md): the
planted foot's ankle point and heading as the plan has them, all 51 joint angles of that knot,
holding_shot true before the release knot and false from it on, and balance_solve on with the
plan's own left-foot share at that knot, so the pose is settled into a stance that can stand still
(turn it off in the file for an in-motion snapshot). It never overwrites a file unless asked to.

    python -m src.traj_opt --list RUN_DIR       # every knot: time, feet, loads
    python -m src.traj_opt --export RUN_DIR --knot 10 --out configs/experiments/MY_POSE.json
"""

import json
import math
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline

from . import looks
from .configuration import CONFIG_DIR, dump_yaml, load_optimization, merge_config
from .controller import ThrowTrajectoryParams, WholeBodyShotPutController
from .kinematics import H1Kinematics
from .shot import BallisticPlanner
from .stance import SIDES, Soles, StanceModel, ankle_feedback, foot_targets, hold_torques, solve_stance
from .traj_opt import keyframe_files, load_run, scene_path
from .utils import (azimuth_deg, elevation_deg, euler_to_quat, heading, min_jerk, quat_to_euler, render_frames,
                    world_vertices)

BODY = 27                 # actuators 0..26: legs, torso, arms (then the fingers)


def playback_settings(config, where):
    """The playback section of a full config: a configs/throw YAML, or a run's config.yaml,
    with any newer default playback keys filled in from optimization.yaml."""
    if "playback" not in config:
        raise ValueError(f"{where} has no playback section; play the run once with --config "
                         "configs/throw/optimization.yaml, which also writes those settings into its config.yaml")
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


class WholeBodyTracker:
    """Task-space inverse dynamics (TSID) around the plan, one bounded least-squares problem per
    control step. Unknowns: the whole-body acceleration a (33: pelvis + 27 joints) and each
    touching sole corner's force as nonnegative weights of its friction pyramid's edges,
    f_c = sum_i beta_ci (n + mu t_i), beta >= 0. Wishes, in order of weight:

        floating base:  M_b a + h_b - J_cb^T f - (shot push on the hand)_b = 0      (physics)
        touching corners do not accelerate:  J_c a + Jdot_c v = 0                  (no slip)
        follow the plan:  a = a_plan + Kp (q_plan - q) + Kd (v_plan - v)           (pelvis too)
        share the load like the plan:  f_c = f_c,plan                              (weak)
        use the plan's torques:  tau = tau_plan          (prior: on the plan, this is the solution)

    The joint torques then follow from the joint rows of the equations of motion. Unlike joint
    feedback alone, an error of the pelvis is corrected, through the ground forces. The gains and
    weights are the playback config's "tsid" section. settle_into() turns it into the balance
    controller of the finish: from then on it follows a path into a still stance instead of the plan.
    """

    def __init__(self, model, data, kin, plan, corner_bodies, corner_local, settings):
        from scipy.interpolate import CubicSpline
        w = settings["weights"]
        self.KP = np.r_[np.full(6, settings["kp_pelvis"]), np.full(BODY, settings["kp_joints"])]   # 1/s^2
        self.KD = 2.0 * settings["damping_ratio"] * np.sqrt(self.KP)
        self.MU = settings["friction"]
        self.W_BASE, self.W_CONTACT, self.W_FORCE = w["base"], w["contact"], w["force"]
        self.W_TRACK = np.r_[np.full(6, w["track_pelvis"]), np.full(BODY, w["track_joints"])]
        self.W_LIMIT, self.W_FF = w["limit"], w["feedforward"]
        self.TOUCH_M = settings["touch_height_m"]
        self.m, self.d, self.kin = model, data, kin
        self.dofs = np.r_[np.arange(6), kin.act_dof_adr[:BODY]]
        self.qadr = kin.act_qpos_adr[:BODY]
        self.corner_bodies, self.corner_local = corner_bodies, corner_local
        self.template = plan["qpos"][0].copy()
        X = np.array([np.r_[q[0:3], quat_to_euler(q[3:7]), q[self.qadr]] for q in plan["qpos"]])
        X[:, 3] = np.unwrap(X[:, 3])
        self.t = plan["t"]
        self.spline = CubicSpline(self.t, X, bc_type="clamped")
        self.plan_forces = plan["forces"]               # (N, 8, 3) at knots 0..N-1
        self.plan_tau = plan["tau"]                     # (N, 27) at knots 0..N-1
        self.hold_tau = plan["hold_tau"]
        self.settle_tau = plan["settle_tau"]
        self.mass = float(model.body_subtreemass[kin.pelvis_id])
        self.tau_max = model.actuator_ctrlrange[:BODY, 1]
        self.shot_geom = model.geom("shot_geom").id
        self.robot_root = kin.pelvis_id
        edges = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
        self.pyramid = np.array([[self.MU * e[0], self.MU * e[1], 1.0] for e in edges]).T   # (3, 4)
        self._M = np.zeros((model.nv, model.nv))
        self._diff = np.zeros(model.nv)
        self._settle = None

    @staticmethod
    def _ease_curve(s, T, tau_b, v0, delta):
        """C^2 path from (0, v0) at s = 0 to (delta, 0) at s = T, exponentially braking initial drift
        v0 over tau_b instead of coasting along it over the whole ease window T."""
        if s >= T:
            z = np.zeros_like(delta)
            return delta.copy(), z, z
        s = max(float(s), 0.0)
        u = s / T
        om = 1.0 - u
        eb = math.exp(-s / tau_b)
        f = tau_b * (1.0 - eb) * om ** 2
        df = eb * om ** 2 - (2.0 * tau_b / T) * (1.0 - eb) * om
        ddf = -(eb / tau_b) * om ** 2 - (4.0 / T) * eb * om + (2.0 * tau_b / T ** 2) * (1.0 - eb)
        p = f * v0 + (3.0 * u ** 2 - 2.0 * u ** 3) * delta
        v = df * v0 + (6.0 * u - 6.0 * u ** 2) * delta / T
        a = ddf * v0 + (6.0 - 12.0 * u) * delta / T ** 2
        return p, v, a

    def settle_into(self, q_target, tau_static, t0, ease_s, brake_s=0.25):
        """From plan time t0 on: follow a smooth path (exponentially braked on initial velocity, cubic
        into q_target) from the current state to the pose q_target, arriving at rest after ease_s, then
        hold it. q_target's static torques replace the plan's as the torque prior, and the plan's floor
        forces are no longer wished for (the feet are where they are, not where the plan had them)."""
        mujoco.mj_differentiatePos(self.m, self._diff, 1.0, self.d.qpos, q_target)
        T = max(float(ease_s), 1e-3)
        tau_b = max(min(float(brake_s), 0.5 * T), 1e-3)
        self._settle = {"q0": self.d.qpos.copy(), "v0": self.d.qvel[self.dofs].copy(),
                        "delta": self._diff[self.dofs].copy(), "t0": float(t0), "T": T, "tau_b": tau_b,
                        "tau": np.asarray(tau_static, dtype=float).copy()}

    def _settling(self, t):
        return self._settle is not None and t >= self._settle["t0"]

    def _settle_reference(self, t):
        s = self._settle
        p, v, a = self._ease_curve(t - s["t0"], s["T"], s["tau_b"], s["v0"], s["delta"])
        full = np.zeros(self.m.nv)
        full[self.dofs] = p
        q = s["q0"].copy()
        mujoco.mj_integratePos(self.m, q, full, 1.0)
        return q, v, a

    def reference(self, t):
        """Planned qpos, and tangent velocity and acceleration (by differences), at plan time t."""
        if self._settling(t):
            return self._settle_reference(t)
        t = float(np.clip(t, self.t[0], self.t[-1]))
        h = 1e-3
        def qpos(tt):
            x = self.spline(np.clip(tt, self.t[0], self.t[-1]))
            q = self.template.copy()
            q[0:3], q[3:7], q[self.qadr] = x[0:3], euler_to_quat(*x[3:6]), x[6:]
            return q
        q0, qm, qp = qpos(t), qpos(t - h), qpos(t + h)
        mujoco.mj_differentiatePos(self.m, self._diff, 1.0, qm, q0)
        back = self._diff[self.dofs].copy()
        mujoco.mj_differentiatePos(self.m, self._diff, 1.0, q0, qp)
        fwd = self._diff[self.dofs].copy()
        at_rest = t <= self.t[0] or t >= self.t[-1]
        v = np.zeros(6 + BODY) if at_rest else (back + fwd) / (2 * h)
        a = np.zeros(6 + BODY) if at_rest else (fwd - back) / h ** 2
        return q0, v, a

    def _shot_load(self):
        """Generalized force of the shot's contacts on the robot (measured)."""
        m, d = self.m, self.d
        out = np.zeros(m.nv)
        force = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if self.shot_geom not in (g1, g2):
                continue
            other = g2 if g1 == self.shot_geom else g1
            body = int(m.geom_bodyid[other])
            if m.body_rootid[body] != self.robot_root:
                continue
            mujoco.mj_contactForce(m, d, i, force)
            world = con.frame.reshape(3, 3).T @ force[:3]          # on geom2, from geom1
            on_robot = world if other == g2 else -world
            mujoco.mj_applyFT(m, d, on_robot, np.zeros(3), con.pos, body, out)
        return out[self.dofs]

    def torques(self, t):
        m, d = self.m, self.d
        q_ref, v_ref, a_ref = self.reference(t)
        mujoco.mj_differentiatePos(m, self._diff, 1.0, d.qpos, q_ref)
        err_q = self._diff[self.dofs].copy()
        err_v = v_ref - d.qvel[self.dofs]
        a_des = a_ref + self.KP * err_q + self.KD * err_v
        mujoco.mj_fullM(m, d, self._M)
        M = self._M[np.ix_(self.dofs, self.dofs)]
        h = (d.qfrc_bias - d.qfrc_passive)[self.dofs]
        shot = self._shot_load()
        # touching corners: Jacobians, Jdot v, pyramid edges
        jac, jdv, f_plan = [], [], []
        per = len(self.corner_bodies) // 2
        touched_foot = [False, False]
        k = int(np.clip(np.searchsorted(self.t, t) - 1, 0, len(self.plan_forces) - 1))
        for c, (body, local) in enumerate(zip(self.corner_bodies, self.corner_local)):
            point = d.xpos[body] + d.xmat[body].reshape(3, 3) @ local
            if point[2] > self.TOUCH_M:
                continue
            touched_foot[c // per] = True
            f_plan.append(self.plan_forces[k, c])
            jp, jd = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, None, point, body)
            mujoco.mj_jacDot(m, d, jd, None, point, body)
            jac.append(jp[:, self.dofs])
            jdv.append(jd @ d.qvel)
        n = 6 + BODY
        nb = 4 * len(jac)
        Jt_G = np.zeros((n, nb))
        for c, j in enumerate(jac):
            Jt_G[:, 4 * c:4 * c + 4] = j.T @ self.pyramid
        scale = 1.0 / self.mass
        rows_a, rows_b = [np.c_[np.diag(self.W_TRACK), np.zeros((n, nb))]], [self.W_TRACK * a_des]
        rows_a.append(self.W_BASE * scale * np.c_[M[:6], -Jt_G[:6]])
        rows_b.append(self.W_BASE * scale * (shot[:6] - h[:6]))
        if self._settling(t):                      # bring any lifted foot gently down onto z = 0
            for foot_idx in (0, 1):
                if touched_foot[foot_idx]:
                    continue
                sl = slice(foot_idx * per, (foot_idx + 1) * per)
                body = self.corner_bodies[sl.start]
                local_mid = self.corner_local[sl].mean(axis=0)
                pt = d.xpos[body] + d.xmat[body].reshape(3, 3) @ local_mid
                jp, jd = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, jp, None, pt, body)
                mujoco.mj_jacDot(m, d, jd, None, pt, body)
                vz = float(jp[2] @ d.qvel)
                az_des = -200.0 * pt[2] - 28.0 * vz - float(jd[2] @ d.qvel)
                w_down = 25.0
                rows_a.append(w_down * np.r_[jp[2, self.dofs], np.zeros(nb)][None])
                rows_b.append(np.array([w_down * az_des]))
        if jac:
            Jc = np.vstack(jac)
            rows_a.append(self.W_CONTACT * np.c_[Jc, np.zeros((len(Jc), nb))])
            rows_b.append(-self.W_CONTACT * np.concatenate(jdv))
            if not self._settling(t):                    # share the load like the plan
                G = np.zeros((3 * len(jac), nb))
                for c in range(len(jac)):
                    G[3 * c:3 * c + 3, 4 * c:4 * c + 4] = self.pyramid
                rows_a.append(self.W_FORCE * np.c_[np.zeros((len(G), n)), G])
                rows_b.append(self.W_FORCE * np.concatenate(f_plan))
        from scipy.optimize import lsq_linear
        lo = np.r_[np.full(n, -np.inf), np.zeros(nb)]
        torque_rows = np.c_[M[6:], -Jt_G[6:]]            # tau = torque_rows @ [a; beta] + h - shot
        if self._settling(t):
            tau_plan = self._settle["tau"]
        elif t < self.t[0]:
            tau_plan = self.hold_tau
        elif t > self.t[-2]:
            tau_plan = self.settle_tau if t > self.t[-1] else self.plan_tau[-1]
        else:
            tau_plan = np.array([np.interp(t, self.t[:-1], self.plan_tau[:, j]) for j in range(BODY)])
        rows_a.append(self.W_FF * torque_rows / self.tau_max[:, None])
        rows_b.append(self.W_FF * (tau_plan - h[6:] + shot[6:]) / self.tau_max)
        pinned = {}
        for _ in range(4):                                # active set on the torque limits
            A, b = np.vstack(rows_a), np.concatenate(rows_b)
            if pinned:
                idx = np.array(sorted(pinned))
                A = np.vstack([A, self.W_LIMIT * torque_rows[idx] / self.tau_max[idx, None]])
                b = np.r_[b, self.W_LIMIT * (np.array([pinned[j] for j in idx]) - h[6:][idx] + shot[6:][idx])
                          / self.tau_max[idx]]
            sol = (lsq_linear(A, b, bounds=(lo, np.full(n + nb, np.inf)), method="bvls").x if nb
                   else np.linalg.lstsq(A, b, rcond=None)[0])
            tau = torque_rows @ sol + h[6:] - shot[6:]
            over = [j for j in np.nonzero(np.abs(tau) > self.tau_max * 1.001)[0] if j not in pinned]
            if not over:
                break
            for j in over:                                # hold this motor at its limit, re-solve
                pinned[j] = float(np.sign(tau[j]) * self.tau_max[j])
        return np.clip(tau, -self.tau_max, self.tau_max)


class PlanFollower:
    """Tracking of a plan in the full contact simulation: the planned torques plus joint feedback,
    centre-of-mass feedback through the ankles and heading feedback through the hips (mode "pd",
    default; it follows the plans best so far), or whole-body inverse dynamics around the plan
    (mode "tsid": holds a stance perfectly, still loses dynamic motions). While the plan carries
    the shot, the right fingers push it with the plan's own wall forces. At the end whole-body
    balance takes over (finish), toward the end stance solved again for where the feet actually
    are. config: the playback settings (default: the playback section of the run's config.yaml);
    the scene, start keyframe and sole points are the plan's own."""

    def __init__(self, run_dir, config=None):
        run_dir = Path(run_dir)
        self.plan_config, cradle = load_run(run_dir)
        self.config = config = (merge_config(load_optimization()["playback"], config) if config is not None
                                else playback_settings(self.plan_config, run_dir / "config.yaml"))
        plan = np.load(run_dir / "plan.npz")
        self.run_dir, self.hold_s, self.open_lead_s = run_dir, config["hold_s"], config["release"]["open_lead_s"]
        self.model = mujoco.MjModel.from_xml_path(scene_path(self.plan_config))
        self.data = mujoco.MjData(self.model)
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
        self.mode = mode = config["tracker"]
        if mode not in ("pd", "tsid"):
            raise ValueError(f"playback tracker {mode!r}: pd or tsid")
        self.balance = config["pd"]["com_feedback"] and mode == "pd"
        self.heading = config["pd"]["heading_feedback"] if mode == "pd" else 0.0
        self.hip_balance = config["pd"]["hip_balance_gain"] if mode == "pd" else 0.0
        self.step_gain = config["pd"]["step_gain"] if mode == "pd" else 0.0
        self.step_damping = config["pd"]["step_ik_damping"]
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
        self.tracker = None
        if mode == "tsid":
            self.tracker = self._whole_body_tracker()
        self._grip_walls(cradle)
        self.finish = config["finish"]
        if self.finish["before_end_s"] < 0:
            raise ValueError("playback finish.before_end_s: the balance takes over at or before the plan's end (>= 0)")
        self.t_balance = self.t_end - self.finish["before_end_s"]
        self.finish_report = None
        self._held = None
        self._steps = 0
        self._sim_steps = 0
        self._start_state()

    def _whole_body_tracker(self):
        return WholeBodyTracker(self.model, self.data, self.kin, self.plan, self.soles.point_body,
                                self.soles.point_local, self.config["tsid"])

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

    def _stance_where_the_feet_are(self):
        """The end stance for the feet where they are now (solve_stance, the static model of the plan's
        own end stance): each foot flat at its spot and heading (its toe where it is), weight share
        within finish.left_share_band pulled toward finish.left_share, the trunk within
        finish.max_trunk_tilt_deg of upright, and the plan's last joint angles as the prior (the legs,
        pelvis and upper body adjust as needed). Falls back to a relaxed solve and then a grounded CoM-
        centred hold if IPOPT cannot converge. Returns (qpos, static torques of the body, solved)."""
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
        aux = mujoco.MjData(self.model)
        aux.qpos[:] = d.qpos
        yaw = quat_to_euler(aux.qpos[3:7])[0]
        aux.qpos[3:7] = euler_to_quat(yaw, 0.0, 0.0)
        mujoco.mj_kinematics(self.model, aux)
        aux.qpos[2] -= self.soles.lowest(self.model, aux)
        mujoco.mj_kinematics(self.model, aux)
        mujoco.mj_comPos(self.model, aux)
        mid = 0.5 * (self.soles.center_world(aux, "left")[:2] + self.soles.center_world(aux, "right")[:2])
        aux.qpos[:2] += mid - aux.subtree_com[kin.pelvis_id][:2]
        mujoco.mj_forward(self.model, aux)
        _, tau_all = hold_torques(self.statics, self.model, aux, False)
        tau_max = self.model.actuator_ctrlrange[:BODY, 1]
        return aux.qpos.copy(), np.clip(tau_all[:BODY], -0.85 * tau_max, 0.85 * tau_max), False

    def _begin_balance(self, t):
        """The finish: from plan time t whole-body balance (WholeBodyTracker, the tsid settings)
        moves the robot into the end stance solved for where its feet are, over finish.ease_s, and
        holds it there."""
        q, tau, solved = self._stance_where_the_feet_are()
        if self.tracker is None:
            self.tracker = self._whole_body_tracker()
        self.tracker.settle_into(q, tau, t, self.finish["ease_s"], self.finish["brake_s"])
        self._held = None
        self.finish_report = {"mode": "balance", "from_s": round(float(t), 4), "stance_solved": bool(solved)}

    def _plan_references(self, t):
        """The plan's centre of mass of the robot (the shot never counted, before the release or after,
        as _balance_torques measures it), its pelvis heading, each sole's planned world centre and
        normal over the plan's time, and at each knot what each foot stands on in the plan."""
        m, kin, pd = self.model, self.kin, self.config["pd"]
        d = mujoco.MjData(m)
        com, yaw, yaw_rate = [], [], []
        sole_pos = {s: [] for s in SIDES}
        sole_nrm = {s: [] for s in SIDES}
        for k, q in enumerate(self.plan["qpos"]):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            com.append(d.subtree_com[kin.pelvis_id][:2].copy())
            yaw.append(quat_to_euler(q[3:7])[0])
            yaw_rate.append(self._yaw_rate(q[3:7], self.plan["vel"][k, 3:6]))
            for side in SIDES:
                sole_pos[side].append(self.soles.center_world(d, side).copy())
                sole_nrm[side].append(d.xmat[self.soles.body[side]].reshape(3, 3)[:, 2].copy())
        self.com_ref = CubicHermiteSpline(t, np.array(com), np.gradient(np.array(com), t, axis=0))
        self.yaw_ref = CubicHermiteSpline(t, np.unwrap(yaw), np.array(yaw_rate))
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

    def _actual_support(self, t):
        """What each foot stands on at plan time t: before release, the plan's own support directions
        (so a foot pivoting on its front edge never gets fore-aft or hip-yaw feedback), gated off if
        the foot has actually left the floor; after release, actual MuJoCo floor loads and flat-sole
        contact span so airborne feet never receive balance torques and landed feet immediately do."""
        planned = self._plan_support(t)
        if self._sim_steps == 0:
            return planned
        m, d, pd = self.model, self.data, self.config["pd"]
        loads = {"left": 0.0, "right": 0.0}
        force = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if self.floor_geom not in (g1, g2):
                continue
            other = g2 if g1 == self.floor_geom else g1
            for side, fg in self.foot_geoms.items():
                if other == fg:
                    mujoco.mj_contactForce(m, d, i, force)
                    loads[side] += max(0.0, float(force[0]))
        if t < self.t_release:
            return {side: (planned[side] if loads[side] > pd["loaded_point_n"] else (0.0, (False, False)))
                    for side in SIDES}
        P = self.soles.points_world(d)
        local = self.soles.point_local
        per = self.soles.per_foot
        feet = {}
        for side, foot in (("left", slice(0, per)), ("right", slice(per, 2 * per))):
            if loads[side] > pd["loaded_point_n"]:
                on = local[foot][P[foot, 2] < 0.008, :2]
                span = np.ptp(on, axis=0) if len(on) else np.zeros(2)
                can = (bool(span[0] >= pd["min_support_span_m"]), bool(span[1] >= pd["min_support_span_m"]))
            else:
                can = (False, False)
            feet[side] = (loads[side], can)
        return feet

    def _ready_for_balance(self, t, support):
        """Whether whole-body finish balance should take over at plan time t."""
        if self._sim_steps == 0:
            return t >= self.t_balance
        if t >= self.t_end:
            return True
        P = self.soles.points_world(self.data)
        per = self.soles.per_foot
        both_low = (max(float(P[:per, 2].min()), float(P[per:, 2].min())) < 0.008
                    and max(float(P[:per, 2].max()), float(P[per:, 2].max())) < 0.015)
        both_loaded = support["left"][0] >= 80.0 and support["right"][0] >= 80.0
        early = self.finish.get("early_after_release_s")
        if early is not None and t >= self.t_release + early and both_low and both_loaded:
            mujoco.mj_subtreeVel(self.model, self.data)
            v_com = float(np.linalg.norm(self.data.subtree_linvel[self.kin.pelvis_id][:2]))
            if v_com <= self.finish["early_com_speed_m_s"]:
                return True
        return t >= self.t_balance and both_low and both_loaded

    def _swing_step_delta(self, t, support):
        """Post-release Cartesian swing-foot grounding and capture-point step adjustment: while one
        foot carries the robot and the other swings or lands, shift the landing foot's world xy target
        toward the capture-point error (staying inside the circle and clear of the stance foot) and
        hold its world sole height and levelness to the plan's so pelvis tilt never lifts it away from
        the floor."""
        out = np.zeros(BODY)
        if self.step_gain <= 0.0 or self._sim_steps == 0 or not (self.t_release < t <= self.t_end):
            return out
        m, d, kin = self.model, self.data, self.kin
        loads = {s: support[s][0] for s in SIDES}
        if min(loads.values()) >= 120.0 or max(loads.values()) < 60.0:
            return out
        swing = "right" if loads["left"] >= loads["right"] else "left"
        planted = "left" if swing == "right" else "right"
        alpha = float(np.clip((t - self.t_release) / 0.12, 0.0, 1.0))
        fade = float(np.clip(1.0 - loads[swing] / 120.0, 0.0, 1.0))
        gain = alpha * fade
        if gain <= 1e-4:
            return out
        mujoco.mj_subtreeVel(m, d)
        com = d.subtree_com[kin.pelvis_id]
        vel = d.subtree_linvel[kin.pelvis_id]
        tc = math.sqrt(max(float(com[2]), 0.3) / 9.81)
        cap_err = (com[:2] - self.com_ref(t)) + tc * (vel[:2] - self.com_ref(t, 1))
        p_plan = self.sole_ref[swing](t).copy()
        p_des = p_plan.copy()
        p_des[:2] += np.clip(self.step_gain * cap_err, -0.22, 0.22)
        p_stance = self.soles.center_world(d, planted)[:2]
        rot_st = d.xmat[self.soles.body[planted]].reshape(3, 3)[:2, :2]
        loc = rot_st.T @ (p_des[:2] - p_stance)
        sign = -1.0 if swing == "right" else 1.0
        if abs(loc[0]) < 0.22 and sign * loc[1] < 0.13:
            loc[1] = sign * 0.13
            p_des[:2] = p_stance + rot_st @ loc
        rel = p_des[:2] - p_stance
        dist = float(np.linalg.norm(rel))
        if dist < 0.16:
            away = rel / dist if dist > 1e-6 else np.array([0.0, sign])
            p_des[:2] = p_stance + 0.16 * away
        r_lim = self.circle_r - 0.14
        rad = float(np.linalg.norm(p_des[:2]))
        if rad > r_lim:
            p_des[:2] *= r_lim / rad
        if p_plan[2] <= 0.006:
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
        err = gain * np.r_[p_des - p_cur, 0.35 * e_rot[:2]]
        dq = J.T @ np.linalg.solve(J @ J.T + (self.step_damping ** 2) * np.eye(5), err)
        out[self.leg_slices[swing]] = np.clip(dq, -0.35, 0.35)
        return out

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
        if (self.hip_balance > 0.0 and self._sim_steps > 0 and t >= self.t_release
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
        self.ctrl.physics_error = None
        self._sim_steps = 0

    def plan_time(self):
        return float(self.data.time) - self.hold_s

    def torques(self):
        """Feedforward + joint feedback for the body (whole-body balance once the finish takes
        over); the right fingers hold the shot (with the plan's push), then open."""
        t = self.plan_time()
        support = self._actual_support(t) if 0.0 <= t <= self.t_end else self._plan_support(min(max(t, 0.0), self.t_end))
        if self.finish_report is None and self._ready_for_balance(t, support):
            self._begin_balance(t)
        q, dq = self.kin.get_actuated_q_dq()
        target, speed = self.fingers_held.copy(), np.zeros(self.model.nu)
        if t < 0.0:
            target[:BODY], ff = self.ref(0.0), self.plan["hold_tau"]
        elif t <= self.t_end:
            target[:BODY], speed[:BODY] = self.ref(t), self.ref(t, 1)
            if self.finish_report is None and self.mode == "pd":
                target[:BODY] = np.clip(target[:BODY] + self._swing_step_delta(t, support),
                                        self.q_lo + 0.02, self.q_hi - 0.02)
            ff = np.array([np.interp(t, self.tau_t, self.tau[:, j]) for j in range(BODY)])
        else:                                 # after the plan: its end stance (the finish drives the body)
            target[:BODY], ff = self.ref(self.t_end), self.plan["settle_tau"]
        opening = t - (self.t_release - self.open_lead_s)
        if opening >= 0.0:
            if not self.ctrl.release_requested:
                self.ctrl.release_requested = True
                self.ctrl.release_command_time_s = float(self.data.time)
            blend, _ = min_jerk(opening / self.config["release"]["finger_open_s"])
            target[BODY:] = (1 - blend) * self.fingers_held[BODY:] + blend * self.fingers_open[BODY:]
        pushing = 0.0 <= t and opening < 0.0 and not self.ctrl.released
        if pushing:                                   # the plan's push, about the angles that touch the shot
            target[BODY:] = self.fingers_touch[BODY:]
        tau = self.kp * (target - q) + self.kd * (speed - dq)
        if pushing:
            tau += self._grip_torques(t)
        if self.mode == "tsid" or self.finish_report is not None:
            if self._held is None or self._steps % self.control_every == 0:
                self._held = self.tracker.torques(t)
            self._steps += 1
            tau[:BODY] = self._held
            return tau
        tau[:BODY] += ff
        if 0.0 <= t <= self.t_end and (self.balance or self.heading):
            if self.balance:
                tau[:BODY] += self._balance_torques(t, support)
            if self.heading:
                tau[:BODY] += self._heading_torques(t, support)
        return tau

    def run(self, after_s=None, until_landing=True, max_s=None):
        """Simulate; record frames; return the measurements (after_s, max_s default to the config's)."""
        m, d, kin = self.model, self.data, self.kin
        cfg, judging = self.config, self.config["judging"]
        after_s = cfg["after_s"] if after_s is None else after_s
        max_s = cfg["max_s"] if max_s is None else max_s
        frames, times, shot_path, tracking, feet_r, pelvis_z = [], [], [], [], [], []
        landing, error = None, None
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
            t = self.plan_time()
            shot = d.qpos[kin.shot_qpos_adr:kin.shot_qpos_adr + 3].copy()
            if step % cfg["recording"]["every_steps"] == 0:
                frames.append(d.qpos.copy())
                times.append(float(d.time))
                shot_path.append(shot)
                pelvis_z.append(float(d.qpos[2]))
                feet_r.append(max(self._foot_reach(g) for g in (kin.left_foot_geom_id, kin.right_foot_geom_id)))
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
        out = {"error": error, "release_reason": self.ctrl.release_reason}
        if rel is not None:
            vel = np.asarray(rel.vel_m_s)
            pred = BallisticPlanner.for_model(m).predict_landing(rel.pos_m, vel)
            out["release"] = {
                "time_after_start_s": round(rel.time_s - self.hold_s, 4),
                "planned_time_s": round(self.t_release, 4),
                "pos_m": np.round(rel.pos_m, 3).tolist(), "vel_m_s": np.round(vel, 3).tolist(),
                "speed_m_s": round(float(np.linalg.norm(vel)), 3),
                "elevation_deg": round(elevation_deg(vel), 1),
                "azimuth_deg": round(azimuth_deg(vel), 1)}
            land = landing if landing is not None else pred.predicted_landing_xy_m
            out["landing"] = {"measured": landing is not None, "xy_m": np.round(land, 3).tolist(),
                              "sector_angle_deg": round(azimuth_deg(land), 2),
                              "distance_past_rim_m": round(float(np.linalg.norm(land) - self.circle_r), 3)}
            if landing is not None:                   # where the shot rolled on to by the end of the run
                end = d.qpos[kin.shot_qpos_adr:kin.shot_qpos_adr + 2]
                out["landing"].update(time_after_start_s=round(self.landing_time - self.hold_s, 4),
                                      rolled_to_xy_m=np.round(end, 3).tolist(),
                                      rolled_m=round(float(np.linalg.norm(end - landing)), 3))
        if tracking:
            err = np.array(tracking)
            names = [m.joint(int(j)).name for j in kin.act_joint_ids[:BODY]]
            worst = np.argsort(-err.max(axis=0))[:5]
            out["tracking_error_rad"] = {names[j]: round(float(err[:, j].max()), 3) for j in worst}
        if self.finish_report is not None:
            out["finish"] = self.finish_report
        out["lowest_pelvis_m"] = round(min(pelvis_z), 3) if pelvis_z else None
        out["fell"] = bool(pelvis_z) and min(pelvis_z) < judging["fallen_pelvis_height_m"]
        out["feet_max_radius_m"] = round(max(feet_r), 3) if feet_r else None
        out["feet_inside_circle"] = bool(feet_r) and max(feet_r) <= self.circle_r
        self.frames, self.times, self.shot_path = np.array(frames), np.array(times), np.array(shot_path)
        return out

    def _landing(self, shot):
        """Whether the released shot has landed: its centre is within judging.landing_height_m of
        resting on the floor."""
        return shot[2] <= self.ctrl.shot_contact.radius_m + self.config["judging"]["landing_height_m"]

    def _foot_reach(self, geom):
        world = world_vertices(self.model, self.data, geom)
        low = world[world[:, 2] < self.config["judging"]["foot_floor_height_m"]]
        return float(np.linalg.norm(low[:, :2], axis=1).max()) if len(low) else 0.0


# ------------------------------------------------------------------------------ pictures
def save_pictures(follower, out_dir, label="MuJoCo physics", model=None):
    """filmstrip.png (still frames with times; the last one from pictures.landing_camera, which
    takes in the landing mark) and throw.gif (the whole rollout). model: the one that draws the
    frames (src/looks.py; default: the simulated one)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    out_dir = Path(out_dir)
    model = follower.model if model is None else model
    pics = follower.config["pictures"]
    times, frames = follower.times - follower.hold_s, follower.frames
    t_rel = follower.t_release
    landing = None if follower.landing is None else (follower.landing, follower.landing_time)
    mark = lambda sel: _marking(model, landing, follower.times[sel])
    picks = [0.0, 0.33 * t_rel, 0.66 * t_rel, 0.85 * t_rel, t_rel, t_rel + 0.08, follower.t_end, times[-1]]
    idx = [int(np.argmin(np.abs(times - p))) for p in picks]
    size = tuple(pics["still_size"])
    images = (render_frames(model, frames[idx[:-1]], size, **pics["camera"], before=mark(idx[:-1]))
              + render_frames(model, frames[idx[-1:]], size, **pics["landing_camera"], before=mark(idx[-1:])))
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
    step = max(1, int(round(pics["gif_frame_s"] / (times[1] - times[0])))) if len(times) > 1 else 1
    sel = list(range(0, len(frames), step))
    gif = render_frames(model, frames[sel], tuple(pics["gif_size"]), **pics["camera"], before=mark(sel))
    Image.fromarray(gif[0]).save(out_dir / "throw.gif", save_all=True,
                                 append_images=[Image.fromarray(g) for g in gif[1:]],
                                 duration=pics["gif_frame_ms"], loop=0)


def render_plan(run_dir, out_name="plan_filmstrip.png", config=None, bucky=False):
    """The optimized plan itself (poses set directly, shot in the hand then on its ballistic path);
    bucky: with the logo on the chest (src/looks.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run_dir = Path(run_dir)
    plan = np.load(run_dir / "plan.npz")
    plan_config, cradle = load_run(run_dir)
    pics = (config or playback_settings(plan_config, run_dir / "config.yaml"))["pictures"]
    model = looks.render_model(scene_path(plan_config), bucky)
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
def play(run_dir, config=None, pictures=True, bucky=False):
    """Physics rollout of RUN_DIR's plan: metrics.json and rollout.npz, the pictures, and the
    playback settings used written into the run's config.yaml (config: those settings; default:
    the ones already there). bucky: the pictures show the logo on the chest (src/looks.py); the
    simulation is the plain scene's either way."""
    follower = PlanFollower(run_dir, config)
    config = follower.config
    look = looks.render_model(scene_path(follower.plan_config), True) if bucky and pictures else None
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
    if pictures:
        save_pictures(follower, run_dir, model=look)
        render_plan(run_dir, config=config, bucky=bucky)
    print(json.dumps(metrics, indent=2))
    return metrics


def view(run_dir, config=None, bucky=False):
    """Replay the saved physics rollout (made by --play, or now) in MuJoCo's viewer, looping;
    bucky: with the logo on the chest (src/looks.py)."""
    import time
    import mujoco.viewer
    run_dir = Path(run_dir)
    config = config or playback_settings(load_run(run_dir)[0], run_dir / "config.yaml")
    speed, camera = config["viewer"]["speed"], config["viewer"]["camera"]
    model = looks.render_model(scene_path(load_run(run_dir)[0]), bucky)
    if not (run_dir / "rollout.npz").exists():
        play(run_dir, config, pictures=False)
    roll = np.load(run_dir / "rollout.npz")
    data = mujoco.MjData(model)
    frames, times = roll["qpos"], roll["times"]
    landing = None                                # a rollout made before the landing mark has none
    if "landing_time" in roll.files and np.isfinite(roll["landing_time"]):
        landing = (roll["landing_xy"], float(roll["landing_time"]))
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
        self.model = mujoco.MjModel.from_xml_path(scene_path(self.config))
        self.data = mujoco.MjData(self.model)
        self.kin = H1Kinematics(self.model, self.data)
        self.feet = {"left": self.kin.left_foot_body_id, "right": self.kin.right_foot_body_id}
        self.t = self.plan["t"]
        self.release_knot = int(self.plan["release_knot"])
        self.n_points = self.plan["forces"].shape[1] // 2
        local = Soles(self.model, self.kin, self.config["feet"]["points"]).point_local
        self.sole_local = {"left": local[:self.n_points], "right": local[self.n_points:]}

    def at(self, k):
        """Knot k: time, each foot's ankle point, heading, tilt, sole height and planned load."""
        self.data.qpos[:] = self.plan["qpos"][k]
        mujoco.mj_kinematics(self.model, self.data)
        forces = self.plan["forces"][min(k, len(self.plan["forces"]) - 1)]
        out = {"knot": k, "t": float(self.t[k]),
               "pelvis_yaw_deg": math.degrees(heading(self.data.xmat[self.kin.pelvis_id].reshape(3, 3)))}
        for i, (side, body) in enumerate(self.feet.items()):
            rot = self.data.xmat[body].reshape(3, 3)
            soles = self.data.xpos[body] + self.sole_local[side] @ rot.T
            out[side] = {
                "ankle_xy": self.data.xpos[body][:2].copy(),
                "heading_deg": math.degrees(heading(rot)),
                "tilt_deg": math.degrees(math.acos(min(1.0, rot[2, 2]))),
                "lowest_mm": 1000 * float(soles[:, 2].min()), "highest_mm": 1000 * float(soles[:, 2].max()),
                "load_n": float(forces[i * self.n_points:(i + 1) * self.n_points, 2].sum()),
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
