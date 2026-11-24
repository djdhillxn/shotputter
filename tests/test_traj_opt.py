"""Whole-body trajectory optimization (src/traj_opt.py): model terms, derivatives, ballistics."""

import unittest

import mujoco
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import ConvexHull

from src import traj_opt as T
from src.shot import BallisticPlanner
from src.utils import euler_to_quat, quat_to_euler


class ThrowOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cradle = T.measure_cradle()
        config = cls.bare(T.default_config())
        cls.few_knots(config)
        cls.model = T.ThrowModel(cls.cradle, config)
        cls.problem = T.ThrowProblem(cls.model, config)
        z = T.initial_guess(cls.problem)
        X, Tq, F, L, hold, dt = cls.problem.unpack(z)
        rng = np.random.default_rng(0)
        F[:, :, 2] += 0.05                       # nonzero forces so that no term hides
        F[:, :, :2] += 0.01 * rng.standard_normal(F[:, :, :2].shape)
        L += 0.05
        cls.z = z

    @staticmethod
    def bare(config):
        """The throw without the standing finish: no end keyframe, the finish options off. The
        tests switch each option on from here."""
        config["keyframes"] = [kf for kf in config["keyframes"] if kf["knot"] != "end"]
        config["finish"].update(max_speed={key: None for key in T.FINISH_SPEEDS}, max_sole_height_m=None,
                                cop_margin_m=None, rest_knots=1, capture_knots=0, capture_margin_m=None)
        return config

    @staticmethod
    def few_knots(config, follow=4):
        """A small problem (5 + 4 + follow knots) whose steps are still graded, so every derivative
        test runs through the grading too."""
        config["time"]["knots"] = {"turn": 5, "strike": 4, "follow": follow}
        config["time"]["grading"] = {"into_strike": 2, "after_release": 1, "out_of_strike": 1}
        return config

    def test_graded_steps(self):
        """time.grading: each step is a fixed blend of the three step variables. The last turn steps
        ramp down to the strike step, the first follow step after the release keeps it and the next
        ramps up to the follow step, so no step jumps as far as the segments' own steps would;
        step_variables gives back the variables for the durations they make. Off, each step is its
        segment's own."""
        p = self.problem
        h = np.array([0.03, 0.01, 0.04])
        steps = p.steps(h)
        expected = [0.03] * 3 + [0.03 * 2 / 3 + 0.01 / 3, 0.03 / 3 + 0.01 * 2 / 3] + [0.01] * 5 + [0.025, 0.04, 0.04]
        np.testing.assert_allclose(steps, expected, rtol=1e-12)
        self.assertLess(np.maximum(steps[1:] / steps[:-1], steps[:-1] / steps[1:]).max(), 2.6)   # ungraded: 4
        t = p.times(h)
        durations = {"turn": t[p.na], "strike": t[p.r] - t[p.na], "follow": t[-1] - t[p.r]}
        np.testing.assert_allclose(p.step_variables(durations), h, rtol=1e-12)
        self.assertEqual(p._dt_ids((p.na - 1, p.na)), [p.idt(0), p.idt(1)])     # a ramp step moves with both
        off = self.few_knots(self.bare(T.default_config()))
        off["time"]["grading"] = {"into_strike": 0, "after_release": 0, "out_of_strike": 0}
        np.testing.assert_array_equal(T.ThrowProblem(self.model, off).steps(h), h[p.seg])

    def test_cradle_holds_the_shot_at_rest(self):
        walls = self.cradle["walls"]
        self.assertEqual(walls[0]["body"], "right_wrist_yaw_link")
        normals = np.array([w["normal"] for w in walls])
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-9)
        # At the start stance the walls can carry the shot's weight with each finger under its cap.
        m, d = self.model.m, self.model.fk(self.problem.keyframe_x[0])
        up_in_wrist = d.xmat[self.model.wrist].reshape(3, 3)[2, :]
        lam, residual = nnls(normals.T, up_in_wrist * self.model.shot_weight)
        self.assertLess(residual, 0.05 * self.model.shot_weight)

    def test_equations_of_motion_agree_with_forward_dynamics(self):
        """Torques from a knot's residual, with the floor forces and the shot's push-back applied as
        Cartesian forces by MuJoCo itself (mj_applyFT), reproduce the knot's acceleration."""
        p, tm = self.problem, self.model
        X, Tq, F, L, hold, dt = p.unpack(self.z)
        k = 2
        dtl, dtr, _, _ = p.knot_dt(k, dt)
        q, v, a = p._motion(X[k - 1], X[k], X[k + 1], dtl, dtr)
        base = tm.inverse(q, v, a)
        held = tm.d.qfrc_inverse.copy()         # the plan treats the fingers as rigid: hold them
        term, parts = tm.contact_terms(F[k], L[k])
        drive = base + term                     # [base wrench still missing; joint torques]
        d = mujoco.MjData(tm.m)
        d.qpos[:] = q
        d.qvel[tm.dofs] = v
        mujoco.mj_kinematics(tm.m, d)
        mujoco.mj_comPos(tm.m, d)
        applied = held.copy()
        applied[tm.dofs] = drive
        corners = tm.corners(d)
        for c in range(tm.nc):
            mujoco.mj_applyFT(tm.m, d, F[k][c] * tm.weight, np.zeros(3), corners[c], tm.corner_body[c], applied)
        mujoco.mj_applyFT(tm.m, d, -parts["push"], np.zeros(3), parts["ps"], tm.wrist, applied)
        d.qfrc_applied[:] = applied
        mujoco.mj_forward(tm.m, d)
        np.testing.assert_allclose(d.qacc[tm.dofs], a, rtol=1e-6, atol=1e-5)

    def test_jacobian_matches_finite_differences(self):
        p = self.problem
        rows, cols = p.jacobianstructure()
        dense = np.zeros((p.m_rows, p.n))
        np.add.at(dense, (rows, cols), p.jacobian(self.z))
        rng = np.random.default_rng(1)
        sample = np.unique(np.r_[rng.choice(p.n, 120, replace=False), p.off["dt"] + np.arange(3)])
        clear_rows = np.zeros(p.m_rows, dtype=bool)
        for b in p.blocks:
            if b["kind"] == "clear":
                clear_rows[b["start"]:b["start"] + b["size"]] = True   # piecewise-smooth distances
        for c in sample:
            zp, zm = self.z.copy(), self.z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            fd = (p.constraints(zp) - p.constraints(zm)) / 2e-6
            err = np.abs(fd - dense[:, c]) / np.maximum(1.0, np.abs(fd))
            self.assertLess(err[~clear_rows].max(), 1e-6, f"column {c}")
            self.assertLess(err[clear_rows].max(), 1e-2, f"column {c} (clearances)")

    def test_gradient_matches_finite_differences(self):
        p = self.problem
        grad = p.gradient(self.z)
        rng = np.random.default_rng(2)
        for c in np.r_[rng.choice(p.n, 40, replace=False), p.off["dt"] + np.arange(3), p._release_columns()[:8]]:
            zp, zm = self.z.copy(), self.z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            fd = (p.objective(zp) - p.objective(zm)) / 2e-6
            self.assertLess(abs(fd - grad[c]) / max(1.0, abs(fd)), 1e-6, f"column {c}")

    def test_release_flight_matches_ballistics(self):
        p = self.problem
        X, _, _, _, _, dt = p.unpack(self.z)
        rel = p.release(X, dt)
        pred = BallisticPlanner(self.model.g, self.model.shot_radius).predict_landing(rel["pos"], rel["vel"])
        np.testing.assert_allclose(rel["land"], pred.predicted_landing_xy_m, atol=1e-9)
        self.assertAlmostEqual(rel["distance"], pred.predicted_origin_distance_m - self.model.circle_r, places=9)

    def test_euler_quaternion_round_trip(self):
        for ypr in ((0.3, -0.2, 0.1), (-2.5, 0.4, -0.3), (3.0, 0.0, 0.0)):
            back = quat_to_euler(euler_to_quat(*ypr))
            np.testing.assert_allclose(back, ypr, atol=1e-12)

    def test_the_optimizer_rejects_what_it_cannot_solve(self):
        config = T.default_config()
        T.check_config(config)
        T.check_config(self.bare(T.default_config()))
        swapped = T.default_config()
        swapped["keyframes"] = swapped["keyframes"][::-1]
        twice = T.default_config()
        twice["keyframes"][2]["knot"] = "end_of_turn"
        only_start_and_end = T.default_config()
        del only_start_and_end["keyframes"][1:3]
        misspelt = T.default_config()
        misspelt["keyframes"][-1]["placment"] = misspelt["keyframes"][-1].pop("placement")
        unknown_placement = T.default_config()
        unknown_placement["keyframes"][-1]["placement"] = "anywhere"
        no_heel = T.default_config()
        no_heel["feet"]["points"] = ["tip+y", "tip-y", "tip"]
        behind_the_toe = T.default_config()                      # the sole points earlier runs were solved with
        behind_the_toe["feet"]["points"] = ["toe+y", "toe-y", "heel+y", "heel-y", "ball"]
        T.check_config(self.with_target(T.default_config(), 2.0))
        no_target = self.with_target(T.default_config(), None)
        behind_the_rim = self.with_target(T.default_config(), -1.0)
        unknown_kind = T.default_config()
        unknown_kind["objective"]["kind"] = "min_time"
        T.check_config(self.at_rest(T.default_config()))
        unknown_speed = self.at_rest(T.default_config())
        unknown_speed["finish"]["max_speed"]["feet_m_s"] = 0.1
        negative_margin = self.at_rest(T.default_config())
        negative_margin["finish"]["cop_margin_m"] = -0.01
        flat_by_word = self.at_rest(T.default_config())
        flat_by_word["finish"]["max_sole_height_m"] = True
        no_rest = T.default_config()
        no_rest["finish"]["rest_knots"] = 0
        rest_too_long = T.default_config()
        rest_too_long["finish"]["rest_knots"] = rest_too_long["time"]["knots"]["follow"] + 1
        capture_too_long = T.default_config()
        capture_too_long["finish"]["capture_knots"] = capture_too_long["time"]["knots"]["follow"] + 1
        capture_without_margin = T.default_config()
        capture_without_margin["finish"]["capture_margin_m"] = None
        capture_by_word = T.default_config()
        capture_by_word["finish"]["capture_knots"] = True
        lift_half_said = T.default_config()
        del lift_half_said["feet"]["lift_to_move"]["per_height"]
        nothing_exempt = T.default_config()
        nothing_exempt["feet"]["lift_to_move"]["exempt_share"] = 0.0
        for bad in (swapped, twice, only_start_and_end, misspelt, unknown_placement, no_heel, behind_the_toe,
                    no_target, behind_the_rim, unknown_kind, unknown_speed, negative_margin, flat_by_word,
                    no_rest, rest_too_long, capture_too_long, capture_without_margin, capture_by_word,
                    lift_half_said, nothing_exempt):
            with self.assertRaises(ValueError):
                T.check_config(bad)
        too_wide = self.stoppable(self.bare(T.default_config()))   # nothing of an 81 mm sole is 45 mm inside it
        too_wide["finish"]["capture_margin_m"] = 0.045
        with self.assertRaises(ValueError):
            T.ThrowProblem(self.model, too_wide)

    @staticmethod
    def with_target(config, distance):
        config["objective"].update(kind="target_distance", target_distance_m=distance, torque_integral=1.0)
        return config

    def test_a_target_distance(self):
        """kind target_distance: the distance leaves the objective and becomes the last release row,
        bounded by the target; the effort over time joins the objective. Both derivatives match
        finite differences."""
        config = self.with_target(self.bare(T.default_config()), 2.0)
        self.few_knots(config)
        p = T.ThrowProblem(self.model, config)
        z = self.z
        X, Tq, _, _, _, dt = p.unpack(z)
        block = next(b for b in p.blocks if b["kind"] == "release")
        default = next(b for b in self.problem.blocks if b["kind"] == "release")
        self.assertEqual(block["size"], default["size"] + 1)
        row = block["start"] + block["size"] - 1
        self.assertEqual((p.cl[row], p.cu[row]), (1.99, 2.01))
        self.assertEqual(p.constraints(z)[row], p.release(X, dt)["distance"])
        terms = p.objective_terms(z)
        self.assertAlmostEqual(terms["torque_integral"], float(np.sum(p.steps(dt) * np.sum(Tq ** 2, axis=1))), places=12)
        self.assertAlmostEqual(terms["total"], sum(terms[k] for k in ("prior", "rate", "torque_integral")), places=12)
        rows, cols = p.jacobianstructure()
        dense = np.zeros((p.m_rows, p.n))
        np.add.at(dense, (rows, cols), p.jacobian(z))
        release_cols = p._release_columns()[:2 * T.NX + 1]
        for c in release_cols[::7].tolist() + [p.idt(1)]:
            zp, zm = z.copy(), z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            fd = (p.constraints(zp)[row] - p.constraints(zm)[row]) / 2e-6
            self.assertLess(abs(fd - dense[row, c]) / max(1.0, abs(fd)), 1e-6, f"column {c}")
        grad = p.gradient(z)
        rng = np.random.default_rng(3)
        taus = p.off["tau"] + rng.choice(p.N * T.BODY, 20, replace=False)
        for c in np.r_[taus, p.off["dt"] + np.arange(3), release_cols[::11]]:
            zp, zm = z.copy(), z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            fd = (p.objective(zp) - p.objective(zm)) / 2e-6
            self.assertLess(abs(fd - grad[c]) / max(1.0, abs(fd)), 1e-6, f"column {c}")

    @staticmethod
    def with_end_keyframe(config):
        config["keyframes"].append({"file": "configs/experiments/the_final_resting_one.json", "knot": "end",
                                    "weight": 1.0, "placement": "free"})
        return config

    def test_an_end_keyframe(self):
        """A keyframe at the last knot: with placement free its pull ignores where the robot stands
        and faces; the initial guess keeps the throw of the three-keyframe guess and then arrives
        at the end keyframe's pose."""
        config = self.with_end_keyframe(self.bare(T.default_config()))
        self.few_knots(config)
        p = T.ThrowProblem(T.ThrowModel(self.cradle, config), config)
        self.assertEqual(p.keyframe_knots, (0, p.na, p.r, p.N))
        np.testing.assert_array_equal(p.prior_w[-1][[0, 1, 3]], 0.0)
        z = T.initial_guess(p)
        X = p.unpack(z)[0]
        np.testing.assert_array_equal(X[:p.r + 1], self.problem.unpack(self.z)[0][:p.r + 1])
        np.testing.assert_allclose(X[p.N, 6:], p.keyframe_x[-1][6:], atol=1e-9)
        prior = p.objective_terms(z)["prior"]
        p.keyframe_x[-1] = p.keyframe_x[-1] + np.r_[0.3, -0.2, 0.0, 0.5, np.zeros(T.NX - 4)]
        self.assertEqual(p.objective_terms(z)["prior"], prior)
        grad = p.gradient(z)
        for c in p.ix(p.N):
            zp, zm = z.copy(), z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            fd = (p.objective(zp) - p.objective(zm)) / 2e-6
            self.assertLess(abs(fd - grad[c]) / max(1.0, abs(fd)), 1e-6, f"column {c}")

    @staticmethod
    def at_rest(config):
        config["finish"].update(max_speed={"pelvis_m_s": 0.05, "pelvis_rad_s": 0.1, "joints_rad_s": 0.1},
                                max_sole_height_m=0.002, cop_margin_m=0.025)
        return config

    def test_an_end_at_rest(self):
        """finish.max_speed, max_sole_height_m and cop_margin_m. Null adds nothing; on (the
        default), the last step bounds every coordinate's speed, every sole point at x_N stays on the
        floor and each loaded foot's centre of pressure stays inside all four edges of its sole
        (the toe too), and the derivatives of those rows match finite differences."""
        p0, z = self.problem, self.z
        config = self.at_rest(self.bare(T.default_config()))
        self.few_knots(config)
        p = T.ThrowProblem(self.model, config)
        N = p.N
        old, new = ({b["kind"]: b for b in q.blocks if b["k"] == q.N} for q in (p0, p))
        self.assertEqual(p.n, p0.n)
        self.assertEqual(p.m_rows, p0.m_rows + 6 + 2)            # pelvis speeds; a toe row per foot
        self.assertEqual((old["final"]["size"], new["final"]["size"]), (1, 7))
        self.assertEqual(new["settle"]["size"], old["settle"]["size"] + 2)
        rows = slice(new["final"]["start"] + 1, new["final"]["start"] + 7)
        np.testing.assert_array_equal(p.cu[rows], [0.05] * 3 + [0.1] * 3)
        np.testing.assert_array_equal(p.cl[rows], [-0.05] * 3 + [-0.1] * 3)
        X, _, _, _, _, dt = p.unpack(z)
        np.testing.assert_allclose(p.constraints(z)[rows], (X[N, :6] - X[N - 1, :6]) / dt[2], rtol=1e-12)
        vel = slice(new["vel"]["start"], new["vel"]["start"] + T.BODY)
        np.testing.assert_array_equal(p0.cu[old["vel"]["start"]:old["vel"]["start"] + T.BODY], 1.0)
        np.testing.assert_array_equal(p.cu[vel], np.minimum(1.0, 0.1 / self.model.v_max))
        z_rows = slice(new["feet"]["start"], new["feet"]["start"] + p.nc)       # a foot block starts with z
        np.testing.assert_array_equal(p0.cu[old["feet"]["start"]:old["feet"]["start"] + p.nc], np.inf)
        np.testing.assert_array_equal(p.cu[z_rows], 0.002)
        x = self.model.corner_local[:p.per_foot, 0]
        toe = [row for row in p.end_margin_coef                     # the left foot's front-edge row
               if np.allclose(row[:p.per_foot], x.max() - 0.025 - x) and not row[p.per_foot:].any()]
        self.assertEqual(len(toe), 1)
        self.assertEqual(len(p.end_margin_coef), len(p.margin_coef) + 2)
        rows_, cols_ = p.jacobianstructure()
        dense = np.zeros((p.m_rows, p.n))
        np.add.at(dense, (rows_, cols_), p.jacobian(z))
        checked = np.zeros(p.m_rows, dtype=bool)
        for b in (new["final"], new["settle"], new["vel"], new["feet"]):
            checked[b["start"]:b["start"] + b["size"]] = True
        it, i_f = p.isettle()
        for c in np.r_[p.ix(N - 1)[[0, 2, 3, 7, 20]], p.ix(N)[[1, 4, 5, 12, 30]], p.idt(2), i_f[2::9]]:
            zp, zm = z.copy(), z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            fd = (p.constraints(zp) - p.constraints(zm)) / 2e-6
            err = np.abs(fd - dense[:, c]) / np.maximum(1.0, np.abs(fd))
            self.assertLess(err[checked].max(), 1e-6, f"column {c}")

    @staticmethod
    def stoppable(config):
        """An end at rest that holds over the last 3 knots, and the capture point inside the feet over
        the last 4 (the default finish, on few knots)."""
        config = ThrowOptimizationTests.at_rest(ThrowOptimizationTests.with_end_keyframe(config))
        config["finish"].update(rest_knots=3, capture_knots=4, capture_margin_m=0.025)
        return config

    def test_a_follow_through_that_can_stop(self):
        """finish.rest_knots: the at-rest rows (speeds, flat feet, CoM speed) hold over the last knots.
        finish.capture_knots: there the capture point p_cap = c + cdot sqrt(z_c / g) is a weighted mean of
        support vertices on the floor, each sole's outline shrunk by capture_margin_m. The rows'
        derivatives match finite differences. A config without the keys has neither."""
        config = self.stoppable(self.bare(T.default_config()))
        self.few_knots(config, follow=6)
        tm = T.ThrowModel(self.cradle, config)
        p = T.ThrowProblem(tm, config)
        N = p.N
        self.assertEqual([b["k"] for b in p.blocks if b["kind"] == "final"], [N - 2, N - 1, N])
        self.assertEqual([b["k"] for b in p.blocks if b["kind"] == "capture"], [N - 3, N - 2, N - 1, N])
        self.assertEqual([b["k"] for b in self.problem.blocks if b["kind"] in ("final", "capture")], [self.problem.N])
        self.assertEqual(self.problem.off["beta"], self.problem.n)          # no weights without the key
        vel = {b["k"]: b["start"] for b in p.blocks if b["kind"] == "vel"}
        feet = {b["k"]: b["start"] for b in p.blocks if b["kind"] == "feet"}
        for k in (N - 3, N - 2, N):
            at_rest = k > N - 3
            self.assertEqual(bool((p.cu[vel[k]:vel[k] + T.BODY] < 1.0).all()), at_rest, f"knot {k}")
            self.assertEqual(bool((p.cu[feet[k]:feet[k] + p.nc] == 0.002).all()), at_rest, f"knot {k}")
        for foot in (range(0, p.per_foot), range(p.per_foot, p.nc)):            # the shrunk outlines
            edges = ConvexHull(tm.corner_local[list(foot), :2]).equations
            mine = np.array(p.sup_body) == tm.corner_body[foot[0]]
            inside = -(p.sup_local[mine, :2] @ edges[:, :2].T + edges[:, 2])
            np.testing.assert_allclose(inside.min(axis=1), 0.025, atol=1e-9)    # each vertex on a shrunk edge
        z = T.initial_guess(p)
        X, _, _, _, _, dt = p.unpack(z)
        KT = p._kinematic_terms(X, False)
        com = lambda k: tm.fk(X[k], com=True).subtree_com[tm.pelvis].copy()
        c = com(N - 1)
        p_cap, _, _ = p.capture_point(N - 1, KT, dt)
        np.testing.assert_allclose(p_cap, c[:2] + (com(N) - com(N - 2))[:2] / (2 * dt[2]) * np.sqrt(c[2] / tm.g), atol=1e-12)
        rows_, cols_ = p.jacobianstructure()
        dense = np.zeros((p.m_rows, p.n))
        np.add.at(dense, (rows_, cols_), p.jacobian(z))
        checked = np.zeros(p.m_rows, dtype=bool)
        for b in p.blocks:
            if b["kind"] in ("final", "capture", "vel", "feet") and b["k"] >= N - 4:
                checked[b["start"]:b["start"] + b["size"]] = True
        for col in np.r_[p.ix(N - 4)[[0, 9]], p.ix(N - 3)[[1, 4, 20]], p.ix(N - 1)[[2, 3, 12]], p.ix(N)[[0, 5, 30]],
                         p.idt(2), p.ibeta(N - 3)[[0, 5, 7]], p.ibeta(N)[[2, 11]]]:
            zp, zm = z.copy(), z.copy()
            zp[col] += 1e-6
            zm[col] -= 1e-6
            fd = (p.constraints(zp) - p.constraints(zm)) / 2e-6
            err = np.abs(fd - dense[:, col]) / np.maximum(1.0, np.abs(fd))
            self.assertLess(err[checked].max(), 1e-6, f"column {col}")

    def test_every_edge_of_a_moving_foot_holds_its_centre_of_pressure(self):
        """The moving feet's centre-of-pressure rows cover every edge of each foot's outline but the
        front one: 5 per foot with the default points (before 2026-11-13 only the first 6 rows were
        built, which left 4 edges of the right foot free)."""
        p = self.problem
        self.assertEqual(len(p.motion_margin_coef), 10)
        self.assertEqual(int(p.motion_margin_coef[:, p.per_foot:].any(axis=1).sum()), 5)
        for k in (0, 1, p.N - 1):
            self.assertEqual(sum(kind == "margin" for kind, _ in p._feet_columns(k)[2]), 10)

    def test_a_foot_lifts_before_it_moves(self):
        """feet.lift_to_move: a sole point of a foot that carries no weight moves at most s_0 a step on
        the floor and k_lift times its height more above it; a foot with exempt_share of the weight
        may pivot on the floor. Null builds no such rows."""
        p, tm = self.problem, self.model
        self.assertEqual(p.lift[:2], (0.003, 3.0))
        self.assertAlmostEqual(p.lift[2], (2 * tm.circle_r) ** 2 / 0.05)
        X, Tq, F, L, hold, dt = p.unpack(self.z)
        KT = p._kinematic_terms(X, False)
        k, c = 2, 1                                     # a point of the left foot, the step into knot 2
        row = p._feet_columns(k)[2].index(("lift", c))

        def value(height, step, load):
            terms = [dict(e) for e in KT]
            before, after = KT[k - 1]["P"].copy(), KT[k - 1]["P"].copy()
            before[c, 2] = after[c, 2] = height
            after[c, 0] += step
            terms[k - 1]["P"], terms[k]["P"] = before, after
            forces = F.copy()
            forces[k - 1:k + 1, :p.per_foot, 2] = load / p.per_foot      # the left foot's share at both knots
            return p._feet_block(k, terms, forces, False)[0][row]

        self.assertGreater(value(0.0, 0.010, 0.0), 0.0)       # slides 1 cm along the floor: no
        self.assertLess(value(0.0, 0.002, 0.0), 0.0)          # creeps 2 mm: yes
        self.assertLess(value(0.02, 0.060, 0.0), 0.0)         # 2 cm up, 6 cm: yes
        self.assertGreater(value(0.02, 0.070, 0.0), 0.0)      # 2 cm up, 7 cm: no
        self.assertLess(value(0.0, 0.100, 0.05), 0.0)         # a foot with 5 % of the weight pivots
        config = self.bare(T.default_config())
        config["feet"]["lift_to_move"] = None
        self.few_knots(config)
        off = T.ThrowProblem(self.model, config)
        self.assertNotIn(("lift", c), off._feet_columns(k)[2])
        self.assertEqual(off.m_rows, p.m_rows - p.N * p.nc)

    def test_the_start_stands_flat_with_the_shot_at_the_neck(self):
        """start.feet_flat and rules.shot_at_neck_m: x_0 stands on two flat soles (three points of each
        held on the floor), the shot starts within shot_at_neck_m of the neck, and at every later
        carried knot its height above the neck is measured against x_0's. Both off (the runs before
        2026-11-24), x_0's soles are only above the floor and the heights are measured against the
        start keyframe's."""
        p, tm = self.problem, self.model
        X = p.unpack(self.z)[0]
        KT, g = p._kinematic_terms(X, False), p.constraints(self.z)
        feet = next(b for b in p.blocks if b["kind"] == "feet" and b["k"] == 0)      # its first rows: heights
        pinned = [c for c in range(p.nc) if tm.points[c % p.per_foot] in ("heel+y", "heel-y", "tip+y")]
        self.assertEqual(len(pinned), 6)
        np.testing.assert_array_equal(p.cu[feet["start"] + np.array(pinned)], 0.0)
        put = {b["k"]: b for b in p.blocks if b["kind"] == "put"}
        self.assertEqual(p.cu[put[0]["start"] + 1], p.shot_at_neck)
        self.assertAlmostEqual(g[put[0]["start"] + 1], KT[0]["put"][2], places=12)          # from the neck
        self.assertAlmostEqual(g[put[2]["start"]], KT[2]["put"][0] - KT[0]["put"][0], places=12)
        self.assertIn(p.ix(0)[tm.hand_x[0]], put[2]["cols"])                              # x_0 moves it
        old = self.few_knots(self.bare(T.default_config()))
        old["start"]["feet_flat"], old["rules"]["shot_at_neck_m"] = False, None
        q = T.ThrowProblem(tm, old)
        feet = next(b for b in q.blocks if b["kind"] == "feet" and b["k"] == 0)
        self.assertTrue(np.isinf(q.cu[feet["start"]:feet["start"] + q.nc]).all())
        put = next(b for b in q.blocks if b["kind"] == "put" and b["k"] == 2)
        self.assertAlmostEqual(q.cl[put["start"]], tm.start_height_above_neck - old["rules"]["neck_drop_tolerance_m"])

    def test_the_sole_points_are_the_real_foot(self):
        """A foot with its heel up stands on the front edge of its sole, as the keyframes have it
        (Soles' toe): at any heel lift the foot mesh stays within a millimetre of the
        plan's lowest sole point (the points of earlier runs, 38 mm further back, let it sink up to
        34 mm). The centre-of-pressure rows follow the tapered outline: a moving foot may load
        the middle of its front edge but not an end of it."""
        from src.utils import mesh_vertices
        tm, p = self.model, self.problem
        points = list(tm.points)
        for i, (side, geom) in enumerate((("left", tm.kin.left_foot_geom_id), ("right", tm.kin.right_foot_geom_id))):
            local = tm.corner_local[i * p.per_foot:(i + 1) * p.per_foot]
            self.assertAlmostEqual(local[points.index("tip"), 0], tm.soles.toe[side][0], places=9)
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, tm.m.geom_quat[geom])
            mesh = mesh_vertices(tm.m, geom) @ rot.reshape(3, 3).T + tm.m.geom_pos[geom]
            for lift in np.radians([5.0, 20.0, 40.0, 60.0]):
                pitch = np.array([[np.cos(lift), 0, np.sin(lift)], [0, 1, 0], [-np.sin(lift), 0, np.cos(lift)]])
                gap = (mesh @ pitch.T)[:, 2].min() - (local @ pitch.T)[:, 2].min()
                self.assertGreater(gap, -0.001, f"{side} foot, heel up {np.degrees(lift):.0f} deg")
        moving = p.motion_margin_coef
        rows = moving[:, :p.per_foot][np.abs(moving[:, :p.per_foot]).sum(axis=1) > 0]   # the left foot's rows
        self.assertTrue((rows[:, points.index("tip")] >= 0.0).all())
        self.assertTrue((rows[:, points.index("tip+y")] < 0.0).any() and (rows[:, points.index("tip-y")] < 0.0).any())

    def test_playback_turns_the_pelvis_back_to_its_planned_heading(self):
        """pd.heading_feedback: a pelvis turned away from the plan's heading gets a hip yaw torque on
        each foot the plan stands on an area of its sole that turns it back (the pelvis feels minus
        the hip yaw torque), sized by that joint's own PD gain; the other joints, and a run with it
        at 0, get none."""
        import tempfile
        from src.configuration import load_optimization
        from src.playback import PlanFollower
        on, off = load_optimization()["playback"], load_optimization()["playback"]
        off["pd"]["heading_feedback"] = 0.0
        with tempfile.TemporaryDirectory() as run_dir:
            T.save_solution(self.problem, self.z, run_dir)
            followers = [PlanFollower(run_dir, c) for c in (on, off)]
        f = followers[0]
        t = 0.5 * f.t_end
        k = int(np.clip(np.searchsorted(f.support_t, t) - 1, 0, len(f.support) - 1))
        support = f._plan_support(t)
        loaded = [j for side, j in (("left", f.hip_yaw[0]), ("right", f.hip_yaw[1])) if all(support[side][1])]
        self.assertTrue(loaded)

        def pose(g, turn):
            g.data.qpos[:] = g.plan["qpos"][k]
            yaw, pitch, roll = quat_to_euler(g.data.qpos[3:7])
            g.data.qpos[3:7] = euler_to_quat(yaw + turn, pitch, roll)
            g.data.qvel[:] = 0.0
            mujoco.mj_forward(g.model, g.data)
            g.data.time = g.hold_s + t

        pose(f, 0.0)
        straight = f._heading_torques(t, support)
        pose(f, 0.1)                                     # the pelvis turned 0.1 rad further than planned
        turned = f._heading_torques(t, support)
        expected = np.zeros_like(turned)
        expected[loaded] = 0.1 * f.kp[loaded]            # a positive hip yaw torque turns the pelvis back
        np.testing.assert_allclose(turned - straight, expected, rtol=1e-9, atol=1e-9)
        taus = []
        for g in followers:
            pose(g, 0.1)
            taus.append(g.torques())
        gap = taus[0] - taus[1]                          # all actuators, the fingers too
        np.testing.assert_allclose(gap[:T.BODY], turned, rtol=1e-12, atol=1e-9)   # only the heading term
        np.testing.assert_array_equal(gap[T.BODY:], 0.0)

    def test_playback_keeps_one_com_and_pushes_only_where_a_foot_can(self):
        """The CoM feedback measures and tracks the robot's own CoM throughout: the shot leaving the
        hand changes neither (the earlier switch to and from robot + shot read as a jump of about
        150 m/s). An ankle pushes only along the directions the sole points its foot's plan loads span:
        a flat foot both ways, a foot on the front edge of its sole sideways only, a foot on its tip
        not at all, and only a foot on an area of its sole gets heading feedback."""
        import tempfile
        from src.playback import PlanFollower
        with tempfile.TemporaryDirectory() as run_dir:
            T.save_solution(self.problem, self.z, run_dir)
            f = PlanFollower(run_dir)
        m, d, kin, t, r = f.model, f.data, f.kin, f.plan["t"], self.problem.r
        for k in (r - 1, r):                             # the reference is the robot's CoM on both sides of the release
            d.qpos[:] = f.plan["qpos"][k]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            np.testing.assert_allclose(f.com_ref(t[k]), d.subtree_com[kin.pelvis_id][:2], atol=1e-12)
        mujoco.mj_forward(m, d)
        support = f._plan_support(t[r])
        f.ctrl.released = False
        carried = f._balance_torques(t[r], support)
        f.ctrl.released = True                           # the shot leaves the hand: nothing jumps
        np.testing.assert_array_equal(f._balance_torques(t[r], support), carried)
        points, k = list(self.model.points), 1
        per = len(points)
        for loaded, expected in ((points, (True, True)), (["tip+y", "tip-y", "tip"], (False, True)), (["tip"], (False, False))):
            f.plan["forces"][k, per:, 2] = [100.0 if name in loaded else 0.0 for name in points]   # the right foot
            f._plan_references(t)
            self.assertEqual(f.support[k]["right"][1], expected, loaded)
        np.testing.assert_array_equal(f._heading_torques(t[k], f.support[k])[f.hip_yaw[1]], 0.0)

    def test_playback_fingers_push_with_the_plans_forces(self):
        """While the plan carries the shot each finger and the thumb get the motor torques J^T f of
        the plan's push on the shot, about the angles at which they touch it in the measured hold."""
        import tempfile
        from src.playback import PlanFollower
        with tempfile.TemporaryDirectory() as run_dir:
            T.save_solution(self.problem, self.z, run_dir)
            f = PlanFollower(run_dir)
        m, d, kin = f.model, f.data, f.kin
        t = 0.5 * f.t_release
        i, body, normal, dofs, motors = next(w for w in f.walls if "thumb" in m.body(w[1]).name)
        rot = d.xmat[kin.right_wrist_body_id].reshape(3, 3)
        lam = np.interp(t, f.plan["t"][:self.problem.r], f.plan["cradle_forces"][:, i])
        self.assertGreater(lam, 0.0)
        shot = d.qpos[kin.shot_qpos_adr:kin.shot_qpos_adr + 3]
        jac = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jac, None, shot - f.shot_radius * (rot @ normal), body)
        np.testing.assert_allclose(f._grip_torques(t)[motors], jac[:, dofs].T @ (lam * rot @ normal), rtol=1e-12)

    def test_playback_balances_into_a_stance_for_the_feet_where_they_are(self):
        """While the plan runs the pd tracker follows it; when it ends the end stance is solved
        again for the feet where they are (solve_stance: both flat on their spots, left_share of the
        weight on the left foot, the plan's last upper body), and whole-body balance follows a path
        from the current state, its velocity included, into that stance at rest after ease_s. (The
        small test plan does not end standing, so its last upper body is the end keyframe's.)"""
        import tempfile
        from src.dynamics import keyframe_poses
        from src.playback import PlanFollower
        from src.stance import foot_targets
        with tempfile.TemporaryDirectory() as run_dir:
            T.save_solution(self.problem, self.z, run_dir)
            f = PlanFollower(run_dir)
        m, d, kin = f.model, f.data, f.kin
        d.time = f.hold_s + 0.5 * f.t_end
        f.torques()
        self.assertIsNone(f.finish_report)
        stance = keyframe_poses(m, ["configs/experiments/the_final_resting_one.json"])[0]
        f.plan["qpos"][-1][kin.act_qpos_adr[:T.BODY]] = stance[kin.act_qpos_adr[:T.BODY]]
        d.qpos[:] = stance                              # two flat feet, moved 4 cm and turned 0.2 rad
        d.qpos[0] += 0.04
        yaw, pitch, roll = quat_to_euler(d.qpos[3:7])
        d.qpos[3:7] = euler_to_quat(yaw + 0.2, pitch, roll)
        d.qvel[:] = 0.0
        d.qvel[0] = 0.1                                 # still moving
        mujoco.mj_forward(m, d)
        feet = foot_targets(f.soles, d)
        q, tau, solved = f._stance_where_the_feet_are()
        self.assertTrue(solved)
        check = mujoco.MjData(m)
        check.qpos[:] = q
        mujoco.mj_forward(m, check)
        solved_feet = foot_targets(f.soles, check)
        for side, body in (("left", kin.left_foot_body_id), ("right", kin.right_foot_body_id)):
            np.testing.assert_allclose(solved_feet[side]["anchor"], feet[side]["anchor"], atol=0.002)
            self.assertLess(abs(solved_feet[side]["yaw"] - feet[side]["yaw"]), np.radians(0.5))
            self.assertLess(np.arccos(min(1.0, check.xmat[body][8])), np.radians(1.0))      # flat
        d.time = f.hold_s + f.t_end + 1e-3
        f.torques()
        self.assertEqual(f.finish_report["mode"], "balance")
        t0 = f.plan_time()
        q0, v0, _ = f.tracker.reference(t0)
        np.testing.assert_allclose(q0, d.qpos, atol=1e-12)
        np.testing.assert_allclose(v0, d.qvel[f.tracker.dofs], atol=1e-12)
        q1, v1, a1 = f.tracker.reference(t0 + f.finish["ease_s"] + 0.5)
        np.testing.assert_allclose(q1[:kin.shot_qpos_adr], q[:kin.shot_qpos_adr], atol=1e-6)
        np.testing.assert_array_equal(np.r_[v1, a1], 0.0)

    def test_progress_reports_leave_the_solve_unchanged(self):
        """With one BLAS thread (as optimize runs its starts) the two solves are bit-identical; with
        several, even two quiet solves differ by about 1e-8, hence the tolerance."""
        p = self.problem
        rounds = [dict(r, max_iter=2) for r in p.cfg["rounds"][:2]]
        quiet = T.solve(p, self.z, rounds, say=None)[0]
        lines, steps = [], []
        z, _, history = T.solve(p, self.z, rounds, say=lines.append, step=lambda *v: steps.append(v))
        np.testing.assert_allclose(z, quiet, rtol=0, atol=1e-6)
        self.assertEqual(len(lines), 2 * len(rounds))
        self.assertEqual([s[:2] for s in steps], [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)])
        self.assertAlmostEqual(steps[-1][2], history[-1]["distance_m"], places=4)

    def test_playback_marks_the_landing_and_the_shot_rolls_to_a_stop(self):
        """The released shot has landed once its centre is within judging.landing_height_m of resting
        on the floor; the landing mark goes there, and the shot rolls on over the scene's landing
        ground and stops. The contact check holds the floor to its own limit (a landing shot sinks a
        few mm) and the robot still to 1 mm."""
        import tempfile
        from src.playback import PlanFollower, show_landing_mark
        from src.shot import ContactPhysicsError
        with tempfile.TemporaryDirectory() as run_dir:
            T.save_solution(self.problem, self.z, run_dir)
            follower = PlanFollower(run_dir)
        m, kin, contact = follower.model, follower.kin, follower.ctrl.shot_contact
        floor = contact.radius_m                               # the centre's height when resting
        self.assertFalse(follower._landing(np.array([4.0, 0.0, floor + 0.003])))
        self.assertTrue(follower._landing(np.array([4.0, 0.0, floor + 0.0015])))
        self.assertTrue(follower._landing(np.array([4.0, 0.0, floor - 0.002])))    # sunk into the ground
        sites = [m.site(name).id for name in ("landing_mark", "landing_post")]
        self.assertTrue((m.site_rgba[sites, 3] == 0.0).all())                       # hidden until a landing
        show_landing_mark(m, np.array([4.2, -1.1]))
        np.testing.assert_allclose(m.site_pos[sites, :2], [[4.2, -1.1], [4.2, -1.1]])
        self.assertTrue((m.site_rgba[sites, 3] == 1.0).all())
        show_landing_mark(m, None)
        self.assertTrue((m.site_rgba[sites, 3] == 0.0).all())
        sink = {"robot_penetration_m": 0.0, "floor_penetration_m": 0.004, "worst_robot_geom": None}
        contact.check(sink)
        with self.assertRaises(ContactPhysicsError):
            contact.check(dict(sink, floor_penetration_m=0.02))
        with self.assertRaises(ContactPhysicsError):
            contact.check(dict(sink, robot_penetration_m=0.0015, worst_robot_geom=contact.hand_geoms[0]))
        d = mujoco.MjData(m)                                   # a shot landing 4 m out, as the throws do
        a, v = kin.shot_qpos_adr, kin.shot_dof_adr
        d.qpos[a:a + 3] = [4.0, 0.0, floor + 0.005]
        d.qvel[v:v + 3] = [4.0, -1.0, -6.0]
        for _ in range(2000):                                  # 1 s
            mujoco.mj_step(m, d)
        self.assertLess(np.linalg.norm(d.qpos[a:a + 2] - [4.0, 0.0]), 1.0)          # it rolled a short way
        self.assertLess(np.linalg.norm(d.qvel[v:v + 3]), 0.05)                       # and stopped


if __name__ == "__main__":
    unittest.main()
