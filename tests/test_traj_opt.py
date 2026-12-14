"""Whole-body trajectory optimization (src/traj_opt.py): model terms, derivatives, ballistics."""

import tempfile
import unittest
from copy import deepcopy

import mujoco
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import ConvexHull

from src import traj_opt as T
from src.shot import ballistic_flight
from src.utils import euler_to_quat, quat_to_euler

# v12's contact scales and recovery caps, off in optimization.yaml since 2026-12-14: the tests of
# those features switch them on with these.
SCALED = {"slip": 1.0e5, "complementarity": 1.0e2, "capture_complementarity": 1.0e2, "friction": 1.0e2}
RECOVERY = {"fraction": 0.78, "by_joint": [["ankle", 0.55], ["torso", 0.75], ["shoulder", 0.72],
                                           ["elbow", 0.68], ["wrist", 0.68]], "ramp_fraction": 0.25}


class ContactScalingTests(unittest.TestCase):
    def test_synthetic_rows_and_solver_feasibility(self):
        # Exercise the actual row mapper and solver interface without needing a robot state.
        p = object.__new__(T.ThrowProblem)
        p.cfg = T.default_config()
        p.cfg["solver"]["contact_scaling"] = dict(SCALED)
        p.kind = "max_distance"
        p.blocks = [{"kind": "feet", "k": 1, "start": 0, "size": 3},
                    {"kind": "capture", "k": 2, "start": 3, "size": 5}]
        p._feet_columns = lambda k: (None, None, [("z", 0), ("comp", 0), ("slip", 0)])
        p.m_rows = 8
        p.jac_rows = np.array([0, 1, 2, 2, 3, 4, 5, 6, 7])
        p.cl = np.array([0., -np.inf, -np.inf, 0., 0., 0., -np.inf, -np.inf])
        p.cu = np.array([np.inf, 0., 0., 0., 0., 0., 0., 0.])
        p.lb, p.ub = np.array([-1.]), np.array([1.])
        p._scale_contact_rows()
        np.testing.assert_array_equal(p.row_scale, [1, 100, 1e5, 1, 1, 1, 100, 100])
        np.testing.assert_array_equal(p.jac_scale, p.row_scale[p.jac_rows])
        for rnd in p.cfg["rounds"]:
            p.set_round(rnd)
            self.assertAlmostEqual(p.cu[1], 100 * rnd["complementarity"])
            self.assertAlmostEqual(p.cu[2], 1e5 * rnd["slip"])
            np.testing.assert_allclose(p.cu[6:], 100 * rnd["complementarity"])
        g = np.zeros(8)
        jac = np.arange(1., 10.)
        p.evaluate = lambda z, want_jac: (g, jac if want_jac else None)
        z = np.zeros(1)
        np.testing.assert_array_equal(p.jacobian(z), jac * p.jac_scale)
        self.assertTrue(p.contact_feasibility(z)["valid"])
        for name, row in (("complementarity", 1), ("slip", 2), ("capture_complementarity", 7)):
            g[:] = 0
            g[row] = (p.cu[row] + 2e-4) / p.row_scale[row]
            self.assertAlmostEqual(p.worst_violation(z), 2e-4, places=12)
            self.assertFalse(p.contact_feasibility(z)[name]["valid"])
            self.assertFalse(p.contact_feasibility(z)["valid"])
            g[row] = (p.cu[row] + 0.5e-4) / p.row_scale[row]
            self.assertTrue(p.contact_feasibility(z)["valid"])
        g[7] = np.nan
        self.assertFalse(p.contact_feasibility(z)["valid"])
        self.assertEqual(p.worst_violation(z), float("inf"))

    def test_contact_scaling_config_validation(self):
        config = T.default_config()
        T.check_config(config)
        del config["solver"]["contact_scaling"]
        self.assertEqual(set(T.contact_scales(config).values()), {1.0})
        for bad in (0, -1, True, "100", float("inf"), float("nan")):
            config["solver"]["contact_scaling"] = {"slip": bad}
            with self.assertRaises(ValueError):
                T.check_config(config)
        for bad in (None, [], {"typo": 1}):
            config["solver"]["contact_scaling"] = bad
            with self.assertRaises(ValueError):
                T.check_config(config)



class CandidatePortfolioTests(unittest.TestCase):
    def test_candidate_settings(self):
        cfg = T.default_config()
        self.assertEqual(T.candidate_settings(cfg), (6, 0.25))
        self.assertEqual(T.candidate_settings({}), (1, 0.25))
        for count in (0, 21, True, 2.5, "6"):
            with self.assertRaises(ValueError):
                T.candidate_settings({"selection": {"candidate_count": count}})
        for sep in (0, -1, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                T.candidate_settings({"selection": {"candidate_min_separation": sep}})

    def test_candidate_portfolio_preserves_nominal_and_filters_alternatives(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        # z[0] is a motion coordinate; z[1] represents an independent feasibility flag.
        def unpack(z):
            X = np.zeros((3, 33))
            X[:, 0] = z[0]
            return X, np.full((2, 27), 0.1), None, None, np.ones(3)
        p = SimpleNamespace(cfg=T.default_config(), unpack=unpack, r=1,
                            tau_frac=np.ones(27), capture_knots=[],
                            worst_violation=lambda z: z[1])
        p.cfg["selection"]["screen_between_knots"] = False
        nominal = np.array([0., 0.])
        data = [(100., 1, np.array([0.02, 0.1])),        # infeasible
                (99., 2, np.array([0.03, 0.])),          # untrusted
                (98., 3, np.array([0.0001, 0.])),        # near nominal
                (97., 4, np.array([0.04, 0.])),          # best distinct feasible
                (97., 4, np.array([0.04, 0.])),          # duplicate archive entry
                (96., 5, np.array([0.0401, 0.])),        # near selected
                (95., 6, np.array([0.08, 0.])),
                (94., 7, np.array([0.12, 0.])),
                (93., 8, np.array([0.16, 0.]))]
        def timing(p, z):
            return {}, {"trusted": z[0] != 0.03, "dynamics_error": {"follow": abs(z[0] - 0.12)}}
        with patch.object(T, "timing", timing):
            result = T._candidate_portfolio(p, nominal, data, 4, 0.25)
            self.assertEqual([r[1] for r in result[:2]], [4, 7])
            self.assertEqual(len(result), 3)
            self.assertNotIn(result[-1][1], (1, 2, 3, 4, 5, 7))
            self.assertEqual(T._candidate_portfolio(p, nominal, data, 1, 0.25), [])
        np.testing.assert_array_equal(nominal, [0., 0.])

    def test_candidate_archive_only_keeps_final_round_feasible_iterates(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        cfg = T.default_config()
        rounds = [dict(r, max_iter=100) for r in cfg["rounds"][:2]]
        scripts = [[(0, 0, 100., 0.)], [(0, 0, 1., 0.), (1, 1, 200., 0.),
                   (0, 2, 300., 1.), (0, 10, 2., 0.)] +
                   [(0, i, float(i), 0.) for i in range(50, 80)]]
        p = SimpleNamespace(cfg=cfg, kind="max_distance", n=1, m_rows=1,
                            lb=np.array([-1e3]), ub=np.array([1e3]), cl=np.zeros(1), cu=np.ones(1),
                            prior_scale=1., rate_scale=1., log=[], iterations=0,
                            _x_dur=lambda z: (z, None), release=lambda z, _: {"distance": float(z[0])},
                            worst_violation=lambda z: 0., set_round=lambda *a, **k: None,
                            objective_terms=lambda z: {"distance": float(z[0]), "total": -float(z[0])})
        class FakeNLP:
            def __init__(self, **kwargs): self.steps = scripts.pop(0)
            def add_option(self, *args): pass
            def get_current_violations(self, **kwargs): return {"g_violation": np.array([self.v])}
            def get_current_iterate(self, **kwargs): return {"x": self.x}
            def solve(self, z, **kwargs):
                for mode, i, x, v in self.steps:
                    self.x, self.v = np.array([x]), v
                    p.iterations = i
                    p.on_iteration(mode, i, -x, v)
                return self.x, dict(status=0, status_msg="fake", mult_g=[], mult_x_L=[], mult_x_U=[])
        pool = []
        with patch.dict(sys.modules, {"cyipopt": SimpleNamespace(Problem=FakeNLP)}), \
                patch.object(T, "timing", lambda *args: ({}, {"trusted": True})):
            z, _, history = T.solve(p, np.zeros(1), rounds=rounds, say=None, candidate_pool=pool)
        self.assertEqual(float(z[0]), 79.)
        self.assertEqual(history[-1]["best_iteration"], 79)
        kept = {float(item[2][0]) for item in pool}
        self.assertTrue({1., 2., 79.} <= kept)  # early points survive the top-20 heap
        self.assertTrue({100., 200., 300.}.isdisjoint(kept))

class RobustPlanningTests(unittest.TestCase):
    def test_carry_clearance_bounds_and_release_row_order(self):
        from types import SimpleNamespace
        p = object.__new__(T.ThrowProblem)
        p.cfg, p.r = T.default_config(), 5
        p.cfg["clearance"]["carry_min_distance_m"] = .01
        names = ["legs", "right arm-trunk", "left arm-trunk", "arms", "arms-legs",
                 "right hand-shoulders", "shoulders-torso", "shot-body"]
        p.tm = SimpleNamespace(groups=[(name,) for name in names], group_margin=np.full(8, .005))
        groups, margins = p._clearance_bounds(p.r - 1)
        self.assertEqual(groups, list(range(8)))
        np.testing.assert_array_equal(margins, [.005, .01, .01, .01, .01, .01, .005, .01])
        for k in (p.r, p.r + 1):
            groups, margins = p._clearance_bounds(k)
            self.assertEqual(groups, list(range(7)))
            np.testing.assert_array_equal(margins, np.full(7, .005))
            KT = {k: {"clear": np.arange(8.), "Jclear": np.arange(16.).reshape(8, 2)}}
            g, jac = p._clear_block(KT, k, True)
            np.testing.assert_array_equal(g, np.arange(7.))
            np.testing.assert_array_equal(jac, KT[k]["Jclear"][:7])
        p.cfg["clearance"]["carry_min_distance_m"] = None
        np.testing.assert_array_equal(p._clearance_bounds(0)[1], np.full(8, .005))
        np.testing.assert_array_equal(p.tm.group_margin, np.full(8, .005))

    def test_clearance_report_is_unrounded_and_rejects_nonfinite(self):
        p = object.__new__(T.ThrowProblem)
        p.cfg = T.default_config()
        p.blocks = [{"kind": "clear", "start": 0, "size": 2},
                    {"kind": "dyn", "start": 2, "size": 1}]
        p.cl = np.array([.01, .005, 0.])
        p.row_scale = np.ones(3)
        g = np.array([.00995, .006, -1.])
        p.constraints = lambda z: g
        report = lambda: {"clearance_feasibility": p.clearance_feasibility(None)}
        self.assertTrue(T.clearance_feasibility_ok(p.cfg, report()))
        g[0] = .0098999999  # just beyond the 0.1 mm tolerance
        self.assertFalse(T.clearance_feasibility_ok(p.cfg, report()))
        g[0] = np.nan
        self.assertFalse(T.clearance_feasibility_ok(p.cfg, report()))
        self.assertFalse(T.clearance_feasibility_ok(p.cfg, {}))
        self.assertTrue(T.clearance_feasibility_ok({}, {}))

    def test_robust_settings_validate_and_inherit(self):
        from pathlib import Path
        from src.configuration import load_optimization, OPTIMIZATION_YAML
        for path in sorted((Path(OPTIMIZATION_YAML).parent / "experiments").glob("*.yaml")):
            cfg = T.check_config(load_optimization(path))
            self.assertEqual(T.clearance_settings(cfg), (None, .0001))
            self.assertEqual(T.target_final_rate_scale(cfg), .25)
            self.assertIsNone(cfg["limits"]["recovery_torque"])
        for key, bad in (("carry_min_distance_m", .001), ("carry_min_distance_m", .05),
                         ("carry_min_distance_m", float("nan")), ("max_violation_m", -1),
                         ("max_violation_m", True)):
            cfg = T.default_config()
            cfg["clearance"][key] = bad
            with self.assertRaises(ValueError):
                T.check_config(cfg)
        for bad in (True, -.1, 1.1, "0.25", float("nan")):
            cfg = T.default_config()
            cfg["objective"]["target_final_rate_scale"] = bad
            with self.assertRaises(ValueError):
                T.check_config(cfg)
        self.assertEqual(T.target_final_rate_scale({}), 0.)

    def test_e2_solver_uses_regularized_score_and_monotonic_rounds(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        for final_scale in (.25, 0.):
            cfg = T.default_config()
            cfg["objective"]["target_final_rate_scale"] = final_scale
            p = object.__new__(T.ThrowProblem)
            p.cfg, p.kind = cfg, "target_distance"
            p.contact_rows = {}
            p.n, p.m_rows = 1, 1
            p.lb, p.ub = np.zeros(1), np.ones(1)
            p.cl, p.cu = np.zeros(1), np.ones(1)
            p.log, p.iterations = [], 0
            p.worst_violation = lambda z: 0.
            # z=0 is cheaper in raw effort, z=1 smoother. At positive final
            # rate weight the latter must win nominal selection.
            p.objective = lambda z: float(1. + .1*z[0] + p.rate_scale*(1.-z[0]))
            p.objective_terms = lambda z: {"distance": 5.5, "total": p.objective(z)}
            class FakeNLP:
                def __init__(self, **kwargs): pass
                def add_option(self, *args): pass
                def get_current_violations(self, **kwargs): return {"g_violation": np.zeros(1)}
                def get_current_iterate(self, **kwargs): return {"x": self.x}
                def solve(self, z, **kwargs):
                    for i in range(2):
                        self.x = np.array([float(i)])
                        p.iterations = i
                        p.on_iteration(0, i, p.objective(self.x), 0.)
                    return self.x, dict(status=0, status_msg="fake", mult_g=[], mult_x_L=[], mult_x_U=[])
            pool = []
            with (patch.dict(sys.modules, {"cyipopt": SimpleNamespace(Problem=FakeNLP)}),
                  patch.object(T, "timing", lambda *args: ({}, {"trusted": True}))):
                z, _, hist = T.solve(p, np.zeros(1), say=None, candidate_pool=pool)
            self.assertEqual([r["rate_scale"] for r in hist],
                             [1., .5 if final_scale else .1, final_scale])
            self.assertEqual(hist[-1]["keyframe_scale"], 0.)
            self.assertEqual(float(z[0]), 1. if final_scale else 0.)
            self.assertEqual(max(pool, key=lambda item: item[0])[2][0], z[0])

    def test_regularized_effort_and_gradient_without_robot(self):
        p = object.__new__(T.ThrowProblem)
        p.cfg, p.kind = T.default_config(), "target_distance"
        p.N, p.r, p.nc, p.nw, p.time_unit = 6, 4, 2, 1, T.TIME_UNIT_S
        p.C = np.repeat(np.eye(3), 2, axis=0) / 2
        p.ds = p.C.sum(axis=1)
        p.off, p.n = {}, 0
        for name, size in (("x", 7*T.NX), ("tau", 6*T.BODY), ("f", 36), ("lam", 4), ("dur", 3)):
            p.off[name] = p.n
            p.n += size
        p.keyframe_knots, p.keyframe_x, p.prior_w = [0], [np.zeros(T.NX)], [np.ones(T.NX)]
        p.contact_rows = {}
        p.w_integral, p.w_release, p.w_recovery = 1., 0., 0.
        p.release = lambda X, dur: {"distance": 5.5}
        rng = np.random.default_rng(8)
        z = rng.uniform(-.1, .1, p.n)
        z[-3:] = np.array([.7, .2, 1.5]) / p.time_unit
        rnd = p.cfg["rounds"][-1]
        p.set_round(rnd, final=True)
        terms = p.objective_terms(z)
        self.assertEqual((p.prior_scale, p.rate_scale), (0., .25))
        self.assertGreater(terms["rate"], 0.)
        self.assertAlmostEqual(p.objective(z), terms["torque_integral"] + terms["rate"])
        grad = p.gradient(z)
        for c in range(p.n):
            zp, zm = z.copy(), z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            self.assertAlmostEqual(grad[c], (p.objective(zp)-p.objective(zm))/2e-6, places=7)
        p.cfg["objective"]["target_final_rate_scale"] = 0.
        p.set_round(rnd, final=True)
        self.assertEqual((p.prior_scale, p.rate_scale), (0., 0.))
        self.assertAlmostEqual(p.objective(z), terms["torque_integral"])
        p.kind = "max_distance"
        p.set_round(rnd, final=True)
        self.assertEqual((p.prior_scale, p.rate_scale), (rnd["keyframe_scale"], 1.))


class RecoveryRefinementTests(unittest.TestCase):
    def test_recovery_caps_are_time_based_and_preserve_strength(self):
        cfg = T.default_config()
        cfg["limits"]["recovery_torque"] = deepcopy(RECOVERY)
        names =["hip_pitch", "ankle_roll", "torso", "shoulder_pitch", "wrist_yaw"]
        progress = np.array([0., 0.125, 0.25, 0.8, 1.])
        for strength in (0.6, 0.8, 1.0):
            cfg["robot"]["motor_strength"] = strength
            base, caps, end = T.recovery_torque_caps(cfg, names, progress)
            np.testing.assert_allclose(base / strength, [.85, .60, .85, .80, .70])
            np.testing.assert_allclose(end / strength, [.78, .55, .75, .72, .68])
            np.testing.assert_allclose(caps[0], base)
            np.testing.assert_allclose(caps[1], (base + end) / 2)
            np.testing.assert_allclose(caps[2:], np.tile(end, (3, 1)))
            self.assertTrue(np.all(np.diff(caps, axis=0) <= 0.))
            self.assertTrue(np.all(caps <= strength))
        cfg["limits"]["torque_fraction_by_joint"].insert(0, ["hip", .4])
        base, caps, end = T.recovery_torque_caps(cfg, names, progress)
        np.testing.assert_allclose(caps[:, 0], .4)
        del cfg["limits"]["recovery_torque"]
        base, caps, end = T.recovery_torque_caps(cfg, names, progress)
        np.testing.assert_array_equal(caps, np.tile(base, (len(progress), 1)))
        np.testing.assert_array_equal(end, base)

    def test_actual_bounds_on_the_grid(self):
        from types import SimpleNamespace
        cfg = T.default_config()
        cfg["limits"]["recovery_torque"] = deepcopy(RECOVERY)
        p = object.__new__(T.ThrowProblem)
        p.cfg = cfg
        p.na, p.nb, p.nf = (cfg["time"]["knots"][s] for s in T.SEGMENTS)
        p.r, p.N = p.na + p.nb, p.na + p.nb + p.nf
        p.seg = np.repeat([0, 1, 2], [p.na, p.nb, p.nf])
        p.C = p._grid(cfg["time"]["fine"])
        p.ds = p.C[np.arange(p.N), p.seg]
        p.nc, p.nw = 14, 5
        p.mu, p.time_unit = cfg["feet"]["friction"], T.TIME_UNIT_S
        p.capture_knots, p.ns = list(range(p.N - cfg["finish"]["capture_knots"] + 1, p.N + 1)), 12
        p.tm = SimpleNamespace(names=["ankle_roll"] + ["hip_pitch"] * (T.BODY - 1),
                               q_lo=-np.ones(T.BODY), q_hi=np.ones(T.BODY), circle_r=1.,
                               caps=np.ones(p.nw), shot_weight=40.)
        p.off, n = {}, 0
        for name, size in (("x", (p.N + 1) * T.NX), ("tau", p.N * T.BODY),
                           ("f", p.N * p.nc * 3), ("lam", p.r * p.nw),
                           ("hold", T.BODY + p.nc * 3 + p.nw), ("settle", T.BODY + p.nc * 3),
                           ("dur", 3), ("beta", len(p.capture_knots) * p.ns)):
            p.off[name] = n
            n += size
        p.n = n
        for strength in (.6, .8, 1.):
            cfg["robot"]["motor_strength"] = strength
            p._bounds()
            for k in range(p.N):
                np.testing.assert_array_equal(p.ub[p.itau(k)], p.tau_caps[k])
                np.testing.assert_array_equal(p.lb[p.itau(k)], -p.tau_caps[k])
            np.testing.assert_allclose(p.ub[p.ihold()[0]], p.tau_frac)
            np.testing.assert_allclose(p.tau_caps[:p.r + 1], np.tile(p.tau_frac, (p.r + 1, 1)))
            np.testing.assert_allclose(p.ub[p.isettle()[0]], p.settle_tau_frac)
            np.testing.assert_allclose(p.tau_caps[-1, :2], strength * np.array([.55, .78]))
            self.assertAlmostEqual(p.ub[p.idur(2)] * p.time_unit, 1.70)   # the follow's knots reach 1.70 s
            # No change to effort normalization or definition, even with tighter caps.
            torques = np.full((p.N, T.BODY), .1)
            durations = np.array([.8, .3, 1.5])
            self.assertAlmostEqual(p.torque_integral(torques, durations), T.BODY * .01 * durations.sum())
        old_bounds = p.ub.copy()
        cfg["limits"]["recovery_torque"] = None
        p._bounds()
        changed = np.flatnonzero(p.ub != old_bounds)
        self.assertTrue(len(changed))
        self.assertTrue(set(changed) <= set(np.r_[np.concatenate([p.itau(k) for k in range(p.r, p.N)]), p.isettle()[0]]))

    def test_recovery_config_validation(self):
        for field, bad in (("fraction", 0), ("fraction", float("nan")),
                           ("ramp_fraction", 1.1), ("ramp_fraction", True),
                           ("by_joint", [["ankle", -1]]), ("by_joint", "ankle")):
            cfg = T.default_config()
            cfg["limits"]["recovery_torque"] = deepcopy(RECOVERY)
            cfg["limits"]["recovery_torque"][field] = bad
            with self.assertRaises(ValueError):
                T.check_config(cfg)
        for bad in (True, 1, 60, 3.5):
            cfg = T.default_config()
            cfg["finish"]["rest_knots"] = bad
            with self.assertRaises(ValueError):
                T.check_config(cfg)
        cfg = T.default_config()
        cfg["limits"]["recovery_torque"] = None
        del cfg["finish"]["rest_knots"]
        T.check_config(cfg)

    def test_sampled_residual_includes_release_and_uses_playback_torques(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from scipy.interpolate import CubicHermiteSpline
        # Linear joint motion, constant residual except for feedforward interpolation.
        t = np.array([0., .2, .3, .6])
        X = np.zeros((4, T.NX)); X[:, 6] = t
        V = np.zeros_like(X); V[:, 6] = 1.
        tau = np.zeros((3, T.BODY)); tau[:, 0] = [0., 1., 2.]
        F = np.zeros((3, 1, 3)); L = np.array([[3.], [5.]])
        seen = []
        def contact(f, lam):
            seen.append(None if lam is None else float(lam[0]))
            return np.zeros(T.NX), {}
        tm = SimpleNamespace(euler_rates=T.StanceModel.euler_rates, qpos=lambda x: x,
                             inverse=lambda q, v, a: a,
                             contact_terms=contact,
                             scale=lambda res, torque: res - np.r_[np.zeros(6), torque])
        p = SimpleNamespace(tm=tm, N=3, r=2, seg=np.array([0, 1, 2]),
                            unpack=lambda z: (X, tau, F, L, None), times=lambda d: t)
        with patch.object(T, "_pose_spline", return_value=CubicHermiteSpline(t, X, V)):
            report = T.sampled_dynamics(p, None)
        self.assertTrue(report["finite"])
        self.assertEqual(report["samples_per_interval"], 3)
        self.assertEqual(seen, [3.5, 4., 4.5, 5., 5., 5., None, None, None])
        self.assertAlmostEqual(report["phase_errors"]["strike"]["motors"], 1.75)
        self.assertAlmostEqual(report["phase_errors"]["follow"]["motors"], 2.)
        self.assertEqual(report["worst"]["interval"], 2)

    def test_euler_rate_conversion(self):
        x = np.zeros(T.NX); x[3:6] = [.7, .3, -.2]
        dx = np.linspace(-.5, .7, T.NX); ddx = np.linspace(.6, -.3, T.NX)
        v, a = T._tangent_rates(T.StanceModel, x, dx, ddx)
        h = 1e-5
        omega = lambda t: T.StanceModel.euler_rates(x + t * dx + .5 * t*t * ddx) @ (dx + t * ddx)[3:6]
        np.testing.assert_allclose(v[3:6], omega(0.))
        np.testing.assert_allclose(a[3:6], (omega(h) - omega(-h)) / (2*h), atol=1e-9)
        np.testing.assert_array_equal(v[6:], dx[6:])
        np.testing.assert_array_equal(a[6:], ddx[6:])


class ThrowOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cradle = T.measure_cradle()
        config = cls.bare(T.default_config())
        cls.few_knots(config)
        cls.model = T.ThrowModel(cls.cradle, config)
        cls.problem = T.ThrowProblem(cls.model, config)
        z = T.initial_guess(cls.problem)
        X, Tq, F, L, dur = cls.problem.unpack(z)
        rng = np.random.default_rng(0)
        F[:, :, 2] += 0.05                       # nonzero forces so that no term hides
        F[:, :, :2] += 0.01 * rng.standard_normal(F[:, :, :2].shape)
        L += 0.05
        cls.z = z

    @staticmethod
    def bare(config):
        """The throw without the end keyframe and the follow-through's finish options (two-foot share,
        end share, capture point, stance width; it still starts and ends at rest in still stances).
        The tests switch each on from here."""
        config["keyframes"] = [kf for kf in config["keyframes"] if kf["knot"] != "end"]
        config["finish"].update(recovery_knots=0, min_foot_share=None, end_left_share=None, capture_knots=0,
                                min_stance_width_m=None)
        return config

    @staticmethod
    def few_knots(config, follow=4):
        """A small problem (5 + 4 + follow knots) whose steps are still finer next to the release, so
        every derivative test runs through the grid too; its knots reach far enough for the phases'
        durations."""
        config["time"]["knots"] = {"turn": 5, "strike": 4, "follow": follow}
        config["finish"]["rest_knots"] = 2
        config["time"]["fine"] = {"ratio": 3.0, "into_strike": 2, "after_release": 1, "out_of_strike": 1}
        config["time"]["max_step_ms"] = {"turn": 250.0, "strike": 100.0, "follow": 400.0}
        return config

    def test_contact_scaling_preserves_formulation_and_continuation(self):
        """Compare the real sparse NLPs, including capture rows and E2's final regularized objective."""
        from copy import deepcopy
        for kind in ("max_distance", "target_distance"):
            config = self.few_knots(self.bare(T.default_config()), follow=6)
            config["feet"]["slip_reference_step_s"] = .02
            config["solver"]["contact_scaling"] = dict(SCALED)
            config["finish"].update(capture_knots=4, capture_margin_m=0.025)
            if kind == "target_distance":
                config = self.with_target(config, 3.5)
            unit = deepcopy(config)
            unit["solver"]["contact_scaling"] = {name: 1.0 for name in T.contact_scales(config)}
            tm = T.ThrowModel(self.cradle, config)
            original, scaled = T.ThrowProblem(tm, unit), T.ThrowProblem(tm, config)
            z = T.initial_guess(original)
            X, _, F, _, _ = original.unpack(z)
            F[:, :, 2] += 0.05  # exercise loaded contact derivatives
            X[2, 0] += 0.002
            for b in scaled.blocks:
                if b["kind"] == "feet" and b["k"] > 0:
                    k = b["k"]
                    _, pos, spec = scaled._feet_columns(k)
                    self.assertEqual(b["cols"][pos["dt"]], scaled.idur(scaled.seg[k - 1]))
                    for i, (kind_, _) in enumerate(spec):
                        self.assertEqual(np.count_nonzero((b["pr"] == i) & (b["pc"] == pos["dt"])),
                                         int(kind_ in ("slip", "lift")))
            for old, new in zip(original.jacobianstructure(), scaled.jacobianstructure()):
                np.testing.assert_array_equal(old, new)
            fixed_scale = scaled.row_scale.copy()
            self.assertEqual(len(scaled.contact_rows["friction"]), (scaled.N + 2) * scaled.nc)
            self.assertEqual(len(scaled.contact_rows["lift"]), scaled.N * len(scaled.outline))
            self.assertEqual(len(scaled.contact_rows["slip"]), scaled.N * scaled.nc)
            self.assertEqual(len(scaled.contact_rows["complementarity"]), scaled.N * scaled.nc)
            self.assertEqual(len(scaled.contact_rows["capture_complementarity"]), 4 * scaled.ns)
            for rnd in config["rounds"]:
                for problem in (original, scaled):
                    problem.set_round(rnd, final=rnd is config["rounds"][-1])
                np.testing.assert_array_equal(scaled.row_scale, fixed_scale)
                np.testing.assert_allclose(scaled.cl / fixed_scale, original.cl, rtol=1e-14, atol=0)
                np.testing.assert_allclose(scaled.cu / fixed_scale, original.cu, rtol=1e-14, atol=0)
                for name, indices in scaled.contact_rows.items():
                    budget = 0.0 if name in ("friction", "lift") else rnd["slip" if name == "slip" else "complementarity"]
                    np.testing.assert_allclose(scaled.cu[indices] / fixed_scale[indices], budget,
                                               rtol=1e-14, atol=0)
                np.testing.assert_allclose(scaled.constraints(z), fixed_scale * original.constraints(z))
                np.testing.assert_allclose(scaled.jacobian(z), scaled.jac_scale * original.jacobian(z))
                self.assertEqual(scaled.objective(z), original.objective(z))
                np.testing.assert_allclose(scaled.gradient(z), original.gradient(z))
                a, b = original.violations(z), scaled.violations(z)
                self.assertEqual(a.keys(), b.keys())
                np.testing.assert_allclose(list(a.values()), list(b.values()), rtol=1e-12, atol=1e-15)

    def test_contact_scaling_rejects_loaded_foot_slip(self):
        """A 2 mm move under 0.2 normalized load is below the old absolute tolerance but not the new one."""
        from unittest.mock import patch
        cfg = deepcopy(self.problem.cfg)
        cfg["feet"]["slip_reference_step_s"] = .02
        cfg["solver"]["contact_scaling"] = dict(SCALED)
        p = T.ThrowProblem(self.model, cfg)
        p.set_round(p.cfg["rounds"][-1])
        k, c = 2, 1
        X, _, F, _, dur = p.unpack(self.z)
        dur[p.seg[k - 1]] = p.slip_reference_step / p.ds[k - 1]  # exactly the reference step
        KT = p._kinematic_terms(X, False)
        before = KT[k - 1]["P"].copy()
        after = before.copy()
        before[c, 2] = after[c, 2] = 0.0
        after[c, 0] += 0.002
        KT[k - 1]["P"], KT[k]["P"] = before, after
        F = F.copy()
        F[k - 1:k + 1, c, 2] = 0.1
        local = p._feet_columns(k)[2].index(("slip", c))
        value = p._feet_block(k, KT, F, dur, False)[0][local]
        self.assertAlmostEqual(value, 8e-7, places=15)
        block = next(b for b in p.blocks if b["kind"] == "feet" and b["k"] == k)
        row = block["start"] + local
        # Isolate this constraint from unrelated violations in the initial guess.
        g = np.zeros(p.m_rows)
        g[row] = value
        with patch.object(p, "evaluate", return_value=(g, None)):
            report = p.contact_feasibility(self.z)
            self.assertFalse(report["valid"])
            self.assertFalse(report["slip"]["valid"])
            self.assertAlmostEqual(report["slip"]["max_excess"], 7.9e-7, places=15)
            self.assertAlmostEqual(report["slip"]["allowed_excess"], 1e-9, places=15)
            self.assertAlmostEqual(p.violations(self.z)["feet slip"], 7.9e-7, places=15)
            self.assertTrue(report["capture_complementarity"]["valid"])
        g[row] = np.nan
        with patch.object(p, "evaluate", return_value=(g, None)):
            report = p.contact_feasibility(self.z)
            self.assertFalse(report["valid"])
            self.assertIsNone(report["slip"]["max_excess"])
            self.assertEqual(p.worst_violation(self.z), float("inf"))

    def test_the_phases_last_what_the_solver_chooses(self):
        """time: the three phase durations are the time variables. Each knot interval takes a fixed
        share of its phase (finer next to the release: the turn's last steps shrink toward 1/ratio of
        its others, the follow's first is that fine and the next grows back), so the steps add up to
        the durations, and stretching one phase stretches only its own steps. A phase's upper bound
        is the tighter of time.durations_s and how far its knots reach at time.max_step_ms."""
        p = self.problem
        dur = np.array([0.6, 0.2, 0.8])
        steps = p.steps(dur)
        for s in range(3):
            self.assertAlmostEqual(steps[p.seg == s].sum(), dur[s], places=14)
        turn = 0.6 / (3 + 7 / 9 + 5 / 9)                  # the even steps; then 1 - 2/9 and 1 - 4/9 of them
        follow = 0.8 / (1 / 3 + 2 / 3 + 2)                # the fine step 1/3, the next 2/3, then even
        np.testing.assert_allclose(steps, [turn] * 3 + [turn * 7 / 9, turn * 5 / 9] + [0.05] * 4
                                   + [follow / 3, follow * 2 / 3, follow, follow], rtol=1e-12)
        np.testing.assert_allclose(p.steps(dur * [1.5, 1.0, 1.0]), np.where(p.seg == 0, 1.5, 1.0) * steps, rtol=1e-14)
        self.assertEqual(p._dur_ids((p.na - 1, p.na)), [p.idur(0), p.idur(1)])     # a knot between two phases
        self.assertEqual(p._dur_ids((p.na + 1,)), [p.idur(1)])
        time = p.cfg["time"]
        for s, name in enumerate(T.SEGMENTS):
            lo, hi = time["durations_s"][name]
            reach = 1e-3 * time["max_step_ms"][name] / p.C[p.seg == s, s].max()
            self.assertAlmostEqual(p.lb[p.idur(s)] * p.time_unit, lo, places=12)
            self.assertAlmostEqual(p.ub[p.idur(s)] * p.time_unit, min(hi, reach), places=12)
        short = self.few_knots(self.bare(T.default_config()))
        short["time"]["max_step_ms"]["turn"] = 35.0       # 5 turn steps of at most 35 ms: under its 0.25 s floor
        with self.assertRaises(ValueError):
            T.ThrowProblem(self.model, short)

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
        X, Tq, F, L, dur = p.unpack(self.z)
        k = 2
        dtl, dtr, _, _ = p.knot_dt(k, dur)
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
        sample = np.unique(np.r_[rng.choice(p.n, 120, replace=False), p.off["dur"] + np.arange(3)])
        clear_rows = np.zeros(p.m_rows, dtype=bool)
        for b in p.blocks:
            if b["kind"] == "clear":
                clear_rows[b["start"]:b["start"] + b["size"]] = True   # piecewise-smooth distances
        for c in sample:
            zp, zm = self.z.copy(), self.z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            fd = (p.constraints(zp) - p.constraints(zm)) / 2e-6
            err = np.abs(fd - dense[:, c]) / np.maximum(p.row_scale, np.abs(fd))
            self.assertLess(err[~clear_rows].max(), 1e-6, f"column {c}")
            self.assertLess(err[clear_rows].max(), 1e-2, f"column {c} (clearances)")

    def test_the_shoulders_are_kept_clear_of_the_hand_and_the_torso(self):
        """clearance: an arm group starts at the shoulder's yaw link, so two more groups keep the right
        forearm and hand off both shoulders' pitch and roll links, and each shoulder's roll link off the
        torso (MuJoCo skips only parent-child pairs, so a roll link and the torso collide). The carried
        shot's group stays last, for the stance grip. Every keyframe clears every body group."""
        from src.dynamics import keyframe_poses
        tm, m = self.model, self.model.m
        names = [g[0] for g in tm.groups]
        self.assertEqual(names[-1], "shot-body")
        self.assertIs(tm.grip_groups[0], tm.groups[-1])
        sides = lambda name: [{m.body(m.geom_bodyid[g]).name for g in side} for side in tm.groups[names.index(name)][1:3]]
        hand, shoulders = sides("right hand-shoulders")
        self.assertTrue({"right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link", "R_thumb_distal"} <= hand)
        self.assertFalse(any(n.startswith(("left_", "L_")) for n in hand))
        self.assertEqual(shoulders, {f"{s}_shoulder_{j}_link" for s in ("left", "right") for j in ("pitch", "roll")})
        self.assertEqual(sides("shoulders-torso"), [{"left_shoulder_roll_link", "right_shoulder_roll_link"}, {"torso_link"}])
        config = T.default_config()
        for q in keyframe_poses(T.load_scene(config), T.keyframe_files(config)):
            gaps, _ = tm.clearances(tm.fk(tm.pose(q)), False)
            self.assertGreaterEqual(gaps.min(), config["clearance"]["min_distance_m"])

    def test_the_self_distance_report_counts_the_pairs_physics_collides(self):
        """summary.json's self_distance: self_collision_pairs are the robot's geom pairs MuJoCo's own
        collision finds (in random poses, every robot contact outside one hand is one of them, and
        every one of them that overlaps is a contact), and the report's least distances, over all of
        them and over those no collision group covers, are the least at the knots."""
        from src.stance import self_collision_pairs
        from src.utils import descends
        tm, m = self.model, self.model.m
        pairs = self_collision_pairs(m, tm.pelvis)
        listed = set(map(tuple, pairs.tolist()))
        palms = [m.body(f"{side}_wrist_yaw_link").id for side in ("left", "right")]
        hand = [next((p for p in palms if descends(m, int(b), p)), -1) for b in m.geom_bodyid]
        robot = m.body_rootid[m.geom_bodyid] == tm.pelvis
        sim = tm.sim                              # the same scene with its contacts on (tm.m has them off)
        d, rng, fromto = mujoco.MjData(sim), np.random.default_rng(0), np.zeros(6)
        hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
                  and m.body_rootid[m.jnt_bodyid[j]] == tm.pelvis]
        for _ in range(60):
            d.qpos[:] = sim.qpos0
            d.qpos[m.jnt_qposadr[hinges]] = rng.uniform(*m.jnt_range[hinges].T)
            mujoco.mj_forward(sim, d)
            found = set(map(tuple, np.sort(d.contact.geom, axis=1).tolist()))
            self.assertLessEqual({(a, b) for a, b in found if robot[a] and robot[b] and (hand[a] < 0 or hand[a] != hand[b])},
                                 listed)
            self.assertLessEqual({(a, b) for a, b in listed if mujoco.mj_geomDistance(sim, d, a, b, 0.01, fromto) < -1e-3},
                                 found)
        p = self.problem
        X = p.unpack(self.z)[0]
        covered = {tuple(sorted(pair)) for _, A, B, _ in tm.groups for pair in zip(A.tolist(), B.tolist())}
        least = {"all_pairs": np.inf, "pairs_no_group_covers": np.inf}
        for k in range(p.N + 1):
            dk = tm.fk(X[k])
            for a, b in pairs.tolist():
                gap = mujoco.mj_geomDistance(m, dk, a, b, 1.0, fromto)
                for key in ("all_pairs", "pairs_no_group_covers")[:1 if (a, b) in covered else 2]:
                    least[key] = min(least[key], gap)
        report = T.summarize(p, self.z)["self_distance"]
        for key, gap in least.items():
            if gap < tm.horizon:
                self.assertAlmostEqual(report[key]["least_m"], gap, delta=1e-4)
            else:
                self.assertIsNone(report[key])

    def test_gradient_matches_finite_differences(self):
        """The objective's gradient, the torques and floor forces on both sides of the release among
        the columns checked: the rates skip the release step (knot r - 1 to r)."""
        p = self.problem
        X, Tq, F, _, _ = p.unpack(self.z)
        w = p.cfg["objective"]
        rate = sum((w["torque_rate"] * np.sum((Tq[k] - Tq[k - 1]) ** 2) + w["force_rate"] * np.sum((F[k] - F[k - 1]) ** 2))
                   / p.ds[k - 1] for k in range(1, p.N) if k != p.r)       # per unit of its phase's progress
        self.assertAlmostEqual(p.objective_terms(self.z)["rate"], rate, places=12)
        grad = p.gradient(self.z)
        rng = np.random.default_rng(2)
        release = np.r_[p.itau(p.r - 1)[::9], p.itau(p.r)[::9], p.iforce(p.r - 1)[2::9], p.iforce(p.r)[2::9]]
        for c in np.r_[rng.choice(p.n, 40, replace=False), p.off["dur"] + np.arange(3), p._release_columns()[:8], release]:
            zp, zm = self.z.copy(), self.z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            fd = (p.objective(zp) - p.objective(zm)) / 2e-6
            self.assertLess(abs(fd - grad[c]) / max(1.0, abs(fd)), 1e-6, f"column {c}")

    def test_release_flight_matches_ballistics(self):
        p, tm = self.problem, self.model
        X, _, _, _, dur = p.unpack(self.z)
        rel = p.release(X, dur)
        flight, land = ballistic_flight(rel["pos"], rel["vel"], tm.g, tm.shot_radius)
        self.assertAlmostEqual(rel["flight_s"], flight, places=12)
        np.testing.assert_allclose(rel["land"], land, atol=1e-12)
        impact = rel["pos"] + rel["vel"] * flight + 0.5 * tm.gravity * flight ** 2
        np.testing.assert_allclose(impact, [land[0], land[1], tm.shot_radius], atol=1e-12)
        self.assertAlmostEqual(rel["distance"], np.linalg.norm(land) - tm.circle_r, places=12)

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
        misspelt["keyframes"][-1]["knto"] = misspelt["keyframes"][-1].pop("knot")
        unknown_keyframe_key = T.default_config()
        unknown_keyframe_key["keyframes"][-1]["placement"] = "free"
        no_heel = T.default_config()
        no_heel["feet"]["points"] = ["tip+y", "tip-y", "tip"]
        too_few_follow = self.bare(T.default_config())
        too_few_follow["time"]["knots"]["follow"] = 2
        T.check_config(self.with_target(T.default_config(), 2.0))
        no_target = self.with_target(T.default_config(), None)
        behind_the_rim = self.with_target(T.default_config(), -1.0)
        unknown_kind = T.default_config()
        unknown_kind["objective"]["kind"] = "min_time"
        bad_time_w = T.default_config()
        bad_time_w["objective"]["recovery_time"] = -0.1
        bad_rate_w = T.default_config()
        bad_rate_w["objective"]["torque_rate"] = -0.1
        rec_too_long = T.default_config()
        rec_too_long["finish"]["recovery_knots"] = rec_too_long["time"]["knots"]["follow"] + 1
        rec_by_word = T.default_config()
        rec_by_word["finish"]["recovery_knots"] = True
        rec_bad_share = self.bare(T.default_config())
        rec_bad_share["finish"].update(recovery_knots=4, min_foot_share=0.6)
        bad_end_share = self.bare(T.default_config())
        bad_end_share["finish"]["end_left_share"] = [0.7, 0.3]
        bad_neck = T.default_config()
        bad_neck["rules"]["shot_at_neck_m"] = None
        lift_half_said = T.default_config()
        del lift_half_said["feet"]["lift_to_move"]["per_height"]
        no_slide = T.default_config()                             # the lift rows are divided by s_0
        no_slide["feet"]["lift_to_move"]["slide_m"] = 0.0
        bad_joint_margin = self.bare(T.default_config())
        bad_joint_margin["limits"]["joint_margin_rad_by_joint"] = [["hip_yaw", -0.01]]
        cap_too_long = T.default_config()
        cap_too_long["finish"]["capture_knots"] = cap_too_long["time"]["knots"]["follow"] + 1
        cap_no_margin = T.default_config()
        cap_no_margin["finish"]["capture_margin_m"] = -0.01
        bad_width = T.default_config()
        bad_width["finish"]["min_stance_width_m"] = -0.1
        slip_in_metres = T.default_config()                       # the load x distance values of 2026-11-27
        slip_in_metres["rounds"][-1]["slip"] = 1e-4
        no_shot = T.default_config()
        no_shot["robot"]["shot_mass_kg"] = 0.0
        for bad in (swapped, twice, only_start_and_end, misspelt, unknown_keyframe_key, no_heel,
                    too_few_follow, no_target, behind_the_rim, unknown_kind, bad_time_w, bad_rate_w,
                    rec_too_long, rec_by_word, rec_bad_share, bad_end_share, bad_neck, lift_half_said,
                    no_slide, bad_joint_margin, cap_too_long, cap_no_margin, bad_width, slip_in_metres, no_shot):
            with self.assertRaises(ValueError):
                T.check_config(bad)

    @staticmethod
    def with_target(config, distance):
        config["objective"].update(kind="target_distance", target_distance_m=distance, torque_integral=1.0,
                                   time_to_release=0.2, recovery_time=0.07)
        return config

    def test_a_target_distance(self):
        """kind target_distance: the distance leaves the objective and becomes the last release row,
        bounded by the target; final rate guidance is optional, and time/keyframe costs vanish.
        The objective and constraint derivatives match finite differences."""
        config = self.with_target(self.bare(T.default_config()), 2.0)
        self.few_knots(config)
        p = T.ThrowProblem(self.model, config)
        z = self.z
        X, Tq, _, _, dur = p.unpack(z)
        block = next(b for b in p.blocks if b["kind"] == "release")
        default = next(b for b in self.problem.blocks if b["kind"] == "release")
        self.assertEqual(block["size"], default["size"] + 1)
        row = block["start"] + block["size"] - 1
        tolerance = config["objective"]["target_tolerance_m"]
        np.testing.assert_allclose((p.cl[row], p.cu[row]), (2.0 - tolerance, 2.0 + tolerance), rtol=0, atol=1e-12)
        self.assertEqual(p.constraints(z)[row], p.release(X, dur)["distance"])
        terms = p.objective_terms(z)
        self.assertAlmostEqual(terms["torque_integral"], float(np.sum(p.steps(dur) * np.sum(Tq ** 2, axis=1))), places=12)
        self.assertEqual(terms["time"], 0.0)
        self.assertAlmostEqual(terms["total"], sum(terms[k] for k in ("prior", "rate", "torque_integral", "time")),
                               places=12)
        rows, cols = p.jacobianstructure()
        dense = np.zeros((p.m_rows, p.n))
        np.add.at(dense, (rows, cols), p.jacobian(z))
        release_cols = p._release_columns()[:2 * T.NX + 1]
        for c in release_cols[::7].tolist() + [p.idur(1)]:
            zp, zm = z.copy(), z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            fd = (p.constraints(zp)[row] - p.constraints(zm)[row]) / 2e-6
            self.assertLess(abs(fd - dense[row, c]) / max(1.0, abs(fd)), 1e-6, f"column {c}")
        rng = np.random.default_rng(3)
        taus = p.off["tau"] + rng.choice(p.N * T.BODY, 20, replace=False)
        forces = p.iforce(0)[::5]
        for rnd, scale in zip(config["rounds"], (1.0, 0.1, 0.0)):
            p.set_round(rnd, target_guidance=scale)
            grad = p.gradient(z)
            for c in np.r_[taus, forces, p.off["dur"] + np.arange(3), release_cols[::11]]:
                zp, zm = z.copy(), z.copy()
                zp[c] += 1e-6
                zm[c] -= 1e-6
                fd = (p.objective(zp) - p.objective(zm)) / 2e-6
                self.assertLess(abs(fd - grad[c]) / max(1.0, abs(fd)), 1e-6, f"column {c}")
        terms = p.objective_terms(z)
        self.assertEqual((terms["prior"], terms["rate"], terms["time"]), (0.0, 0.0, 0.0))
        self.assertEqual(terms["total"], p.torque_integral(Tq, dur))
        # Actual final-round policy keeps weak rates, never keyframe/time costs.
        p.set_round(config["rounds"][-1], final=True)
        terms = p.objective_terms(z)
        self.assertEqual(p.rate_scale, 0.25)
        self.assertEqual((terms["prior"], terms["time"]), (0.0, 0.0))
        self.assertGreater(terms["rate"], 0.0)
        self.assertAlmostEqual(p.objective(z), p.torque_integral(Tq, dur) + terms["rate"])
        grad = p.gradient(z)
        for c in np.r_[taus, forces, p.off["dur"] + np.arange(3), release_cols[::11]]:
            zp, zm = z.copy(), z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            fd = (p.objective(zp) - p.objective(zm)) / 2e-6
            self.assertLess(abs(fd - grad[c]) / max(1.0, abs(fd)), 1e-6, f"column {c}")

    @staticmethod
    def with_end_keyframe(config):
        config["keyframes"].append({"file": "configs/waypoints/the_final_resting_one.json", "knot": "end"})
        return config

    def test_an_end_keyframe(self):
        """A keyframe at the last knot: its pull ignores where the robot stands and faces; the
        initial guess keeps the throw of the three-keyframe guess and arrives at rest in the end pose."""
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

    def test_the_plan_starts_and_ends_at_rest_on_two_flat_feet(self):
        """x_0 and x_N are still stances on two flat feet, each with its own torques and floor forces
        (x_0 also with its cradle pushes): at both ends three points of each sole are held on the floor
        (so all of them are), and x_{N-2} = x_{N-1} = x_N (the plan arrives at rest). The still stances
        have friction and centre-of-pressure rows (from every edge, the front one too) but no
        complementarity rows: every sole point is on the floor. tip, the middle of the tip+-y edge, has
        no height rows (its follow). The derivatives of the end's rows match finite differences."""
        p, tm, z = self.problem, self.model, self.z
        N = p.N
        pinned = [c for c in range(p.nc) if tm.points[c % p.per_foot] in ("heel+y", "heel-y", "tip+y")]
        tips = [c for c in range(p.nc) if tm.points[c % p.per_foot] == "tip"]
        for k in (0, 1, N):
            b = next(bb for bb in p.blocks if bb["kind"] == "feet" and bb["k"] == k)
            heights = {c: b["start"] + row for row, (kind, c) in enumerate(p._feet_columns(k)[2]) if kind == "z"}
            self.assertFalse(set(tips) & set(heights))
            self.assertEqual(sorted(c for c, row in heights.items() if p.cu[row] == 0.0), pinned if k in (0, N) else [])
        X = p.unpack(z)[0]
        rest_blocks = [b for b in p.blocks if b["kind"] == "rest"]
        self.assertEqual([b["k"] for b in rest_blocks], [N - 1, N])
        for b in rest_blocks:
            rows = slice(b["start"], b["start"] + b["size"])
            np.testing.assert_array_equal(p.constraints(z)[rows], X[b["k"]] - X[b["k"] - 1])
            np.testing.assert_array_equal(np.r_[p.cl[rows], p.cu[rows]], 0.0)
        hold, settle = (next(b for b in p.blocks if b["kind"] == kind) for kind in ("hold", "settle"))
        self.assertEqual((hold["k"], settle["k"]), (0, N))
        nm = len(p.margin_coef)
        self.assertEqual((hold["size"], settle["size"]), (T.NX + 3 + p.nc + nm, T.NX + p.nc + nm))
        self.assertEqual(nm, len(p.motion_margin_coef) + 2)      # the front edge of each foot too
        x = tm.corner_local[:p.per_foot, 0]
        self.assertEqual(sum(np.allclose(row[:p.per_foot], x.max() - 0.025 - x) and not row[p.per_foot:].any()
                             for row in p.margin_coef), 1)       # the left foot's front edge, 25 mm in
        rows_, cols_ = p.jacobianstructure()
        dense = np.zeros((p.m_rows, p.n))
        np.add.at(dense, (rows_, cols_), p.jacobian(z))
        checked = np.zeros(p.m_rows, dtype=bool)
        for b in p.blocks:
            if b["kind"] in ("rest", "settle", "hold") or (b["kind"] == "feet" and b["k"] in (N - 1, N)):
                checked[b["start"]:b["start"] + b["size"]] = True
        _, i_f = p.isettle()
        it_hold, _, i_lam = p.ihold()
        for c in np.r_[p.ix(N - 1)[[0, 2, 3, 7, 20]], p.ix(N)[[1, 4, 5, 12, 30]], p.ix(0)[[3, 9]], i_f[2::9],
                       it_hold[::9], i_lam[:2]]:
            zp, zm = z.copy(), z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            fd = (p.constraints(zp) - p.constraints(zm)) / 2e-6
            err = np.abs(fd - dense[:, c]) / np.maximum(p.row_scale, np.abs(fd))
            self.assertLess(err[checked].max(), 1e-6, f"column {c}")

    def test_a_womens_shot(self):
        """New plans share the 110 mm diameter. Playback can still load an archived 95 mm shot."""
        default = T.default_config()
        plain = mujoco.MjModel.from_xml_path(T.scene_path(default))
        same = T.load_scene(default)
        for field in ("body_mass", "body_inertia", "geom_size", "body_subtreemass", "dof_invweight0", "actuator_ctrlrange"):
            np.testing.assert_array_equal(getattr(same, field), getattr(plain, field), field)
        women = T.default_config()
        women["robot"]["shot_mass_kg"] = 4.0
        T.check_config(women)
        model = T.load_scene(women)
        shot, geom = model.body("shot_ball").id, model.geom("shot_geom").id
        self.assertEqual((model.body_mass[shot], model.geom_size[geom, 0]), (4.0, 0.055))
        np.testing.assert_allclose(model.body_inertia[shot], 0.4 * 4.0 * 0.055 ** 2, rtol=1e-12)
        others = np.arange(model.nbody) != shot
        np.testing.assert_array_equal(model.body_mass[others], plain.body_mass[others])
        np.testing.assert_array_equal(model.geom_size, plain.geom_size)
        cradle = T.measure_cradle(women)
        self.assertEqual(cradle["walls"][0]["body"], "right_wrist_yaw_link")    # it rests on the palm
        tm = T.ThrowModel(cradle, women)
        self.assertEqual((tm.shot_mass, tm.shot_radius), (4.0, 0.055))
        women["robot"]["shot_diameter_m"] = 0.095
        self.assertEqual(T.load_scene(women).geom_size[geom, 0], 0.0475)
        for mass, diameter in ((4.0, 0.095), (7.26, 0.12), (4.0, 0.95), (5.0, 0.11)):
            bad = T.default_config()
            bad["robot"].update(shot_mass_kg=mass, shot_diameter_m=diameter)
            with self.assertRaises(ValueError):
                T.check_config(bad)

    def test_sampled_dynamics_matches_saved_joint_reference(self):
        from scipy.interpolate import CubicHermiteSpline
        p = self.problem
        X, _, _, _, dur = p.unpack(self.z)
        qpos = np.array([p.tm.qpos(x) for x in X])
        vel = T.reference_velocities(p, dur, qpos)
        joint_ref = CubicHermiteSpline(p.times(dur), qpos[:, p.tm.qadr], vel[:, 6:])
        pose_ref = T._pose_spline(p, X, dur)
        t = p.times(dur)
        mid = (t[:-1] + t[1:]) / 2
        for derivative in (0, 1, 2):
            np.testing.assert_allclose(pose_ref(mid, derivative)[:, 6:], joint_ref(mid, derivative), atol=1e-9)
        report = T.sampled_dynamics(p, self.z)
        self.assertTrue(report["finite"])
        self.assertEqual(set(report["phase_errors"]), set(T.SEGMENTS))
        self.assertGreaterEqual(report["worst"]["error"], 0.)

    def test_experiments_inherit_the_grid(self):
        config = T.default_config()
        problem = T.ThrowProblem(self.model, config)
        self.assertEqual((problem.na, problem.nb, problem.nf), (32, 20, 60))
        self.assertAlmostEqual(problem.reach[2], 1.70, places=2)
        self.assertAlmostEqual(problem.ub[problem.idur(2)] * problem.time_unit, problem.reach[2])
        self.assertEqual(problem.capture_knots[0] - problem.r, 13)
        self.assertEqual(problem.two_feet_from - problem.r, 14)
        self.assertEqual(problem.n_sep, 10)
        self.assertEqual(problem.rest_knots, 2)
        self.assertEqual([b["k"] for b in problem.blocks if b["kind"] == "rest"],
                         list(range(problem.N - 1, problem.N + 1)))
        np.testing.assert_allclose(problem.ub[problem.itau(problem.r)], problem.tau_frac)
        np.testing.assert_allclose(problem.ub[problem.itau(problem.N - 1)], problem.settle_tau_frac)
        np.testing.assert_allclose(problem.ub[problem.isettle()[0]], problem.settle_tau_frac)
        for path in sorted((T.ROOT / "configs/trajopt/experiments").glob("*.yaml")):
            with self.subTest(experiment=path.name):
                experiment = T.check_config(T.load_optimization(path))
                self.assertEqual(experiment["time"], config["time"])
                self.assertEqual(experiment["finish"], config["finish"])
                self.assertEqual(experiment["robot"]["shot_diameter_m"], 0.110)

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
        """feet.lift_to_move: between two knots a sole point moves sideways at most s_0 on the floor and
        k_lift times its mean height more above it, whatever its foot carries (the runs before
        2026-11-24 let a foot with any load slide: the solver's 0.03 N of leftover load let a swinging
        foot skim the floor, and every plan that did so fell). A row is (|step|^2 - max(reach, 0)^2) / (2 s_0):
        about |step| - s_0 in m near the floor; a point under it may not move. Null builds no such rows."""
        p, tm = self.problem, self.model
        self.assertEqual(p.lift, (0.003, 3.0))
        X, Tq, F, L, dur = p.unpack(self.z)
        KT = p._kinematic_terms(X, False)
        k, c = 2, 1                                     # a point of the left foot, the step into knot 2
        row = p._feet_columns(k)[2].index(("lift", c))
        if p.slip_reference_step is not None:           # stated per reference step: make this step one
            dur[p.seg[k - 1]] = p.slip_reference_step / p.ds[k - 1]

        def value(height, step, load):
            terms = [dict(e) for e in KT]
            before, after = KT[k - 1]["P"].copy(), KT[k - 1]["P"].copy()
            before[c, 2] = after[c, 2] = height
            after[c, 0] += step
            terms[k - 1]["P"], terms[k]["P"] = before, after
            forces = F.copy()
            forces[k - 1:k + 1, :p.per_foot, 2] = load / p.per_foot      # the left foot's share at both knots
            return p._feet_block(k, terms, forces, dur, False)[0][row]

        self.assertGreater(value(0.0, 0.010, 0.0), 0.0)       # slides 1 cm along the floor: no
        self.assertLess(value(0.0, 0.002, 0.0), 0.0)          # creeps 2 mm: yes
        self.assertLess(value(0.02, 0.060, 0.0), 0.0)         # 2 cm up, 6 cm: yes
        self.assertGreater(value(0.02, 0.070, 0.0), 0.0)      # 2 cm up, 7 cm: no
        self.assertGreater(value(0.0, 0.010, 0.05), 0.0)      # nor with 5 % of the weight on the foot
        self.assertGreater(value(-0.01, 0.002, 0.0), 0.0)     # 1 cm under the floor: no move at all (reach^2:
        self.assertEqual(value(-0.01, 0.0, 0.0), value(-0.05, 0.0, 0.0))   # yes), and the rows leave lifting it to z
        self.assertAlmostEqual(value(0.0, 0.006, 0.0), (0.006 ** 2 - 0.003 ** 2) / 0.006, places=15)   # / (2 s_0)
        config = self.bare(T.default_config())
        config["feet"]["lift_to_move"] = None
        self.few_knots(config)
        off = T.ThrowProblem(self.model, config)
        self.assertNotIn(("lift", c), off._feet_columns(k)[2])
        self.assertEqual(off.m_rows, p.m_rows - p.N * len(p.outline))

    def test_the_shot_starts_at_the_neck(self):
        """rules.shot_at_neck_m: the shot starts within shot_at_neck_m of the neck, and at every later
        carried knot its height above the neck is measured against x_0's."""
        p, tm = self.problem, self.model
        X = p.unpack(self.z)[0]
        KT, g = p._kinematic_terms(X, False), p.constraints(self.z)
        put = {b["k"]: b for b in p.blocks if b["kind"] == "put"}
        self.assertEqual(p.cu[put[0]["start"] + 1], p.shot_at_neck)
        self.assertAlmostEqual(g[put[0]["start"] + 1], KT[0]["put"][2], places=12)          # from the neck
        self.assertAlmostEqual(g[put[2]["start"]], KT[2]["put"][0] - KT[0]["put"][0], places=12)
        self.assertIn(p.ix(0)[tm.hand_x[0]], put[2]["cols"])                              # x_0 moves it

    def test_the_sole_points_are_the_real_foot(self):
        """A foot with its heel up stands on the front edge of its sole, as the keyframes have it
        (Soles' toe): at any heel lift the foot mesh stays within a millimetre of the
        plan's lowest sole point (the points of earlier runs, 38 mm further back, let it sink up to
        34 mm). The centre-of-pressure rows follow the tapered outline: a moving foot may load
        the middle of its front edge but not an end of it. tip is that middle (so its height, circle
        and lift rows follow from tip+-y's) and every point lies on the sole's plane (so three of them
        on the floor put all of them there)."""
        from src.utils import mesh_vertices
        tm, p = self.model, self.problem
        points = list(tm.points)
        for i, (side, geom) in enumerate((("left", tm.kin.left_foot_geom_id), ("right", tm.kin.right_foot_geom_id))):
            local = tm.corner_local[i * p.per_foot:(i + 1) * p.per_foot]
            self.assertAlmostEqual(local[points.index("tip"), 0], tm.soles.toe[side][0], places=9)
            np.testing.assert_allclose(local[points.index("tip")],
                                       0.5 * (local[points.index("tip+y")] + local[points.index("tip-y")]), atol=1e-9)
            np.testing.assert_allclose(local[:, 2], local[0, 2], atol=1e-9)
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
        from src.playback import FootSupport, PlanFollower
        from src.stance import foot_targets
        with tempfile.TemporaryDirectory() as run_dir:
            T.save_solution(self.problem, self.z, run_dir)
            f = PlanFollower(run_dir)
        m, d, kin = f.model, f.data, f.kin
        d.time = f.hold_s + 0.5 * f.t_end
        f.torques()
        self.assertIsNone(f.finish_report)
        stance = keyframe_poses(m, ["configs/waypoints/the_final_resting_one.json"])[0]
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
        f._sim_steps = 1
        f.ctrl.released = True  # measured separation is required before balance handover
        two_feet = {"left": (300.0, (True, True)), "right": (300.0, (True, True))}
        # Isolate handover's time/velocity check from the measured-contact estimator, whose
        # load, geometry and dwell are tested separately in test_playback_contacts.py.
        measured = {side: FootSupport(np.zeros((3, 3)), np.array([0., 0., 300.]), None,
                                      True, True, np.array([.1, .1]), True) for side in two_feet}
        self.assertFalse(f._ready_for_balance(f.t_release + 0.5 * f.finish["after_release_s"], two_feet, measured))
        self.assertTrue(f._ready_for_balance(f.t_release + f.finish["after_release_s"] + 0.01, two_feet, measured))
        f._sim_steps = 0
        d.time = f.hold_s + f.t_end + 1e-3
        f.torques()
        self.assertEqual(f.finish_report["mode"], "balance")
        self.assertEqual(f.finish_report["solver"], "reduced_bvls")
        t0 = f.plan_time()
        # Both modes must produce finite motor-limited torques at the same recovery state.
        # The momentum/contact/reference tasks are unchanged; only the solver differs.
        for solver in ("legacy_bvls", "reduced_bvls"):
            with self.subTest(solver=solver):
                f.finisher.solver = solver
                torque = f.finisher.torques(t0)
                self.assertTrue(np.all(np.isfinite(torque)))
                self.assertTrue(np.all(torque >= m.actuator_ctrlrange[:T.BODY, 0]))
                self.assertTrue(np.all(torque <= m.actuator_ctrlrange[:T.BODY, 1]))
        f.finisher.solver = "reduced_bvls"
        q0, v0, _ = f.finisher.reference(t0)
        np.testing.assert_allclose(q0, d.qpos, atol=1e-12)
        np.testing.assert_allclose(v0, d.qvel[f.finisher.dofs], atol=1e-12)
        q1, v1, a1 = f.finisher.reference(t0 + f.finish["ease_s"] + 0.5)
        np.testing.assert_allclose(q1[:kin.shot_qpos_adr], q[:kin.shot_qpos_adr], atol=1e-6)
        np.testing.assert_array_equal(np.r_[v1, a1], 0.0)
        # Exponentially braked settle path caps initial velocity coasting well below old Hermite 0.148 * T * v0
        q_mid, _, _ = f.finisher.reference(t0 + 0.3 * f.finish["ease_s"])
        self.assertLess(q_mid[0] - q0[0], 0.05)

    def test_playback_finish_asks_for_a_momentum_rate_its_soles_can_carry(self):
        """tsid track_com and track_angular_momentum: the finish asks the touching sole points' forces
        for the rate of the robot's centroidal momentum. For any forces its rows give the net
        horizontal force over the robot's mass and the net moment about its CoM over m z (the cross
        product's order and sign included); a robot at rest over its target CoM is asked for nothing,
        and one at rest 5 cm from it is eased toward it, not jerked (the posture's ease curve, then
        kp_com); one drifting slowly gets the CoM pull and the angular momentum decay as asked; one
        sliding fast gets the CoM pull as asked, against its slide, and a horizontal angular momentum
        rate that keeps the centre of pressure of the two tsid.cop_margin_m inside the touching points'
        outline; the twist is always braked as asked, and the pelvis then tracks only its height and
        orientation."""
        import tempfile
        from scipy.spatial import ConvexHull
        from src.dynamics import keyframe_poses
        from src.playback import PlanFollower
        with tempfile.TemporaryDirectory() as run_dir:
            T.save_solution(self.problem, self.z, run_dir)
            f = PlanFollower(run_dir)
        m, d, kin, cfg = f.model, f.data, f.kin, f.config["tsid"]
        stance = keyframe_poses(m, ["configs/waypoints/the_final_resting_one.json"])[0]
        f.plan["qpos"][-1][kin.act_qpos_adr[:T.BODY]] = stance[kin.act_qpos_adr[:T.BODY]]
        d.qpos[:] = stance
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        f._begin_balance(f.t_end)
        b = f.finisher
        self.assertTrue(b.W_COM > 0.0 and b.W_H > 0.0)
        np.testing.assert_array_equal(b.W_TRACK[:6], [0.0, 0.0] + [cfg["weights"]["track_pelvis"]] * 4)
        points = f.soles.points_world(d)
        points = points[points[:, 2] <= f.config["contact"]["touch_height_m"]]
        self.assertEqual(len(points), 2 * f.soles.per_foot)            # both soles flat on the floor
        n, g = 6 + T.BODY, -m.opt.gravity[2]
        mujoco.mj_subtreeVel(m, d)
        c = d.subtree_com[kin.pelvis_id].copy()
        b.com_target, b.com0, b.vcom0 = c.copy(), c[:2].copy(), np.zeros(2)   # at rest over its target CoM
        rows, rhs = b._centroidal_rows(points, n, b.t0)
        np.testing.assert_array_equal(np.concatenate(rhs), 0.0)
        b.com_target = c + np.array([0.05, 0.0, 0.0])                   # a stance 5 cm off: eased into from
        for t, pull in ((b.t0, 0.0), (b.t0 + b.T + 0.1, b.KP_COM)):     # rest (the quintic), never jumped at
            np.testing.assert_allclose(b._centroidal_rows(points, n, t)[1][0] / b.W_COM, [pull * 0.05, 0.0],
                                       atol=1e-12)
        b.com_target = c.copy()
        beta = np.random.default_rng(0).uniform(0.0, 50.0, 4 * len(points))
        force = beta.reshape(-1, 4) @ b.pyramid.T                        # each point's force
        x = np.r_[np.zeros(n), beta]
        np.testing.assert_allclose(rows[0] @ x, b.W_COM * force[:, :2].sum(axis=0) / b.mass, atol=1e-9)
        np.testing.assert_allclose(rows[1] @ x, b.W_H * np.cross(points - c, force).sum(axis=0) / (b.mass * c[2]),
                                   atol=1e-9)
        hull = ConvexHull(points[:, :2])
        for slide, spin, fits in (([0.02, 0.01], 0.2, True), ([0.5, 0.0], 1.0, False), ([0.0, 0.5], 1.0, False),
                                  ([-0.4, -0.3], 1.0, False)):
            d.qvel[:] = 0.0
            d.qvel[:2] = slide                                           # the whole robot sliding
            d.qvel[5] = spin                                             # and turning about its pelvis
            mujoco.mj_forward(m, d)
            mujoco.mj_subtreeVel(m, d)
            v, h = d.subtree_linvel[kin.pelvis_id][:2].copy(), d.subtree_angmom[kin.pelvis_id].copy()
            _, rhs = b._centroidal_rows(points, n, b.t0)
            acc, hdot = rhs[0] / b.W_COM, rhs[1] / b.W_H * b.mass * c[2]
            np.testing.assert_allclose(acc, -b.KD_COM * v, atol=1e-12)  # the CoM's pull as asked
            self.assertLess(acc @ v, 0.0)                                # against the slide
            self.assertAlmostEqual(hdot[2], -h[2] / b.tau_b, places=9)   # the twist braked as asked
            cop = c[:2] - c[2] / g * (acc + np.array([hdot[1], -hdot[0]]) / (b.mass * c[2]))
            room = -(hull.equations[:, :2] @ cop + hull.equations[:, 2]).max()
            if fits:                                                     # all of it fits on the soles
                np.testing.assert_allclose(hdot, -h / b.tau_b, atol=1e-9)
                self.assertGreater(room, cfg["cop_margin_m"])
            else:                                                        # the tilt's rate gives way
                self.assertAlmostEqual(room, cfg["cop_margin_m"], places=9)

    def test_playback_asks_a_loaded_foot_only_for_what_its_sole_can_carry(self):
        """pd.sole_margin_m: ankle torques that call for a centre of pressure beyond a loaded sole (40 N m
        on the left ankle's roll) become those of the point where the line from the sole's centre to it
        enters the margin: the measured floor force there balances them about both ankle axes. The
        sole's outline sets that, not where MuJoCo's few contacts on the mesh foot happen to be (on a
        flat foot pressed into the floor they span a few cm^2 of its 200). Torques the sole can carry,
        and a foot in the air, keep theirs."""
        from src.playback import PlanFollower
        from src.stance import ANKLES
        with tempfile.TemporaryDirectory() as run_dir:
            T.save_solution(self.problem, self.z, run_dir)
            f = PlanFollower(run_dir)
        m, d, kin = f.model, f.data, f.kin
        d.qpos[2] -= 0.002                               # the start stance, both soles pressed into the floor
        mujoco.mj_forward(m, d)
        measured = f.contact_estimator.sample()
        self.assertTrue(measured["left"].loaded)
        F = measured["left"].force
        joints = list(ANKLES["left"])
        rot = d.xmat[f.soles.body["left"]].reshape(3, 3)
        under = d.xpos[f.soles.body["left"]] + f.soles.center["left"][2] * rot[:, 2]

        def cop(tau):                                    # the point of the sole whose force balances tau
            rows, rhs = [], []
            for j in joints:
                a, o = d.xaxis[kin.act_joint_ids[j]], d.xanchor[kin.act_joint_ids[j]]
                arm = np.cross(F, a)                     # tau_j + (p - o_j) . (F x a_j) = 0
                rows.append([rot[:, 0] @ arm, rot[:, 1] @ arm])
                rhs.append(-tau[j] - (under - o) @ arm)
            return np.linalg.solve(np.array(rows), np.array(rhs))

        hull = ConvexHull(f.soles.outline["left"][:, :2])
        inside = lambda p: -np.max(hull.equations[:, :2] @ p + hull.equations[:, 2])   # distance in from the edge
        small = np.zeros(m.nu)
        small[joints] = [2.0, -1.0]
        self.assertGreater(inside(cop(small)), f.sole_margin)
        np.testing.assert_array_equal(f._sole_limit(small.copy(), measured), small)
        big = small.copy()
        big[joints[1]] = 40.0
        asked = cop(big)
        self.assertLess(inside(asked), 0.0)              # beyond the sole
        limited = f._sole_limit(big.copy(), measured)
        got = cop(limited)
        self.assertAlmostEqual(inside(got), f.sole_margin, places=9)
        center = f.soles.center["left"][:2]
        (gx, gy), (ax, ay) = got - center, asked - center
        self.assertAlmostEqual(gx * ay - gy * ax, 0.0, places=12)                  # on that line
        self.assertGreater((got - center) @ (asked - center), 0.0)
        np.testing.assert_array_equal(np.delete(limited, joints), np.delete(big, joints))
        d.qpos[2] += 0.05                                # in the air: nothing to carry, nothing changes
        mujoco.mj_forward(m, d)
        np.testing.assert_array_equal(f._sole_limit(big.copy()), big)

    def test_playback_turns_a_tilted_pelvis_back_through_the_stance_hip(self):
        """pd.pelvis_tilt_gains: with one foot down after release, a pelvis tilted 0.05 rad further than
        the plan's (about the world x axis) gets torques on the stance hip's pitch and roll only, whose
        reaction on the pelvis turns it back with kp times that tilt; no weight, no torque."""
        from src.playback import PlanFollower
        with tempfile.TemporaryDirectory() as run_dir:
            T.save_solution(self.problem, self.z, run_dir)
            f = PlanFollower(run_dir)
        m, d, kin = f.model, f.data, f.kin
        k = self.problem.r + 1                           # a knot after release
        t = f.plan["t"][k]
        joints = [f.hip_pitch[0], f.hip_roll[0]]         # the left foot carries the robot

        def on_pelvis(turn):                             # the stance hip's reaction on the pelvis, its up axis
            d.qpos[:] = f.plan["qpos"][k]
            mujoco.mju_mulQuat(d.qpos[3:7], np.array([np.cos(turn / 2), np.sin(turn / 2), 0.0, 0.0]),
                               f.plan["qpos"][k][3:7].copy())
            d.qvel[:] = 0.0
            mujoco.mj_kinematics(m, d)
            tau = f._tilt_torques(t, "left", 1.0)
            self.assertLessEqual(set(np.flatnonzero(tau)), set(joints))
            axes = np.array([d.xaxis[kin.act_joint_ids[j]] for j in joints]).T
            return -(axes @ tau[joints]), d.xmat[kin.pelvis_id].reshape(3, 3)[:, 2].copy()

        straight, up = on_pelvis(0.0)
        tilted, up_tilted = on_pelvis(0.05)
        kp = f.tilt_gains[0]
        np.testing.assert_allclose((tilted - straight)[:2], -kp * np.cross(up, up_tilted)[:2], rtol=1e-9, atol=1e-9)
        self.assertLess((tilted - straight)[0], -0.5 * kp * np.sin(0.05))   # back about x
        np.testing.assert_array_equal(f._tilt_torques(t, "left", 0.0), 0.0)

    def test_two_foot_recovery_balanced_end_and_joint_margins(self):
        """finish.recovery_knots, min_foot_share, end_left_share, the arrival at rest over the last 2
        steps and limits.joint_margin_rad_by_joint: bounds, values and exact analytical Jacobians."""
        config = self.with_end_keyframe(self.bare(T.default_config()))
        self.few_knots(config, follow=6)
        config["finish"].update(recovery_knots=3, min_foot_share=0.2, end_left_share=[0.35, 0.65])
        p = T.ThrowProblem(T.ThrowModel(self.cradle, config), config)
        N = p.N
        margins = p.joint_margins()
        for j, name in enumerate(p.tm.names):
            expected = 0.08 if "hip_yaw" in name else (0.05 if "ankle_roll" in name else 0.02)
            self.assertAlmostEqual(margins[j], expected, places=12)
            self.assertAlmostEqual(p.lb[p.ix(0)[6 + j]], p.tm.q_lo[j] + expected, places=12)
            self.assertAlmostEqual(p.ub[p.ix(0)[6 + j]], p.tm.q_hi[j] - expected, places=12)
        self.assertEqual([b["k"] for b in p.blocks if b["kind"] == "rest"], [N - 1, N])
        share = next(b for b in p.blocks if b["kind"] == "end share")
        rows = slice(share["start"], share["start"] + share["size"])
        np.testing.assert_array_equal(np.r_[p.cl[rows], p.cu[rows]], [0.0, -np.inf, np.inf, 0.0])
        z = T.initial_guess(p)
        X, _, F, _, _ = p.unpack(z)
        np.testing.assert_allclose(X[N], X[N - 1], atol=1e-12)
        np.testing.assert_allclose(X[N - 1], X[N - 2], atol=1e-12)
        F[:, :, 2] += 0.04
        z[p.isettle()[1][2::3]] += 0.05
        for k in range(N):
            kinds = [kind for kind, _ in p._feet_columns(k)[2]]
            self.assertEqual(kinds.count("share"), 2 if k >= N - 3 else 0)
        rows_, cols_ = p.jacobianstructure()
        dense = np.zeros((p.m_rows, p.n))
        np.add.at(dense, (rows_, cols_), p.jacobian(z))
        checked = np.zeros(p.m_rows, dtype=bool)
        for b in p.blocks:
            if b["kind"] in ("rest", "end share") or (b["kind"] == "feet" and b["k"] >= N - 3):
                checked[b["start"]:b["start"] + b["size"]] = True
        cols_check = np.r_[p.ix(N - 2)[[0, 7]], p.ix(N - 1)[[1, 8]], p.ix(N)[[2, 9]],
                           p.iforce(N - 3)[2::6], p.iforce(N - 1)[2::6], p.isettle()[1][2::5]]
        for c in cols_check:
            zp, zm = z.copy(), z.copy()
            zp[c] += 1e-6
            zm[c] -= 1e-6
            fd = (p.constraints(zp) - p.constraints(zm)) / 2e-6
            err = np.abs(fd - dense[:, c]) / np.maximum(p.row_scale, np.abs(fd))
            self.assertLess(err[checked].max(), 1e-8, f"column {c}")

    def test_a_follow_through_that_can_stop_on_feet_apart(self):
        """finish.capture_knots: over the last knots the capture point p_cap = c + cdot sqrt(z_c / g) is a
        weighted mean of support vertices on the floor, each sole's outline shrunk by capture_margin_m;
        finish.min_stance_width_m: in the end stance the sole centres are that far apart sideways in
        the pelvis's heading frame. The rows' derivatives match finite differences. A config without
        the keys has neither (nor the weights)."""
        config = self.with_end_keyframe(self.bare(T.default_config()))
        config["finish"].update(recovery_knots=4, min_foot_share=0.3, capture_knots=4, capture_margin_m=0.025,
                                min_stance_width_m=0.3)
        self.few_knots(config, follow=6)
        tm = T.ThrowModel(self.cradle, config)
        p = T.ThrowProblem(tm, config)
        N = p.N
        self.assertEqual([b["k"] for b in p.blocks if b["kind"] == "capture"], [N - 3, N - 2, N - 1, N])
        self.assertEqual([b["k"] for b in p.blocks if b["kind"] == "stance"], [N])
        self.assertFalse([b for b in self.problem.blocks if b["kind"] in ("capture", "stance")])
        self.assertEqual(self.problem.off["beta"], self.problem.n)          # no weights without the key
        for foot in (range(0, p.per_foot), range(p.per_foot, p.nc)):            # the shrunk outlines
            edges = ConvexHull(tm.corner_local[list(foot), :2]).equations
            mine = np.array(p.sup_body) == tm.corner_body[foot[0]]
            inside = -(p.sup_local[mine, :2] @ edges[:, :2].T + edges[:, 2])
            np.testing.assert_allclose(inside.min(axis=1), 0.025, atol=1e-9)    # each vertex on a shrunk edge
        z = T.initial_guess(p)
        X, _, _, _, dur = p.unpack(z)
        KT = p._kinematic_terms(X, False)
        com = lambda k: tm.fk(X[k], com=True).subtree_com[tm.pelvis].copy()
        c = com(N - 1)
        p_cap, _, _ = p.capture_point(N - 1, KT, dur)
        a, b = p.steps(dur)[N - 2:N]
        v = (b * (c - com(N - 2)) / a + a * (com(N) - c) / b) / (a + b)
        np.testing.assert_allclose(p_cap, c[:2] + v[:2] * np.sqrt(c[2] / tm.g), atol=1e-12)
        d = tm.fk(X[N])
        left, right = (tm.soles.center_world(d, side) for side in ("left", "right"))
        row = next(b for b in p.blocks if b["kind"] == "stance")["start"]
        self.assertAlmostEqual(p.constraints(z)[row], (left - right) @ [-np.sin(X[N, 3]), np.cos(X[N, 3]), 0.0], places=12)
        self.assertEqual((p.cl[row], p.cu[row]), (0.3, np.inf))
        rows_, cols_ = p.jacobianstructure()
        dense = np.zeros((p.m_rows, p.n))
        np.add.at(dense, (rows_, cols_), p.jacobian(z))
        checked = np.zeros(p.m_rows, dtype=bool)
        for b in p.blocks:
            if b["kind"] in ("capture", "stance", "vel", "feet", "terminal tilt") and b["k"] >= N - 4:
                checked[b["start"]:b["start"] + b["size"]] = True
        for col in np.r_[p.ix(N - 4)[[0, 9]], p.ix(N - 3)[[1, 4, 20]], p.ix(N - 1)[[2, 3, 12]],
                         p.ix(N)[[0, 3, 5, 8, 12, 30]], p.idur(2), p.ibeta(N - 3)[[0, 5, 7]], p.ibeta(N)[[2, 11]]]:
            zp, zm = z.copy(), z.copy()
            zp[col] += 1e-6
            zm[col] -= 1e-6
            fd = (p.constraints(zp) - p.constraints(zm)) / 2e-6
            err = np.abs(fd - dense[:, col]) / np.maximum(p.row_scale, np.abs(fd))
            self.assertLess(err[checked].max(), 1e-6, f"column {col}")

    def test_the_last_round_returns_its_farthest_feasible_trusted_iterate(self):
        """solve(): IPOPT returns its last iterate; the last round returns instead, of its iterates
        within solver.ipopt.constr_viol_tol of feasible (restoration iterations do not count) and its
        final point (if feasible), the one that throws farthest, the first in that order the
        between-knots check trusts (none trusted: the farthest). An earlier round returns its final
        point, which the next starts from with its multipliers. IPOPT is played here by a stand-in
        that walks through given iterates, the between-knots check by a stand-in that trusts only
        the iterates it is told to (a longer strike throws shorter: that orders them)."""
        from unittest import mock
        p = T.ThrowProblem(self.model, self.problem.cfg)
        distance = lambda z: p.release(*p._x_dur(z))["distance"]

        def iterate(stretch):                    # the strike stretched: its last step longer, the shot slower
            z = self.z.copy()
            z[p.idur(1)] *= stretch
            return z

        script, untrusted = [], []
        real_timing = T.timing

        def judged(problem, z):                  # the between-knots check, with its verdict overridden
            report, between = real_timing(problem, z)
            return report, dict(between, trusted=not any(np.array_equal(z, u) for u in untrusted))

        class StandIn:
            def __init__(self, **kwargs):
                self.steps, self.final = script.pop(0)

            def add_option(self, key, value):
                pass

            def get_current_iterate(self, scaled=False):
                return {"x": self.x}

            def get_current_violations(self, scaled=False):
                return {"g_violation": np.array([self.v]), "x_L_violation": np.zeros(1), "x_U_violation": np.zeros(1)}

            def solve(self, z, **warm):
                for i, (alg_mod, x, v) in enumerate(self.steps):
                    self.x, self.v = x, v
                    p.intermediate(alg_mod, i, p.objective(x), v, 10.0 ** i, 0, 0, 0, 0, 0, 0)
                return self.final, {"status": -1, "status_msg": b"stand-in", "mult_g": np.zeros(p.m_rows),
                                    "mult_x_L": np.zeros(p.n), "mult_x_U": np.zeros(p.n)}

        far, mid, near, nearer, nearest = (iterate(s) for s in (0.9, 1.0, 1.1, 1.2, 1.3))
        self.assertTrue(distance(far) > distance(mid) > distance(near) > distance(nearer) > distance(nearest))
        rounds = [dict(r, max_iter=4) for r in p.cfg["rounds"][:2]]
        last = [(0, far, 1e-2),                  # the farthest, but not feasible
                (0, mid, 0.0),                   # the farthest that counts
                (1, far, 0.0),                   # restoration
                (0, nearer, 0.0)]
        for final, final_feasible, distrusted, expected, at, why in (
                (nearest, True, [], mid, 1, "largest distance, trusted between knots"),     # beats the end
                (iterate(0.95), True, [], iterate(0.95), 3, "largest distance, trusted between knots"),   # the end
                (far, False, [], mid, 1, "largest distance, trusted between knots"),        # the end not feasible
                (nearest, True, [mid], nearer, 3, "largest distance, trusted between knots"),   # the next trusted
                (nearest, True, [mid, nearer, nearest], mid, 1, "largest distance, none trusted between knots")):
            script[:] = [([(0, far, 0.0)], nearest), (last, final)]
            untrusted[:] = distrusted
            p.worst_violation = lambda z, v=(0.0 if final_feasible else 1.0): v
            with mock.patch("cyipopt.Problem", StandIn), mock.patch.object(T, "timing", judged):
                z, _, history = T.solve(p, self.z, rounds, say=None)
            np.testing.assert_array_equal(z, expected)
            self.assertEqual([h["best_iteration"] for h in history], [0, at])     # round 1: its final point
            self.assertEqual([h["chosen"] for h in history], ["final point", why])
            self.assertEqual(history[-1]["final_dual_infeasibility"], 1000.0)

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
        returned = next(s for s in steps if s[:2] == (2, history[-1]["best_iteration"]))   # the iterate it returned
        self.assertAlmostEqual(returned[2], history[-1]["distance_m"], places=4)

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
        mark = m.site("landing_mark").id                       # a disk on the floor, nothing standing up
        self.assertEqual(m.site_type[mark], mujoco.mjtGeom.mjGEOM_CYLINDER)
        self.assertLessEqual(m.site_size[mark, 1], 0.002)
        self.assertEqual(m.site_rgba[mark, 3], 0.0)                                  # hidden until a landing
        show_landing_mark(m, np.array([4.2, -1.1]))
        np.testing.assert_allclose(m.site_pos[mark, :2], [4.2, -1.1])
        self.assertEqual(m.site_rgba[mark, 3], 1.0)
        show_landing_mark(m, None)
        self.assertEqual(m.site_rgba[mark, 3], 0.0)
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

    def test_motor_strength_caps_the_plan_and_the_physics(self):
        """robot.motor_strength s: the plan's torque bounds are s times limits.torque_fraction*, and the
        playback holds every body motor (the fingers keep theirs), its finish's stance solve too, to s
        times its URDF limit. E1's 80 and 60 % settings differ from the 100 % one in s alone. A run
        solved before the key existed had full-strength motors; s outside (0, 1] is refused."""
        from src.playback import BODY, PlanFollower
        config = self.few_knots(self.bare(T.default_config()))
        config["robot"]["motor_strength"] = 0.6
        weak = T.ThrowProblem(self.model, config)
        np.testing.assert_array_equal(weak.tau_frac, 0.6 * self.problem.tau_frac)
        np.testing.assert_array_equal(weak.ub[weak.itau(0)], weak.tau_frac)
        np.testing.assert_array_equal(weak.ub[weak.ihold()[0]], weak.tau_frac)
        torques = np.concatenate([weak.itau(k) for k in range(weak.N)] + [weak.ihold()[0], weak.isettle()[0]])
        np.testing.assert_array_equal(weak.ub != self.problem.ub, np.isin(np.arange(weak.n), torques))   # nothing else
        hw = mujoco.MjModel.from_xml_path(T.scene_path(config)).actuator_ctrlrange
        with tempfile.TemporaryDirectory() as run_dir:
            T.save_solution(weak, self.z, run_dir)
            follower = PlanFollower(run_dir)
        np.testing.assert_array_equal(follower.model.actuator_ctrlrange[:BODY], 0.6 * hw[:BODY])
        np.testing.assert_array_equal(follower.model.actuator_ctrlrange[BODY:], hw[BODY:])
        np.testing.assert_array_equal(follower.statics.tau_max, 0.6 * hw[:BODY, 1])
        experiments = T.ROOT / "configs/trajopt/experiments"
        full = T.load_optimization(experiments / "e1_cap_100.yaml")
        for name, strength in (("e1_cap_080", 0.8), ("e1_cap_060", 0.6)):
            setting = T.check_config(T.load_optimization(experiments / f"{name}.yaml"))
            self.assertEqual(setting["robot"]["motor_strength"], strength)
            self.assertEqual(dict(setting, robot=dict(setting["robot"], motor_strength=1.0), output=full["output"]), full)
        self.assertEqual(T.motor_strength({"robot": {"shot_mass_kg": 7.26}}), 1.0)
        for bad in (0.0, 1.2, -0.5, "0.8", True):
            config["robot"]["motor_strength"] = bad
            with self.assertRaises(ValueError):
                T.check_config(config)

    def test_playback_judges_whether_the_robot_stood(self):
        """still_at_end: over the run's last window, the top speed of the robot's centre of mass and the
        bodies other than its feet on the floor; still only when slow and on its soles alone (a robot
        lying on the floor is slow too). _floor_touches: nothing but the soles in the start stance,
        the trunk and an arm with the robot on its back."""
        from src.playback import PlanFollower, still_at_end
        samples = [(4.0, 0.5, {7}), (4.6, 0.004, set()), (5.0, 0.002, set())]
        self.assertEqual(still_at_end(samples, 5.0, 0.5, 0.01), (0.004, [], True))
        self.assertEqual(still_at_end(samples, 5.0, 1.0, 0.01), (0.5, [7], False))    # the window takes in the fall
        self.assertEqual(still_at_end([(4.6, 0.0003, {3, 1}), (5.0, 0.0003, {1})], 5.0, 0.5, 0.01), (0.0003, [1, 3], False))
        self.assertEqual(still_at_end([], 5.0, 0.5, 0.01), (None, [], False))
        with tempfile.TemporaryDirectory() as run_dir:
            T.save_solution(self.problem, self.z, run_dir)
            follower = PlanFollower(run_dir)
        self.assertEqual(follower._floor_touches(), set())
        m, d = follower.model, follower.data
        d.qpos[2], d.qpos[3:7] = 0.12, [np.cos(-np.pi / 4), 0.0, np.sin(-np.pi / 4), 0.0]   # on its back
        mujoco.mj_forward(m, d)
        lying = {m.body(b).name for b in follower._floor_touches()}
        self.assertIn("torso_link", lying)
        self.assertFalse(lying & {m.body(m.geom_bodyid[g]).name for g in follower.foot_geoms.values()})

    def test_playback_measures_how_hard_the_robot_presses_on_itself(self):
        """_self_contact (metrics.json's self_contact): nothing in the start stance; the left shoulder's
        roll link at its lower limit, which its URDF range allows, presses into the torso."""
        from src.playback import PlanFollower
        with tempfile.TemporaryDirectory() as run_dir:
            T.save_solution(self.problem, self.z, run_dir)
            follower = PlanFollower(run_dir)
        self.assertEqual(follower._self_contact(), (0.0, None))
        m, d = follower.model, follower.data
        roll = m.joint("left_shoulder_roll_joint").id
        d.qpos[m.jnt_qposadr[roll]] = m.jnt_range[roll, 0]
        mujoco.mj_forward(m, d)
        force, bodies = follower._self_contact()
        self.assertGreater(force, 50.0)
        self.assertEqual({m.body(b).name for b in bodies}, {"torso_link", "left_shoulder_roll_link"})


class ReducedBalanceSolverTests(unittest.TestCase):
    """Numerical regressions for torque-space BVLS, independent of a robot scene."""

    @staticmethod
    def solver(strength=1.0):
        from types import SimpleNamespace
        from src.playback import BalanceFinisher
        finisher = BalanceFinisher.__new__(BalanceFinisher)
        finisher.mass = 67.0
        finisher.m = SimpleNamespace(opt=SimpleNamespace(gravity=np.array([0., 0., -9.81])))
        finisher.tau_max = strength * np.linspace(18., 300., T.BODY)
        finisher.tau_min = -finisher.tau_max.copy()
        finisher.solver_tol, finisher.solver_max_iter = 1e-8, 300
        return finisher

    def test_reduced_balance_solver_respects_dynamics_and_motor_limits(self):
        rng = np.random.default_rng(42)
        n = 6 + T.BODY
        R = rng.normal(size=(n, n))
        M = R.T @ R + 5.0 * np.eye(n)
        h = rng.normal(size=n) * 30.0
        for strength in (0.6, 0.8, 1.0):
            for nb in (4, 28, 56):
                with self.subTest(strength=strength, contact_coefficients=nb):
                    f = self.solver(strength)
                    K = rng.normal(size=(n, nb))
                    # Mix acceleration and force tasks, including a deliberately aggressive target.
                    A = np.eye(n + nb)
                    A[n:, n:] /= 100.0
                    b = np.r_[rng.normal(size=n) * 100.0, rng.uniform(0.0, 1.0, nb)]
                    tau, a, beta = f._solve_reduced(M, h, K, [A[:n], A[n:]], [b[:n], b[n:]])
                    np.testing.assert_allclose(M @ a + h, np.r_[np.zeros(6), tau] + K @ beta,
                                               atol=1e-7, rtol=0.0)
                    self.assertTrue(np.all(tau >= f.tau_min))
                    self.assertTrue(np.all(tau <= f.tau_max))
                    self.assertTrue(np.all(beta >= 0.0))
                    self.assertTrue(np.any(np.isclose(np.abs(tau), f.tau_max)))

    def test_reduced_balance_solver_redistributes_saturated_torques(self):
        f = self.solver()
        f.tau_min, f.tau_max = -np.ones(T.BODY), np.ones(T.BODY)
        n = 6 + T.BODY
        # Unconstrained optimum is (2, 1.1); pinning both at +1 is suboptimal.
        # With the first motor saturated, the second should be free at +0.3.
        A = np.eye(n)
        A[7, 6] = -0.8
        b = np.zeros(n)
        b[6:8] = [2.0, -0.5]
        tau, a, beta = f._solve_reduced(np.eye(n), np.zeros(n), np.empty((n, 0)), [A], [b])
        np.testing.assert_allclose(tau[:2], [1.0, 0.3], atol=1e-9)
        np.testing.assert_allclose(tau[2:], 0.0, atol=1e-9)
        self.assertEqual(beta.size, 0)
        pinned = a.copy()
        pinned[7] = 1.0
        self.assertLess(np.linalg.norm(A @ a - b), np.linalg.norm(A @ pinned - b))

    def test_reduced_balance_solver_without_contacts(self):
        f = self.solver(0.6)
        f.tau_min *= 0.5                         # asymmetric bounds are also respected
        n = 6 + T.BODY
        M = np.diag(np.linspace(1., 3., n))
        h = np.linspace(-10., 20., n)
        target = np.r_[np.zeros(6), np.tile([-1000., 1000.], 14)[:T.BODY]]
        tau, a, beta = f._solve_reduced(M, h, np.empty((n, 0)), [np.eye(n)], [target])
        self.assertEqual(beta.shape, (0,))
        np.testing.assert_allclose(M @ a + h, np.r_[np.zeros(6), tau], atol=1e-10)
        np.testing.assert_allclose(tau, np.where(target[6:] < 0, f.tau_min, f.tau_max), atol=1e-9)

    def test_reduced_balance_solver_rejects_nonconvergence(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        f = self.solver()
        n = 6 + T.BODY
        with patch("src.playback.lsq_linear", return_value=SimpleNamespace(success=False, message="test failure")):
            with self.assertRaisesRegex(RuntimeError, "Reduced balance solve failed: test failure"):
                f._solve_reduced(np.eye(n), np.zeros(n), np.empty((n, 0)), [np.eye(n)], [np.zeros(n)])


class KeyframePathTests(unittest.TestCase):
    """The spline path through the keyframes that seeds the initial guess (src/dynamics.py)."""

    def test_anchor_foot_stays_flat_and_passes_through_keyframes(self):
        from src.dynamics import KeyframePath, keyframe_poses
        from src.kinematics import H1Kinematics
        config = T.default_config()
        model = mujoco.MjModel.from_xml_path(T.scene_path(config))
        data = mujoco.MjData(model)
        kin = H1Kinematics(model, data)
        path = KeyframePath(model, data, kin, keyframe_poses(model, T.keyframe_files(config)[:3]))
        for s in np.linspace(0, path.length, 9):                 # the anchor (left) foot stays flat
            path.qpos(s)
            self.assertAlmostEqual(data.xmat[kin.left_foot_body_id][8], 1.0)
        for k, (x, y, z, yaw) in enumerate(path.foot_poses):     # and passes through each keyframe's spot
            path.qpos(k)
            np.testing.assert_allclose(data.xpos[kin.left_foot_body_id], [x, y, z], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
