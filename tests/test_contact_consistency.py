"""Package B: contact constraints, using analytic synthetic point kinematics."""
from types import SimpleNamespace as NS
from unittest import TestCase

import numpy as np

from src import traj_opt as T
from src.configuration import contact_feasibility_ok


class ContactConsistencyTests(TestCase):
    def problem(self, reference=.02):
        p = T.ThrowProblem.__new__(T.ThrowProblem)
        p.cfg = T.default_config()
        p.cfg["feet"]["slip_reference_step_s"] = reference
        # v12's contact scales, off in optimization.yaml since 2026-12-14
        p.cfg["solver"]["contact_scaling"] = {"slip": 1.0e5, "complementarity": 1.0e2,
                                              "capture_complementarity": 1.0e2, "friction": 1.0e2}
        p.slip_reference_step = reference
        p.kind, p.N, p.nc, p.per_foot = "max_distance", 3, 1, 1
        p.seg, p.ds = np.arange(3), np.array([.1, .2, .4])
        p.time_unit = T.TIME_UNIT_S
        p.off = {"x": 0, "f": 4 * T.NX, "dur": 4 * T.NX + 9}
        p.tm = NS(feet_x=[0, 1, 2])
        p.outline, p.motion_margin_coef, p.two_feet_from = [0], [], 4
        p.mu, p.limit_r2, p.lift = .8, 1., (.003, 3.)
        return p

    def state(self, p, durations, velocity):
        z = np.zeros(p.off["dur"] + 3)
        z[p.off["dur"]:] = np.array(durations) / p.time_unit
        x = 0.
        for k in range(p.N + 1):
            z[p.ix(k)[:3]] = [x, .01, .002]
            if k < p.N:
                z[p.iforce(k)] = [.01, .02, .1]
                x += velocity * p.ds[k] * durations[p.seg[k]]
        return z

    def block(self, p, z, k, want_jac=False):
        jp = np.zeros((1, 3, T.NX))
        jp[0, :, :3] = np.eye(3)
        KT = [{"P": z[p.ix(i)[:3]][None, :], "JP": jp} for i in range(p.N + 1)]
        F = z[p.off["f"]:p.off["dur"]].reshape(p.N, p.nc, 3)
        return p._feet_block(k, KT, F, z[p.off["dur"]:] * p.time_unit, want_jac)

    def test_same_velocity_same_constraint_at_different_dt(self):
        p = self.problem()
        for durations in ([.1, .2, .3], [.2, .1, .05]):
            z = self.state(p, durations, .025)
            for k in range(1, p.N + 1):
                spec = p._feet_columns(k)[2]
                g = self.block(p, z, k)[0]
                load = .1 if k == p.N else .2
                step = .025 * .02
                self.assertAlmostEqual(g[spec.index(("slip", 0))], load * step**2)
                self.assertAlmostEqual(g[spec.index(("lift", 0))], (step**2 - .009**2) / .006)
        p = self.problem(None)
        z = self.state(p, [.1,.2,.3], .025)
        self.assertNotIn("dt", p._feet_columns(1)[1])
        g = self.block(p, z, 1)[0]
        self.assertAlmostEqual(g[p._feet_columns(1)[2].index(("slip",0))], .2*(.025*.01)**2)

    def test_analytic_jacobian_including_duration_at_every_boundary(self):
        for reference in (None, .02):
            p = self.problem(reference)
            z = self.state(p, [.1, .2, .3], .08)
            for k in range(p.N + 1):
                cols, pos, spec = p._feet_columns(k)
                g, J = self.block(p, z, k, True)
                if k and reference is not None:
                    self.assertEqual(cols[pos["dt"]], p.idur(p.seg[k - 1]))
                for j, c in enumerate(cols):
                    plus, minus = z.copy(), z.copy()
                    plus[c] += 1e-7
                    minus[c] -= 1e-7
                    fd = (self.block(p, plus, k)[0] - self.block(p, minus, k)[0]) / 2e-7
                    np.testing.assert_allclose(J[:, j], fd, atol=1e-8, rtol=1e-6)

    def test_actual_sparse_structure_has_only_the_correct_duration_column(self):
        p = self.problem()
        p.r, p.nw, p.n_sep = 2, 1, 0
        p.C = np.diag(p.ds)
        p.tm.row_x, p.tm.hand_x = [[] for _ in range(T.NX)], []
        p.tm.row_corner, p.tm.row_hand = np.zeros((T.NX,1),bool), np.zeros(T.NX,bool)
        p.tm.corner_x = [[0,1,2]]
        p.tm.groups, p.tm.group_margin = [("legs",)], np.array([.005])
        p.flat, p.margin_coef = [], np.zeros((0,1))
        p.capture_knots, p.min_width, p.end_left_share, p.rest_knots = [], None, None, 2
        p.shot_at_neck = p.cfg["rules"]["shot_at_neck_m"]
        p.off, n = {}, 0
        for name,size in (("x",4*T.NX),("tau",3*T.BODY),("f",9),("lam",2),
                          ("hold",T.BODY+4),("settle",T.BODY+3),("dur",3),("beta",0)):
            p.off[name] = n
            n += size
        p.terminal_tilts = [("pelvis", .96), ("torso", .94)]
        p._structure()
        terminal = next(b for b in p.blocks if b["kind"] == "terminal tilt")
        self.assertEqual(terminal["k"], p.N)
        np.testing.assert_allclose(p.cl[terminal["start"]:terminal["start"]+2], [.96,.94])
        for row in range(terminal["start"],terminal["start"]+2):
            np.testing.assert_array_equal(p.jac_cols[p.jac_rows==row], p.ix(p.N))
        for b in p.blocks:
            if b["kind"] != "feet":
                continue
            k = b["k"]
            _, _, spec = p._feet_columns(k)
            for local,(kind,_) in enumerate(spec):
                row = b["start"]+local
                dcols = p.jac_cols[(p.jac_rows==row)&(p.jac_cols>=p.off["dur"])]
                if kind in ("slip","lift"):
                    np.testing.assert_array_equal(dcols,[p.idur(p.seg[k-1])])
                else:
                    self.assertEqual(len(dcols),0)
        self.assertEqual(len(p.contact_rows["friction"]),5)

    def test_friction_and_lift_row_mapping_and_final_budget(self):
        p = self.problem()
        spec = p._feet_columns(1)[2]
        n = len(spec)
        hold, settle = n, n + T.NX + 3 + p.nc + 2
        p.m_rows = settle + T.NX + p.nc + 2
        p.blocks = [{"kind":"feet", "k":1, "start":0, "size":n},
                    {"kind":"hold", "start":hold, "size":settle-hold},
                    {"kind":"settle", "start":settle, "size":p.m_rows-settle}]
        p.cl = np.full(p.m_rows, -np.inf)
        p.cu = np.zeros(p.m_rows)
        p.jac_rows = np.arange(p.m_rows)
        p._scale_contact_rows()
        friction = [spec.index(("friction",0)), hold+T.NX+3, settle+T.NX]
        lift = spec.index(("lift",0))
        np.testing.assert_array_equal(p.contact_rows["friction"], friction)
        np.testing.assert_array_equal(p.contact_rows["lift"], [lift])
        np.testing.assert_array_equal(p.row_scale[friction], 100.)
        for rnd in p.cfg["rounds"]:
            p.set_round(rnd)
            np.testing.assert_array_equal(p.cu[friction], 0.)
            self.assertEqual(p.cu[lift], 0.)
        g = np.zeros(p.m_rows)
        p.evaluate = lambda z, want_jac: (g, None)
        def report():
            return {"contact_feasibility":p.contact_feasibility(None)}
        self.assertTrue(contact_feasibility_ok(p.cfg, report()))
        for i in friction:
            g[i] = (0.005)**2  # ghost friction at zero normal load
            self.assertFalse(contact_feasibility_ok(p.cfg, report()))
            g[i] = 0.
        g[lift] = 1.1e-4
        self.assertFalse(contact_feasibility_ok(p.cfg, report()))
        g[lift] = 0.
        g[friction[0]] = np.nan
        self.assertFalse(contact_feasibility_ok(p.cfg, report()))
        self.assertFalse(contact_feasibility_ok(p.cfg, {"contact_feasibility":{"valid":True}}))
        self.assertTrue(contact_feasibility_ok({"solver":{"contact_scaling":{"slip":1e5}}},
                                               {"contact_feasibility":{"valid":True}}))

    def test_reference_config_validation_and_experiment_inheritance(self):
        from pathlib import Path
        from src.configuration import OPTIMIZATION_YAML, load_optimization
        for path in (Path(OPTIMIZATION_YAML).parent / "experiments").glob("*.yaml"):
            cfg = T.check_config(load_optimization(path))
            self.assertIsNone(cfg["feet"]["slip_reference_step_s"])
            self.assertEqual(set(T.contact_scales(cfg).values()), {1.0})
        for bad in (0., -1., True, "0.02", np.nan, np.inf):
            cfg = T.default_config()
            cfg["feet"]["slip_reference_step_s"] = bad
            with self.assertRaises(ValueError):
                T.check_config(cfg)
