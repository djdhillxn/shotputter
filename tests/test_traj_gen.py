"""E0 (src/traj_gen.py): the cradle path, the palm tilt, the timing LP, the fixed base and the
settings check. The whole pipeline is checked by running it (python -m src.traj_gen)."""
from copy import deepcopy
import unittest

import mujoco
import numpy as np

from src.configuration import load_optimization, load_yaml, repo_path
from src.traj_gen import (CONFIG, CradlePath, TimingGrid, activate_fixture, active_names,
                          axis_rotation_error, check_settings, direction, make_model, solve_timing)

CFG = load_yaml(repo_path(CONFIG))


def shapes():
    """The shipped angles plus each delivery shape on its own (a curved entry without drop)."""
    out = {a: deepcopy(CFG) for a in CFG["angles"]}
    flat = deepcopy(CFG)
    flat["angles"] = {40: dict(CFG["angles"][55], entry_drop_deg=0.0, support_pulse_deg=6.0, terminal_tilt_deg=None)}
    out[40] = flat
    return out


def central(f, s, h=1e-6):
    return (np.asarray(f(s + h)) - np.asarray(f(s - h))) / (2 * h)


class CradlePathTest(unittest.TestCase):
    def test_release_point_and_direction(self):
        for angle, cfg in shapes().items():
            path = CradlePath(angle, cfg)
            p, v, _ = path.geometry(0.)
            np.testing.assert_allclose(p, 0., atol=1e-15)
            p, v, a = path.geometry(path.L)
            np.testing.assert_allclose(v, direction(angle), atol=1e-12)   # leaves along the launch direction
            if path.offset is not None:
                np.testing.assert_allclose(p, path.offset, atol=1e-12)
            # The follow-through ends at rest on the retreat, still pointing along d.
            p_end, v_end, a_end = path.geometry(path.total)
            np.testing.assert_allclose(v_end, direction(angle), atol=1e-12)
            np.testing.assert_allclose(p_end - p, path.follow * path.d - path.retreat, atol=1e-12)

    def test_derivatives_and_joins(self):
        for angle, cfg in shapes().items():
            path = CradlePath(angle, cfg)
            joins = [path.L] + ([path.prefix] if path.line else [])
            for s in np.r_[np.linspace(1e-4, path.total - 1e-4, 57), [j + e for j in joins for e in (-1e-4, 1e-4)]]:
                p, v, a = path.geometry(s)
                np.testing.assert_allclose(central(lambda x: path.geometry(x)[0], s), v, atol=1e-7)
                np.testing.assert_allclose(central(lambda x: path.geometry(x)[1], s), a, atol=2e-6)
            for j in joins:                                # C2 at every join
                for k in range(3):
                    np.testing.assert_allclose(path.geometry(j - 1e-12)[k], path.geometry(j + 1e-12)[k], atol=1e-8)

    def test_palm_tilt(self):
        for angle, cfg in shapes().items():
            path = CradlePath(angle, cfg)
            shape = cfg["angles"][angle]
            self.assertEqual(path.tilt(0.), (0., 0.))
            final = shape["palm_tilt_deg"] if shape["terminal_tilt_deg"] is None else shape["terminal_tilt_deg"]
            self.assertAlmostEqual(path.tilt(path.L)[0], np.deg2rad(final), places=12)   # the pulse is gone
            self.assertEqual(path.tilt(path.total), path.tilt(path.L))
            for s in np.linspace(1e-4, path.L - 1e-4, 41):
                self.assertAlmostEqual(central(lambda x: path.tilt(x)[0], s), path.tilt(s)[1], places=6)
        pulsed, plain = CradlePath(15, CFG), deepcopy(CFG)    # 15 deg: palm 10 deg, pulse 12 deg
        plain["angles"][15]["support_pulse_deg"] = 0.
        plain = CradlePath(15, plain)
        for u in np.linspace(CFG["palm"]["pulse_rise_u"], CFG["palm"]["pulse_fall_u"], 9):
            self.assertAlmostEqual(pulsed.tilt(u * pulsed.L)[0] - plain.tilt(u * plain.L)[0], np.deg2rad(12.), places=12)

    def test_axis_rotation_error(self):
        rng = np.random.default_rng(0)
        for a, b in [rng.normal(size=(2, 3)) for _ in range(20)] + [(np.array([0, 0, 1.]), np.array([0, 0, -1.]))]:
            a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
            r = axis_rotation_error(a, b)
            theta = np.linalg.norm(r)
            k = r / theta
            rotated = a * np.cos(theta) + np.cross(k, a) * np.sin(theta) + k * (k @ a) * (1 - np.cos(theta))
            np.testing.assert_allclose(rotated, b, atol=1e-12)
        np.testing.assert_array_equal(axis_rotation_error([0, 0, 1.], [0, 0, 1.]), np.zeros(3))


class TimingTest(unittest.TestCase):
    def test_lp_limits_and_clock(self):
        timing = CFG["timing"]
        grid = TimingGrid(0.54, 0.13, timing["grid_m"])
        rng = np.random.default_rng(1)
        qs = np.outer(1 + 0.5 * np.sin(np.linspace(0, 3, len(grid.s))), rng.uniform(0.5, 2., 7))
        caps = np.full(7, 9.)
        result = solve_timing(grid, qs, caps, timing, 8.)
        self.assertLessEqual(result.speed_ratio, timing["speed_fraction"] + 1e-6)
        speed = np.sqrt(np.maximum(0, grid.X @ result.x.c))
        self.assertLessEqual(np.max(speed[grid.s <= 0.35 * 0.54]), timing["early_speed_m_s"] + 1e-6)
        self.assertLessEqual(np.max(np.abs(grid.U[grid.carrying] @ result.x.c)), 8. + 1e-6)
        # The clock: sdot and sddot are the derivatives of s, continuous through release and rest.
        for t in np.r_[np.linspace(0.01, result.end - 0.01, 61), result.duration]:
            s, ds, dds = result.state(t)
            self.assertAlmostEqual(central(lambda x: result.state(x)[0], t, 1e-6), ds, places=5)
            self.assertAlmostEqual(central(lambda x: result.state(x)[1], t, 1e-6), dds, delta=2e-3 * max(1, abs(dds)))
        np.testing.assert_allclose(result.state(result.duration - 1e-9), result.state(result.duration + 1e-9), atol=1e-5)
        self.assertAlmostEqual(result.state(result.duration)[2], 0., places=5)   # sddot = 0 at release
        self.assertEqual(result.state(result.end), (0.54 + 0.13, 0., 0.))
        self.assertEqual(result.state(-1.), (0., 0., 0.))


class FixtureTest(unittest.TestCase):
    def test_fixture_holds_the_pose_it_is_activated_at(self):
        from src.kinematics import H1Kinematics
        base = load_optimization()
        base["robot"].update(shot_mass_kg=4., shot_diameter_m=.110)
        m = make_model(base, CFG["fixture"]["solref_s"])
        d = mujoco.MjData(m)
        kin = H1Kinematics(m, d)
        names, arm, fingers, held = active_names(m)
        self.assertEqual((len(arm), len(fingers), len(held)), (7, 12, 32))
        self.assertAlmostEqual(m.body_mass[kin.shot_body_id], 4.)
        self.assertAlmostEqual(m.geom_size[m.geom("shot_geom").id, 0], .055)
        d.qpos[:3] += [.1, -.2, .4]
        d.qpos[3:7] = [np.cos(.2), 0, 0, np.sin(.2)]
        d.qpos[kin.act_qpos_adr[held[0]]] = .1
        activate_fixture(m, d, kin, names, held)      # raises unless every constraint is met here
        self.assertEqual(int(np.count_nonzero(d.eq_active)), 33)
        self.assertEqual(int(m.jnt_type[kin.shot_joint_id]), int(mujoco.mjtJoint.mjJNT_FREE))
        self.assertFalse(any(kin.shot_body_id in (int(m.eq_obj1id[i]), int(m.eq_obj2id[i])) for i in range(m.neq)))


class SettingsTest(unittest.TestCase):
    def test_shipped_and_bad_settings(self):
        check_settings(deepcopy(CFG))
        bad = [("release_offset_m", [-0.1, 0., 0.2]), ("terminal_line_fraction", 0.6), ("entry_drop_deg", 10.),
               ("support_pulse_deg", -1.), ("max_delivery_accel_m_s2", 0.)]
        for key, value in bad:
            cfg = deepcopy(CFG)
            cfg["angles"][35][key] = value
            with self.assertRaises(ValueError, msg=key):
                check_settings(cfg)
        cfg = deepcopy(CFG)
        cfg["angles"][55]["terminal_line_fraction"] = 0.2     # a straight end needs an explicit release point
        with self.assertRaises(ValueError):
            check_settings(cfg)
        cfg = deepcopy(CFG)
        del cfg["angles"][15]["palm_tilt_deg"]
        with self.assertRaises(ValueError):
            check_settings(cfg)


if __name__ == "__main__":
    unittest.main()
