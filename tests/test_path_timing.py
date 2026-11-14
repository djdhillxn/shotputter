"""Path timing (src/dynamics.py): path dynamics terms, the pivoting anchor foot, TOPP-RA limits."""

from pathlib import Path
import unittest

import mujoco
import numpy as np

from src import dynamics as D
from src.stance import StanceSolver


ROOT = Path(__file__).resolve().parents[1]


class PathTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/h1_2_shotput_scene.xml"))
        poses = D.keyframe_poses(cls.model, D.KEYFRAMES)
        cls.data = mujoco.MjData(cls.model)
        cls.kin = D.H1Kinematics(cls.model, cls.data)
        cls.path = D.KeyframePath(cls.model, cls.data, cls.kin, poses)
        cls.timing = D.PathTiming(cls.path, StanceSolver(cls.model, cls.data, cls.kin), 8)

    def test_path_terms_match_mujoco_inverse_dynamics(self):
        m, d = self.model, self.data
        u, x = 0.7, 3.0
        for q, dq, ddq, a, b, g, _ in self.timing.samples[1::5]:
            d.qpos[:], d.qvel[:], d.qacc[:] = q, dq * np.sqrt(x), dq * u + ddq * x
            m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
            mujoco.mj_inverse(m, d)
            m.opt.disableflags = 0
            expected = d.qfrc_inverse - m.dof_damping * d.qvel   # path terms leave damping out
            np.testing.assert_allclose(a * u + b * x + g, expected, atol=1e-6)

    def test_anchor_foot_stays_flat_and_passes_through_keyframes(self):
        for k, (x, y, z, yaw) in enumerate(self.path.foot_poses):
            for s in np.linspace(0, self.path.length, 9):
                self.path.qpos(s)
                self.assertAlmostEqual(self.data.xmat[self.kin.left_foot_body_id][8], 1.0)
            self.path.qpos(k)
            np.testing.assert_allclose(self.data.xpos[self.kin.left_foot_body_id], [x, y, z], atol=1e-9)

    def test_kinematic_timing_respects_speed_and_acceleration_limits(self):
        t = self.timing
        result = t.solve("kinematic")
        self.assertTrue(result["feasible"])
        speed = np.sqrt(result["x"])
        self.assertEqual(speed[0], 0.0)
        for st, v, z, x in zip(result["stages"], speed, result["z"], result["x"]):
            dq = st.dq[t.body_dofs]
            self.assertTrue(np.all(np.abs(dq * v) <= t.v_max * (1 + 1e-6)))
            acc = dq * z[0] + st.ddq[t.body_dofs] * x
            self.assertTrue(np.all(np.abs(acc) <= st.b_ub[:D.BODY_JOINTS] * (1 + 1e-6) + 1e-9))
        report = t.report(result)
        for seg in report["segments"]:
            self.assertGreaterEqual(seg["duration_s"], seg["speed_only_bound_s"])

    def test_dynamic_scan_explains_infeasible_stretches(self):
        result = self.timing.solve("dynamic")
        if result["feasible"]:
            self.assertGreater(self.timing.report(result)["total_s"], 0)
            return
        report = self.timing.report(result)
        self.assertTrue(report["impossible_at_any_speed"])
        for stretch in report["impossible_at_any_speed"]:
            self.assertLessEqual(stretch["from_s"], stretch["to_s"])
            if "motor torque" in stretch["reason"]:
                self.assertTrue(all(x > 1.0 for x in stretch["torque_needed_x"].values()))


if __name__ == "__main__":
    unittest.main()
