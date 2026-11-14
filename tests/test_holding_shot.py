"""A pose without the shot in the hand (start_pose.holding_shot false), e.g. the finish."""

import json
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from src.configuration import CONFIG_DIR
from src.controller import SHOT_PARKED_XY_M, ThrowTrajectoryParams, WholeBodyShotPutController

FINISH = CONFIG_DIR / "experiments" / "the_final_resting_one.json"


class HoldingShotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(CONFIG_DIR.parent / "assets/h1_2_shotput_scene.xml"))
        cls.tmp = tempfile.TemporaryDirectory()
        config = json.loads(FINISH.read_text())
        config["extends"] = str(CONFIG_DIR / "base.json")
        config["start_pose"]["holding_shot"] = False
        config["balance_solve"].update(on=True, left_foot_weight=0.5)
        cls.path = Path(cls.tmp.name) / "finish.json"
        cls.path.write_text(json.dumps(config))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def reset(self):
        data = mujoco.MjData(self.model)
        ctrl = WholeBodyShotPutController(self.model, data)
        ctrl.reset(ThrowTrajectoryParams.from_config(self.path))
        return ctrl, data

    def test_the_robot_is_balanced_alone_and_the_arm_left_as_posed(self):
        ctrl, data = self.reset()
        solution = ctrl.stance_solution
        self.assertTrue(solution.success)
        self.assertFalse(solution.with_shot)
        robot_com = data.subtree_com[ctrl.kinematics.pelvis_id][:2]
        np.testing.assert_allclose(solution.com_xy, robot_com, atol=1e-9)    # no shot mass in the CoM
        self.assertLess(solution.com_error_m, 0.01)
        legs = np.arange(12)
        unchanged = np.setdiff1d(np.arange(len(solution.q)), legs)
        np.testing.assert_allclose(solution.q[unchanged], solution.q_prior[unchanged], atol=1e-12)

    def test_the_shot_lies_in_the_sector_and_nothing_is_released(self):
        ctrl, data = self.reset()
        shot = data.qpos[ctrl.kinematics.shot_qpos_adr:ctrl.kinematics.shot_qpos_adr + 3]
        np.testing.assert_allclose(shot[:2], SHOT_PARKED_XY_M)
        self.assertEqual(ctrl.contact_info["hand_contact_count"], 0)
        self.assertTrue(ctrl.released)
        self.assertEqual(ctrl.release_reason, "not_held")


if __name__ == "__main__":
    unittest.main()
