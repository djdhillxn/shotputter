"""
test_stance_solve.py
--------------------
The start pose of a keyframe pose file: reset() stands it on its planted foot (and brings the other
foot's toe down to the floor when asked), and the balance solve (src/stance.py) turns the human
prior into a statically balanced, both-feet-flat stance that carries the free shot, which the
controller holds under full contact physics.
"""

from pathlib import Path
import unittest

import mujoco
import numpy as np

from src.configuration import FOOT_ORIGIN_HEIGHT_M
from src.controller import ThrowTrajectoryParams, WholeBodyShotPutController
from src.stance import LEG_INDICES
from src.utils import heading, world_vertices

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "configs/experiments"
PILOT = EXPERIMENTS / "the_pilot.json"


class StanceSolveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/h1_2_shotput_scene.xml"))

    def setUp(self):
        self.data = mujoco.MjData(self.model)
        self.ctrl = WholeBodyShotPutController(self.model, self.data)

    def test_the_planted_foot_is_flat_on_its_spot(self):
        """Without the balance solve the pose hangs from its planted foot: that sole flat on z = 0 at
        the file's ankle point and heading. Such a pose can be previewed but not held."""
        params = ThrowTrajectoryParams.from_config(EXPERIMENTS / "the_release_position.json")
        self.ctrl.reset(params)
        self.assertIsNone(self.ctrl.stance_solution)
        pose, kin = params.settings["start_pose"], self.ctrl.kinematics
        self.assertEqual(pose["planted_foot"], "left")
        rot = self.data.xmat[kin.left_foot_body_id].reshape(3, 3)
        np.testing.assert_allclose(self.data.xpos[kin.left_foot_body_id][:2], pose["planted_foot_xy_m"], atol=1e-5)
        self.assertAlmostEqual(self.data.xpos[kin.left_foot_body_id][2], FOOT_ORIGIN_HEIGHT_M, places=5)
        np.testing.assert_allclose(rot[:, 2], [0.0, 0.0, 1.0], atol=1e-6)
        self.assertAlmostEqual(heading(rot), np.radians(pose["planted_foot_heading_deg"]), places=5)
        self.assertAlmostEqual(float(world_vertices(self.model, self.data, kin.left_foot_geom_id)[:, 2].min()), 0.0,
                               places=6)
        with self.assertRaisesRegex(ValueError, "balance_solve.on false"):
            self.ctrl.step(params)

    def test_the_other_foot_touches_the_floor_with_its_toe(self):
        """start_pose.other_foot toe: the other foot's ankle bends until its toe touches the floor."""
        self.ctrl.reset(ThrowTrajectoryParams.from_config(EXPERIMENTS / "the_one_after_the_initial_stance.json"))
        kin = self.ctrl.kinematics
        verts = world_vertices(self.model, self.data, kin.right_foot_geom_id)
        local = (verts - self.data.xpos[kin.right_foot_body_id]) @ self.data.xmat[kin.right_foot_body_id].reshape(3, 3)
        self.assertAlmostEqual(float(verts[local[:, 0] > 0.05, 2].min()), 0.0, places=4)   # the toe on the floor
        self.assertGreater(float(verts[local[:, 0] < -0.04, 2].min()), 0.01)               # the heel up

    def test_solution_is_flat_grounded_and_balanced(self):
        params = ThrowTrajectoryParams.from_config(PILOT)
        self.ctrl.reset(params)
        sol = self.ctrl.stance_solution
        self.assertTrue(sol.success, sol.message)
        for side in ("left", "right"):
            self.assertLess(sol.foot_tilt_deg[side], 0.5)
            self.assertLess(abs(sol.sole_centers[side][2]), 0.002)
        self.assertLess(sol.com_error_m, 0.005)
        self.assertAlmostEqual(self.ctrl.stance.lowest_sole_z(), 0.0, places=6)
        np.testing.assert_allclose(self.ctrl.q_cocked, sol.q)
        np.testing.assert_allclose(self.data.qpos[0:7], sol.base_qpos)
        # leg joints inside their limits with the configured margin
        ids = self.ctrl.kinematics.act_joint_ids[LEG_INDICES]
        margin = params.settings["balance_solve"]["leg_joint_margin_rad"] - 1e-6
        self.assertTrue(np.all(sol.q[LEG_INDICES] >= self.model.jnt_range[ids, 0] + margin))
        self.assertTrue(np.all(sol.q[LEG_INDICES] <= self.model.jnt_range[ids, 1] - margin))

    def test_static_torques_split_weight_by_support_ratio(self):
        params = ThrowTrajectoryParams.from_config(PILOT)
        self.ctrl.reset(params)
        tau, wrench = self.ctrl.stance.static_contact_torques(include_shot=True)
        self.assertTrue(np.all(np.isfinite(tau)))
        total = wrench[2] + wrench[8]
        weight = (self.ctrl.kinematics.robot_mass_kg + self.ctrl.stance.shot_mass_kg) * 9.81
        self.assertAlmostEqual(total, weight, delta=0.02 * weight)
        self.assertAlmostEqual(wrench[2] / total, params.settings["balance_solve"]["left_foot_weight"], delta=0.03)

    def test_cradle_turns_palm_up_within_arm_torque_limits(self):
        self.ctrl.reset(ThrowTrajectoryParams.from_config(PILOT))
        self.assertLess(self.ctrl.stance_palm_tilt_deg, 10.0)
        limits = self.model.actuator_ctrlrange[self.ctrl.stance.cradle_indices, 1]
        self.assertLess(np.max(np.abs(self.ctrl.stance.arm_static_torques()) / limits), 0.7)

    def test_later_waypoints_inherit_solved_joints(self):
        params = ThrowTrajectoryParams.from_config(PILOT)
        first = params.settings["waypoints"][0]
        params.settings["waypoints"] = [first, {"name": "torso_only", "duration_s": 0.5,
                                                "posture": {"torso_joint": -0.4}}]
        self.ctrl.reset(params)
        wps = self.ctrl.trajectory_waypoints
        torso = self.ctrl.joint_indices["torso_joint"]
        others = np.arange(self.ctrl.nu) != torso
        np.testing.assert_allclose(wps[1]["q"][others], wps[0]["q"][others])   # inherited, solved values
        self.assertAlmostEqual(wps[1]["q"][torso], -0.4)                       # explicit value kept
        np.testing.assert_allclose(wps[0]["q"], self.ctrl.stance_solution.q)

    def test_the_pilot_stands_where_its_file_puts_both_feet(self):
        """start_pose.other_foot_xy_m / other_foot_heading_deg and balance_solve.pelvis_heading_deg /
        max_trunk_tilt_deg: the solve holds both feet flat at the file's spots and headings (the
        no-step start), turns the pelvis to its heading, keeps the trunk upright and still puts the
        weight where the file says."""
        params = ThrowTrajectoryParams.from_config(PILOT)
        pose, solve = params.settings["start_pose"], params.settings["balance_solve"]
        self.ctrl.reset(params)
        sol, kin = self.ctrl.stance_solution, self.ctrl.kinematics
        self.assertTrue(sol.success, sol.message)
        self.assertEqual(sol.support_ratio, solve["left_foot_weight"])
        for body, xy, facing in ((kin.right_foot_body_id, pose["planted_foot_xy_m"], pose["planted_foot_heading_deg"]),
                                 (kin.left_foot_body_id, pose["other_foot_xy_m"], pose["other_foot_heading_deg"])):
            rot = self.data.xmat[body].reshape(3, 3)
            np.testing.assert_allclose(self.data.xpos[body][:2], xy, atol=0.002)
            self.assertLess(abs(np.degrees(heading(rot)) - facing), 0.2)
            self.assertLess(np.degrees(np.arccos(min(1.0, rot[2, 2]))), 0.5)          # flat
        pelvis = self.data.xmat[kin.pelvis_id].reshape(3, 3)
        self.assertLess(abs(np.degrees(heading(pelvis)) - solve["pelvis_heading_deg"]), 1.5)
        for body in (kin.pelvis_id, self.model.body("torso_link").id):
            tilt = np.degrees(np.arccos(np.clip(self.data.xmat[body][8], -1.0, 1.0)))
            self.assertLess(tilt, solve["max_trunk_tilt_deg"] + 0.5)

    def test_hold_stands_and_carries_shot(self):
        params = ThrowTrajectoryParams.from_config(PILOT)
        tel = self.ctrl.run_rollout(params, duration_s=3.0)
        self.assertTrue(tel.contact_valid, tel.contact_error)
        self.assertTrue(tel.robot_remained_standing)
        self.assertIsNone(tel.release_state)                    # shot never left the hand
        self.assertGreater(np.mean(tel.shot_hand_force_n[-200:]), 60.0)
        self.assertLess(abs(tel.pelvis_pos_m[-1, 2] - tel.pelvis_pos_m[0, 2]), 0.01)
        com_drift = np.linalg.norm(tel.com_pos_m[-1, :2] - self.ctrl.stance_solution.com_xy)
        self.assertLess(com_drift, 0.02)
        left_share = np.mean(tel.left_grf_n[-200:]) / np.mean(tel.grf_normal_n[-200:])
        self.assertAlmostEqual(left_share, params.settings["balance_solve"]["left_foot_weight"], delta=0.1)


if __name__ == "__main__":
    unittest.main()
