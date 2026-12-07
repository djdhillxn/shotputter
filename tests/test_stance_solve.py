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

from src.controller import ThrowTrajectoryParams, WholeBodyShotPutController
from src.stance import FOOT_ORIGIN_HEIGHT_M, LEG_INDICES, foot_targets, hold_torques, solve_stance, static_forces
from src.utils import heading, skew, world_vertices

ROOT = Path(__file__).resolve().parents[1]
WAYPOINTS = ROOT / "configs/waypoints"
PILOT = WAYPOINTS / "the_pilot.json"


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
        params = ThrowTrajectoryParams.from_config(WAYPOINTS / "the_release_position.json")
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
        self.ctrl.reset(ThrowTrajectoryParams.from_config(WAYPOINTS / "the_one_after_the_initial_stance.json"))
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
        self.assertAlmostEqual(self.ctrl.soles.lowest(self.model, self.data), 0.0, places=6)
        np.testing.assert_allclose(self.ctrl.q_cocked, sol.q)
        np.testing.assert_allclose(self.data.qpos[0:7], sol.base_qpos)
        # leg joints inside their limits with the configured margin
        ids = self.ctrl.kinematics.act_joint_ids[LEG_INDICES]
        margin = params.settings["balance_solve"]["leg_joint_margin_rad"] - 1e-6
        self.assertTrue(np.all(sol.q[LEG_INDICES] >= self.model.jnt_range[ids, 0] + margin))
        self.assertTrue(np.all(sol.q[LEG_INDICES] <= self.model.jnt_range[ids, 1] - margin))

    def test_static_torques_split_weight_by_support_ratio(self):
        """hold_torques: the floor carries the robot and the shot, split between the feet as solved,
        each foot pushing down (no point pulls) through the middle of its sole."""
        params = ThrowTrajectoryParams.from_config(PILOT)
        self.ctrl.reset(params)
        f, tau = hold_torques(self.ctrl.statics, self.model, self.data, True)
        self.assertTrue(np.all(np.isfinite(tau)))
        statics = self.ctrl.statics
        total, left = f[:, 2].sum(), f[:statics.per_foot, 2].sum()
        self.assertAlmostEqual(total, statics.weight, delta=0.02 * statics.weight)
        self.assertAlmostEqual(left / total, params.settings["balance_solve"]["left_foot_weight"], delta=0.03)
        self.assertGreaterEqual(f[:, 2].min(), 0.0)
        for feet, side in zip(statics.soles.feet(), ("left", "right")):
            P = statics.soles.points_world(self.data)[feet.start:feet.stop]
            cop = f[feet.start:feet.stop, 2] @ P[:, :2] / f[feet.start:feet.stop, 2].sum()
            np.testing.assert_allclose(cop, statics.soles.center_world(self.data, side)[:2], atol=0.005)

    def test_floor_force_fit_handles_three_collinear_toe_points(self):
        points = np.array([[0.15, -0.04, 0.0], [0.15, 0.04, 0.0], [0.15, 0.0, 0.0],
                           [-0.15, -0.04, 0.1], [-0.15, 0.04, 0.1], [-0.15, 0.0, 0.1]])
        jacobian = np.array([np.c_[np.eye(3), -skew(point)] for point in points])
        need = np.array([0.0, 0.0, 600.0, 0.0, -90.0, 0.0])
        forces, _ = static_forces(jacobian, points, np.zeros((2, 3)), need, 3,
                                  active=[True, True, True, False, False, False])
        np.testing.assert_allclose(np.einsum("nkj,nk->j", jacobian, forces), need, atol=1e-8)
        np.testing.assert_array_equal(forces[3:], 0.0)
        self.assertGreaterEqual(forces[:, 2].min(), 0.0)

    def test_cradle_turns_palm_up_within_arm_torque_limits(self):
        """The grip: the palm up (GRIP_UP), the shot and the hand clear of the body, and every motor
        within balance_solve.max_torque_fraction of its limit, in the stance's own static model and
        in the hold's feedforward."""
        params = ThrowTrajectoryParams.from_config(PILOT)
        self.ctrl.reset(params)
        sol, statics = self.ctrl.stance_solution, self.ctrl.statics
        self.assertLess(self.ctrl.stance_palm_tilt_deg, 0.5)
        fraction = params.settings["balance_solve"]["max_torque_fraction"]
        self.assertLessEqual(np.max(np.abs(sol.tau) / statics.tau_max), fraction + 1e-6)
        _, tau = hold_torques(statics, self.model, self.data, True)
        self.assertLessEqual(np.max(np.abs(tau[:27]) / statics.tau_max), fraction + 1e-3)
        statics.template = self.data.qpos.copy()
        gaps, _ = statics.clearances(statics.fk(statics.pose(self.data.qpos)), True, statics.grip_groups)
        self.assertGreaterEqual(gaps.min(), 0.015 - 1e-6)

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

    def test_finish_stance_with_share_band_and_free_upper(self):
        params = ThrowTrajectoryParams.from_config(WAYPOINTS / "the_final_resting_one.json")
        self.ctrl.reset(params)
        feet = foot_targets(self.ctrl.soles, self.data)
        feet["left"]["anchor"] = feet["left"]["anchor"] + np.array([0.15, -0.05])
        sol = solve_stance(self.ctrl.statics, self.data.qpos.copy(), share=0.5, with_shot=False,
                           feet=feet, max_tilt_deg=15.0, share_band=(0.2, 0.8), free_upper=True)
        self.assertTrue(sol.success, sol.message)
        self.assertGreaterEqual(sol.support_ratio, 0.2 - 1e-5)
        self.assertLessEqual(sol.support_ratio, 0.8 + 1e-5)
        self.assertLess(sol.com_error_m, 0.01)


if __name__ == "__main__":
    unittest.main()
