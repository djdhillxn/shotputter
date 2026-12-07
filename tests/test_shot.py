"""Physics regression tests for the free 7.26 kg shot and actual robot surfaces."""

from pathlib import Path
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from src.controller import ThrowTrajectoryParams, WholeBodyShotPutController
from src.shot import ContactPhysicsError, ShotPlacementError


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs/waypoints/the_pilot.json"


def pilot(**posture):
    """The pilot keyframe (balance-solved, shot in the cradled palm), with posture changes."""
    params = ThrowTrajectoryParams.from_config(PILOT)
    params.settings["waypoints"][0]["posture"].update(posture)
    return params


class ShotContactTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/h1_2_shotput_scene.xml"))
        self.ctrl = WholeBodyShotPutController(self.model, mujoco.MjData(self.model))

    def test_regulation_dimensions_mass_inertia_and_no_attachment(self):
        m, c = self.model, self.ctrl
        self.assertAlmostEqual(c.shot_contact.radius_m * 2, 0.110)
        self.assertAlmostEqual(c.shot_contact.mass_kg, 7.26)
        np.testing.assert_allclose(m.body_inertia[c.kinematics.shot_body_id], 0.4 * 7.26 * 0.055**2)
        self.assertEqual(m.jnt_type[c.kinematics.shot_joint_id], mujoco.mjtJoint.mjJNT_FREE)
        self.assertEqual(m.neq, 0)   # no equality constraint in the scene: nothing attaches the shot

    def test_collision_coverage_matches_every_visual_robot_mesh(self):
        m, contact = self.model, self.ctrl.shot_contact
        for visual in range(m.ngeom):
            if (m.body_rootid[m.geom_bodyid[visual]] != self.ctrl.kinematics.pelvis_id
                    or m.geom_type[visual] != mujoco.mjtGeom.mjGEOM_MESH):
                continue
            copies = [g for g in contact.robot_geoms
                      if m.geom_bodyid[g] == m.geom_bodyid[visual]
                      and m.geom_dataid[g] == m.geom_dataid[visual]
                      and np.allclose(m.geom_pos[g], m.geom_pos[visual])
                      and np.allclose(m.geom_quat[g], m.geom_quat[visual])]
            self.assertTrue(copies, f"Uncovered visual geom {visual}")
        self.assertGreater(len(contact.hand_geoms), 12)

    def test_reset_every_keyframe_pose_without_overlap(self):
        for path in sorted((ROOT / "configs/waypoints").glob("*.json")):
            with self.subTest(config=path.name):
                params = ThrowTrajectoryParams.from_config(path)
                self.ctrl.reset(params)
                c = self.ctrl
                self.assertEqual(c.contact_info["max_penetration_m"], 0)
                for geom in c.shot_contact.robot_geoms:
                    gap = mujoco.mj_geomDistance(self.model, c.data, c.shot_contact.geom_id, geom, 0.2, None)
                    self.assertGreaterEqual(gap, -1e-7)
                if params.settings["start_pose"]["holding_shot"]:
                    self.assertLess(c.contact_info["hand_distance_m"], 0.000501)
                else:   # a pose without the shot (e.g. the finish): it lies far from the robot
                    self.assertEqual(c.contact_info["robot_contact_count"], 0)
                    self.assertGreater(c.contact_info["hand_distance_m"], 0.1)

    def test_impossible_torso_pose_is_rejected_and_the_cradle_repairs_it(self):
        inside = dict(right_shoulder_pitch_joint=-1.1115, right_shoulder_roll_joint=-0.158,   # the shot would sit
                      right_shoulder_yaw_joint=0.2512, right_elbow_joint=-0.6974,             # inside the torso
                      right_wrist_roll_joint=-2.128, right_wrist_pitch_joint=0.4325, right_wrist_yaw_joint=-1.24)
        p = pilot(**inside)
        p.settings["balance_solve"]["on"] = False
        p.settings["start_pose"].update(other_foot_xy_m=None, other_foot_heading_deg=None)
        with self.assertRaisesRegex(ShotPlacementError, "No collision-free"):
            self.ctrl.reset(p)
        self.ctrl.reset(pilot(**inside))   # the cradle moves the arm until the shot clears
        self.assertLessEqual(self.ctrl.contact_info["max_penetration_m"],
                             self.ctrl.shot_contact.settings["max_penetration_m"])

    def test_palm_supports_weight_without_weld_or_external_force(self):
        tel = self.ctrl.run_rollout(pilot(), 1.0)
        self.assertTrue(tel.contact_valid, tel.contact_error)
        self.assertIsNone(tel.release_state)
        self.assertGreater(tel.shot_hand_contact_count[-1], 1)
        self.assertGreater(np.mean(tel.shot_hand_force_n[-200:]), 60.0)
        self.assertLess(np.mean(tel.shot_hand_force_n[-200:]), 120.0)
        self.assertLessEqual(tel.max_shot_penetration_m, self.ctrl.shot_contact.settings["max_penetration_m"])
        np.testing.assert_array_equal(self.ctrl.data.xfrc_applied, 0)
        np.testing.assert_array_equal(self.ctrl.data.qfrc_applied, 0)

    def test_an_unsupported_shot_falls_out_of_the_hand(self):
        p = pilot(right_wrist_roll_joint=0.0, right_wrist_yaw_joint=0.1)
        p.settings["balance_solve"]["shot_in_palm"] = False      # no cradle: the palm does not face up
        tel = self.ctrl.run_rollout(p, 0.2)
        self.assertTrue(tel.contact_valid, tel.contact_error)
        self.assertEqual(tel.release_reason, "grip_loss")
        self.assertIsNone(tel.release_command_time_s)
        self.assertLess(tel.shot_pos_m[-1, 2], tel.shot_pos_m[0, 2] - 0.05)

    def test_shot_collides_with_finger_palm_and_torso_surfaces(self):
        c, m = self.ctrl, self.model
        c.reset(pilot())
        for body_name in ("R_index_proximal", "right_wrist_yaw_link", "torso_link"):
            with self.subTest(body=body_name):
                geom = next(g for g in c.shot_contact.robot_geoms if m.body(m.geom_bodyid[g]).name == body_name)
                c.data.qpos[c.kinematics.shot_qpos_adr:c.kinematics.shot_qpos_adr + 3] = c.data.geom_xpos[geom] + np.array([0.001, 0.002, 0.003])
                mujoco.mj_forward(m, c.data)
                matches = [i for i in range(c.data.ncon)
                           if set(c.data.contact[i].geom) == {geom, c.shot_contact.geom_id}]
                self.assertTrue(matches)
                force = np.zeros(6)
                mujoco.mj_contactForce(m, c.data, matches[0], force)
                self.assertGreater(force[0], 0)
                with self.assertRaises(ContactPhysicsError):
                    c.shot_contact.check(c.shot_contact.summary())

    def test_rejected_step_restores_state_and_stays_stopped_until_reset(self):
        c, p = self.ctrl, pilot()
        c.reset(p)
        before = c.data.qpos.copy(), c.data.qvel.copy(), c.data.time
        with patch.object(c.shot_contact, "check", side_effect=ContactPhysicsError("test invalid contact")):
            with self.assertRaises(ContactPhysicsError):
                c.step(p)
        np.testing.assert_array_equal(c.data.qpos, before[0])
        np.testing.assert_array_equal(c.data.qvel, before[1])
        self.assertEqual(c.data.time, before[2])
        self.assertEqual(self.model.opt.timestep, 0.0005)
        with self.assertRaises(ContactPhysicsError):
            c.step(p)
        c.reset(p)
        c.step(p)
        self.assertIsNone(c.physics_error)


if __name__ == "__main__":
    unittest.main()
