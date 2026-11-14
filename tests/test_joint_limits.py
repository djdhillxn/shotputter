"""
test_joint_limits.py
--------------------
The simulated robot must keep the real Unitree H1-2 joint limits: the scene, the
waypoint explorer's limit table, and every config value all agree with the
official URDF (assets/h1_2_description/h1_2.urdf). The scene's model audit
(src/inspect_h1.py) counts its joints and masses once each.
"""

import glob
import json
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET

import mujoco

ROOT = Path(__file__).resolve().parents[1]


def urdf_limits():
    root = ET.parse(ROOT / "assets/h1_2_description/h1_2.urdf").getroot()
    limits = {}
    for joint in root.iter("joint"):
        limit = joint.find("limit")
        if joint.get("type") == "revolute" and limit is not None:
            limits[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")),
                                         float(limit.get("effort")))
    return limits


class JointLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/h1_2_shotput_scene.xml"))
        cls.urdf = urdf_limits()
        cls.scene = {cls.model.joint(i).name: tuple(cls.model.jnt_range[i])
                     for i in range(cls.model.njnt) if cls.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE}

    def test_scene_matches_official_urdf(self):
        self.assertEqual(set(self.scene), set(self.urdf))
        for name, (lo, hi) in self.scene.items():
            with self.subTest(joint=name):
                self.assertAlmostEqual(lo, self.urdf[name][0], places=4)
                self.assertAlmostEqual(hi, self.urdf[name][1], places=4)

    def test_actuator_torques_match_official_urdf(self):
        for a in range(self.model.nu):
            name = self.model.joint(self.model.actuator_trnid[a, 0]).name
            with self.subTest(joint=name):
                self.assertAlmostEqual(self.model.actuator_ctrlrange[a, 1], self.urdf[name][2], places=4)

    def test_explorer_limit_table_matches_scene(self):
        html = (ROOT / "waypoint_explorer.html").read_text()
        rows = re.findall(r'\{ id: \d+, name: "(\w+)", [^}]*?min: ([-\d.]+), max: ([-\d.]+),', html)
        self.assertEqual({name for name, _, _ in rows}, set(self.scene))
        for name, lo, hi in rows:
            with self.subTest(joint=name):
                self.assertAlmostEqual(float(lo), self.scene[name][0], places=4)
                self.assertAlmostEqual(float(hi), self.scene[name][1], places=4)

    def test_every_config_value_is_within_limits(self):
        def walk(node, where):
            if isinstance(node, dict):
                for key, value in node.items():
                    if key in self.scene and isinstance(value, (int, float)) and not isinstance(value, bool):
                        lo, hi = self.scene[key]
                        self.assertTrue(lo - 1e-9 <= value <= hi + 1e-9, f"{where}.{key} = {value}")
                    else:
                        walk(value, f"{where}.{key}")
            elif isinstance(node, list):
                for i, value in enumerate(node):
                    walk(value, f"{where}[{i}]")

        for path in sorted(glob.glob(str(ROOT / "configs/**/*.json"), recursive=True)):
            walk(json.loads(Path(path).read_text()), Path(path).name)

    def test_scene_audit_does_not_double_count_shot_or_free_joints(self):
        from src.inspect_h1 import audit_mjcf_model
        report = audit_mjcf_model(ROOT / "assets/h1_2_shotput_scene.xml", {})
        self.assertEqual(report["free_joint_count"], 2)
        self.assertEqual(report["hinge_joint_count"], 51)
        self.assertAlmostEqual(report["total_robot_mass_kg"], 67.3676, places=4)
        self.assertAlmostEqual(report["total_system_mass_kg"], 74.6276, places=4)
        self.assertAlmostEqual(report["shot_mass_in_scene_kg"], 7.26)


if __name__ == "__main__":
    unittest.main()
