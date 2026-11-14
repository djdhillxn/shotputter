"""Config loading: the JSON keyframe pose files (inheritance, validation, snapshots), run_shotput's
command line, the YAML configs of the trajectory optimization and playback, and the code style."""

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import mujoco

from src import configuration
from src.configuration import CONFIG_DIR, load_config, save_resolved_config
from src.controller import ThrowTrajectoryParams, WholeBodyShotPutController


ROOT = Path(__file__).resolve().parents[1]
PILOT = CONFIG_DIR / "experiments/the_pilot.json"


class PoseFileTests(unittest.TestCase):
    """The JSON keyframe pose files: configs/base.json and configs/experiments/."""

    def write_config(self, folder, updates, name="pose.json"):
        document = {"extends": str(PILOT), **updates}
        path = Path(folder) / name
        path.write_text(json.dumps(document))
        return path

    def test_relative_inheritance_and_recursive_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "tuning.json").write_text(json.dumps({"balance": {"standing_sagittal": {"kp": 123}}}))
            self.write_config(folder, {"controller": "tuning.json", "start_pose": {"raise_m": 0.01}}, "parent.json")
            child = self.write_config(folder, {"extends": "parent.json",
                                               "balance_solve": {"left_foot_weight": 0.4}}, "child.json")
            result = load_config(child)
        self.assertEqual(result["start_pose"]["raise_m"], 0.01)
        self.assertEqual(result["start_pose"]["other_foot_heading_deg"], -37.0)        # from the pilot
        self.assertEqual(result["balance_solve"]["left_foot_weight"], 0.4)
        self.assertEqual(result["balance_solve"]["pelvis_heading_deg"], -68.0)          # from the pilot
        self.assertEqual(result["run"]["camera_azimuth_deg"], 45.0)                     # from base.json
        self.assertEqual(result["controller"]["balance"]["standing_sagittal"], {"kp": 123, "kd": 80.0})

    def test_unknown_fields_bad_numbers_and_wrong_values_fail_clearly(self):
        invalid = [
            {"run": {"speed": 0}},
            {"run": {"duration_s": True}},
            {"run": {"release_shot": False}},
            {"parameters": {"initial_pelvis_x_m": 0}},
            {"start_pose": {"pelvis_placement": {"y_m": 0}}},
            {"start_pose": {"planted_foot": "none"}},
            {"start_pose": {"planted_foot": "middle"}},
            {"start_pose": {"other_foot": "flat"}},
            {"start_pose": {"other_foot_heading_deg": None}},         # the spot and the heading go together
            {"start_pose": {"other_foot_xy_m": [0.8]}},
            {"balance_solve": {"on": False}},                          # the other foot's spot needs the solve
            {"balance_solve": {"left_foot_weight": 1.5}},
            {"balance_solve": {"max_trunk_tilt_deg": 120}},
            {"balance_solve": {"pelvis_heading_deg": "west"}},
            {"controller": {"balance": {"typo": 1}}},
            {"waypoints": [{"name": "w", "posture": {"left_knee_joint": "bent"}}]},
            {"waypoints": [{"name": "w", "feet_planted": True}]},
            {"waypoints": [{"name": "w", "support_ratio": 0.3}]},
        ]
        with tempfile.TemporaryDirectory() as folder:
            for updates in invalid:
                with self.subTest(updates=updates):
                    path = self.write_config(folder, updates)
                    with self.assertRaises(ValueError):
                        load_config(path)

    def test_duplicate_keys_and_inheritance_cycles_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.json"
            path.write_text('{"run": {}, "run": {}}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                load_config(path)
            path.write_text('{"extends": "bad.json"}')
            with self.assertRaisesRegex(ValueError, "inheritance cycle"):
                load_config(path)

    def test_resolved_snapshot_is_independent_and_replayable(self):
        with tempfile.TemporaryDirectory() as folder:
            source = self.write_config(folder, {"start_pose": {"raise_m": 0.01}})
            original = ThrowTrajectoryParams.from_config(source)
            saved = save_resolved_config(original, folder)
            source.write_text("{}")
            replay = ThrowTrajectoryParams.from_config(saved)
            self.assertEqual(original.to_config(), replay.to_config())
            replay.settings["start_pose"]["raise_m"] = 0.02
            self.assertEqual(original.settings["start_pose"]["raise_m"], 0.01)

    def test_waypoint_postures_name_real_joints_within_their_limits(self):
        model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/h1_2_shotput_scene.xml"))
        ctrl = WholeBodyShotPutController(model, mujoco.MjData(model))
        params = ThrowTrajectoryParams.from_config(PILOT)
        posture = params.settings["waypoints"][0]["posture"]
        posture["typo_joint"] = 0.1
        with self.assertRaisesRegex(ValueError, "Unknown joint"):
            ctrl.reset(params)
        del posture["typo_joint"]
        posture["left_knee_joint"] = 10
        with self.assertRaisesRegex(ValueError, "outside joint limits"):
            ctrl.reset(params)
        params.settings["waypoints"] = []
        with self.assertRaisesRegex(ValueError, "at least one waypoint"):
            ctrl.reset(params)

    def test_run_shotput_holds_a_pose_and_protects_its_results(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            config = self.write_config(folder, {})
            command = [sys.executable, "run_shotput.py", "--config", str(config), "--headless",
                       "--duration", "0.02", "--output-dir", str(folder / "run")]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            saved = json.loads((folder / "run/resolved_config.json").read_text())
            self.assertEqual(saved["run"]["duration_s"], 0.02)
            for name in ("pose_targets.json", "metrics.json", "telemetry.npz"):
                self.assertTrue((folder / "run" / name).exists(), name)
            repeated = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("Results already exist", repeated.stderr)
            unsolved = subprocess.run([sys.executable, "run_shotput.py", "--config",
                                       str(CONFIG_DIR / "experiments/the_release_position.json"), "--headless",
                                       "--output-dir", str(folder / "release")], cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(unsolved.returncode, 0)
            self.assertIn("can only be previewed", unsolved.stderr)

    def test_python_source_contains_no_type_annotations(self):
        for path in [*ROOT.glob("*.py"), *ROOT.joinpath("src").glob("*.py")]:
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.AnnAssign, path)
                if isinstance(node, ast.arg):
                    self.assertIsNone(node.annotation, path)
                if isinstance(node, ast.FunctionDef):
                    self.assertIsNone(node.returns, path)
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, ("typing", "__future__"), path)


class YamlConfigTests(unittest.TestCase):
    """The YAML configs of the trajectory optimization and playback (configs/throw/)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text)
        return path

    def test_numbers_are_numbers(self):
        config = configuration.load_optimization()
        self.assertIsInstance(config["objective"]["torque"], float)
        self.assertEqual(config["time"]["knots"], {"turn": 24, "strike": 20, "follow": 12})
        self.assertIsInstance(config["time"]["knots"]["turn"], int)
        self.assertEqual(config["solver"]["ipopt"]["sb"], "yes")
        plain = self.write("plain.yaml", "a: 1e-3\nb: -3E5\nc: 2\nd: 1.5\n")
        self.assertEqual(configuration.load_yaml(plain), {"a": 1e-3, "b": -3e5, "c": 2, "d": 1.5})

    def test_a_variant_states_only_what_differs(self):
        self.write("base.yaml", "time:\n  knots: {turn: 24, strike: 20}\n  bounds: [1, 2]\nname: base\n")
        variant = self.write("variant.yaml", "extends: base.yaml\ntime:\n  knots: {turn: 30}\n  bounds: [5]\n")
        config = configuration.load_yaml(variant)
        self.assertEqual(config, {"time": {"knots": {"turn": 30, "strike": 20}, "bounds": [5]}, "name": "base"})

    def test_a_misspelt_key_is_an_error(self):
        self.write("base.yaml", "time:\n  knots: {turn: 24}\n")
        variant = self.write("variant.yaml", "extends: base.yaml\ntime:\n  knot: {turn: 30}\n")
        with self.assertRaises(KeyError) as caught:
            configuration.load_yaml(variant)
        self.assertIn("time.knot", str(caught.exception))

    def test_ipopt_options_may_be_added(self):
        variant = self.write("variant.yaml", f"extends: {configuration.OPTIMIZATION_YAML}\nsolver:\n  ipopt: {{print_frequency_iter: 5}}\n")
        self.assertEqual(configuration.load_yaml(variant)["solver"]["ipopt"]["print_frequency_iter"], 5)

    def test_a_dumped_config_reads_back_the_same(self):
        for config in (configuration.load_optimization(), configuration.load_playback()):
            path = self.dir / "dumped.yaml"
            configuration.dump_yaml(config, path)
            self.assertEqual(configuration.load_yaml(path), config)


if __name__ == "__main__":
    unittest.main()
