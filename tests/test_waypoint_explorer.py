"""
test_waypoint_explorer.py
-------------------------
Unit tests verifying the Waypoint Explorer backend HTTP server,
REST endpoints, config loading, and save verification.
"""

import json
import threading
import unittest
import urllib.error
import urllib.request
import urllib.parse

from waypoint_explorer import WaypointExplorerHandler, ThreadedHTTPServer, find_free_port, PROJECT_ROOT, sanitize_config_name


class TestWaypointExplorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = find_free_port(preferred_port=8990)
        cls.server = ThreadedHTTPServer(("127.0.0.1", cls.port), WaypointExplorerHandler)
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_status_endpoint(self):
        req = urllib.request.urlopen(f"{self.base_url}/api/status")
        self.assertEqual(req.status, 200)
        data = json.loads(req.read().decode())
        self.assertEqual(data.get("status"), "ok")

    def test_list_configs_endpoint(self):
        req = urllib.request.urlopen(f"{self.base_url}/api/configs")
        self.assertEqual(req.status, 200)
        data = json.loads(req.read().decode())
        configs = data.get("configs", [])
        self.assertTrue(len(configs) > 0)
        names = [c["name"] for c in configs]
        self.assertIn("the_pilot.json", names)

    def test_load_config_endpoint(self):
        url = f"{self.base_url}/api/config?file=configs/waypoints/the_pilot.json"
        req = urllib.request.urlopen(url)
        self.assertEqual(req.status, 200)
        data = json.loads(req.read().decode())
        self.assertIn("data", data)
        self.assertIn("waypoints", data["data"])
        on_disk = json.loads((PROJECT_ROOT / "configs/waypoints/the_pilot.json").read_text())
        self.assertEqual(data["data"]["waypoints"], on_disk["waypoints"])          # the file as it is
        pose = data["data"]["start_pose"]
        self.assertEqual(pose["planted_foot"], "right")
        self.assertEqual(len(pose["planted_foot_xy_m"]), 2)
        self.assertEqual(len(pose["other_foot_xy_m"]), 2)
        self.assertEqual(data["inherited"]["start_pose"]["planted_foot"], "right")   # from base.json

    def test_load_intermediate_position(self):
        url = f"{self.base_url}/api/config?file=configs/waypoints/an_intermediate_position.json"
        data = json.loads(urllib.request.urlopen(url).read().decode())
        self.assertNotIn("initial_base", data["data"])
        self.assertEqual(data["data"]["start_pose"]["planted_foot"], "right")
        self.assertAlmostEqual(data["data"]["start_pose"]["planted_foot_heading_deg"], -130.0)
        self.assertEqual(data["data"]["balance_solve"]["left_foot_weight"], 0.15)

    def test_html_served(self):
        req = urllib.request.urlopen(f"{self.base_url}/waypoint_explorer.html")
        self.assertEqual(req.status, 200)
        html = req.read().decode()
        self.assertIn("Unitree H1-2", html)
        self.assertIn("Shotput Trajectory Waypoint Explorer", html)
        # Check directional change highlights
        self.assertIn("cell-changed-increase", html)
        self.assertIn("cell-changed-decrease", html)
        self.assertIn("change-badge-increase", html)
        self.assertIn("change-badge-decrease", html)
        # Check footer info bar is present below table
        self.assertIn("infoFooterBar", html)
        self.assertIn("info-footer-bar", html)
        pos_table = html.find('id="tableContainer"')
        pos_footer = html.find('id="infoFooterBar"')
        self.assertTrue(pos_table > 0 and pos_footer > pos_table, "Footer info bar must be placed after table container")
        # Check joint limits format with line break
        self.assertIn("<br><span style=\"color:#64748b;\">(", html)
        # Check sticky column width optimization
        self.assertIn("min-width: 215px;", html)
        self.assertNotIn("joints changed", html)
        # Balance solve controls map to the config's "balance_solve" section
        for element_id in ("stanceEnabled", "stanceSupportRatio", "stanceScale", "stanceJointMargin", "stanceCradle"):
            self.assertIn(f'id="{element_id}"', html)
        # Base card keeps its fields but drops the explanatory subtitles and yaw presets
        self.assertNotIn("base-field-subtext", html)
        self.assertNotIn("pill-preset", html)
        # Check the start pose card controls
        self.assertIn("baseConfigCard", html)
        for element_id in ("selectPlantedFoot", "selectOtherFoot", "inputFootX", "inputFootY", "inputFootHeading",
                           "inputRaise"):
            self.assertIn(f'id="{element_id}"', html)
        self.assertIn("wp-stance-yaw-row", html)

    def test_save_config_creates_backup_and_updates(self):
        # Test save to a temporary experiment file
        test_rel_path = "configs/waypoints/_test_tmp_experiment.json"
        test_file = PROJECT_ROOT / test_rel_path
        initial_data = {"description": "Initial test", "waypoints": []}
        test_file.write_text(json.dumps(initial_data))

        try:
            # Update data
            updated_data = {"description": "Updated test", "waypoints": [{"name": "wp1", "duration_s": 0.5}]}
            payload = json.dumps({"filePath": test_rel_path, "data": updated_data}).encode("utf-8")

            req = urllib.request.Request(
                f"{self.base_url}/api/save",
                data=payload,
                headers={"Content-Type": "application/json"}
            )
            resp = urllib.request.urlopen(req)
            self.assertEqual(resp.status, 200)

            # Check that file was updated on disk
            saved_disk = json.loads(test_file.read_text())
            self.assertEqual(saved_disk["description"], "Updated test")

            # Check that .bak backup was created
            bak_file = test_file.with_suffix(".json.bak")
            self.assertTrue(bak_file.exists())
            bak_disk = json.loads(bak_file.read_text())
            self.assertEqual(bak_disk["description"], "Initial test")
        finally:
            if test_file.exists():
                test_file.unlink()
            bak_file = test_file.with_suffix(".json.bak")
            if bak_file.exists():
                bak_file.unlink()

    def _post(self, endpoint, body):
        req = urllib.request.Request(f"{self.base_url}{endpoint}", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            resp = urllib.request.urlopen(req)
            return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def test_sanitize_config_name(self):
        self.assertEqual(sanitize_config_name("Power Position"), "power_position.json")
        self.assertEqual(sanitize_config_name("release-keyframe.json"), "release_keyframe.json")
        self.assertEqual(sanitize_config_name("../../etc/passwd"), "etcpasswd.json")
        with self.assertRaises(ValueError):
            sanitize_config_name("  ../ ")

    def test_create_config_new_file_and_no_overwrite(self):
        target = PROJECT_ROOT / "configs/waypoints/zz_test_tmp_create.json"
        data = {"description": "created", "waypoints": [{"name": "wp1", "hold_duration_s": 1.0}]}
        try:
            status, res = self._post("/api/create", {"name": "ZZ Test Tmp Create", "data": data})
            self.assertEqual(status, 200, res)
            self.assertEqual(res["path"], "configs/waypoints/zz_test_tmp_create.json")
            self.assertEqual(json.loads(target.read_text()), data)
            # A second create with the same name must not overwrite
            status, res = self._post("/api/create", {"name": "zz_test_tmp_create.json", "data": {"x": 1}})
            self.assertEqual(status, 409)
            self.assertEqual(json.loads(target.read_text()), data)
            # Shows up in the config list
            listed = json.loads(urllib.request.urlopen(f"{self.base_url}/api/configs").read().decode())
            self.assertIn("zz_test_tmp_create.json", [c["name"] for c in listed["configs"]])
        finally:
            if target.exists():
                target.unlink()

    def test_create_config_rejects_bad_input(self):
        status, _ = self._post("/api/create", {"name": "///", "data": {}})
        self.assertEqual(status, 400)
        status, _ = self._post("/api/create", {"name": "ok_name"})
        self.assertEqual(status, 400)
        self.assertFalse((PROJECT_ROOT / "configs/waypoints/ok_name.json").exists())

    def test_timing_endpoint(self):
        files = ["configs/waypoints/the_pilot.json", "configs/waypoints/the_one_after_the_initial_stance.json"]
        status, res = self._post("/api/timing", {"files": files, "mode": "kinematic", "points": 10})
        self.assertEqual(status, 200)
        self.assertEqual(res["keyframes"], files)
        self.assertEqual(res["path_length"], 1)
        self.assertTrue(res["kinematic"]["feasible"])
        self.assertNotIn("dynamic", res)
        self.assertGreater(res["kinematic"]["segments"][0]["duration_s"], 0)
        status, _ = self._post("/api/timing", {"files": files[:1]})
        self.assertEqual(status, 400)
        status, _ = self._post("/api/timing", {"files": files + ["configs/waypoints/nope.json"]})
        self.assertEqual(status, 404)
        html = urllib.request.urlopen(f"{self.base_url}/waypoint_explorer.html").read().decode()
        for element_id in ("btnTiming", "timingModal", "timingFiles", "btnRunTiming"):
            self.assertIn(f'id="{element_id}"', html)


if __name__ == "__main__":
    unittest.main()
