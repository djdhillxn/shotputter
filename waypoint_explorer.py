#!/usr/bin/env python3
"""
waypoint_explorer.py
--------------------
Local HTTP Server and CLI Launcher for the Unitree H1-2 Shotput Waypoint Explorer.

Serves the interactive standalone UI (`waypoint_explorer.html`) and provides REST endpoints
to list, load, and directly save experiment waypoint configurations to disk in `configs/experiments/`.
"""

import argparse
import http.server
import json
import re
import shutil
import socketserver
import sys
import threading
import urllib.parse
import webbrowser
from datetime import datetime
from pathlib import Path

from src.configuration import CONFIG_DIR, _read_inherited, merge_config


PROJECT_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DIR = PROJECT_ROOT / "configs" / "experiments"
DEFAULT_CONFIG_PATH = EXPERIMENTS_DIR / "the_pilot.json"
HTML_FILE = PROJECT_ROOT / "waypoint_explorer.html"


def inherited_sections(target, data):
    """start_pose / balance_solve a config file inherits (base.json plus its extends
    chain, without the file itself), so the explorer can show values it does not set."""
    try:
        merged = _read_inherited(CONFIG_DIR / "base.json")
        if isinstance(data.get("extends"), str):
            merged = merge_config(merged, _read_inherited(target.parent / data["extends"]))
        return {key: merged.get(key) for key in ("start_pose", "balance_solve")}
    except ValueError:
        return None


def sanitize_config_name(name):
    """'Power Position' -> 'power_position.json'. Raises ValueError for unusable names."""
    stem = str(name).strip()
    if stem.lower().endswith(".json"):
        stem = stem[:-5]
    stem = re.sub(r"[\s\-]+", "_", stem.lower())
    stem = re.sub(r"[^a-z0-9_]", "", stem).strip("_")
    if not stem:
        raise ValueError("File name must contain letters or digits.")
    if len(stem) > 80:
        raise ValueError("File name is too long (max 80 characters).")
    return stem + ".json"


class WaypointExplorerHandler(http.server.SimpleHTTPRequestHandler):
    """Custom HTTP handler serving waypoint_explorer.html with live REST endpoints."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PROJECT_ROOT), **kwargs)

    def end_headers(self):
        # Prevent browser caching so live updates and JSON reloads are always instantaneous
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self.send_response(302)
            self.send_header("Location", "/waypoint_explorer.html")
            self.end_headers()
            return

        if path == "/api/status":
            self._send_json({"status": "ok", "state": "running", "root": str(PROJECT_ROOT)})
            return

        if path == "/api/configs":
            self._handle_list_configs()
            return

        if path == "/api/config":
            query = urllib.parse.parse_qs(parsed.query)
            file_param = query.get("file", ["configs/experiments/the_pilot.json"])[0]
            self._handle_load_config(file_param)
            return

        super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/save":
            self._handle_save_config()
            return

        if path == "/api/create":
            self._handle_create_config()
            return

        if path == "/api/timing":
            self._handle_timing()
            return

        self.send_error(404, "Endpoint not found")

    def _handle_create_config(self):
        """Create a NEW config file in configs/experiments/ (never overwrites)."""
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            data = payload.get("data")
            if not isinstance(data, dict):
                self._send_json({"error": "Missing 'data' object in request body"}, status_code=400)
                return
            try:
                filename = sanitize_config_name(payload.get("name", ""))
            except ValueError as e:
                self._send_json({"error": str(e)}, status_code=400)
                return
            target = EXPERIMENTS_DIR / filename
            rel_path = str(target.relative_to(PROJECT_ROOT))
            if target.exists():
                self._send_json({"error": f"{rel_path} already exists; pick another name.",
                                 "path": rel_path}, status_code=409)
                return
            EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Created new config {target}")
            self._send_json({"status": "ok", "path": rel_path, "name": filename})
        except Exception as e:
            print(f"Error creating config: {e}", file=sys.stderr)
            self._send_json({"error": str(e)}, status_code=500)

    def _handle_timing(self):
        """Fastest timing along the path through keyframe files (src.dynamics.time_keyframes).
        Body: {"files": [paths in order], "mode": "kinematic"|"both", "hand": "push"|"grip", "points": int}."""
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            files = [self._resolve_safe_path(f) for f in payload.get("files", [])]
            if len(files) < 2:
                self._send_json({"error": "Pick at least two keyframe files, in order."}, status_code=400)
                return
            missing = [str(f) for f in files if not f.is_file()]
            if missing:
                self._send_json({"error": f"File not found: {missing[0]}"}, status_code=404)
                return
            modes = ("kinematic",) if payload.get("mode") == "kinematic" else ("kinematic", "dynamic")
            hand = "grip" if payload.get("hand") == "grip" else "push"
            points = max(10, min(120, int(payload.get("points", 40))))
            from src.dynamics import time_keyframes
            with TIMING_LOCK:   # one MuJoCo model, one run at a time
                report = time_keyframes(files, points, modes, hand, model=_timing_model())
            report["keyframes"] = [str(f.relative_to(PROJECT_ROOT)) for f in files]
            self._send_json(report)
        except Exception as e:
            print(f"Error timing keyframes: {e}", file=sys.stderr)
            self._send_json({"error": f"{type(e).__name__}: {e}"}, status_code=500)

    def _send_json(self, data, status_code=200):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_list_configs(self):
        configs = []
        if EXPERIMENTS_DIR.exists():
            for f in sorted(EXPERIMENTS_DIR.glob("*.json")):
                rel_path = f.relative_to(PROJECT_ROOT)
                has_waypoints = False
                desc = ""
                try:
                    with open(f, "r", encoding="utf-8") as fp:
                        d = json.load(fp)
                        has_waypoints = "waypoints" in d and len(d["waypoints"]) > 0
                        desc = d.get("description", "")
                except Exception:
                    pass
                configs.append({
                    "name": f.name,
                    "path": str(rel_path),
                    "has_waypoints": has_waypoints,
                    "description": desc,
                    "is_default": (f.resolve() == DEFAULT_CONFIG_PATH.resolve()),
                })
        self._send_json({"configs": configs, "default": "configs/experiments/the_pilot.json"})

    def _resolve_safe_path(self, rel_or_abs):
        candidate = (PROJECT_ROOT / rel_or_abs).resolve()
        # Security: restrict file writes to within PROJECT_ROOT
        if not candidate.is_relative_to(PROJECT_ROOT):
            raise PermissionError("Path traversal outside project root is not permitted.")
        return candidate

    def _handle_load_config(self, rel_path):
        try:
            target = self._resolve_safe_path(rel_path)
            if not target.exists() or not target.is_file():
                self._send_json({"error": f"File not found: {rel_path}"}, status_code=404)
                return
            with open(target, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._send_json({"path": rel_path, "data": data, "inherited": inherited_sections(target, data)})
        except Exception as e:
            self._send_json({"error": str(e)}, status_code=500)

    def _handle_save_config(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8"))

            rel_path = payload.get("filePath", "configs/experiments/the_pilot.json")
            data = payload.get("data")
            if data is None:
                self._send_json({"error": "Missing 'data' in request body"}, status_code=400)
                return

            target = self._resolve_safe_path(rel_path)
            target.parent.mkdir(parents=True, exist_ok=True)

            # Create an automatic timestamped backup if target already exists
            if target.exists():
                bak_path = target.with_suffix(target.suffix + ".bak")
                shutil.copyfile(target, bak_path)

            formatted_json = json.dumps(data, indent=2) + "\n"
            target.write_text(formatted_json, encoding="utf-8")

            print(f"[{datetime.now().strftime('%H:%M:%S')}] Saved updated config to {target}")
            self._send_json({
                "status": "ok",
                "message": f"Successfully saved to {rel_path}",
                "path": rel_path,
                "saved_at": datetime.now().isoformat(),
            })
        except Exception as e:
            print(f"Error saving config: {e}", file=sys.stderr)
            self._send_json({"error": str(e)}, status_code=500)


TIMING_LOCK = threading.Lock()
_TIMING_MODEL = []


def _timing_model():
    """The MuJoCo scene, loaded once on the first timing request."""
    if not _TIMING_MODEL:
        import mujoco
        _TIMING_MODEL.append(mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "assets/h1_2_shotput_scene.xml")))
    return _TIMING_MODEL[0]


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def find_free_port(preferred_port=8050, max_attempts=20):
    import socket
    for port in range(preferred_port, preferred_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred_port


def main():
    parser = argparse.ArgumentParser(
        description="Launch local HTTP server and UI for Unitree H1-2 Shotput Waypoint Explorer."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="Port to bind local web server (default: 8050)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically launch web browser",
    )
    args = parser.parse_args()

    port = find_free_port(args.port)
    server_address = ("127.0.0.1", port)
    url = f"http://localhost:{port}/waypoint_explorer.html"

    print("=" * 80)
    print("UNITREE H1-2 SHOTPUT WAYPOINT EXPLORER")
    print("=" * 80)
    print(f"  Project Root       : {PROJECT_ROOT}")
    print(f"  Explorer URL       : {url}")
    print(f"  Default Experiment : configs/experiments/the_pilot.json")
    print(f"  Live Disk Saving   : ENABLED (overwrites file and writes .bak backup)")
    print("=" * 80)
    print("Serving HTTP. Press Ctrl+C to terminate the server.\n")

    httpd = ThreadedHTTPServer(server_address, WaypointExplorerHandler)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Waypoint Explorer server.")
        httpd.server_close()


if __name__ == "__main__":
    main()
