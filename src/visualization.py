"""Pause, step, inspect phases, and render actual simulated poses with live hot-reloading."""

from copy import deepcopy
import json
from pathlib import Path
from queue import SimpleQueue
import time

import mujoco
import numpy as np

from .shot_contact import ContactPhysicsError
from .configuration import apply_cli_overrides, get_config_dependencies
from .experiments import advance_to_time, inspect_state, phase_checkpoints, phase_name


class FileWatcher:
    """Watches experiment configurations, profiles, and python source files for changes on disk."""

    def __init__(self, config_source=None, watch_code=True, check_interval_s=0.1):
        self.config_source = config_source
        self.watch_code = watch_code
        self.check_interval_s = check_interval_s
        self.project_root = Path(__file__).resolve().parents[1]
        self._config_paths = set()
        self._code_paths = set()
        self._mtimes = {}
        self._last_check_monotonic = 0.0
        self.refresh_tracked_files()

    def refresh_tracked_files(self):
        """Update the set of tracked file paths and record their initial mtimes."""
        self._config_paths = set()
        if self.config_source:
            try:
                self._config_paths = get_config_dependencies(self.config_source)
            except Exception:
                try:
                    p = Path(self.config_source).resolve()
                    if p.exists():
                        self._config_paths = {p}
                except Exception:
                    pass

        self._code_paths = set()
        if self.watch_code:
            src_dir = self.project_root / "src"
            if src_dir.is_dir():
                self._code_paths.update(p.resolve() for p in src_dir.glob("*.py"))
            run_script = (self.project_root / "run_shotput.py").resolve()
            if run_script.exists():
                self._code_paths.add(run_script)

        # Record initial modification timestamps without triggering false reload
        for path in self._config_paths | self._code_paths:
            if path not in self._mtimes and path.exists():
                try:
                    self._mtimes[path] = path.stat().st_mtime
                except OSError:
                    pass

    def check(self):
        """
        Check if any watched file has been modified on disk.
        Returns: (changed: bool, path: Path | None, change_type: str | None)
        """
        now = time.monotonic()
        if now - self._last_check_monotonic < self.check_interval_s:
            return False, None, None
        self._last_check_monotonic = now

        # 1. Check experiment / profile JSON configurations first
        for path in list(self._config_paths):
            try:
                if not path.exists():
                    continue
                mtime = path.stat().st_mtime
                prev = self._mtimes.get(path)
                if prev is not None and mtime > prev:
                    self._mtimes[path] = mtime
                    return True, path, "config"
                self._mtimes[path] = mtime
            except OSError:
                pass

        # 2. Check Python source files
        for path in list(self._code_paths):
            try:
                if not path.exists():
                    continue
                mtime = path.stat().st_mtime
                prev = self._mtimes.get(path)
                if prev is not None and mtime > prev:
                    self._mtimes[path] = mtime
                    return True, path, "code"
                self._mtimes[path] = mtime
            except OSError:
                pass

        return False, None, None


class Playback:
    """Playback commands and live hot-reloading controller loop."""

    def __init__(
        self,
        ctrl,
        params,
        paused=None,
        speed=None,
        start_time=None,
        duration_s=None,
        config_source=None,
        cli_overrides=None,
        watch=True,
    ):
        self.ctrl = ctrl
        self.params = params
        self.config_source = config_source or getattr(params, "_config_source", None)
        self.cli_overrides = deepcopy(cli_overrides) if cli_overrides else {}
        self.watch = watch

        run = params.settings["run"]
        self.paused = (run["paused"] or run["preview"]) if paused is None else paused
        self.speed = run["speed"] if speed is None else speed
        self.duration_s = run["duration_s"] if duration_s is None else duration_s
        self.start_time = (0.0 if run["preview"] else run["start_time_s"]) if start_time is None else start_time
        self.time_credit_s = 0.0
        self.commands = SimpleQueue()

        self.last_reload_time = None
        self.last_error = None
        self.watcher = FileWatcher(self.config_source, watch_code=True) if watch else None

        ctrl.reset(params)
        advance_to_time(ctrl, params, self.start_time)

    def key_callback(self, keycode):
        # The viewer invokes this on its UI thread. Queue commands so only the
        # simulation thread writes MuJoCo data and controller bookkeeping.
        if 0 <= keycode < 128:
            self.commands.put(chr(keycode).upper())

    def reload_config(self, changed_path=None, force=False):
        """Reload configuration from disk, apply CLI overrides, and reset simulation."""
        if not self.config_source:
            self.ctrl.reset(self.params)
            return False

        from .controller import ThrowTrajectoryParams

        # Retry loop to smoothly handle atomic file saves / non-flushed writes from editors
        new_params = None
        last_err = None
        for attempt in range(4):
            try:
                new_params = ThrowTrajectoryParams.from_config(self.config_source)
                if self.cli_overrides:
                    apply_cli_overrides(new_params, self.cli_overrides)
                new_params.validate()
                break
            except Exception as err:
                last_err = err
                time.sleep(0.025)

        file_name = changed_path.name if changed_path else Path(self.config_source).name
        if new_params is None:
            self.last_error = f"{file_name}: {last_err}"
            print(f"\n[Hot-Reload] ⚠️  Parse/Validation error in {file_name}:")
            print(f"             {last_err}")
            print("             [Keeping previous simulation active; waiting for next valid save]")
            return False

        try:
            candidate_data = mujoco.MjData(self.ctrl.model)
            candidate = type(self.ctrl)(self.ctrl.model, candidate_data)
            candidate.reset(new_params)
            self.ctrl.reset(new_params)
            self.params = new_params
            run = new_params.settings["run"]
            self.duration_s = run["duration_s"]
            if self.cli_overrides.get("speed") is not None:
                self.speed = self.cli_overrides["speed"]
            self.time_credit_s = 0.0

            start_t = 0.0 if run["preview"] else run["start_time_s"]
            if self.cli_overrides.get("start_time_s") is not None:
                start_t = self.cli_overrides["start_time_s"]
            if start_t > 0:
                advance_to_time(self.ctrl, self.params, start_t)

            from .stance import store_solved_for_run
            store_solved_for_run(self.ctrl, new_params, self.config_source, self.cli_overrides)

            if self.watcher:
                self.watcher.refresh_tracked_files()

            self.last_error = None
            self.last_reload_time = time.time()

            num_waypoints = len(new_params.settings.get("waypoints", []))
            ts = time.strftime("%H:%M:%S")
            print("=" * 80)
            print(f"[Hot-Reload] ⚡ {file_name} modified at {ts}")
            print(f"[Hot-Reload] ✨ Reloaded successfully ({num_waypoints} waypoints, duration {self.duration_s:.2f}s) | Reset to t={start_t:.3f}s")
            print("=" * 80)
            return True
        except Exception as err:
            self.last_error = f"Reset failed: {err}"
            print(f"\n[Hot-Reload] ⚠️  Controller reset failed with new config: {err}")
            return False

    def reload_code(self, changed_path=None):
        """Reload Python source modules in-place and recreate controller."""
        file_name = changed_path.name if changed_path else "code"
        ts = time.strftime("%H:%M:%S")
        print("=" * 80)
        print(f"[Hot-Reload] 🐍 Python code modified: {file_name} at {ts}")
        import importlib
        try:
            import src.configuration
            import src.shot_contact
            import src.ballistics
            import src.kinematics
            import src.dynamics
            import src.controller
            import src.experiments

            for mod in (
                src.configuration,
                src.shot_contact,
                src.ballistics,
                src.kinematics,
                src.dynamics,
                src.controller,
                src.experiments,
            ):
                importlib.reload(mod)

            # Keep the local exception class synchronized with reloaded modules.
            global ContactPhysicsError
            ContactPhysicsError = src.shot_contact.ContactPhysicsError
            new_ctrl = src.controller.WholeBodyShotPutController(self.ctrl.model, self.ctrl.data)
            self.ctrl = new_ctrl
            self.reload_config(force=True)
            print(f"[Hot-Reload] ✨ Python modules and controller reloaded successfully!")
            print("=" * 80)
            return True
        except Exception as err:
            self.last_error = f"Code reload: {err}"
            print(f"[Hot-Reload] ⚠️  Code reload failed: {err}")
            print("=" * 80)
            return False

    def get_overlay_text(self):
        """Generate formatted status lines for the MuJoCo viewer HUD."""
        now = time.time()
        reload_tag = ""
        if self.last_error:
            reload_tag = f" | ⚠️ ERROR: {self.last_error[:35]}"
        elif self.last_reload_time and (now - self.last_reload_time < 5.0):
            ts = time.strftime("%H:%M:%S", time.localtime(self.last_reload_time))
            reload_tag = f" | ⚡ RELOADED ({ts})"

        lines = [
            f"{self.params.mode} | {'PAUSED' if self.paused else 'PLAYING'}{reload_tag}",
            f"t={self.ctrl.data.time:.3f} s | {phase_name(self.params, self.ctrl.data.time)}",
            f"shot={self.ctrl.shot_status} | speed={self.speed:g}x",
            "P play/pause | N step | F +0.05 s | G next phase | R reload & reset",
        ]
        if self.watch:
            lines.append("⚡ Hot-Reload: ACTIVE (watching config & src/)")
        return "\n".join(lines)

    def handle_commands(self):
        while not self.commands.empty():
            command = self.commands.get()
            self.time_credit_s = 0.0
            if command == "P":
                self.paused = not self.paused
            elif command == "R":
                reloaded = self.reload_config(force=True)
                if not reloaded:
                    self.ctrl.reset(self.params)
                self.paused = True
            elif command in ("N", "F", "G"):
                self.paused = True
                now = float(self.ctrl.data.time)
                dt = float(self.ctrl.model.opt.timestep)
                if command == "N":
                    target = now + dt
                elif command == "F":
                    target = now + 0.05
                else:
                    times = [t for _, t in phase_checkpoints(self.params, dt) if t > now + 0.5 * dt]
                    target = times[0] if times else now + 0.25
                advance_to_time(self.ctrl, self.params, target)

    def advance_frame(self):
        try:
            self._advance_frame()
        except ContactPhysicsError as error:
            self.paused = True
            self.last_error = str(error)
            print(f"[Contact physics] {error}")

    def _advance_frame(self):
        self.handle_commands()
        if self.watcher:
            changed, path, change_type = self.watcher.check()
            if changed:
                if change_type == "config":
                    self.reload_config(changed_path=path)
                elif change_type == "code":
                    self.reload_code(changed_path=path)
        if self.paused:
            return
        if self.ctrl.data.time >= self.duration_s:
            self.ctrl.reset(self.params)
        # Carry fractional steps between frames to preserve the requested speed.
        dt = float(self.ctrl.model.opt.timestep)
        self.time_credit_s += self.speed / 60.0
        steps = int((self.time_credit_s + 1e-12) / dt)
        self.time_credit_s -= steps * dt
        target = min(self.duration_s, float(self.ctrl.data.time) + steps * dt)
        advance_to_time(self.ctrl, self.params, target)


def run_viewer(
    model,
    data,
    ctrl,
    params,
    paused=None,
    speed=None,
    start_time=None,
    duration_s=None,
    config_source=None,
    cli_overrides=None,
    watch=True,
):
    """Run with mjpython on macOS. P pauses; N/F/G advance; R resets and pauses; hot-reload auto-refreshes."""
    import mujoco.viewer

    playback = Playback(
        ctrl,
        params,
        paused=paused,
        speed=speed,
        start_time=start_time,
        duration_s=duration_s,
        config_source=config_source,
        cli_overrides=cli_overrides,
        watch=watch,
    )
    print("=" * 80)
    print("MUJOCO INTERACTIVE VIEWER: UNITREE H1-2 SHOT PUT")
    print("=" * 80)
    print("  Controls   : P play/pause | N one physics step | F +0.05 s | G next phase | R reload & reset")
    print("  Camera     : Left-click rotate | Right-click pan | Scroll zoom")
    if watch:
        src_label = str(config_source) if config_source else params.mode
        print(f"  Hot-Reload : ACTIVE ⚡ (Auto-reloads on disk save for config & code)")
        print(f"  Watching   : {src_label}")
    else:
        print("  Hot-Reload : DISABLED")
    print("=" * 80)
    print("Phase checkpoints:", phase_checkpoints(params, model.opt.timestep))

    # Display a copy so geometry refreshes cannot change controller inputs or
    # solver warm starts relative to the equivalent headless rollout.
    display_data, _ = inspect_state(playback.ctrl, playback.params)
    with mujoco.viewer.launch_passive(model, display_data, key_callback=playback.key_callback) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [data.qpos[0], data.qpos[1], 1.0]
            viewer.cam.distance = 3.4
            viewer.cam.azimuth = (
                params.settings["run"]["camera_azimuth_deg"]
                + np.degrees(params.settings["initial_base"]["pelvis_yaw_rad"])
            )
            viewer.cam.elevation = -12.0

        while viewer.is_running():
            frame_start = time.perf_counter()
            playback.advance_frame()
            mujoco.mj_copyData(display_data, model, playback.ctrl.data)
            mujoco.mj_forward(model, display_data)
            if hasattr(viewer, "set_texts"):
                hud = playback.get_overlay_text()
                viewer.set_texts((None, None, hud, ""))
            viewer.sync()
            time.sleep(max(0.0, 1.0 / 60.0 - (time.perf_counter() - frame_start)))


def render_inspection_sequence(ctrl, params, output_dir, snapshot_times=None):
    """Save full-body + hand views, including t=0, from a forward physics rollout."""
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = phase_checkpoints(params, ctrl.model.opt.timestep)
    if snapshot_times is not None:
        checkpoints = [(f"Snapshot {i + 1}", t) for i, t in enumerate(sorted(set(snapshot_times)))]
    ctrl.reset(params)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.azimuth = (params.settings["run"]["camera_azimuth_deg"]
                      + np.degrees(params.settings["initial_base"]["pelvis_yaw_rad"]))
    camera.elevation = -12.0
    records = []
    # Each column is one actual physics state, with a matching close-up below.
    fig, axes = plt.subplots(2, len(checkpoints), squeeze=False,
                             figsize=(max(5.4, 3.4 * len(checkpoints)), 7.0), dpi=140)
    try:
        with mujoco.Renderer(ctrl.model, height=480, width=480) as renderer:
            for i, (label, target) in enumerate(checkpoints):
                advance_to_time(ctrl, params, target)
                display_data, record = inspect_state(ctrl, params)
                record["checkpoint"] = label
                records.append(record)
                pelvis = np.array(record["pelvis_pos_m"])
                camera.lookat[:] = [pelvis[0], pelvis[1], 0.95]
                camera.distance = 2.9
                renderer.update_scene(display_data, camera=camera)
                full_image = renderer.render().copy()
                plt.imsave(output_dir / f"frame_{i:02d}_body.png", full_image)
                axes[0, i].imshow(full_image)
                axes[0, i].set_title(f"{label}\nt={record['time_s']:.3f} s", fontsize=9)
                hand = display_data.site_xpos[ctrl.kinematics.right_hand_site_id]
                camera.lookat[:] = hand
                camera.distance = 0.85
                renderer.update_scene(display_data, camera=camera)
                hand_image = renderer.render().copy()
                plt.imsave(output_dir / f"frame_{i:02d}_hand.png", hand_image)
                axes[1, i].imshow(hand_image)
                axes[1, i].set_title(
                    f"Shot: {record['shot_status']}\n"
                    f"GRF L/R: {record['left_foot_grf_n']:.0f}/{record['right_foot_grf_n']:.0f} N", fontsize=9)
        for ax in axes.flat:
            ax.axis("off")
        fig.suptitle(f"{params.mode}: simulation states\nBody (top) / right hand (bottom)", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(output_dir / "phase_sequence.png")
    finally:
        plt.close(fig)
    (output_dir / "snapshots.json").write_text(json.dumps(records, indent=2))
    print(f"Saved phase_sequence.png, individual frames, and snapshots.json to {output_dir}")
