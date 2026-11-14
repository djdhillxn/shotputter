"""Watch a keyframe pose file in MuJoCo's viewer (pause, step, hold, reload on save) and save
pictures of actual simulated states."""

from copy import deepcopy
import json
from pathlib import Path
from queue import SimpleQueue
import time

import mujoco
import numpy as np

from .shot import ContactPhysicsError
from .configuration import apply_cli_overrides, get_config_dependencies, start_heading_rad

# Named inspection times of a hold (s): the pose as posed, and after it settles under physics.
HOLD_CHECKPOINTS = (("Initial hold", 0.0), ("Settled hold", 0.6))
NO_HOLD = "this pose has balance_solve.on false: it can be previewed, not held under physics"


# ------------------------------------------------------------------ inspection
def advance_to_time(ctrl, params, target_s):
    """Reach a time by running the controller and physics, never by posing joints."""
    while ctrl.data.time + 1e-10 < target_s:
        ctrl.step(params)


def inspect_state(ctrl):
    """Describe a physics state without changing the running simulation's solver state."""
    # mj_step integrates qpos after evaluating transforms. Forward a COPY to
    # obtain transforms and contact forces at the displayed, integrated pose.
    data = mujoco.MjData(ctrl.model)
    mujoco.mj_copyData(data, ctrl.model, ctrl.data)
    mujoco.mj_forward(ctrl.model, data)
    from .kinematics import H1Kinematics
    from .dynamics import H1Dynamics

    kin = H1Kinematics(ctrl.model, data)
    dyn = H1Dynamics(ctrl.model, data, kin)
    feet = dyn.get_foot_contact_summary()
    shot_pos, shot_vel = kin.get_shot_state()
    return data, {
        "time_s": float(data.time),
        "phase": "Hold",
        "shot_status": ctrl.shot_status,
        "shot_contact": ctrl.shot_contact.summary(),
        "release_requested": ctrl.release_requested,
        "release_command_time_s": ctrl.release_command_time_s,
        "release_reason": ctrl.release_reason,
        "contact_valid": ctrl.physics_error is None,
        "contact_error": ctrl.physics_error,
        "shot_radius_m": ctrl.shot_contact.radius_m,
        "shot_mass_kg": ctrl.shot_contact.mass_kg,
        "pelvis_pos_m": data.qpos[:3].tolist(),
        "left_foot_pos_m": data.xpos[kin.left_foot_body_id].tolist(),
        "right_foot_pos_m": data.xpos[kin.right_foot_body_id].tolist(),
        "left_foot_grf_n": feet.left_foot_normal_force_n,
        "right_foot_grf_n": feet.right_foot_normal_force_n,
        "com_pos_m": kin.get_whole_body_com(include_shot=ctrl.contact_info["hand_normal_force_n"] > 1e-3).tolist(),
        "shot_pos_m": shot_pos.tolist(),
        "shot_speed_m_s": float(np.linalg.norm(shot_vel)),
    }


# ------------------------------------------------------------------ live viewer
class FileWatcher:
    """Watches a pose file and the config files it inherits for changes on disk."""

    def __init__(self, config_source=None, check_interval_s=0.1):
        self.config_source = config_source
        self.check_interval_s = check_interval_s
        self._config_paths = set()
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
        # Record initial modification timestamps without triggering false reload
        for path in self._config_paths:
            if path not in self._mtimes and path.exists():
                try:
                    self._mtimes[path] = path.stat().st_mtime
                except OSError:
                    pass

    def check(self):
        """Whether a watched file changed on disk since the last check: (changed, path)."""
        now = time.monotonic()
        if now - self._last_check_monotonic < self.check_interval_s:
            return False, None
        self._last_check_monotonic = now
        for path in list(self._config_paths):
            try:
                if not path.exists():
                    continue
                mtime = path.stat().st_mtime
                prev = self._mtimes.get(path)
                if prev is not None and mtime > prev:
                    self._mtimes[path] = mtime
                    return True, path
                self._mtimes[path] = mtime
            except OSError:
                pass
        return False, None


class Playback:
    """Viewer commands and the simulation loop, reloading the pose file when it is saved."""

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
        self.watcher = FileWatcher(self.config_source) if watch else None

        ctrl.reset(params)
        if not self.can_hold:
            self.paused = True
        else:
            advance_to_time(ctrl, params, self.start_time)

    @property
    def can_hold(self):
        return self.ctrl.stance_solution is not None

    @property
    def name(self):
        return Path(str(self.config_source)).name if self.config_source else "pose"

    def key_callback(self, keycode):
        # The viewer invokes this on its UI thread. Queue commands so only the
        # simulation thread writes MuJoCo data and controller bookkeeping.
        if 0 <= keycode < 128:
            self.commands.put(chr(keycode).upper())

    def reload_config(self, changed_path=None, force=False):
        """Reload the pose file from disk, apply the CLI settings, and reset the simulation."""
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
            if not self.can_hold:
                self.paused = True
            elif start_t > 0:
                advance_to_time(self.ctrl, self.params, start_t)

            from .stance import store_solved_for_run
            store_solved_for_run(self.ctrl, self.config_source)

            if self.watcher:
                self.watcher.refresh_tracked_files()

            self.last_error = None
            self.last_reload_time = time.time()

            ts = time.strftime("%H:%M:%S")
            print("=" * 80)
            print(f"[Hot-Reload] ⚡ {file_name} modified at {ts}")
            print(f"[Hot-Reload] ✨ Reloaded successfully | Reset to t={start_t:.3f}s")
            print("=" * 80)
            return True
        except Exception as err:
            self.last_error = f"Reset failed: {err}"
            print(f"\n[Hot-Reload] ⚠️  Controller reset failed with new config: {err}")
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
            f"{self.name} | {'PAUSED' if self.paused else 'PLAYING'}{reload_tag}",
            f"t={self.ctrl.data.time:.3f} s | {'Hold' if self.can_hold else 'Preview only (no balance solve)'}",
            f"shot={self.ctrl.shot_status} | speed={self.speed:g}x",
            "P play/pause | N step | F +0.05 s | G next phase | R reload & reset",
        ]
        if self.watch:
            lines.append("⚡ Hot-Reload: ACTIVE (watching the pose file)")
        return "\n".join(lines)

    def handle_commands(self):
        while not self.commands.empty():
            command = self.commands.get()
            self.time_credit_s = 0.0
            if command == "R":
                reloaded = self.reload_config(force=True)
                if not reloaded:
                    self.ctrl.reset(self.params)
                self.paused = True
            elif command in ("P", "N", "F", "G") and not self.can_hold:
                print(f"[{self.name}] {NO_HOLD}")
            elif command == "P":
                self.paused = not self.paused
            elif command in ("N", "F", "G"):
                self.paused = True
                now = float(self.ctrl.data.time)
                dt = float(self.ctrl.model.opt.timestep)
                if command == "N":
                    target = now + dt
                elif command == "F":
                    target = now + 0.05
                else:
                    times = [t for _, t in HOLD_CHECKPOINTS if t > now + 0.5 * dt]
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
            changed, path = self.watcher.check()
            if changed:
                self.reload_config(changed_path=path)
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
    """Run with mjpython on macOS. P pauses; N/F/G advance; R reloads and pauses; saving the pose file reloads it."""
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
        print("  Hot-Reload : ACTIVE ⚡ (reloads when the pose file or a file it inherits is saved)")
        print(f"  Watching   : {playback.name}")
    else:
        print("  Hot-Reload : DISABLED")
    if not playback.can_hold:
        print(f"  Note       : {NO_HOLD}")
    print("=" * 80)

    # Display a copy so geometry refreshes cannot change controller inputs or
    # solver warm starts relative to the equivalent headless rollout.
    display_data, _ = inspect_state(playback.ctrl)
    with mujoco.viewer.launch_passive(model, display_data, key_callback=playback.key_callback) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [data.qpos[0], data.qpos[1], 1.0]
            viewer.cam.distance = 3.4
            viewer.cam.azimuth = (
                params.settings["run"]["camera_azimuth_deg"]
                + np.degrees(start_heading_rad(params.settings))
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
    checkpoints = list(HOLD_CHECKPOINTS)
    if snapshot_times is not None:
        checkpoints = [(f"Snapshot {i + 1}", t) for i, t in enumerate(sorted(set(snapshot_times)))]
    ctrl.reset(params)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.azimuth = (params.settings["run"]["camera_azimuth_deg"]
                      + np.degrees(start_heading_rad(params.settings)))
    camera.elevation = -12.0
    records = []
    # Each column is one actual physics state, with a matching close-up below.
    fig, axes = plt.subplots(2, len(checkpoints), squeeze=False,
                             figsize=(max(5.4, 3.4 * len(checkpoints)), 7.0), dpi=140)
    try:
        with mujoco.Renderer(ctrl.model, height=480, width=480) as renderer:
            for i, (label, target) in enumerate(checkpoints):
                advance_to_time(ctrl, params, target)
                display_data, record = inspect_state(ctrl)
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
        name = Path(str(getattr(params, "_config_source", None) or "pose")).stem
        fig.suptitle(f"{name}: simulation states\nBody (top) / right hand (bottom)", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(output_dir / "phase_sequence.png")
    finally:
        plt.close(fig)
    (output_dir / "snapshots.json").write_text(json.dumps(records, indent=2))
    print(f"Saved phase_sequence.png, individual frames, and snapshots.json to {output_dir}")
