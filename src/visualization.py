"""Pause, step, inspect phases, and render actual simulated poses."""

import json
from pathlib import Path
from queue import SimpleQueue
import time

import mujoco
import numpy as np

from .experiments import advance_to_time, inspect_state, phase_checkpoints, phase_name


class Playback:
    """Playback commands live here so they can also be checked without opening a GUI."""

    def __init__(self, ctrl, params, paused=None, speed=None, start_time=None, duration_s=None):
        self.ctrl = ctrl
        self.params = params
        run = params.settings["run"]
        self.paused = (run["paused"] or run["preview"]) if paused is None else paused
        self.speed = run["speed"] if speed is None else speed
        self.duration_s = run["duration_s"] if duration_s is None else duration_s
        start_time = (0.0 if run["preview"] else run["start_time_s"]) if start_time is None else start_time
        self.time_credit_s = 0.0
        self.commands = SimpleQueue()
        ctrl.reset(params)
        advance_to_time(ctrl, params, start_time)

    def key_callback(self, keycode):
        # The viewer invokes this on its UI thread. Queue commands so only the
        # simulation thread writes MuJoCo data and controller bookkeeping.
        if 0 <= keycode < 128:
            self.commands.put(chr(keycode).upper())

    def handle_commands(self):
        while not self.commands.empty():
            command = self.commands.get()
            self.time_credit_s = 0.0
            if command == "P":
                self.paused = not self.paused
            elif command == "R":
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
        self.handle_commands()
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


def run_viewer(model, data, ctrl, params, paused=None, speed=None, start_time=None, duration_s=None):
    """Run with mjpython on macOS. P pauses; N/F/G advance; R resets and pauses."""
    import mujoco.viewer

    playback = Playback(ctrl, params, paused, speed, start_time, duration_s)
    print("Viewer: P play/pause | N one physics step | F +0.05 s | G next checkpoint | R reset/pause")
    print("Use the mouse to rotate, pan, and zoom. Close the window or press Esc to exit.")
    print("Phase checkpoints:", phase_checkpoints(params, model.opt.timestep))
    # Display a copy so geometry refreshes cannot change controller inputs or
    # solver warm starts relative to the equivalent headless rollout.
    display_data, _ = inspect_state(ctrl, params)
    with mujoco.viewer.launch_passive(model, display_data, key_callback=playback.key_callback) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [data.qpos[0], data.qpos[1], 1.0]
            viewer.cam.distance = 3.4
            viewer.cam.azimuth = (params.settings["run"]["camera_azimuth_deg"]
                                   + np.degrees(params.settings["initial_base"]["pelvis_yaw_rad"]))
            viewer.cam.elevation = -12.0
        while viewer.is_running():
            frame_start = time.perf_counter()
            playback.advance_frame()
            mujoco.mj_copyData(display_data, model, data)
            mujoco.mj_forward(model, display_data)
            if hasattr(viewer, "set_texts"):
                viewer.set_texts((None, None,
                    f"{params.mode} | {'PAUSED' if playback.paused else 'PLAYING'}\n"
                    f"t={data.time:.3f} s | {phase_name(params, data.time)}\n"
                    f"shot={'held' if data.eq_active[0] else 'released'} | speed={playback.speed:g}x\n"
                    "P play/pause | N step | F +0.05 s | G next phase | R reset", ""))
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
                    f"Shot {'held' if record['shot_held_by_weld'] else 'released'}\n"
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
