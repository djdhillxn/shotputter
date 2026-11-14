#!/usr/bin/env python3
"""
run_shotput.py
--------------
Look at a keyframe pose file (configs/experiments/*.json) in MuJoCo: the pose as reset() puts it
and, for a balance-solved pose, its hold under full physics.

  mjpython run_shotput.py --config configs/experiments/the_pilot.json --preview   # viewer, paused at t = 0
  mjpython run_shotput.py --config configs/experiments/the_pilot.json             # viewer, holding the pose
  python run_shotput.py --config FILE --preview --headless --output-dir DIR       # pictures at t = 0
  python run_shotput.py --config FILE --headless --duration 5 --output-dir DIR    # hold: metrics, telemetry, plot

On macOS the viewer needs mjpython; headless runs use python. Every run keeps the file's
"solved" entries in step with its balance solve. A pose without a balance solve can only be
previewed.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import mujoco
import numpy as np

from src.configuration import apply_cli_overrides, save_resolved_config
from src.controller import ThrowTrajectoryParams, WholeBodyShotPutController
from src.stance import store_solved_for_run
from src.visualization import inspect_state, render_inspection_sequence, run_viewer


PROJECT_ROOT = Path(__file__).resolve().parent
SCENE_XML = PROJECT_ROOT / "assets" / "h1_2_shotput_scene.xml"
DOCS_DIR = PROJECT_ROOT / "docs"


def print_rollout_summary(label, tel):
    """Print the measurements of a hold."""
    print("=" * 98)
    print(f"HOLD SUMMARY: {label}")
    print("=" * 98)
    frequency = len(tel.time_s) / tel.time_s[-1] if tel.time_s[-1] > 0 else 0
    print(f"  Duration Simulated       : {tel.time_s[-1]:.3f} s ({len(tel.time_s)} steps @ {frequency:.0f} Hz)")
    print(
        f"  Pelvis-Height Check      : {'PASS' if tel.robot_remained_standing else 'FAIL (below threshold)'} "
        f"(min pelvis z = {tel.pelvis_pos_m[:, 2].min():.4f} m, final z = {tel.pelvis_pos_m[-1, 2]:.4f} m)"
    )
    print(
        f"  Approx. Front-Foot Check : {'PASS' if not tel.toeboard_foul else 'FOUL (crossed x=1.0675 m)'}"
    )
    print(f"  Peak GRF Normal Force    : {tel.grf_normal_n.max():.1f} N")
    print(f"  Max Actuator Sat. Ratio  : {tel.max_torque_saturation_ratio:.3f} (clamped at 1.000 of MJCF limits)")

    print(f"  Shot Contact Check      : {'PASS' if tel.contact_valid else 'INVALID'}")
    print(f"  Maximum Shot Overlap    : {1000 * tel.max_shot_penetration_m:.3f} mm (1 mm acceptance limit)")
    print(f"  Hand Separation Result  : {tel.release_reason or 'no separation observed'}")
    if tel.contact_error:
        print(f"  Contact Error           : {tel.contact_error}")
    print("=" * 98)


def save_rollout(tel, model, output_dir, metrics, label):
    """Save the settings, measurements, and arrays of one hold."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"config": tel.params._config_source, "metrics": metrics}
    save_resolved_config(tel.params, output_dir)
    payload["actuator_names"] = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)
    ]
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2))
    # These arrays already contain every physics timestep, not just image times.
    arrays = {name: value for name, value in vars(tel).items() if isinstance(value, np.ndarray)}
    np.savez_compressed(output_dir / "telemetry.npz", **arrays)
    plot_motion_diagnostics(tel, model, output_dir / "motion_diagnostics.png", label)
    print(f"Saved metrics.json, telemetry.npz, motion_diagnostics.png to {output_dir}")


def plot_motion_diagnostics(tel, model, output_path, label):
    """Leg and torso angles, foot forces, travel and shot speed over the hold."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=140)
    for index in (1, 3, 4, 7, 9, 10, 12):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index)
        axes[0, 0].plot(tel.time_s, tel.joint_pos_rad[:, index], label=name.replace("_joint", ""))
    axes[0, 0].set(title="Actual leg and torso angles", ylabel="rad")
    axes[0, 0].legend(fontsize=7)
    axes[0, 1].plot(tel.time_s, tel.left_grf_n, label="Left foot")
    axes[0, 1].plot(tel.time_s, tel.right_grf_n, label="Right foot")
    axes[0, 1].set(title="Foot vertical ground reaction forces", ylabel="N")
    axes[0, 1].legend()
    axes[1, 0].plot(tel.time_s, tel.pelvis_pos_m[:, 0], label="Pelvis x")
    axes[1, 0].plot(tel.time_s, tel.com_pos_m[:, 0], label="CoM x (held shot included)")
    axes[1, 0].set(title="Forward travel from circle center", ylabel="m")
    axes[1, 0].legend()
    axes[1, 1].plot(tel.time_s, np.linalg.norm(tel.shot_vel_m_s, axis=1))
    axes[1, 1].set(title="Shot speed", ylabel="m/s")
    for ax in axes.flat:
        ax.set_xlabel("Simulation time (s)")
        ax.grid(alpha=0.25)
        if tel.release_state:
            ax.axvline(tel.release_state.time_s, color="black", linestyle="--", alpha=0.6)
    fig.suptitle(f"{label}: dashed line = measured hand separation")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def serialize_rollout_metrics(tel):
    """JSON-serializable summary of a hold's `RolloutTelemetry`."""
    return {
        "shot_mass_kg": tel.shot_mass_kg,
        "shot_radius_m": tel.shot_radius_m,
        "contact_valid": tel.contact_valid,
        "contact_error": tel.contact_error,
        "max_shot_penetration_m": tel.max_shot_penetration_m,
        "max_shot_robot_penetration_m": tel.max_shot_robot_penetration_m,
        "max_contact_substeps": tel.max_contact_substeps,
        "release_reason": tel.release_reason,
        "release_time_s": tel.release_state.time_s if tel.release_state else None,
        "peak_grf_normal_n": float(tel.grf_normal_n.max()),
        "robot_remained_standing": tel.robot_remained_standing,
        "toeboard_foul": tel.toeboard_foul,
    }


def prepare_output_dir(requested, name, overwrite=False):
    if requested is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = DOCS_DIR / "runs" / f"{name}_{stamp}"
    else:
        path = requested
    artifacts = ("resolved_config.json", "metrics.json", "phases", "pose_targets.json")
    if not overwrite and any((path / item).exists() for item in artifacts):
        raise ValueError(f"Results already exist in {path}; choose a new --output-dir or pass --overwrite")
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_pose_targets(ctrl, output_dir):
    """The joint targets of the pose by joint name, and the measured state at reset."""
    targets = {"pose": dict(zip(ctrl.joint_names, map(float, ctrl.q_cocked)))}
    _, targets["initial_state"] = inspect_state(ctrl)
    (output_dir / "pose_targets.json").write_text(json.dumps(targets, indent=2) + "\n")


def save_run_info(output_dir, experiment):
    sources = [PROJECT_ROOT / "run_shotput.py", *sorted((PROJECT_ROOT / "src").glob("*.py")), SCENE_XML]
    info = {"experiment": str(experiment), "python": sys.version.split()[0],
            "mujoco": mujoco.__version__, "numpy": np.__version__,
            "sha256": {str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sources}}
    (output_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Preview a keyframe pose file in MuJoCo, or hold it under physics")
    parser.add_argument("--config", type=Path, required=True,
                        help="Keyframe pose file (configs/experiments/*.json), or a saved resolved_config.json")
    parser.add_argument("--headless", action="store_true", help="Save results without opening the viewer")
    parser.add_argument("--preview", action="store_true", help="Only the pose at t=0; headless saves t=0 images")
    parser.add_argument("--paused", action="store_true", default=None, help="Open the viewer paused (P to play)")
    parser.add_argument("--speed", type=float, help="Override the configured viewer speed")
    parser.add_argument("--start-time", type=float, help="Override the configured viewer start time")
    parser.add_argument("--duration", type=float, help="Override the configured hold duration")
    parser.add_argument("--render", action="store_true", help="Save body/hand images of the hold")
    parser.add_argument("--snapshot-times", type=float, nargs="+", help="Custom physics times for those images")
    parser.add_argument("--output-dir", type=Path, help="Output folder (default: a new folder under docs/runs/)")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing files in an existing output folder")
    parser.add_argument(
        "--watch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reload the viewer when the pose file, or a file it inherits, is saved (default: True)",
    )
    args = parser.parse_args()
    try:
        params = ThrowTrajectoryParams.from_config(args.config)
    except ValueError as error:
        parser.error(str(error))
    name = args.config.stem
    cli_overrides = {
        "duration_s": args.duration,
        "speed": args.speed,
        "start_time_s": args.start_time,
        "paused": args.paused,
        "preview": args.preview,
    }
    try:
        apply_cli_overrides(params, cli_overrides)
        run = params.settings["run"]
        if run["preview"] and args.snapshot_times is not None and any(t != 0 for t in args.snapshot_times):
            raise ValueError("--preview shows t=0; leave it out for later physics snapshots")
        params.validate()
        if args.snapshot_times is not None and any(not np.isfinite(t) or t < 0 for t in args.snapshot_times):
            raise ValueError("--snapshot-times must be finite and nonnegative")
    except (ValueError, TypeError) as error:
        parser.error(str(error))

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    if run["duration_s"] < model.opt.timestep:
        parser.error(f"duration_s must be at least one physics timestep ({model.opt.timestep} s)")
    data = mujoco.MjData(model)
    ctrl = WholeBodyShotPutController(model, data)
    try:
        # Validate named joints and configured limits before making output files.
        ctrl.reset(params)
        if ctrl.stance_solution is None and not run["preview"] and (args.headless or args.render
                                                                     or args.snapshot_times is not None):
            raise ValueError(f"{args.config.name} has balance_solve.on false: it can only be previewed (--preview)")
        output_dir = prepare_output_dir(args.output_dir, name, args.overwrite)
    except ValueError as error:
        parser.error(str(error))
    store_solved_for_run(ctrl, args.config)
    print(f"Results: {output_dir}")
    save_run_info(output_dir, args.config)
    save_resolved_config(params, output_dir)
    save_pose_targets(ctrl, output_dir)
    preview = run["preview"]
    if args.headless and not preview:
        tel = ctrl.run_rollout(params, duration_s=run["duration_s"])
        print_rollout_summary(name, tel)
        save_rollout(tel, model, output_dir, serialize_rollout_metrics(tel), name)
        if not tel.contact_valid:
            parser.exit(2, f"Contact physics rejected this run: {tel.contact_error}\n")
    if args.render or args.snapshot_times is not None or (args.headless and preview):
        times = [0.0] if preview else args.snapshot_times
        render_inspection_sequence(ctrl, params, output_dir / "phases", times)
    if not args.headless:
        run_viewer(
            model,
            data,
            ctrl,
            params,
            config_source=args.config,
            cli_overrides=cli_overrides,
            watch=args.watch,
            paused=run["paused"],
            speed=run["speed"],
            start_time=run["start_time_s"],
            duration_s=run["duration_s"],
        )


if __name__ == "__main__":
    main()
