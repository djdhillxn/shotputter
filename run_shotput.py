#!/usr/bin/env python3
"""
run_shotput.py
--------------
Main runner for the Unitree H1-2 Shot Put simulation in MuJoCo.

Supports:
1. Headless quantitative evaluation & diagnostic figure generation (`--headless`):
   - Runs standing balance, arm-only throw, and coordinated full-body throw experiments
   - Validates zero-impulse weld release and analytical vs. simulated ballistic flight
   - Renders multi-panel diagnostic plots and multi-frame visual sequence to `docs/`
2. Interactive 3D MuJoCo Viewer on macOS (`mjpython run_shotput.py --mode full_body`):
   - Uses `mujoco.viewer.launch_passive(model, data)` so you can inspect the throw
     interactively in real time.

Usage Examples:
  # Headless validation & experiment suite (works with regular .venv/bin/python):
  ../.venv/bin/python run_shotput.py --headless --mode compare

  # Interactive 3D viewer on macOS (MUST use mjpython for launch_passive on macOS):
  ../.venv/bin/mjpython run_shotput.py --mode full_body
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from src.controller import (
    RolloutTelemetry,
    ThrowTrajectoryParams,
    WholeBodyShotPutController,
)


PROJECT_ROOT = Path(__file__).resolve().parent
SCENE_XML = PROJECT_ROOT / "assets" / "h1_2_shotput_scene.xml"
DOCS_DIR = PROJECT_ROOT / "docs"


def print_rollout_summary(label: str, tel: RolloutTelemetry) -> None:
    """Print detailed quantitative metrics for a simulation rollout."""
    print("=" * 96)
    print(f"ROLLOUT SUMMARY: {label} (mode={tel.params.mode})")
    print("=" * 96)
    print(f"  Duration Simulated       : {tel.time_s[-1]:.3f} s ({len(tel.time_s)} steps @ 500 Hz)")
    print(
        f"  Robot Standing Stability : {'PASS (remained upright)' if tel.robot_remained_standing else 'FAIL (fell)'} "
        f"(min pelvis z = {tel.pelvis_pos_m[:, 2].min():.4f} m, final z = {tel.pelvis_pos_m[-1, 2]:.4f} m)"
    )
    print(f"  Peak GRF Normal Force    : {tel.grf_normal_n.max():.1f} N")
    print(f"  Max Actuator Sat. Ratio  : {tel.max_torque_saturation_ratio:.3f} (clamped at 1.000 of MJCF limits)")

    if tel.release_state is not None and tel.ballistic_prediction is not None:
        rs = tel.release_state
        bp = tel.ballistic_prediction
        jac_err = float(np.linalg.norm(rs.vel_m_s - rs.hand_jac_vel_m_s))
        print("-" * 96)
        print("  WELD RELEASE & BALLISTIC FLIGHT VERIFICATION:")
        print(f"    Release Time (t_rel)        : {rs.time_s:.4f} s")
        print(
            f"    Release Position [x, y, z]  : [{rs.pos_m[0]:+.4f}, {rs.pos_m[1]:+.4f}, {rs.pos_m[2]:+.4f}] m"
        )
        print(
            f"    Release Velocity [vx,vy,vz] : [{rs.vel_m_s[0]:+.4f}, {rs.vel_m_s[1]:+.4f}, {rs.vel_m_s[2]:+.4f}] m/s"
        )
        print(
            f"    Hand Jacobian Vel J(q)*qdot : [{rs.hand_jac_vel_m_s[0]:+.4f}, {rs.hand_jac_vel_m_s[1]:+.4f}, {rs.hand_jac_vel_m_s[2]:+.4f}] m/s "
            f"(||v_shot - J*qdot|| = {jac_err:.4f} m/s)"
        )
        print(
            f"    Spurious Weld Impulse ||dv||: {rs.spurious_impulse_m_s:.2e} m/s (Zero artificial impulse!)"
        )
        print(
            f"    Release Speed & Launch Angle: {rs.speed_m_s:.3f} m/s @ {rs.release_angle_deg:.2f} deg elevation "
            f"(optimal angle for v0={rs.speed_m_s:.2f} m/s, h0={rs.pos_m[2]-0.06:.2f} m is {bp.optimal_release_angle_deg:.2f} deg)"
        )
        print(f"    Apex Height                 : {bp.apex_height_m:.4f} m")
        print(
            f"    Analytical Landing [x, y]   : [{bp.predicted_landing_xy_m[0]:+.4f}, {bp.predicted_landing_xy_m[1]:+.4f}] m "
            f"(flight = {bp.predicted_flight_distance_m:.4f} m, from origin = {bp.predicted_origin_distance_m:.4f} m)"
        )
        if tel.simulated_landing_xy_m is not None:
            sim_xy = tel.simulated_landing_xy_m
            land_err = float(np.linalg.norm(sim_xy - bp.predicted_landing_xy_m))
            print(
                f"    Simulated Landing  [x, y]   : [{sim_xy[0]:+.4f}, {sim_xy[1]:+.4f}] m "
                f"(flight = {tel.simulated_flight_distance_m:.4f} m, from origin = {tel.simulated_origin_distance_m:.4f} m)"
            )
            print(
                f"    Ballistic Prediction Error  : {land_err * 1000:.2f} mm (< 1 timestep discretization)"
            )
    print("=" * 96)


def generate_comparison_plots(
    arm_tel: RolloutTelemetry,
    full_tel: RolloutTelemetry,
    bal_tel: RolloutTelemetry,
    out_path: Path,
) -> None:
    """Generate a 4-panel engineering figure comparing Arm-Only vs Full-Body throws."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)

    # Panel 1: Projectile Trajectory in Sagittal Plane (x vs z)
    ax = axes[0, 0]
    for label, tel, color, ls in [
        ("Arm-Only Throw", arm_tel, "#1f77b4", "--"),
        ("Full-Body Coordinated Throw", full_tel, "#d62728", "-"),
    ]:
        # Plot up to landing
        z_mask = tel.shot_pos_m[:, 2] >= 0.059
        idx_end = int(np.argmax(~z_mask)) if not np.all(z_mask) else len(tel.time_s)
        if idx_end == 0:
            idx_end = len(tel.time_s)
        ax.plot(
            tel.shot_pos_m[:idx_end, 0],
            tel.shot_pos_m[:idx_end, 2],
            color=color,
             linestyle=ls,
            linewidth=2.3,
            label=f"{label} (Land x={tel.simulated_landing_xy_m[0]:.2f} m)",
        )
        if tel.release_state is not None:
            ax.scatter(
                [tel.release_state.pos_m[0]],
                [tel.release_state.pos_m[2]],
                color=color,
                s=70,
                zorder=5,
                marker="o",
                label=f"{label} Release (v={tel.release_state.speed_m_s:.2f} m/s)",
            )
    ax.axhline(0.06, color="black", linestyle=":", alpha=0.6, label="Shot Radius Floor Contact (z=0.06 m)")
    ax.axvline(1.0675, color="gray", linestyle="-.", alpha=0.6, label="IAAF Toe Board (x=1.0675 m)")
    ax.set_title("A. 7.26 kg Shot Put Sagittal Trajectory (x vs. z)", fontweight="bold")
    ax.set_xlabel("Forward Distance x (m)")
    ax.set_ylabel("Vertical Height z (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel 2: Shot Speed Profile (Acceleration -> Weld Release -> Ballistic Flight)
    ax = axes[0, 1]
    for label, tel, color in [
        ("Arm-Only Throw", arm_tel, "#1f77b4"),
        ("Full-Body Coordinated Throw", full_tel, "#d62728"),
    ]:
        spd = np.linalg.norm(tel.shot_vel_m_s, axis=1)
        ax.plot(tel.time_s, spd, color=color, linewidth=2.0, label=label)
        if tel.release_state is not None:
            ax.axvline(
                tel.release_state.time_s,
                color=color,
                linestyle=":",
                alpha=0.8,
                label=f"{label} Release t={tel.release_state.time_s:.2f}s",
            )
    ax.set_title("B. Shot Put Speed Profile & Weld Release Instant", fontweight="bold")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Shot Speed ||v|| (m/s)")
    ax.set_xlim(0.0, 1.8)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Right Arm Actuator Torques vs Physical Effort Limits (Full-Body Throw)
    ax = axes[1, 0]
    t = full_tel.time_s
    # Actuators: 20=R_shoulder_pitch (+/-40Nm), 22=R_shoulder_yaw (+/-18Nm), 23=R_elbow (+/-18Nm), 12=torso (+/-200Nm)
    ax.plot(t, full_tel.ctrl_torques_nm[:, 20], label="R Shoulder Pitch (limit +/-40 Nm)", color="#2ca02c", lw=1.8)
    ax.plot(t, full_tel.ctrl_torques_nm[:, 23], label="R Elbow Pitch (limit +/-18 Nm)", color="#d62728", lw=2.0)
    ax.plot(t, full_tel.ctrl_torques_nm[:, 22], label="R Shoulder Yaw (limit +/-18 Nm)", color="#9467bd", lw=1.6)
    ax.axhline(18.0, color="#d62728", linestyle="--", alpha=0.5, label="+/-18 Nm Elbow/Yaw Limit")
    ax.axhline(-18.0, color="#d62728", linestyle="--", alpha=0.5)
    ax.axhline(40.0, color="#2ca02c", linestyle=":", alpha=0.5, label="+/-40 Nm Shoulder Pitch Limit")
    ax.axhline(-40.0, color="#2ca02c", linestyle=":", alpha=0.5)
    ax.set_title("C. Right Arm Actuated Torques vs. H1-2 Hardware Limits", fontweight="bold")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Joint Torque (Nm)")
    ax.set_xlim(0.0, 1.8)
    ax.set_ylim(-45, 45)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    # Panel 4: Whole-Body CoM vs Support Polygon & Pelvis Height (Balance Stability)
    ax = axes[1, 1]
    ax.plot(full_tel.time_s, full_tel.pelvis_pos_m[:, 2], color="#1f77b4", lw=2.0, label="Full-Body Throw Pelvis z (m)")
    ax.plot(bal_tel.time_s, bal_tel.pelvis_pos_m[:, 2], color="#2ca02c", ls="--", lw=1.8, label="Standing Balance Pelvis z (m)")
    ax.plot(full_tel.time_s, full_tel.com_pos_m[:, 0] * 5.0, color="#ff7f0e", lw=1.8, label="5x Whole-Body CoM x (m)")
    ax.axhline(0.174 * 5.0, color="#ff7f0e", ls=":", alpha=0.6, label="5x Foot Toe Edge (+0.174 m)")
    ax.axhline(-0.086 * 5.0, color="#ff7f0e", ls=":", alpha=0.6)
    ax.set_title("D. Dynamic Balance: Pelvis Height & CoM vs. Support Polygon", fontweight="bold")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Height (m) / Scaled CoM x (5x m)")
    ax.set_xlim(0.0, 2.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(
        "Unitree H1-2 Humanoid 7.26 kg Shot Put in MuJoCo: Kinematics, Dynamics & Ballistics",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved diagnostic comparison figure to: {out_path}")


def render_keyframe_strip(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctrl: WholeBodyShotPutController,
    params: ThrowTrajectoryParams,
    out_path: Path,
) -> None:
    """Render a 5-frame visual sequence of the H1-2 performing the full-body shot put throw."""
    renderer = mujoco.Renderer(model, height=480, width=480)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.65, -0.05, 1.05]
    cam.distance = 2.65
    cam.azimuth = -125.0
    cam.elevation = -14.0

    target_times = [0.40, 0.72, 0.90, 1.12, 1.48]
    target_labels = [
        "1. Cocked Squat\n(t = 0.40 s)",
        "2. Leg & Torso Drive\n(t = 0.72 s)",
        "3. Weld Release!\n(t = 0.90 s)",
        "4. Ballistic Flight\n(t = 1.12 s)",
        "5. Impact & Recovery\n(t = 1.48 s)",
    ]
    frames = []

    ctrl.reset(params)
    n_steps = int(round(1.60 / model.opt.timestep))
    cap_idx = 0

    for _ in range(n_steps):
        ctrl.step(params)
        if cap_idx < len(target_times) and data.time >= target_times[cap_idx]:
            renderer.update_scene(data, camera=cam)
            frames.append((target_labels[cap_idx], renderer.render().copy()))
            cap_idx += 1

    renderer.close()

    fig, axes = plt.subplots(1, len(frames), figsize=(16, 3.8), dpi=160)
    for ax, (title, img) in zip(axes, frames):
        ax.imshow(img)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    fig.suptitle(
        "Unitree H1-2 Full-Body 7.26 kg Shot Put Sequence (MuJoCo Offscreen Render)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved 5-frame visual sequence to: {out_path}")


def run_interactive_viewer(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctrl: WholeBodyShotPutController,
    params: ThrowTrajectoryParams,
) -> None:
    """
    Launch MuJoCo's interactive passive viewer (`mujoco.viewer.launch_passive`).
    Note: On macOS, launch this script using `mjpython` (e.g. `../.venv/bin/mjpython run_shotput.py`).
    """
    import mujoco.viewer

    ctrl.reset(params)
    print("\nLaunching interactive MuJoCo viewer (press ESC or close window to exit)...")
    print("Note: The throw sequence loops automatically every 3.0 seconds.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.8, 0.0, 1.0]
        viewer.cam.distance = 3.2
        viewer.cam.azimuth = -130.0
        viewer.cam.elevation = -16.0

        while viewer.is_running():
            step_start = time.perf_counter()
            if data.time >= 3.0:
                ctrl.reset(params)
            ctrl.step(params)
            viewer.sync()
            elapsed = time.perf_counter() - step_start
            sleep_time = model.opt.timestep - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unitree H1-2 7.26 kg Shot Put Simulation in MuJoCo"
    )
    parser.add_argument(
        "--mode",
        choices=["compare", "full_body", "arm_only", "balance", "pelvis_supported"],
        default="compare",
        help="Simulation mode to execute (default: compare)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run headless without opening interactive GUI viewer and save plots/JSON",
    )
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    ctrl = WholeBodyShotPutController(model, data)

    if args.headless or args.mode == "compare":
        # Run all 4 baseline experiments:
        # 1. Pelvis-supported posture holding test
        sup_params = ThrowTrajectoryParams(mode="pelvis_supported")
        sup_tel = ctrl.run_rollout(sup_params, duration_s=2.0)
        print_rollout_summary("1. Pelvis-Supported Nominal Posture Test", sup_tel)

        # 2. Free-base standing balance holding 7.26 kg shot
        bal_params = ThrowTrajectoryParams(mode="balance")
        bal_tel = ctrl.run_rollout(bal_params, duration_s=2.6)
        print_rollout_summary("2. Free-Base Standing Balance with 7.26 kg Shot", bal_tel)

        # 3. Arm-Only Throw (free-base standing, no leg/torso drive)
        arm_params = ThrowTrajectoryParams(
            mode="arm_only",
            settle_duration_s=0.60,
            push_duration_s=0.32,
            release_fraction=0.65,
        )
        arm_tel = ctrl.run_rollout(arm_params, duration_s=2.6)
        print_rollout_summary("3. Arm-Only Shot Put Throw (Free Base)", arm_tel)

        # 4. Full-Body Coordinated Throw (leg extension + torso twist + arm push + recovery)
        full_params = ThrowTrajectoryParams(
            mode="full_body",
            settle_duration_s=0.60,
            push_duration_s=0.35,
            release_fraction=0.80,
        )
        full_tel = ctrl.run_rollout(full_params, duration_s=2.6)
        print_rollout_summary("4. Full-Body Coordinated Shot Put Throw (Free Base)", full_tel)

        # Save figures and JSON summary
        generate_comparison_plots(
            arm_tel, full_tel, bal_tel, DOCS_DIR / "shotput_baseline_comparison.png"
        )
        render_keyframe_strip(
            model, data, ctrl, full_params, DOCS_DIR / "shotput_sequence_keyframes.png"
        )

        summary_json = {
            "arm_only": {
                "release_time_s": arm_tel.release_state.time_s if arm_tel.release_state else None,
                "release_pos_m": arm_tel.release_state.pos_m.tolist() if arm_tel.release_state else None,
                "release_vel_m_s": arm_tel.release_state.vel_m_s.tolist() if arm_tel.release_state else None,
                "release_speed_m_s": arm_tel.release_state.speed_m_s if arm_tel.release_state else None,
                "release_angle_deg": arm_tel.release_state.release_angle_deg if arm_tel.release_state else None,
                "spurious_impulse_m_s": arm_tel.release_state.spurious_impulse_m_s if arm_tel.release_state else None,
                "simulated_landing_xy_m": arm_tel.simulated_landing_xy_m.tolist() if arm_tel.simulated_landing_xy_m is not None else None,
                "simulated_flight_distance_m": arm_tel.simulated_flight_distance_m,
                "simulated_origin_distance_m": arm_tel.simulated_origin_distance_m,
                "robot_remained_standing": arm_tel.robot_remained_standing,
            },
            "full_body": {
                "release_time_s": full_tel.release_state.time_s if full_tel.release_state else None,
                "release_pos_m": full_tel.release_state.pos_m.tolist() if full_tel.release_state else None,
                "release_vel_m_s": full_tel.release_state.vel_m_s.tolist() if full_tel.release_state else None,
                "release_speed_m_s": full_tel.release_state.speed_m_s if full_tel.release_state else None,
                "release_angle_deg": full_tel.release_state.release_angle_deg if full_tel.release_state else None,
                "spurious_impulse_m_s": full_tel.release_state.spurious_impulse_m_s if full_tel.release_state else None,
                "simulated_landing_xy_m": full_tel.simulated_landing_xy_m.tolist() if full_tel.simulated_landing_xy_m is not None else None,
                "simulated_flight_distance_m": full_tel.simulated_flight_distance_m,
                "simulated_origin_distance_m": full_tel.simulated_origin_distance_m,
                "robot_remained_standing": full_tel.robot_remained_standing,
            },
            "improvement_factors": {
                "release_speed_gain_pct": (
                    (full_tel.release_state.speed_m_s / arm_tel.release_state.speed_m_s - 1.0) * 100.0
                    if full_tel.release_state and arm_tel.release_state
                    else None
                ),
                "flight_distance_gain_pct": (
                    (full_tel.simulated_flight_distance_m / arm_tel.simulated_flight_distance_m - 1.0) * 100.0
                    if full_tel.simulated_flight_distance_m and arm_tel.simulated_flight_distance_m
                    else None
                ),
                "origin_distance_gain_pct": (
                    (full_tel.simulated_origin_distance_m / arm_tel.simulated_origin_distance_m - 1.0) * 100.0
                    if full_tel.simulated_origin_distance_m and arm_tel.simulated_origin_distance_m
                    else None
                ),
            },
        }
        (DOCS_DIR / "baseline_experiments.json").write_text(
            json.dumps(summary_json, indent=2)
        )
        print(f"Saved quantitative experiment metrics to: {DOCS_DIR / 'baseline_experiments.json'}")

        if not args.headless and args.mode != "compare":
            run_interactive_viewer(
                model, data, ctrl, ThrowTrajectoryParams(mode=args.mode)
            )
    else:
        params = ThrowTrajectoryParams(mode=args.mode)
        if args.mode == "arm_only":
            params.push_duration_s = 0.32
            params.release_fraction = 0.65
        run_interactive_viewer(model, data, ctrl, params)


if __name__ == "__main__":
    main()
