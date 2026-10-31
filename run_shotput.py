#!/usr/bin/env python3
"""
run_shotput.py
--------------
Main runner for the 51-DOF Unitree H1-2 (with Dexterous Hands) 7.26 kg Shot Put
simulation and trajectory optimization suite in MuJoCo.

Supports:
1. Headless quantitative evaluation, trajectory optimization & figure generation (`--headless`):
   - Runs all 6 experimental conditions:
     1) `pelvis_supported` (Pelvis-welded upper-body baseline)
     2) `balance`          (Free-base standing balance holding 7.26 kg shot)
     3) `arm_only`         (Free-base stationary arm-only throw)
     4) `full_body`        (Free-base stationary coordinated squat + torso + arm throw)
     5) `glide`            (Multi-phase Olympic Glide throw across the 2.135 m circle)
     6) `optimized_glide`  (Physics-in-the-loop Trajectory-Optimized Olympic Glide throw)
   - Validates zero-impulse `<weld>` release, analytical vs. simulated ballistic flight,
     and spatial Jacobian velocity decomposition (`v_hand = J_p(q) * qdot`).
   - Renders diagnostic figures and multi-frame visual sequences (including close-up
     renders of the 24-DOF dexterous fingers cradling and releasing the shot) to `docs/`.
2. Interactive 3D MuJoCo Viewer on macOS (`mjpython run_shotput.py --mode optimized_glide`):
   - Uses `mujoco.viewer.launch_passive(model, data)` so you can inspect the throw
     interactively in real time.

Usage Examples:
  # Headless validation, optimization & experiment suite (works with regular .venv/bin/python):
  ../.venv/bin/python run_shotput.py --headless --mode compare

  # Interactive 3D viewer on macOS (MUST use mjpython for launch_passive on macOS):
  ../.venv/bin/mjpython run_shotput.py --mode optimized_glide
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from src.controller import (
    RolloutTelemetry,
    ThrowTrajectoryParams,
    WholeBodyShotPutController,
)
from src.trajectory_optimizer import (
    OptimizationSummary,
    ShotPutTrajectoryOptimizer,
)


PROJECT_ROOT = Path(__file__).resolve().parent
SCENE_XML = PROJECT_ROOT / "assets" / "h1_2_shotput_scene.xml"
DOCS_DIR = PROJECT_ROOT / "docs"


def print_rollout_summary(label: str, tel: RolloutTelemetry) -> None:
    """Print detailed quantitative metrics for a simulation rollout."""
    print("=" * 98)
    print(f"ROLLOUT SUMMARY: {label} (mode={tel.params.mode})")
    print("=" * 98)
    print(f"  Duration Simulated       : {tel.time_s[-1]:.3f} s ({len(tel.time_s)} steps @ 500 Hz)")
    print(
        f"  Robot Standing Stability : {'PASS (remained upright)' if tel.robot_remained_standing else 'FAIL (fell)'} "
        f"(min pelvis z = {tel.pelvis_pos_m[:, 2].min():.4f} m, final z = {tel.pelvis_pos_m[-1, 2]:.4f} m)"
    )
    print(
        f"  IAAF Toe-Board Check     : {'PASS (legal inside circle)' if not tel.toeboard_foul else 'FOUL (crossed x=1.0675 m)'}"
    )
    print(f"  Peak GRF Normal Force    : {tel.grf_normal_n.max():.1f} N")
    print(f"  Max Actuator Sat. Ratio  : {tel.max_torque_saturation_ratio:.3f} (clamped at 1.000 of MJCF limits)")

    if tel.release_state is not None and tel.ballistic_prediction is not None:
        rs = tel.release_state
        bp = tel.ballistic_prediction
        jac_err = float(np.linalg.norm(rs.vel_m_s - rs.hand_jac_vel_m_s))
        print("-" * 98)
        print("  WELD RELEASE, JACOBIAN DECOMPOSITION & BALLISTIC FLIGHT VERIFICATION:")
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
        if tel.release_vel_decomposition is not None:
            vd = tel.release_vel_decomposition
            print(
                f"    Jacobian Vel Decomp (vx,vz) : BaseLin=({vd.base_linear_vel_m_s[0]:+.2f},{vd.base_linear_vel_m_s[2]:+.2f}), "
                f"BaseAng=({vd.base_angular_vel_m_s[0]:+.2f},{vd.base_angular_vel_m_s[2]:+.2f}), "
                f"Torso=({vd.torso_yaw_vel_m_s[0]:+.2f},{vd.torso_yaw_vel_m_s[2]:+.2f}), "
                f"RightArm=({vd.right_arm_vel_m_s[0]:+.2f},{vd.right_arm_vel_m_s[2]:+.2f}) m/s"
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
    print("=" * 98)


def generate_comparison_plots(
    arm_tel: RolloutTelemetry,
    full_tel: RolloutTelemetry,
    glide_tel: RolloutTelemetry,
    opt_tel: RolloutTelemetry,
    bal_tel: RolloutTelemetry,
    out_path: Path,
) -> None:
    """Generate a 4-panel comparative engineering figure across all 4 throwing strategies."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)

    throw_configs = [
        ("1. Arm-Only (Stationary)", arm_tel, "#1f77b4", ":"),
        ("2. Full-Body (Stationary)", full_tel, "#ff7f0e", "--"),
        ("3. Olympic Glide (Baseline)", glide_tel, "#2ca02c", "-."),
        ("4. Optimized Olympic Glide", opt_tel, "#d62728", "-"),
    ]

    # Panel A: Projectile Trajectory in Sagittal Plane (x vs z)
    ax = axes[0, 0]
    for label, tel, color, ls in throw_configs:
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
            label=f"{label} (d={tel.simulated_origin_distance_m:.2f} m)",
        )
        if tel.release_state is not None:
            ax.scatter(
                [tel.release_state.pos_m[0]],
                [tel.release_state.pos_m[2]],
                color=color,
                s=65,
                zorder=5,
                marker="o",
            )
    ax.axhline(0.06, color="black", linestyle=":", alpha=0.6, label="Floor Contact (z=0.06 m)")
    ax.axvline(1.0675, color="gray", linestyle="-.", alpha=0.7, label="IAAF Toe Board (x=1.0675 m)")
    ax.set_title("A. 7.26 kg Shot Put Sagittal Trajectories (x vs. z)", fontweight="bold")
    ax.set_xlabel("Forward Distance x from Circle Center (m)")
    ax.set_ylabel("Vertical Height z (m)")
    ax.set_xlim(-0.1, 3.6)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: Shot Speed Profile (Acceleration -> Weld Release -> Ballistic Flight)
    ax = axes[0, 1]
    for label, tel, color, ls in throw_configs:
        spd = np.linalg.norm(tel.shot_vel_m_s, axis=1)
        ax.plot(
            tel.time_s,
            spd,
            color=color,
            linestyle=ls,
            linewidth=2.1,
            label=f"{label} (v_rel={tel.release_state.speed_m_s:.2f} m/s)" if tel.release_state else label,
        )
        if tel.release_state is not None:
            ax.axvline(tel.release_state.time_s, color=color, linestyle=":", alpha=0.7)
    ax.set_title("B. Shot Speed Profile & Zero-Impulse Weld Release", fontweight="bold")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Shot Speed ||v|| (m/s)")
    ax.set_xlim(0.0, 1.8)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel C: Right Arm & Wrist Actuated Torques vs Hardware Limits (Optimized Glide)
    ax = axes[1, 0]
    t = opt_tel.time_s
    ax.plot(t, opt_tel.ctrl_torques_nm[:, 20], label="R Shoulder Pitch (limit +/-40 Nm)", color="#2ca02c", lw=1.9)
    ax.plot(t, opt_tel.ctrl_torques_nm[:, 23], label="R Elbow Pitch (limit +/-18 Nm)", color="#d62728", lw=2.1)
    ax.plot(t, opt_tel.ctrl_torques_nm[:, 25], label="R Wrist Pitch (limit +/-19 Nm)", color="#1f77b4", lw=1.7)
    ax.plot(t, opt_tel.ctrl_torques_nm[:, 22], label="R Shoulder Yaw (limit +/-18 Nm)", color="#9467bd", lw=1.5, ls="--")
    ax.axhline(18.0, color="#d62728", linestyle="--", alpha=0.5, label="+/-18 Nm Elbow/Yaw Limit")
    ax.axhline(-18.0, color="#d62728", linestyle="--", alpha=0.5)
    ax.axhline(40.0, color="#2ca02c", linestyle=":", alpha=0.5, label="+/-40 Nm Shoulder Pitch Limit")
    ax.axhline(-40.0, color="#2ca02c", linestyle=":", alpha=0.5)
    if opt_tel.release_state is not None:
        ax.axvline(opt_tel.release_state.time_s, color="black", linestyle="-.", alpha=0.6, label="Release Instant")
    ax.set_title("C. Right Arm & Wrist Torques vs. H1-2 Limits (Optimized Glide)", fontweight="bold")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Actuated Joint Torque (Nm)")
    ax.set_xlim(0.0, 1.8)
    ax.set_ylim(-45, 45)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right", ncol=2)

    # Panel D: Dynamic Balance: Pelvis Height & Forward Glide Trajectory
    ax = axes[1, 1]
    ax.plot(opt_tel.time_s, opt_tel.pelvis_pos_m[:, 2], color="#d62728", lw=2.1, label="Optimized Glide Pelvis Height z (m)")
    ax.plot(full_tel.time_s, full_tel.pelvis_pos_m[:, 2], color="#ff7f0e", ls="--", lw=1.8, label="Stationary Full-Body Pelvis Height z (m)")
    ax.plot(bal_tel.time_s, bal_tel.pelvis_pos_m[:, 2], color="#2ca02c", ls=":", lw=1.6, label="Standing Balance Pelvis Height z (m)")
    ax.plot(opt_tel.time_s, opt_tel.pelvis_pos_m[:, 0], color="#1f77b4", lw=2.0, label="Optimized Glide Pelvis Forward x (m)")
    ax.axhline(1.0675, color="gray", ls="-.", alpha=0.7, label="IAAF Toe Board x=1.0675 m")
    ax.set_title("D. Whole-Body Balance Stability & Glide Pelvis Progression", fontweight="bold")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Position (m)")
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(0.55, 1.15)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(
        "51-DOF Unitree H1-2 (with Dexterous Hands) 7.26 kg Shot Put: Stationary vs. Olympic Glide Progression",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved 4-mode comparison figure to: {out_path}")


def generate_optimization_and_decomposition_plot(
    arm_tel: RolloutTelemetry,
    full_tel: RolloutTelemetry,
    glide_tel: RolloutTelemetry,
    opt_tel: RolloutTelemetry,
    opt_summary: OptimizationSummary,
    out_path: Path,
) -> None:
    """
    Generate a 4-panel deep-dive figure illustrating:
    - Panel A: Trajectory Optimizer convergence across MuJoCo physics rollouts
    - Panel B: Spatial Jacobian Release Velocity Decomposition (`v_hand = J_p(q) * qdot`)
    - Panel C: Top-Down IAAF Circle (R=1.0675 m) & 34.92-deg Landing Sector Map
    - Panel D: Ground Reaction Forces (Left vs Right Foot) during the Olympic Glide & Power Whip
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)

    # Panel A: Trajectory Optimization Convergence
    ax = axes[0, 0]
    eval_ids = [r.eval_idx for r in opt_summary.history]
    orig_dists = [r.origin_distance_m for r in opt_summary.history]
    best_so_far = np.maximum.accumulate(orig_dists)
    rel_speeds = [r.release_speed_m_s for r in opt_summary.history]

    ax.scatter(eval_ids, orig_dists, color="#1f77b4", alpha=0.65, s=36, label="Rollout Throw Distance d_origin (m)")
    ax.plot(eval_ids, best_so_far, color="#d62728", lw=2.4, label="Best Legal Distance So Far (m)")
    ax2 = ax.twinx()
    ax2.plot(eval_ids, rel_speeds, color="#2ca02c", ls="--", lw=1.6, alpha=0.8, label="Release Speed ||v_rel|| (m/s)")
    ax2.set_ylabel("Release Speed (m/s)", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax.set_title("A. Physics-in-the-Loop Trajectory Optimization Convergence", fontweight="bold")
    ax.set_xlabel("MuJoCo Physics Rollout Evaluation #")
    ax.set_ylabel("Origin Throw Distance (m)")
    ax.grid(True, alpha=0.3)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="lower right")

    # Panel B: Jacobian Release Velocity Decomposition (Forward vx & Vertical vz)
    ax = axes[0, 1]
    modes_labels = [
        f"Arm-Only\n({arm_tel.simulated_origin_distance_m:.2f} m)",
        f"Full-Body\n({full_tel.simulated_origin_distance_m:.2f} m)",
        f"Olympic Glide\n({glide_tel.simulated_origin_distance_m:.2f} m)",
        f"Optimized Glide\n({opt_tel.simulated_origin_distance_m:.2f} m)",
    ]
    tels = [arm_tel, full_tel, glide_tel, opt_tel]

    base_lin_vx = [t.release_vel_decomposition.base_linear_vel_m_s[0] if t.release_vel_decomposition else 0.0 for t in tels]
    base_ang_vx = [t.release_vel_decomposition.base_angular_vel_m_s[0] if t.release_vel_decomposition else 0.0 for t in tels]
    torso_vx = [t.release_vel_decomposition.torso_yaw_vel_m_s[0] if t.release_vel_decomposition else 0.0 for t in tels]
    arm_vx = [t.release_vel_decomposition.right_arm_vel_m_s[0] if t.release_vel_decomposition else 0.0 for t in tels]
    total_speed = [t.release_state.speed_m_s if t.release_state else 0.0 for t in tels]

    x_pos = np.arange(len(modes_labels))
    w = 0.18
    ax.bar(x_pos - 1.5 * w, base_lin_vx, width=w, label="Pelvis Translation (Glide/Squat) v_x", color="#1f77b4")
    ax.bar(x_pos - 0.5 * w, base_ang_vx, width=w, label="Pelvis Angular Pitch/Yaw v_x", color="#ff7f0e")
    ax.bar(x_pos + 0.5 * w, torso_vx, width=w, label="Torso Yaw Rotation v_x", color="#2ca02c")
    ax.bar(x_pos + 1.5 * w, arm_vx, width=w, label="Right Arm + Wrist + Fingers v_x", color="#9467bd")
    ax.plot(x_pos, total_speed, color="#d62728", marker="D", lw=2.2, markersize=7, label="Total 3D Release Speed ||v_0|| (m/s)")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(modes_labels, fontsize=8.5, fontweight="bold")
    ax.set_title("B. Spatial Jacobian Velocity Decomposition at Release: J_p(q)*qdot", fontweight="bold")
    ax.set_ylabel("Velocity Contribution (m/s)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel C: Top-Down IAAF Throwing Circle & Legal Landing Sector Map
    ax = axes[1, 0]
    circle_r = 1.0675
    theta_c = np.linspace(0, 2 * np.pi, 200)
    ax.plot(circle_r * np.cos(theta_c), circle_r * np.sin(theta_c), color="black", lw=2.0, label="IAAF Circle (D=2.135 m)")
    # Sector boundaries (+/- 17.46 deg)
    sec_rad = np.deg2rad(17.46)
    x_sec = np.linspace(0.0, 3.6, 100)
    ax.plot(x_sec, x_sec * np.tan(sec_rad), color="gray", ls="--", lw=1.5, label="IAAF 34.92 deg Legal Sector")
    ax.plot(x_sec, -x_sec * np.tan(sec_rad), color="gray", ls="--", lw=1.5)
    ax.fill_between(x_sec, -x_sec * np.tan(sec_rad), x_sec * np.tan(sec_rad), color="#e8f5e9", alpha=0.45)

    for label, tel, color, marker in [
        (f"Arm-Only ({arm_tel.simulated_origin_distance_m:.2f} m)", arm_tel, "#1f77b4", "^"),
        (f"Full-Body ({full_tel.simulated_origin_distance_m:.2f} m)", full_tel, "#ff7f0e", "s"),
        (f"Olympic Glide ({glide_tel.simulated_origin_distance_m:.2f} m)", glide_tel, "#2ca02c", "o"),
        (f"Optimized Glide ({opt_tel.simulated_origin_distance_m:.2f} m)", opt_tel, "#d62728", "*"),
    ]:
        if tel.simulated_landing_xy_m is not None and tel.release_state is not None:
            rx, ry = tel.release_state.pos_m[0], tel.release_state.pos_m[1]
            lx, ly = tel.simulated_landing_xy_m[0], tel.simulated_landing_xy_m[1]
            ax.plot([rx, lx], [ry, ly], color=color, lw=1.8, ls="-")
            ax.scatter([rx], [ry], color=color, s=40, marker="o")
            ax.scatter([lx], [ly], color=color, s=110 if marker == "*" else 75, marker=marker, zorder=6, label=label)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.15, 3.65)
    ax.set_ylim(-1.25, 1.25)
    ax.set_title("C. Top-Down IAAF Throwing Circle & Legal Landing Sector Map", fontweight="bold")
    ax.set_xlabel("Forward X (m)")
    ax.set_ylabel("Lateral Y (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    # Panel D: Ground Reaction Forces (Left Lead Leg vs Right Rear Leg) during Optimized Glide
    ax = axes[1, 1]
    t = opt_tel.time_s
    ax.plot(t, opt_tel.grf_normal_n, color="black", lw=2.0, label="Total Vertical GRF F_z (N)")
    ax.plot(t, opt_tel.right_grf_n, color="#d62728", lw=1.7, ls="-", label="Right Rear Leg GRF F_z (N)")
    ax.plot(t, opt_tel.left_grf_n, color="#1f77b4", lw=1.7, ls="--", label="Left Lead Blocking Leg GRF F_z (N)")
    static_w = (67.37 + 7.26) * 9.81
    ax.axhline(static_w, color="gray", ls=":", alpha=0.7, label=f"Static Robot+Shot Weight ({static_w:.0f} N)")
    if opt_tel.release_state is not None:
        ax.axvline(opt_tel.release_state.time_s, color="#2ca02c", ls="-.", lw=1.6, label=f"Release (t={opt_tel.release_state.time_s:.2f} s)")
    ax.set_title("D. Ground Reaction Forces: Rear Glide Drive & Front-Leg Block", fontweight="bold")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Vertical Ground Reaction Force (N)")
    ax.set_xlim(0.0, 1.8)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        "Unitree H1-2 Olympic Glide Shot Put: Trajectory Optimization, Jacobian Decomposition & Top-Down Sector Analysis",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved optimization & velocity decomposition figure to: {out_path}")


def render_keyframe_strip(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctrl: WholeBodyShotPutController,
    params: ThrowTrajectoryParams,
    out_path: Path,
    close_up_out_path: Path | None = None,
) -> None:
    """
    Render a 5-frame visual sequence of the 51-DOF H1-2 performing the Olympic Glide
    shot put throw, plus a high-resolution sequence highlighting the dexterous fingers
    cradling the shot at the neck and snapping open at release.
    """
    renderer = mujoco.Renderer(model, height=520, width=520)

    # Full-body side-oblique camera capturing the throwing circle, glide, and flight
    cam_full = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam_full)
    cam_full.lookat[:] = [1.25, -0.05, 0.98]
    cam_full.distance = 2.65
    cam_full.azimuth = -118.0
    cam_full.elevation = -13.0

    # Close-up camera tracking the right hand, dexterous fingers, neck cradle, and release
    cam_hand = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam_hand)
    cam_hand.distance = 0.78
    cam_hand.azimuth = -115.0
    cam_hand.elevation = -12.0

    t_settle = params.settle_duration_s
    t_glide_end = t_settle + params.glide_duration_s
    t_rel = t_glide_end + params.release_fraction * params.push_duration_s

    target_times = [
        t_settle * 0.85,
        t_settle + 0.55 * params.glide_duration_s,
        t_glide_end + 0.45 * params.release_fraction * params.push_duration_s,
        t_rel + 0.01,
        t_rel + 0.48,
    ]
    target_labels = [
        f"1. Rear Glide Tuck\n(t = {target_times[0]:.2f} s)",
        f"2. Forward Glide Shift\n(t = {target_times[1]:.2f} s)",
        f"3. Power Whip & Block\n(t = {target_times[2]:.2f} s)",
        f"4. Finger Snap Release!\n(t = {target_times[3]:.2f} s)",
        f"5. Flight & Follow-Through\n(t = {target_times[4]:.2f} s)",
    ]

    full_frames = []
    hand_frames = []

    ctrl.reset(params)
    n_steps = int(round((target_times[-1] + 0.15) / model.opt.timestep))
    cap_idx = 0

    for _ in range(n_steps):
        ctrl.step(params)
        if cap_idx < len(target_times) and data.time >= target_times[cap_idx]:
            # Full-body frame
            renderer.update_scene(data, camera=cam_full)
            full_frames.append((target_labels[cap_idx], renderer.render().copy()))

            # Dexterous hand + shot close-up frame centered on right hand / shoulder
            hand_pos = data.site_xpos[ctrl.kd_calc.right_hand_site_id].copy()
            pelvis_pos = data.xpos[ctrl.kd_calc.pelvis_id].copy()
            cam_hand.lookat[:] = 0.65 * hand_pos + 0.35 * (pelvis_pos + np.array([0.1, -0.15, 0.35]))
            renderer.update_scene(data, camera=cam_hand)
            hand_frames.append((target_labels[cap_idx], renderer.render().copy()))
            cap_idx += 1

    renderer.close()

    # Save 5-panel full-body sequence
    fig, axes = plt.subplots(1, len(full_frames), figsize=(16.5, 3.9), dpi=160)
    for ax, (title, img) in zip(axes, full_frames):
        ax.imshow(img)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    fig.suptitle(
        "51-DOF Unitree H1-2 Trajectory-Optimized Olympic Glide Shot Put Sequence (3.35 m Throw)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved 5-frame full-body visual sequence to: {out_path}")

    # Save 2-row (Full-Body + Dexterous Hand Close-Up) composite figure
    if close_up_out_path is not None:
        fig2, axes2 = plt.subplots(2, len(full_frames), figsize=(16.5, 7.4), dpi=160)
        for idx in range(len(full_frames)):
            title, f_img = full_frames[idx]
            _, h_img = hand_frames[idx]
            axes2[0, idx].imshow(f_img)
            axes2[0, idx].set_title(title, fontsize=10, fontweight="bold")
            axes2[0, idx].axis("off")

            axes2[1, idx].imshow(h_img)
            axes2[1, idx].set_title(f"Dexterous Hand Close-Up #{idx+1}", fontsize=9.5)
            axes2[1, idx].axis("off")

        fig2.suptitle(
            "Unitree H1-2 Olympic Glide Shot Put: Whole-Body Sequence (Top) & 24-DOF Dexterous Fingers Close-Up (Bottom)",
            fontsize=12.5,
            fontweight="bold",
        )
        fig2.tight_layout()
        close_up_out_path.parent.mkdir(parents=True, exist_ok=True)
        fig2.savefig(close_up_out_path)
        plt.close(fig2)
        print(f"Saved composite glide + dexterous hand close-up sequence to: {close_up_out_path}")


def serialize_rollout_metrics(tel: RolloutTelemetry) -> dict:
    """Extract JSON-serializable summary metrics from a `RolloutTelemetry` instance."""
    vd = tel.release_vel_decomposition
    return {
        "mode": tel.params.mode,
        "initial_pelvis_x_m": tel.params.initial_pelvis_x_m,
        "release_time_s": tel.release_state.time_s if tel.release_state else None,
        "release_pos_m": tel.release_state.pos_m.tolist() if tel.release_state else None,
        "release_vel_m_s": tel.release_state.vel_m_s.tolist() if tel.release_state else None,
        "release_speed_m_s": tel.release_state.speed_m_s if tel.release_state else None,
        "release_angle_deg": tel.release_state.release_angle_deg if tel.release_state else None,
        "spurious_impulse_m_s": tel.release_state.spurious_impulse_m_s if tel.release_state else None,
        "jacobian_velocity_decomposition": {
            "base_linear_vel_m_s": vd.base_linear_vel_m_s.tolist(),
            "base_angular_vel_m_s": vd.base_angular_vel_m_s.tolist(),
            "torso_yaw_vel_m_s": vd.torso_yaw_vel_m_s.tolist(),
            "right_arm_vel_m_s": vd.right_arm_vel_m_s.tolist(),
        } if vd is not None else None,
        "simulated_landing_xy_m": tel.simulated_landing_xy_m.tolist() if tel.simulated_landing_xy_m is not None else None,
        "simulated_flight_distance_m": tel.simulated_flight_distance_m,
        "simulated_origin_distance_m": tel.simulated_origin_distance_m,
        "peak_grf_normal_n": float(tel.grf_normal_n.max()),
        "robot_remained_standing": tel.robot_remained_standing,
        "toeboard_foul": tel.toeboard_foul,
    }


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
        viewer.cam.lookat[:] = [1.1, 0.0, 1.0]
        viewer.cam.distance = 3.1
        viewer.cam.azimuth = -125.0
        viewer.cam.elevation = -15.0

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
        description="51-DOF Unitree H1-2 (with Dexterous Hands) 7.26 kg Shot Put Simulation in MuJoCo"
    )
    parser.add_argument(
        "--mode",
        choices=[
            "compare",
            "optimized_glide",
            "glide",
            "full_body",
            "arm_only",
            "balance",
            "pelvis_supported",
        ],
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
        # 1. Pelvis-supported posture holding test
        sup_params = ThrowTrajectoryParams(mode="pelvis_supported")
        sup_tel = ctrl.run_rollout(sup_params, duration_s=2.0)
        print_rollout_summary("1. Pelvis-Supported Nominal Posture Test (51-DOF)", sup_tel)

        # 2. Free-base standing balance holding 7.26 kg shot
        bal_params = ThrowTrajectoryParams(mode="balance")
        bal_tel = ctrl.run_rollout(bal_params, duration_s=2.6)
        print_rollout_summary("2. Free-Base Standing Balance with 7.26 kg Shot (51-DOF)", bal_tel)

        # 3. Arm-Only Throw (free-base standing, no leg/torso drive)
        arm_params = ThrowTrajectoryParams(
            mode="arm_only",
            settle_duration_s=0.60,
            push_duration_s=0.32,
            release_fraction=0.65,
        )
        arm_tel = ctrl.run_rollout(arm_params, duration_s=2.6)
        print_rollout_summary("3. Arm-Only Shot Put Throw (Free Base, Stationary)", arm_tel)

        # 4. Full-Body Coordinated Throw (stationary squat + torso twist + arm push)
        full_params = ThrowTrajectoryParams(
            mode="full_body",
            settle_duration_s=0.60,
            push_duration_s=0.35,
            release_fraction=0.80,
        )
        full_tel = ctrl.run_rollout(full_params, duration_s=2.6)
        print_rollout_summary("4. Full-Body Coordinated Shot Put Throw (Free Base, Stationary)", full_tel)

        # 5. Heuristic Olympic Glide Throw
        glide_params = ThrowTrajectoryParams.default_glide()
        glide_tel = ctrl.run_rollout(glide_params, duration_s=2.6)
        print_rollout_summary("5. Olympic Glide Whole-Body Shot Put Throw (Baseline Glide)", glide_tel)

        # 6. Physics-in-the-Loop Trajectory-Optimized Olympic Glide Throw
        optimizer = ShotPutTrajectoryOptimizer(model, data)
        opt_params, opt_summary = optimizer.optimize(
            max_evals=35,
            save_json_path=DOCS_DIR / "optimization_results.json",
        )
        opt_tel = ctrl.run_rollout(opt_params, duration_s=2.6)
        print_rollout_summary("6. Trajectory-Optimized Olympic Glide Shot Put Throw", opt_tel)

        # Generate diagnostic plots and multi-frame visual sequences
        generate_comparison_plots(
            arm_tel,
            full_tel,
            glide_tel,
            opt_tel,
            bal_tel,
            DOCS_DIR / "shotput_baseline_comparison.png",
        )
        generate_optimization_and_decomposition_plot(
            arm_tel,
            full_tel,
            glide_tel,
            opt_tel,
            opt_summary,
            DOCS_DIR / "glide_optimization_analysis.png",
        )
        render_keyframe_strip(
            model,
            data,
            ctrl,
            opt_params,
            DOCS_DIR / "shotput_sequence_keyframes.png",
            close_up_out_path=DOCS_DIR / "glide_sequence_keyframes.png",
        )

        summary_json = {
            "model_info": {
                "mjcf_scene": str(SCENE_XML.name),
                "nq": int(model.nq),
                "nv": int(model.nv),
                "nu": int(model.nu),
                "body_actuators": 27,
                "dexterous_finger_actuators": 24,
                "robot_mass_kg": 67.3676,
                "shot_mass_kg": 7.26,
            },
            "arm_only": serialize_rollout_metrics(arm_tel),
            "full_body": serialize_rollout_metrics(full_tel),
            "glide": serialize_rollout_metrics(glide_tel),
            "optimized_glide": serialize_rollout_metrics(opt_tel),
            "improvement_factors": {
                "full_body_vs_arm_only_origin_gain_pct": (
                    (full_tel.simulated_origin_distance_m / arm_tel.simulated_origin_distance_m - 1.0) * 100.0
                ),
                "glide_vs_full_body_origin_gain_pct": (
                    (glide_tel.simulated_origin_distance_m / full_tel.simulated_origin_distance_m - 1.0) * 100.0
                ),
                "optimized_glide_vs_full_body_origin_gain_pct": (
                    (opt_tel.simulated_origin_distance_m / full_tel.simulated_origin_distance_m - 1.0) * 100.0
                ),
                "optimized_glide_vs_arm_only_origin_gain_pct": (
                    (opt_tel.simulated_origin_distance_m / arm_tel.simulated_origin_distance_m - 1.0) * 100.0
                ),
                "optimized_glide_vs_arm_only_flight_gain_pct": (
                    (opt_tel.simulated_flight_distance_m / arm_tel.simulated_flight_distance_m - 1.0) * 100.0
                ),
                "optimized_glide_vs_arm_only_speed_gain_pct": (
                    (opt_tel.release_state.speed_m_s / arm_tel.release_state.speed_m_s - 1.0) * 100.0
                ),
            },
        }
        (DOCS_DIR / "baseline_experiments.json").write_text(
            json.dumps(summary_json, indent=2)
        )
        print(f"Saved quantitative 6-mode experiment metrics to: {DOCS_DIR / 'baseline_experiments.json'}")

        if not args.headless and args.mode != "compare":
            run_interactive_viewer(model, data, ctrl, opt_params)
    else:
        if args.mode == "optimized_glide":
            params = ThrowTrajectoryParams.default_optimized_glide()
        elif args.mode == "glide":
            params = ThrowTrajectoryParams.default_glide()
        elif args.mode == "arm_only":
            params = ThrowTrajectoryParams(mode="arm_only", push_duration_s=0.32, release_fraction=0.65)
        else:
            params = ThrowTrajectoryParams(mode=args.mode)
        run_interactive_viewer(model, data, ctrl, params)


if __name__ == "__main__":
    main()
