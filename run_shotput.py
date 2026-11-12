#!/usr/bin/env python3
"""
run_shotput.py
--------------
Main runner for the 51-DOF Unitree H1-2 (with Dexterous Hands) 7.26 kg Shot Put
simulation and trajectory optimization suite in MuJoCo.

Choose an individual --mode to watch or measure it. --headless saves metrics,
arrays, and plots; --render also saves body/hand snapshots. --mode compare runs
the six-mode suite and a parameter search. The modes named glide are early
weight-shift baselines; see README.md for the plan toward actual glide footwork.

Usage Examples:
  # Headless validation, optimization & experiment suite (works with regular python):
  python run_shotput.py --headless --mode compare

  # Interactive 3D viewer on macOS (MUST use mjpython for launch_passive on macOS):
  mjpython run_shotput.py --mode optimized_glide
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
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from src.controller import ThrowTrajectoryParams, WholeBodyShotPutController
from src.trajectory_optimizer import ShotPutTrajectoryOptimizer

from src.configuration import MODES, apply_cli_overrides, save_resolved_config
from src.stance import store_solved_for_run
from src.visualization import inspect_state, render_inspection_sequence, run_viewer


PROJECT_ROOT = Path(__file__).resolve().parent
SCENE_XML = PROJECT_ROOT / "assets" / "h1_2_shotput_scene.xml"
DOCS_DIR = PROJECT_ROOT / "docs"


def print_rollout_summary(label, tel):
    """Print detailed quantitative metrics for a simulation rollout."""
    print("=" * 98)
    print(f"ROLLOUT SUMMARY: {label} (mode={tel.params.mode})")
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
    if tel.post_release_robot_contact:
        print("  Flight includes robot contact; free-flight prediction is only a reference.")
    if tel.release_state is not None and tel.ballistic_prediction is not None:
        rs = tel.release_state
        bp = tel.ballistic_prediction
        jac_err = float(np.linalg.norm(rs.vel_m_s - rs.hand_jac_vel_m_s))
        print("-" * 98)
        print("  MEASURED SEPARATION, HAND VELOCITY & FREE-FLIGHT REFERENCE:")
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
            f"    Velocity artificially assigned at release: {rs.spurious_impulse_m_s:.2e} m/s"
        )
        print(
            f"    Release Speed & Launch Angle: {rs.speed_m_s:.3f} m/s @ {rs.release_angle_deg:.2f} deg elevation "
            f"(optimal angle for v0={rs.speed_m_s:.2f} m/s, h0={rs.pos_m[2]-tel.shot_radius_m:.2f} m is {bp.optimal_release_angle_deg:.2f} deg)"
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
                f"    Ballistic Prediction Error  : {land_err * 1000:.2f} mm (contacts after separation can change flight)"
            )
            radius = tel.params.settings["controller"]["diagnostics"]["circle_radius_m"]
            print(f"    Approx. distance from rim   : {tel.simulated_origin_distance_m - radius:.4f} m (center distance minus radius)")
    print("=" * 98)


def distance_label(tel):
    if not tel.contact_valid:
        return "invalid contact"
    if tel.release_reason == "grip_loss":
        return "grip loss"
    if tel.simulated_origin_distance_m is None:
        return "no landing"
    return f"{tel.simulated_origin_distance_m:.2f} m"


def gain_percent(numerator, denominator, field):
    if any(not t.contact_valid or t.release_reason != "commanded_release"
           or t.post_release_robot_contact for t in (numerator, denominator)):
        return None
    if field == "speed":
        a, b = numerator.release_state.speed_m_s, denominator.release_state.speed_m_s
    else:
        a, b = getattr(numerator, field), getattr(denominator, field)
    return (a / b - 1.0) * 100.0 if a is not None and b else None


def generate_comparison_plots(arm_tel, full_tel, glide_tel, opt_tel, bal_tel, out_path,):
    """Generate a 4-panel comparative engineering figure across all 4 throwing strategies."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)

    throw_configs = [
        ("1. Arm-Only (Stationary)", arm_tel, "#1f77b4", ":"),
        ("2. Full-Body (Stationary)", full_tel, "#ff7f0e", "--"),
        ("3. Glide Baseline (Baseline)", glide_tel, "#2ca02c", "-."),
        ("4. Optimized Glide Baseline", opt_tel, "#d62728", "-"),
    ]

    # Panel A: Projectile Trajectory in Sagittal Plane (x vs z)
    ax = axes[0, 0]
    for label, tel, color, ls in throw_configs:
        z_mask = tel.shot_pos_m[:, 2] >= tel.shot_radius_m - 0.001
        idx_end = int(np.argmax(~z_mask)) if not np.all(z_mask) else len(tel.time_s)
        if idx_end == 0:
            idx_end = len(tel.time_s)
        ax.plot(
            tel.shot_pos_m[:idx_end, 0],
            tel.shot_pos_m[:idx_end, 2],
            color=color,
            linestyle=ls,
            linewidth=2.3,
            label=f"{label} (d={distance_label(tel)})",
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
    ax.axhline(arm_tel.shot_radius_m, color="black", linestyle=":", alpha=0.6, label=f"Floor Contact (z={arm_tel.shot_radius_m:g} m)")
    ax.axvline(1.0675, color="gray", linestyle="-.", alpha=0.7, label="IAAF Toe Board (x=1.0675 m)")
    ax.set_title("A. 7.26 kg Shot Put Sagittal Trajectories (x vs. z)", fontweight="bold")
    ax.set_xlabel("Forward Distance x from Circle Center (m)")
    ax.set_ylabel("Vertical Height z (m)")
    ax.set_xlim(-0.1, 3.6)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: Shot Speed Profile (Acceleration -> Hand Separation -> Ballistic Flight)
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
    ax.set_title("B. Shot Speed Profile & Zero-Impulse Hand Separation", fontweight="bold")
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
        "51-DOF Unitree H1-2 (with Dexterous Hands) 7.26 kg Shot Put: Stationary vs. Glide Baseline Progression",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved 4-mode comparison figure to: {out_path}")


def generate_optimization_and_decomposition_plot(arm_tel, full_tel, glide_tel, opt_tel, opt_summary, out_path,):
    """
    Generate a 4-panel deep-dive figure illustrating:
    - Panel A: Trajectory Optimizer convergence across MuJoCo physics rollouts
    - Panel B: Spatial Jacobian Release Velocity Decomposition (`v_hand = J_p(q) * qdot`)
    - Panel C: Top-Down IAAF Circle (R=1.0675 m) & 34.92-deg Landing Sector Map
    - Panel D: Ground Reaction Forces (Left vs Right Foot) during the Glide Baseline & Power Whip
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)

    # Panel A: Trajectory Optimization Convergence
    ax = axes[0, 0]
    eval_ids = [r.eval_idx for r in opt_summary.history]
    orig_dists = [r.origin_distance_m if r.valid_throw else np.nan for r in opt_summary.history]
    best_so_far = np.fmax.accumulate(orig_dists)
    rel_speeds = [r.release_speed_m_s if r.valid_throw else np.nan for r in opt_summary.history]

    ax.scatter(eval_ids, orig_dists, color="#1f77b4", alpha=0.65, s=36, label="Rollout Throw Distance d_origin (m)")
    ax.plot(eval_ids, best_so_far, color="#d62728", lw=2.4, label="Best Valid Contact Throw So Far (m)")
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
        f"Arm-Only\n({distance_label(arm_tel)})",
        f"Full-Body\n({distance_label(full_tel)})",
        f"Glide Baseline\n({distance_label(glide_tel)})",
        f"Optimized Glide\n({distance_label(opt_tel)})",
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
        (f"Arm-Only ({distance_label(arm_tel)})", arm_tel, "#1f77b4", "^"),
        (f"Full-Body ({distance_label(full_tel)})", full_tel, "#ff7f0e", "s"),
        (f"Glide Baseline ({distance_label(glide_tel)})", glide_tel, "#2ca02c", "o"),
        (f"Optimized Glide ({distance_label(opt_tel)})", opt_tel, "#d62728", "*"),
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
        "Unitree H1-2 Glide Baseline Shot Put: Trajectory Optimization, Jacobian Decomposition & Top-Down Sector Analysis",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved optimization & velocity decomposition figure to: {out_path}")


def render_keyframe_strip(model, data, ctrl, params, out_path, close_up_out_path=None,):
    """
    Legacy five-frame figure helper. The CLI uses render_inspection_sequence()
    for configurable times, t=0 inspection, and matching JSON measurements.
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
    glide_duration = params.glide_duration_s if params.mode in ("glide", "optimized_glide") else 0.0
    t_glide_end = t_settle + glide_duration
    t_rel = t_glide_end + params.release_fraction * params.push_duration_s

    target_times = [
        t_settle * 0.85,
        t_settle + 0.55 * glide_duration,
        t_glide_end + 0.45 * params.release_fraction * params.push_duration_s,
        t_rel + 0.01,
        t_rel + 0.48,
    ]
    target_labels = [
        f"1. Initial Contact Posture\n(t = {target_times[0]:.2f} s)",
        f"2. Reference Shift\n(t = {target_times[1]:.2f} s)",
        f"3. Push\n(t = {target_times[2]:.2f} s)",
        f"4. After Hand Separation\n(t = {target_times[3]:.2f} s)",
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
            hand_pos = data.site_xpos[ctrl.kinematics.right_hand_site_id].copy()
            pelvis_pos = data.xpos[ctrl.kinematics.pelvis_id].copy()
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
        f"Unitree H1-2 Shot Put Sequence ({params.mode})",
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
            "Unitree H1-2 Glide Baseline Shot Put: Whole-Body Sequence (Top) & 24-DOF Dexterous Fingers Close-Up (Bottom)",
            fontsize=12.5,
            fontweight="bold",
        )
        fig2.tight_layout()
        close_up_out_path.parent.mkdir(parents=True, exist_ok=True)
        fig2.savefig(close_up_out_path)
        plt.close(fig2)
        print(f"Saved composite glide + dexterous hand close-up sequence to: {close_up_out_path}")


def save_rollout(tel, model, output_dir, metrics):
    """Save parameters, measurements, and arrays for one reproducible experiment."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"params": vars(tel.params).copy(), "metrics": metrics}
    save_resolved_config(tel.params, output_dir)
    payload["actuator_names"] = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)
    ]
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2))
    # These arrays already contain every physics timestep, not just image times.
    arrays = {name: value for name, value in vars(tel).items() if isinstance(value, np.ndarray)}
    np.savez_compressed(output_dir / "telemetry.npz", **arrays)
    plot_motion_diagnostics(tel, model, output_dir / "motion_diagnostics.png")
    print(f"Saved metrics.json, telemetry.npz, motion_diagnostics.png to {output_dir}")


def plot_motion_diagnostics(tel, model, output_path):
    """Make leg motion and contact timing visible alongside shot speed and base travel."""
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
    axes[1, 1].set(title="Shot speed (including flight and impact)", ylabel="m/s")
    for ax in axes.flat:
        ax.set_xlabel("Simulation time (s)")
        ax.grid(alpha=0.25)
        if tel.release_state:
            ax.axvline(tel.release_state.time_s, color="black", linestyle="--", alpha=0.6)
    fig.suptitle(f"{tel.params.mode}: dashed line = measured hand separation")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def serialize_rollout_metrics(tel):
    """Extract JSON-serializable summary metrics from a `RolloutTelemetry` instance."""
    vd = tel.release_vel_decomposition
    return {
        "mode": tel.params.mode,
        "initial_pelvis_x_m": tel.params.initial_pelvis_x_m,
        "shot_mass_kg": tel.shot_mass_kg,
        "shot_radius_m": tel.shot_radius_m,
        "contact_valid": tel.contact_valid,
        "contact_error": tel.contact_error,
        "max_shot_penetration_m": tel.max_shot_penetration_m,
        "max_shot_robot_penetration_m": tel.max_shot_robot_penetration_m,
        "max_contact_substeps": tel.max_contact_substeps,
        "release_command_time_s": tel.release_command_time_s,
        "release_reason": tel.release_reason,
        "post_release_robot_contact": tel.post_release_robot_contact,
        "valid_throw": bool(tel.contact_valid and tel.release_reason == "commanded_release"
                            and tel.simulated_landing_xy_m is not None
                            and not tel.post_release_robot_contact),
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
        "approx_circle_edge_distance_m": (
            tel.simulated_origin_distance_m - tel.params.settings["controller"]["diagnostics"]["circle_radius_m"]
            if tel.simulated_origin_distance_m is not None else None
        ),
        "peak_grf_normal_n": float(tel.grf_normal_n.max()),
        "robot_remained_standing": tel.robot_remained_standing,
        "toeboard_foul": tel.toeboard_foul,
    }


def run_interactive_viewer(
    model,
    data,
    ctrl,
    params,
    config_source=None,
    cli_overrides=None,
    watch=True,
    **playback_options,
):
    """
    Launch MuJoCo's interactive passive viewer (`mujoco.viewer.launch_passive`).
    Supports live in-process hot-reloading when experiment configs or code are saved.
    Note: On macOS, launch this script using `mjpython` (e.g. `mjpython run_shotput.py`).
    """
    run_viewer(
        model,
        data,
        ctrl,
        params,
        config_source=config_source,
        cli_overrides=cli_overrides,
        watch=watch,
        **playback_options,
    )


def run_comparison(model, data, ctrl, output_dir, max_evals, render=False):
    """Run the preserved suite using the same JSON presets as individual runs."""
    telemetry = {}
    for mode in ("pelvis_supported", "balance", "arm_only", "full_body", "glide"):
        params = ThrowTrajectoryParams.from_config(mode)
        tel = ctrl.run_rollout(params, params.settings["run"]["comparison_duration_s"])
        telemetry[mode] = tel
        print_rollout_summary(mode, tel)
        save_rollout(tel, model, output_dir / "experiments" / mode, serialize_rollout_metrics(tel))
    sup_tel, bal_tel, arm_tel, full_tel, glide_tel = (
        telemetry[mode] for mode in ("pelvis_supported", "balance", "arm_only", "full_body", "glide"))
    optimizer = ShotPutTrajectoryOptimizer(model, data, params=glide_tel.params)
    opt_params, opt_summary = optimizer.optimize(max_evals=max_evals,
                                                save_json_path=output_dir / "optimization_results.json")
    opt_tel = ctrl.run_rollout(opt_params, opt_params.settings["optimizer"]["verification_duration_s"])
    print_rollout_summary("optimized_glide", opt_tel)
    save_rollout(opt_tel, model, output_dir / "experiments" / "optimized_glide", serialize_rollout_metrics(opt_tel))
    # Generate diagnostic plots and multi-frame visual sequences
    generate_comparison_plots(
        arm_tel, full_tel, glide_tel, opt_tel, bal_tel,
        output_dir / "shotput_baseline_comparison.png",
    )
    generate_optimization_and_decomposition_plot(
        arm_tel, full_tel, glide_tel, opt_tel, opt_summary,
        output_dir / "glide_optimization_analysis.png",
    )
    if render:
        render_inspection_sequence(ctrl, opt_params, output_dir / "phases")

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
        "pelvis_supported": serialize_rollout_metrics(sup_tel),
        "balance": serialize_rollout_metrics(bal_tel),
        "arm_only": serialize_rollout_metrics(arm_tel),
        "full_body": serialize_rollout_metrics(full_tel),
        "glide": serialize_rollout_metrics(glide_tel),
        "optimized_glide": serialize_rollout_metrics(opt_tel),
        "improvement_factors": {
            "full_body_vs_arm_only_origin_gain_pct": (
                gain_percent(full_tel, arm_tel, "simulated_origin_distance_m")
            ),
            "glide_vs_full_body_origin_gain_pct": (
                gain_percent(glide_tel, full_tel, "simulated_origin_distance_m")
            ),
            "optimized_glide_vs_full_body_origin_gain_pct": (
                gain_percent(opt_tel, full_tel, "simulated_origin_distance_m")
            ),
            "optimized_glide_vs_arm_only_origin_gain_pct": (
                gain_percent(opt_tel, arm_tel, "simulated_origin_distance_m")
            ),
            "optimized_glide_vs_arm_only_flight_gain_pct": (
                gain_percent(opt_tel, arm_tel, "simulated_flight_distance_m")
            ),
            "optimized_glide_vs_arm_only_speed_gain_pct": (
                gain_percent(opt_tel, arm_tel, "speed")
            ),
        },
    }
    (output_dir / "baseline_experiments.json").write_text(
        json.dumps(summary_json, indent=2)
    )
    print(f"Saved experiment metrics to: {output_dir / 'baseline_experiments.json'}")

def prepare_output_dir(requested, name, overwrite=False):
    if requested is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = DOCS_DIR / "runs" / f"{name}_{stamp}"
    else:
        path = requested
    artifacts = ("resolved_config.json", "metrics.json", "baseline_experiments.json",
                 "optimization_results.json", "phases", "pose_targets.json")
    if not overwrite and any((path / item).exists() for item in artifacts):
        raise ValueError(f"Results already exist in {path}; choose a new --output-dir or pass --overwrite")
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_pose_targets(ctrl, params, output_dir):
    """Export the actual generated keyframes, using joint names instead of indices."""
    poses = {"initial": ctrl.q_cocked, "power": ctrl.q_glide_power,
             "release": ctrl.q_extend, "recovery": ctrl.q_recovery}
    targets = {phase: dict(zip(ctrl.joint_names, map(float, angles)))
               for phase, angles in poses.items()}
    _, targets["initial_state"] = inspect_state(ctrl, params)
    (output_dir / "pose_targets.json").write_text(json.dumps(targets, indent=2) + "\n")


def save_run_info(output_dir, experiment):
    sources = [PROJECT_ROOT / "run_shotput.py", *sorted((PROJECT_ROOT / "src").glob("*.py")), SCENE_XML]
    info = {"experiment": str(experiment), "python": sys.version.split()[0],
            "mujoco": mujoco.__version__, "numpy": np.__version__,
            "sha256": {str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sources}}
    (output_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Config-driven H1-2 shot-put experiments and pose previews")
    parser.add_argument("--config", type=Path, help="Experiment JSON, including saved resolved_config.json")
    parser.add_argument("--mode", choices=["compare", *MODES],
                        help="Built-in experiment (default: compare without --config)")
    parser.add_argument("--headless", action="store_true", help="Save results without opening the viewer")
    parser.add_argument("--preview", action="store_true", help="Inspect only the initial pose; headless saves t=0 images")
    parser.add_argument("--hold", action="store_true", help="Hold the initial reference under physics without throwing")
    parser.add_argument("--paused", action="store_true", default=None, help="Open the viewer paused (P to play)")
    parser.add_argument("--speed", type=float, help="Override configured viewer speed")
    parser.add_argument("--start-time", type=float, help="Override configured viewer start time")
    parser.add_argument("--duration", type=float, help="Override configured single-run duration")
    parser.add_argument("--render", action="store_true", help="Save body/hand phase images")
    parser.add_argument("--snapshot-times", type=float, nargs="+", help="Custom physics times for phase images")
    parser.add_argument("--output-dir", type=Path, help="Output folder (default: a new folder under docs/runs/)")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing files in an existing output folder")
    parser.add_argument("--optimize", action="store_true", help="Search from the selected glide config")
    parser.add_argument("--max-evals", type=int, help="Override the configured search evaluation budget")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="Override a numeric trajectory parameter after loading the config")
    parser.add_argument(
        "--watch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically hot-reload the interactive viewer when config or code changes (default: True)",
    )
    args = parser.parse_args()
    mode = args.mode or (None if args.config else "compare")
    if mode == "compare":
        if args.config or args.set or args.snapshot_times is not None or args.preview or args.hold:
            parser.error("Choose one experiment for --config, --set, --snapshot-times, --preview, or --hold")
        params = ThrowTrajectoryParams.from_config("glide")
        name = "compare"
    else:
        try:
            params = ThrowTrajectoryParams.from_config(args.config or mode)
        except ValueError as error:
            parser.error(str(error))
        if mode is not None and mode != params.mode:
            parser.error(f"--mode {mode} conflicts with config mode {params.mode}; omit --mode")
        mode = params.mode
        name = args.config.stem if args.config else mode
    cli_overrides = {
        "set": list(args.set),
        "duration_s": args.duration,
        "speed": args.speed,
        "start_time_s": args.start_time,
        "paused": args.paused,
        "hold": args.hold,
        "preview": args.preview,
        "max_evals": args.max_evals,
    }
    try:
        apply_cli_overrides(params, cli_overrides)
        run = params.settings["run"]
        if run["preview"] and args.snapshot_times is not None and any(t != 0 for t in args.snapshot_times):
            raise ValueError("--preview shows t=0; use --hold for later physics snapshots")
        params.validate()
        if args.snapshot_times is not None and any(not np.isfinite(t) or t < 0 for t in args.snapshot_times):
            raise ValueError("--snapshot-times must be finite and nonnegative")
        if args.optimize and (mode not in ("glide", "optimized_glide") or params.holds_initial_pose
                              or not run["release_shot"]):
            raise ValueError("--optimize requires a glide config with preview/hold disabled and release_shot enabled")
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
        output_dir = prepare_output_dir(args.output_dir, name, args.overwrite)
    except ValueError as error:
        parser.error(str(error))
    if args.config:
        store_solved_for_run(ctrl, params, args.config, cli_overrides)
    print(f"Results: {output_dir}")
    save_run_info(output_dir, args.config or mode)
    if mode == "compare":
        run_comparison(model, data, ctrl, output_dir,
                       params.settings["optimizer"]["cli_max_evals"], args.render)
        return
    if args.optimize:
        save_resolved_config(params, output_dir, "initial_config.json")
        optimizer = ShotPutTrajectoryOptimizer(model, data, params=params)
        try:
            params, _ = optimizer.optimize(max_evals=params.settings["optimizer"]["cli_max_evals"],
                                            save_json_path=output_dir / "optimization_results.json")
        except ValueError as error:
            parser.error(str(error))
        ctrl.reset(params)
        run = params.settings["run"]
    save_resolved_config(params, output_dir)
    save_pose_targets(ctrl, params, output_dir)
    preview = run["preview"]
    if args.headless and not preview:
        tel = ctrl.run_rollout(params, duration_s=run["duration_s"])
        print_rollout_summary(params.mode, tel)
        save_rollout(tel, model, output_dir, serialize_rollout_metrics(tel))
        if not tel.contact_valid:
            parser.exit(2, f"Contact physics rejected this run: {tel.contact_error}\n")
    if args.render or args.snapshot_times is not None or (args.headless and preview):
        times = [0.0] if preview else args.snapshot_times
        render_inspection_sequence(ctrl, params, output_dir / "phases", times)
    if not args.headless:
        config_source = args.config if args.config else mode
        run_interactive_viewer(
            model,
            data,
            ctrl,
            params,
            config_source=config_source,
            cli_overrides=cli_overrides,
            watch=args.watch,
            paused=run["paused"],
            speed=run["speed"],
            start_time=run["start_time_s"],
            duration_s=run["duration_s"],
        )


if __name__ == "__main__":
    main()
