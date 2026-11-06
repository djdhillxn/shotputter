"""Small experiment helpers: select a baseline, inspect phases, and save results."""

import json
from pathlib import Path

import mujoco
import numpy as np

from .controller import ThrowTrajectoryParams
from .configuration import save_resolved_config


def params_for_mode(mode):
    """Keep GUI and headless runs on exactly the same baseline parameters."""
    return ThrowTrajectoryParams.from_config(mode)


def phase_checkpoints(params, timestep=0.0005):
    """Named inspection times in seconds; these describe the current timed controller."""
    if params.holds_initial_pose:
        return [("Initial hold", 0.0), ("Settled hold", params.settle_duration_s)]
    raw_waypoints = params.settings.get("waypoints")
    if raw_waypoints:
        checkpoints = [("Initial hold", 0.0)]
        t = 0.0
        for i, wp in enumerate(raw_waypoints):
            dur = wp.get("duration_s", wp.get("hold_duration_s", wp.get("transition_duration_s", 1.0)))
            t += float(dur)
            name = wp.get("name", f"Waypoint {i+1}")
            checkpoints.append((name, t))
        return checkpoints
    settle = params.settle_duration_s
    has_power = params.mode in ("glide", "optimized_glide") or bool(params.settings["postures"].get("power"))
    glide = params.glide_duration_s if has_power else 0.0
    push = settle + glide
    release = push + params.release_fraction * params.push_duration_s
    checkpoints = [("Initial hold", 0.0), ("Settling ends", settle)]
    if glide:
        mid_label = "Weight shift midpoint" if params.mode in ("glide", "optimized_glide") else "Transition midpoint"
        power_label = "Push starts" if params.mode in ("glide", "optimized_glide") else "Power position"
        checkpoints.extend([(mid_label, settle + 0.5 * glide), (power_label, push)])
    checkpoints.extend([
        ("Push midpoint", push + 0.5 * params.release_fraction * params.push_duration_s),
        # The release test runs BEFORE mj_step. One extra step makes finger opening
        # observable even when the scheduled time lies exactly on a step boundary.
        ("Just after hand-opening command" if params.settings["run"]["release_shot"]
         else "Delivery checkpoint (release disabled)", release + timestep),
        ("Recovery", push + params.push_duration_s + params.recovery_duration_s),
    ])
    return checkpoints


def phase_name(params, time_s):
    if params.holds_initial_pose:
        return "Hold"
    raw_waypoints = params.settings.get("waypoints")
    if raw_waypoints:
        t = 0.0
        for i, wp in enumerate(raw_waypoints):
            dur = wp.get("duration_s", wp.get("hold_duration_s", wp.get("transition_duration_s", 1.0)))
            t += float(dur)
            if time_s <= t:
                return wp.get("name", f"Waypoint {i+1}")
        return raw_waypoints[-1].get("name", "Final hold")
    settle = params.settle_duration_s
    has_power = params.mode in ("glide", "optimized_glide") or bool(params.settings["postures"].get("power"))
    push = settle + (params.glide_duration_s if has_power else 0.0)
    if time_s < settle:
        return "Settle / hold"
    if time_s < push:
        return "Weight shift" if params.mode in ("glide", "optimized_glide") else "Turn to power position"
    if time_s <= push + params.push_duration_s:
        return "Push"
    return "Recovery"


def advance_to_time(ctrl, params, target_s):
    """Reach a time by running the controller and physics, never by posing joints."""
    while ctrl.data.time + 1e-10 < target_s:
        ctrl.step(params)


def inspect_state(ctrl, params):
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
        "phase": phase_name(params, data.time),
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
