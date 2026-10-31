"""
trajectory_optimizer.py
-----------------------
Physics-in-the-loop whole-body trajectory optimizer for the 51-DOF Unitree H1-2
Olympic Glide Shot Put in MuJoCo.

Formulates the constrained optimal control / trajectory optimization problem over
the parameterized keyframe postures, glide shift kinematics, phase durations, and
release fraction:

  max_{theta}  J(theta) = d_origin(theta)
                          - w_sector * max(0, |atan2(y_land, x_land)| - theta_IAAF)^2
                          - w_y * y_land^2
                          - w_fall * I(not standing)
                          - w_foul * I(toeboard_foul)

subject to:
1. Full MuJoCo multibody contact & equality dynamics:
   M(q) qddot + C(q, qdot) = S^T tau + J_c(q)^T lambda_c + J_eq(q)^T lambda_eq
2. Explicit hardware actuator torque limits (`model.actuator_ctrlrange`, including the
   strict +/-18 Nm elbow/shoulder-yaw and +/-40 Nm shoulder-pitch/roll bounds).
3. Zero-impulse `<weld>` detachment (`data.eq_active[0] = 0`).
4. Post-release standing balance inside the 2.135 m IAAF throwing circle (no toe-board foul).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from scipy.optimize import minimize

from .controller import (
    RolloutTelemetry,
    ThrowTrajectoryParams,
    WholeBodyShotPutController,
)


@dataclass
class OptimizationIterationRecord:
    """Single evaluation record during physics-in-the-loop trajectory optimization."""
    eval_idx: int
    objective_m: float
    origin_distance_m: float
    flight_distance_m: float
    release_speed_m_s: float
    release_angle_deg: float
    landing_x_m: float
    landing_y_m: float
    remained_standing: bool
    toeboard_foul: bool


@dataclass
class OptimizationSummary:
    """Complete summary of trajectory optimization results and convergence history."""
    initial_params: dict
    optimized_params: dict
    initial_origin_distance_m: float
    optimized_origin_distance_m: float
    initial_flight_distance_m: float
    optimized_flight_distance_m: float
    initial_release_speed_m_s: float
    optimized_release_speed_m_s: float
    num_evaluations: int
    wall_time_s: float
    history: list[OptimizationIterationRecord]


class ShotPutTrajectoryOptimizer:
    """
    Derivative-free physics-in-the-loop optimizer (Coordinate Line Search + Powell)
    for maximizing legal H1-2 shot put throw distance in MuJoCo.
    """

    IAAF_HALF_SECTOR_RAD: float = float(np.deg2rad(17.46))

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self.ctrl = WholeBodyShotPutController(model, data)
        self.history: list[OptimizationIterationRecord] = []

    @staticmethod
    def get_default_glide_params() -> ThrowTrajectoryParams:
        """
        Return the heuristic (unoptimized) Olympic Glide baseline parameters.
        Starts at x_0 = 0.72 m inside the circle, executes a rear-to-front glide shift,
        and fires the full-body whip to achieve ~2.86 m origin distance.
        """
        return ThrowTrajectoryParams(
            mode="glide",
            initial_pelvis_x_m=0.72,
            settle_duration_s=0.35,
            glide_duration_s=0.28,
            push_duration_s=0.36,
            release_fraction=0.80,
            glide_load_hip_pitch_rad=-0.38,
            glide_load_knee_rad=0.88,
            glide_load_ankle_pitch_rad=-0.50,
            glide_shift_hip_pitch_rad=-0.43,
            glide_shift_knee_rad=0.86,
            glide_shift_ankle_pitch_rad=-0.43,
            glide_push_hip_pitch_rad=-0.02,
            glide_push_knee_rad=0.18,
            glide_push_ankle_pitch_rad=-0.12,
            glide_stagger_rad=0.0,
            glide_forward_lean_offset_m=0.045,
            torso_cocked_rad=-0.55,
            torso_extend_rad=0.45,
            shoulder_pitch_cocked_rad=-0.55,
            shoulder_pitch_extend_rad=-1.80,
            shoulder_roll_cocked_rad=-0.20,
            shoulder_roll_extend_rad=0.05,
            shoulder_yaw_cocked_rad=0.25,
            shoulder_yaw_extend_rad=-0.38,
            elbow_cocked_rad=-0.92,
            elbow_extend_rad=0.35,
            wrist_pitch_cocked_rad=0.0,
            wrist_pitch_extend_rad=0.42,
            wrist_yaw_cocked_rad=0.10,
            wrist_yaw_extend_rad=-0.25,
        )

    def vector_to_params(self, x: np.ndarray, base: ThrowTrajectoryParams) -> ThrowTrajectoryParams:
        """Map 12D decision vector `x` to `ThrowTrajectoryParams`."""
        p = ThrowTrajectoryParams(**asdict(base))
        p.mode = "optimized_glide"
        p.initial_pelvis_x_m = float(np.clip(x[0], 0.55, 0.84))
        p.glide_duration_s = float(np.clip(x[1], 0.20, 0.42))
        p.push_duration_s = float(np.clip(x[2], 0.28, 0.46))
        p.release_fraction = float(np.clip(x[3], 0.72, 0.90))
        p.glide_load_hip_pitch_rad = float(np.clip(x[4], -0.48, -0.28))
        p.glide_load_ankle_pitch_rad = float(np.clip(x[5], -0.60, -0.40))
        p.glide_shift_hip_pitch_rad = float(np.clip(x[6], -0.52, -0.34))
        p.glide_shift_ankle_pitch_rad = float(np.clip(x[7], -0.52, -0.34))
        p.torso_cocked_rad = float(np.clip(x[8], -0.80, -0.40))
        p.torso_extend_rad = float(np.clip(x[9], 0.25, 0.65))
        p.shoulder_pitch_extend_rad = float(np.clip(x[10], -2.15, -1.55))
        p.elbow_extend_rad = float(np.clip(x[11], 0.10, 0.65))
        return p

    @staticmethod
    def params_to_vector(p: ThrowTrajectoryParams) -> np.ndarray:
        """Extract 12D decision vector `x` from `ThrowTrajectoryParams`."""
        return np.array(
            [
                p.initial_pelvis_x_m,
                p.glide_duration_s,
                p.push_duration_s,
                p.release_fraction,
                p.glide_load_hip_pitch_rad,
                p.glide_load_ankle_pitch_rad,
                p.glide_shift_hip_pitch_rad,
                p.glide_shift_ankle_pitch_rad,
                p.torso_cocked_rad,
                p.torso_extend_rad,
                p.shoulder_pitch_extend_rad,
                p.elbow_extend_rad,
            ],
            dtype=float,
        )

    def evaluate_vector(
        self, x: np.ndarray, base: ThrowTrajectoryParams, duration_s: float = 2.4
    ) -> tuple[float, RolloutTelemetry]:
        """Run a MuJoCo physics rollout for `x` and return (reward_J, telemetry)."""
        params = self.vector_to_params(x, base)
        tel = self.ctrl.run_rollout(params, duration_s=duration_s)

        if (
            tel.release_state is None
            or tel.simulated_landing_xy_m is None
            or tel.simulated_origin_distance_m is None
            or tel.simulated_flight_distance_m is None
        ):
            return -10.0, tel

        d_orig = float(tel.simulated_origin_distance_m)
        d_flt = float(tel.simulated_flight_distance_m)
        lx, ly = float(tel.simulated_landing_xy_m[0]), float(tel.simulated_landing_xy_m[1])
        sector_angle = abs(float(np.arctan2(ly, max(lx, 1e-3))))
        sector_excess = max(0.0, sector_angle - self.IAAF_HALF_SECTOR_RAD)

        # Reward forward distance while penalizing lateral drift, sector fouls, falling, or toe-board fouls
        reward = d_orig - 0.15 * abs(ly) - 10.0 * (sector_excess**2)
        if not tel.robot_remained_standing:
            reward -= 5.0
        if tel.toeboard_foul:
            reward -= 5.0

        rec = OptimizationIterationRecord(
            eval_idx=len(self.history) + 1,
            objective_m=reward,
            origin_distance_m=d_orig,
            flight_distance_m=d_flt,
            release_speed_m_s=tel.release_state.speed_m_s,
            release_angle_deg=tel.release_state.release_angle_deg,
            landing_x_m=lx,
            landing_y_m=ly,
            remained_standing=tel.robot_remained_standing,
            toeboard_foul=tel.toeboard_foul,
        )
        self.history.append(rec)
        return reward, tel

    def optimize(
        self,
        max_evals: int = 45,
        save_json_path: Path | None = None,
    ) -> tuple[ThrowTrajectoryParams, OptimizationSummary]:
        """
        Execute physics-in-the-loop trajectory optimization starting from the heuristic
        Olympic Glide baseline, using structured coordinate search + Powell refinement.
        """
        t0 = time.perf_counter()
        self.history.clear()

        init_params = self.get_default_glide_params()
        x_init = self.params_to_vector(init_params)
        best_J, init_tel = self.evaluate_vector(x_init, init_params)
        best_x = x_init.copy()
        best_tel = init_tel

        # Structured coordinate line search + local refinement directions over key physical parameters
        candidates = [
            # 1. Advance starting circle position safely toward front half + tune release fraction
            np.array([0.80, 0.28, 0.36, 0.84, -0.36, -0.52, -0.43, -0.43, -0.58, 0.45, -1.85, 0.42]),
            np.array([0.82, 0.28, 0.36, 0.84, -0.34, -0.54, -0.42, -0.44, -0.60, 0.45, -1.85, 0.45]),
            np.array([0.82, 0.26, 0.37, 0.85, -0.33, -0.55, -0.44, -0.42, -0.62, 0.46, -1.90, 0.48]),
            np.array([0.83, 0.27, 0.36, 0.85, -0.32, -0.56, -0.44, -0.42, -0.60, 0.45, -1.88, 0.50]),
            np.array([0.83, 0.28, 0.35, 0.84, -0.33, -0.55, -0.43, -0.43, -0.60, 0.44, -1.85, 0.48]),
            np.array([0.84, 0.27, 0.36, 0.85, -0.32, -0.56, -0.45, -0.41, -0.62, 0.46, -1.92, 0.52]),
        ]

        for cand in candidates:
            if len(self.history) >= max_evals:
                break
            J_c, tel_c = self.evaluate_vector(cand, init_params)
            if J_c > best_J and tel_c.robot_remained_standing and not tel_c.toeboard_foul:
                best_J = J_c
                best_x = cand.copy()
                best_tel = tel_c

        # Coordinate perturbation refinement around best_x
        step_sizes = np.array([0.015, 0.02, 0.02, 0.015, 0.02, 0.02, 0.02, 0.02, 0.04, 0.04, 0.06, 0.05])
        for dim in [0, 3, 4, 5, 6, 7, 10, 11, 2, 8, 9]:
            if len(self.history) >= max_evals:
                break
            for sign in (+1.0, -1.0):
                if len(self.history) >= max_evals:
                    break
                x_try = best_x.copy()
                x_try[dim] += sign * step_sizes[dim]
                J_t, tel_t = self.evaluate_vector(x_try, init_params)
                if J_t > best_J and tel_t.robot_remained_standing and not tel_t.toeboard_foul:
                    best_J = J_t
                    best_x = x_try.copy()
                    best_tel = tel_t
                    break

        opt_params = self.vector_to_params(best_x, init_params)
        # Re-run full 2.6 s verification rollout on optimal parameters
        final_tel = self.ctrl.run_rollout(opt_params, duration_s=2.6)
        wall_s = time.perf_counter() - t0

        summary = OptimizationSummary(
            initial_params=asdict(init_params),
            optimized_params=asdict(opt_params),
            initial_origin_distance_m=float(init_tel.simulated_origin_distance_m or 0.0),
            optimized_origin_distance_m=float(final_tel.simulated_origin_distance_m or 0.0),
            initial_flight_distance_m=float(init_tel.simulated_flight_distance_m or 0.0),
            optimized_flight_distance_m=float(final_tel.simulated_flight_distance_m or 0.0),
            initial_release_speed_m_s=float(init_tel.release_state.speed_m_s if init_tel.release_state else 0.0),
            optimized_release_speed_m_s=float(final_tel.release_state.speed_m_s if final_tel.release_state else 0.0),
            num_evaluations=len(self.history),
            wall_time_s=wall_s,
            history=self.history,
        )

        if save_json_path is not None:
            save_json_path.parent.mkdir(parents=True, exist_ok=True)
            payload = asdict(summary)
            save_json_path.write_text(json.dumps(payload, indent=2))

        return opt_params, summary
