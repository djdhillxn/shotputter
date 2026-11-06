"""
trajectory_optimizer.py
-----------------------
Physics-in-the-loop whole-body trajectory optimizer for the 51-DOF Unitree H1-2
Glide Baseline Shot Put in MuJoCo.

Searches a 12-parameter family of joint-reference motions, phase durations, and
release fractions. MuJoCo enforces the configured dynamics and actuator limits;
standing and foul diagnostics enter a penalized objective rather than exact
whole-body motion constraints:

  max_{theta}  J(theta) = d_origin(theta)
                          - w_sector * max(0, |atan2(y_land, x_land)| - theta_IAAF)^2
                          - w_y * y_land^2
                          - w_fall * I(not standing)
                          - w_foul * I(toeboard_foul)

Simulation assumptions:
1. Full MuJoCo multibody contact & equality dynamics:
   M(q) qddot + C(q, qdot) = S^T tau + J_c(q)^T lambda_c + J_eq(q)^T lambda_eq
2. Explicit hardware actuator torque limits (`model.actuator_ctrlrange`, including the
   strict +/-18 Nm elbow/shoulder-yaw and +/-40 Nm shoulder-pitch/roll bounds).
3. Contact-only shot handling; measured separation after commanded finger opening.
4. Approximate standing and front-foot checks; full-circle legality is not checked.
"""

from copy import deepcopy
import json
import time
import numpy as np

from .configuration import save_resolved_config

from .controller import (
    ThrowTrajectoryParams,
    WholeBodyShotPutController,
)


class OptimizationIterationRecord:
    """Single evaluation record during physics-in-the-loop trajectory optimization."""

    def __init__(
        self,
        eval_idx,
        objective_m,
        origin_distance_m,
        flight_distance_m,
        release_speed_m_s,
        release_angle_deg,
        landing_x_m,
        landing_y_m,
        remained_standing,
        toeboard_foul,
    ):
        self.eval_idx = eval_idx
        self.objective_m = objective_m
        self.origin_distance_m = origin_distance_m
        self.flight_distance_m = flight_distance_m
        self.release_speed_m_s = release_speed_m_s
        self.release_angle_deg = release_angle_deg
        self.landing_x_m = landing_x_m
        self.landing_y_m = landing_y_m
        self.remained_standing = remained_standing
        self.toeboard_foul = toeboard_foul


class OptimizationSummary:
    """Complete summary of trajectory optimization results and convergence history."""

    def __init__(
        self,
        initial_params,
        optimized_params,
        initial_origin_distance_m,
        optimized_origin_distance_m,
        initial_flight_distance_m,
        optimized_flight_distance_m,
        initial_release_speed_m_s,
        optimized_release_speed_m_s,
        num_evaluations,
        wall_time_s,
        history,
    ):
        self.initial_params = initial_params
        self.optimized_params = optimized_params
        self.initial_origin_distance_m = initial_origin_distance_m
        self.optimized_origin_distance_m = optimized_origin_distance_m
        self.initial_flight_distance_m = initial_flight_distance_m
        self.optimized_flight_distance_m = optimized_flight_distance_m
        self.initial_release_speed_m_s = initial_release_speed_m_s
        self.optimized_release_speed_m_s = optimized_release_speed_m_s
        self.num_evaluations = num_evaluations
        self.wall_time_s = wall_time_s
        self.history = history


class ShotPutTrajectoryOptimizer:
    """
    Candidate evaluation followed by coordinate perturbations in MuJoCo.
    This tunes the existing motion family; it cannot invent new stepping phases.
    """

    def __init__(self, model, data, params=None):
        self.model = model
        self.data = data
        self.ctrl = WholeBodyShotPutController(model, data)
        self.history = []
        self.initial_params = deepcopy(params) if params is not None else self.get_default_glide_params()
        self.search = self.initial_params.settings["optimizer"]
        self.IAAF_HALF_SECTOR_RAD = float(np.deg2rad(self.search["objective"]["half_sector_deg"]))

    @staticmethod
    def get_default_glide_params():
        """Use the same baseline as the viewer; keep its defaults in one place."""
        return ThrowTrajectoryParams.default_glide()

    def vector_to_params(self, x, base):
        """Map the named search dimensions from JSON into a complete experiment."""
        specs = base.settings["optimizer"]["parameters"]
        if len(x) != len(specs) or not np.all(np.isfinite(x)):
            raise ValueError("Search vector must match the configured dimensions and contain finite numbers")
        p = ThrowTrajectoryParams(**deepcopy(vars(base)))
        p.mode = "optimized_glide"
        for value, item in zip(x, specs):
            low, high = item["bounds"]
            setattr(p, item["name"], float(np.clip(value, low, high)))
        return p

    @staticmethod
    def params_to_vector(p):
        return np.array([getattr(p, item["name"])
                         for item in p.settings["optimizer"]["parameters"]], dtype=float)

    def evaluate_vector(
        self, x, base, duration_s=None
    ):
        """Run a MuJoCo physics rollout for `x` and return (reward_J, telemetry)."""
        if duration_s is None:
            duration_s = base.settings["optimizer"]["evaluation_duration_s"]
        objective = base.settings["optimizer"]["objective"]
        params = self.vector_to_params(x, base)
        tel = self.ctrl.run_rollout(params, duration_s=duration_s)

        complete = (tel.release_state is not None and tel.simulated_landing_xy_m is not None
                    and tel.simulated_origin_distance_m is not None
                    and tel.simulated_flight_distance_m is not None)
        valid_throw = (complete and tel.contact_valid and tel.release_reason == "commanded_release"
                       and not tel.post_release_robot_contact)
        d_orig = tel.simulated_origin_distance_m
        d_flt = tel.simulated_flight_distance_m
        lx, ly = (map(float, tel.simulated_landing_xy_m) if tel.simulated_landing_xy_m is not None
                  else (None, None))
        reward = objective["incomplete_reward"]
        if valid_throw:
            sector_angle = abs(float(np.arctan2(ly, max(lx, 1e-3))))
            sector_excess = max(0.0, sector_angle - float(np.deg2rad(objective["half_sector_deg"])))
            reward = d_orig - objective["lateral_weight"] * abs(ly) - objective["sector_weight"] * sector_excess**2
            if not tel.robot_remained_standing:
                reward -= objective["fall_penalty"]
            if tel.toeboard_foul:
                reward -= objective["foul_penalty"]
        # Failed grasps/invalid physics still count toward the evaluation budget.
        rec = OptimizationIterationRecord(
            eval_idx=len(self.history) + 1, objective_m=reward,
            origin_distance_m=d_orig, flight_distance_m=d_flt,
            release_speed_m_s=tel.release_state.speed_m_s if tel.release_state else None,
            release_angle_deg=tel.release_state.release_angle_deg if tel.release_state else None,
            landing_x_m=lx, landing_y_m=ly,
            remained_standing=tel.robot_remained_standing, toeboard_foul=tel.toeboard_foul,
        )
        rec.valid_throw = bool(valid_throw)
        rec.release_reason = tel.release_reason
        rec.contact_valid = tel.contact_valid
        rec.contact_error = tel.contact_error
        self.history.append(rec)
        return reward, tel

    def optimize(
        self,
        max_evals=None,
        save_json_path=None,
    ):
        """
        Execute physics-in-the-loop trajectory optimization starting from the heuristic
        glide baseline, using preset candidates and coordinate perturbations.
        """
        if max_evals is None:
            max_evals = self.search["api_max_evals"]
        if type(max_evals) is not int or max_evals < 1:
            raise ValueError("max_evals must be a positive integer")
        t0 = time.perf_counter()
        self.history.clear()

        init_params = deepcopy(self.initial_params)
        # Capture the effective budget, including direct Python API overrides.
        init_params.settings["optimizer"]["api_max_evals"] = max_evals
        init_params.settings["optimizer"]["cli_max_evals"] = max_evals
        init_params.validate()
        if (init_params.mode not in ("glide", "optimized_glide") or init_params.holds_initial_pose
                or not init_params.settings["run"]["release_shot"]):
            raise ValueError("Optimization requires a glide config with hold_pose disabled and release_shot enabled")
        specs = self.search["parameters"]
        names = [item["name"] for item in specs]
        for item in specs:
            value = getattr(init_params, item["name"])
            if not item["bounds"][0] <= value <= item["bounds"][1]:
                raise ValueError(f"Initial {item['name']}={value} is outside optimizer bounds {item['bounds']}; edit the search bounds first")
        x_init = self.params_to_vector(init_params)
        best_J, init_tel = self.evaluate_vector(x_init, init_params)
        best_x = x_init.copy()

        # All seed values and their dimension names are preserved in JSON.
        candidates = [np.array([candidate[name] for name in names], dtype=float)
                      for candidate in self.search["candidates"]]

        for cand in candidates:
            if len(self.history) >= max_evals:
                break
            J_c, tel_c = self.evaluate_vector(cand, init_params)
            if J_c > best_J and tel_c.robot_remained_standing and not tel_c.toeboard_foul:
                best_J = J_c
                best_x = cand.copy()

        # Coordinate perturbation refinement around best_x
        step_sizes = np.array([item["step"] for item in specs])
        for name in self.search["refinement_order"]:
            dim = names.index(name)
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
                    break

        opt_params = self.vector_to_params(best_x, init_params)
        # Re-run the configured verification horizon on the best parameters.
        final_tel = self.ctrl.run_rollout(opt_params, duration_s=self.search["verification_duration_s"])
        wall_s = time.perf_counter() - t0

        summary = OptimizationSummary(
            initial_params=vars(init_params).copy(),
            optimized_params=vars(opt_params).copy(),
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

        summary.valid_throw_found = any(record.valid_throw for record in self.history)
        summary.verification_valid_throw = bool(
            final_tel.contact_valid and final_tel.release_reason == "commanded_release"
            and final_tel.simulated_landing_xy_m is not None and not final_tel.post_release_robot_contact)
        summary.status = "valid throw found" if summary.verification_valid_throw else "no verified throw"
        if save_json_path is not None:
            save_json_path.parent.mkdir(parents=True, exist_ok=True)
            payload = vars(summary).copy()
            payload["history"] = [vars(record).copy() for record in summary.history]
            save_json_path.write_text(json.dumps(payload, indent=2))
            save_resolved_config(opt_params, save_json_path.parent, "optimized_config.json")

        return opt_params, summary
