"""
configuration.py
----------------
Every config file of the project.

JSON keyframe pose files (configs/base.json, configs/waypoints/): loading, inheritance,
validation and reproducible snapshots. Paths in extends/controller are relative to the file
declaring them. Objects merge recursively; lists and individual values replace their parents.

YAML files of the trajectory optimization and its physics playback (configs/trajopt/: the solve's
settings and, in the section playback, the playback's): a file may begin with `extends: <file>`
(a path relative to itself). It then states only what differs from that file: every key it
states must already exist there (a misspelt key is an error, not a silently ignored setting), a
nested map is merged key by key, and a list (keyframes, starts, rounds, ...) replaces the whole
list. The maps in OPEN_MAPS (IPOPT's own options, E0's launch angles) may also gain new keys. Numbers are read as
YAML 1.2 numbers, so 1e-3 is a float (PyYAML alone would read it as text). Paths inside a YAML
config (the scene, keyframe files, the output folder) are relative to the repository root.
"""

from copy import deepcopy
import json
import math
from pathlib import Path
import re

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
OPTIMIZATION_YAML = CONFIG_DIR / "trajopt" / "optimization.yaml"
WAYPOINT_KEYS = ("name", "duration_s", "hold_duration_s", "transition_duration_s", "posture", "solved")


# ------------------------------------------------------------------------ JSON keyframe pose files


def merge_config(parent, changes):
    result = deepcopy(parent)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError(f"JSON numbers must be finite: {value}")


def _read_json(path):
    try:
        data = json.loads(path.read_text(), object_pairs_hook=_unique_keys,
                          parse_constant=_bad_constant)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot load config {path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must contain a JSON object")
    return data


def start_heading_rad(settings):
    """World heading (rad) of the start pose, the planted foot's (to aim cameras)."""
    return math.radians(settings["start_pose"]["planted_foot_heading_deg"])


def _read_inherited(path, stack=()):
    path = Path(path).resolve()
    if path in stack:
        raise ValueError("Config inheritance cycle: " + " → ".join(str(p) for p in (*stack, path)))
    data = _read_json(path)
    parent = data.pop("extends", None)
    if parent is not None and not isinstance(parent, str):
        raise ValueError(f"extends in {path} must be a relative or absolute file path")
    # Resolve the controller file here, before inheritance, so a relative path keeps its
    # meaning even when a child lives in another directory.
    if isinstance(data.get("controller"), str):
        data["controller"] = _read_json(path.parent / data["controller"])
    if parent is not None:
        data = merge_config(_read_inherited(path.parent / parent, (*stack, path)), data)
    return data


def config_path(name_or_path):
    """A pose file's path, from a path or a bare name in configs/waypoints (e.g. the_pilot)."""
    candidate = Path(name_or_path)
    if candidate.suffix or candidate.exists():
        return candidate.resolve()
    pose_file = CONFIG_DIR / "waypoints" / f"{name_or_path}.json"
    if not pose_file.exists():
        raise ValueError(f"Unknown pose file: {name_or_path}")
    return pose_file.resolve()


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")


def _known_keys(data, allowed, label):
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be an object")
    unknown = set(data) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {label} field(s): {', '.join(sorted(unknown))}")


def _validate_tree(data, template, label):
    """Catch misspelled fixed settings while allowing named joint-pose maps."""
    _known_keys(data, template, label)
    for key, value in data.items():
        expected = template[key]
        field = f"{label}.{key}"
        if isinstance(expected, dict):
            if label == "controller.posture_defaults" or field == "controller.joint_gains":
                if not isinstance(value, dict):
                    raise ValueError(f"{field} must be an object")
                if field == "controller.joint_gains":
                    for joint, gains in value.items():
                        _validate_tree(gains, {"kp": 0, "kd": 0}, f"{field}.{joint}")
                        if set(gains) != {"kp", "kd"} or any(v < 0 for v in gains.values()):
                            raise ValueError(f"{field}.{joint} needs nonnegative kp and kd")
                else:
                    for joint, angle in value.items():
                        _number(angle, f"{field}.{joint}")
            else:
                _validate_tree(value, expected, field)
        elif isinstance(expected, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{field} must be true or false")
        elif isinstance(expected, (int, float)):
            _number(value, field)
        elif isinstance(expected, (list, tuple)):
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"{field} must be a list")
            for item in value:   # numbers, or lists of numbers (e.g. 3-D offsets)
                for number in (item if isinstance(item, (list, tuple)) else (item,)):
                    _number(number, f"{field} item")
        elif isinstance(expected, str) and not isinstance(value, str):
            raise ValueError(f"{field} must be a string")


def validate_config(config):
    defaults = _read_inherited(CONFIG_DIR / "base.json")
    _known_keys(config, defaults, "config")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    for section in ("controller", "run", "start_pose", "balance_solve"):
        _validate_tree(config[section], defaults[section], section)
    solve = config["balance_solve"]
    if not 0 <= solve["left_foot_weight"] <= 1:
        raise ValueError("balance_solve.left_foot_weight must be in [0, 1] (fraction of weight on the left foot)")
    if solve["foot_spacing_scale"] <= 0 or solve["leg_joint_margin_rad"] < 0:
        raise ValueError("balance_solve.foot_spacing_scale must be positive and leg_joint_margin_rad nonnegative")
    if not 0 < solve["max_torque_fraction"] <= 1:
        raise ValueError("balance_solve.max_torque_fraction must be in (0, 1] (of each motor's torque limit)")
    pose = config["start_pose"]
    if pose["planted_foot"] not in ("right", "left"):
        raise ValueError("start_pose.planted_foot must be right or left")
    if len(pose["planted_foot_xy_m"]) != 2:
        raise ValueError("start_pose.planted_foot_xy_m must be [x, y]")
    if pose["other_foot"] not in ("free", "toe"):
        raise ValueError("start_pose.other_foot must be free or toe")
    spot, facing = pose["other_foot_xy_m"], pose["other_foot_heading_deg"]
    if (spot is None) != (facing is None):
        raise ValueError("start_pose.other_foot_xy_m and other_foot_heading_deg go together (both null or both set)")
    if spot is not None:
        if not isinstance(spot, (list, tuple)) or len(spot) != 2:
            raise ValueError("start_pose.other_foot_xy_m must be [x, y] or null")
        for value in (*spot, facing):
            _number(value, "start_pose.other_foot_xy_m / other_foot_heading_deg")
        if not solve["on"]:
            raise ValueError("start_pose.other_foot_xy_m places the other foot through the balance solve: it needs "
                             "balance_solve.on true")
    if solve["pelvis_heading_deg"] is not None:
        _number(solve["pelvis_heading_deg"], "balance_solve.pelvis_heading_deg")
    tilt = solve["max_trunk_tilt_deg"]
    if tilt is not None:
        _number(tilt, "balance_solve.max_trunk_tilt_deg")
        if not 0 < tilt < 90:
            raise ValueError("balance_solve.max_trunk_tilt_deg must be between 0 and 90 (degrees from upright) or null")
    run = config["run"]
    for key in ("duration_s", "speed"):
        if run[key] <= 0:
            raise ValueError(f"run.{key} must be positive")
    if not 0 <= run["start_time_s"] <= run["duration_s"]:
        raise ValueError("run.start_time_s must be between zero and run.duration_s")
    waypoints = config.get("waypoints", [])
    if not isinstance(waypoints, list):
        raise ValueError("waypoints must be a list")
    for i, wp in enumerate(waypoints):
        if not isinstance(wp, dict):
            raise ValueError(f"waypoint[{i}] must be an object")
        _known_keys(wp, WAYPOINT_KEYS, f"waypoint[{i}]")
        posture = wp.get("posture", {})
        if not isinstance(posture, dict):
            raise ValueError(f"waypoint[{i}].posture must map joint names to angles in radians")
        for joint, angle in posture.items():
            _number(angle, f"waypoint[{i}].posture.{joint}")
    return config


def load_config(name_or_path):
    """Load a JSON pose file (a path, or a bare name in configs/waypoints) with everything it inherits."""
    defaults = _read_inherited(CONFIG_DIR / "base.json")
    resolved = merge_config(defaults, _read_inherited(config_path(name_or_path)))
    return validate_config(resolved)


def load_defaults():
    return validate_config(_read_inherited(CONFIG_DIR / "base.json"))


def save_resolved_config(params, output_dir, filename="resolved_config.json"):
    """Write a self-contained config, including profiles and all inherited values."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    path.write_text(json.dumps(params.to_config(), indent=2, allow_nan=False) + "\n")
    return path


def get_config_dependencies(name_or_path):
    """
    Return a set of absolute Path objects for all configuration files involved
    in loading this pose file (base.json, the extends chain and the controller file).
    """
    dependencies = set()
    base_file = (CONFIG_DIR / "base.json").resolve()
    if base_file.exists():
        dependencies.add(base_file)

    def _collect(candidate, stack=()):
        try:
            resolved = config_path(candidate).resolve()
        except Exception:
            resolved = Path(candidate).resolve()
        if not resolved.exists() or resolved in stack:
            return
        dependencies.add(resolved)
        try:
            content = resolved.read_text(encoding="utf-8")
            data = json.loads(content)
        except Exception:
            return
        if not isinstance(data, dict):
            return
        parent = data.get("extends")
        if parent and isinstance(parent, str):
            _collect(resolved.parent / parent, (*stack, resolved))
        ref = data.get("controller")
        if isinstance(ref, str):
            sub_path = (resolved.parent / ref).resolve()
            if sub_path.exists():
                dependencies.add(sub_path)

    _collect(name_or_path)
    if base_file.exists():
        _collect(base_file)
    return dependencies


def apply_cli_overrides(params, overrides):
    """Apply run_shotput's command-line settings (duration, speed, start time, paused, preview)
    to a loaded pose file's run section. A preview opens paused at t = 0."""
    if not overrides:
        return params
    run = params.settings["run"]
    for key in ("duration_s", "speed", "start_time_s", "paused"):
        if overrides.get(key) is not None:
            run[key] = overrides[key]
    if overrides.get("preview"):
        run["preview"] = True
    if run.get("preview"):
        run.update(paused=True, start_time_s=0.0)
    return params



# ------------------------------------------- YAML files of the trajectory optimization and playback
OPEN_MAPS = {("solver", "ipopt"), ("solver", "warm_start"), ("angles",)}


class _YamlLoader(yaml.SafeLoader):
    """SafeLoader that also reads exponent-only numbers (1e-3, 3e5) as floats."""


_YamlLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?[0-9][0-9_]*(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789"))


def _merge_yaml(base, override, where=()):
    """base with override's values; override may only use keys base has (see OPEN_MAPS)."""
    out = deepcopy(base)
    for key, value in override.items():
        path = where + (key,)
        if key not in out and where not in OPEN_MAPS:
            raise KeyError(f"unknown setting {'.'.join(map(str, path))} (it is not in the file this one extends)")
        if isinstance(out.get(key), dict) and isinstance(value, dict):
            out[key] = _merge_yaml(out[key], value, path)
        else:
            out[key] = deepcopy(value)
    return out


def load_yaml(path):
    """The YAML config at path as a plain dict, with its `extends` chain resolved."""
    path = Path(path).resolve()
    data = yaml.load(path.read_text(), Loader=_YamlLoader) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a config file must be a map of settings")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    try:
        return _merge_yaml(load_yaml(path.parent / parent), data)
    except KeyError as err:
        raise KeyError(f"{path}: {err.args[0]}") from None


def dump_yaml(config, path):
    """Write a resolved config (no comments) that load_yaml() reads back unchanged."""
    Path(path).write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=None, width=100))


def repo_path(relative):
    """A path from a YAML config, which is relative to the repository root."""
    path = Path(relative)
    return path if path.is_absolute() else ROOT / path


def load_optimization(path=None):
    return load_yaml(path or OPTIMIZATION_YAML)


CONTACT_SCALE_KEYS = ("slip", "complementarity", "capture_complementarity", "friction")


def contact_scales(config):
    """Explicit NLP row scales; resolved pre-scaling configs retain unit scales."""
    settings = config.get("solver", {}).get("contact_scaling", {})
    if not isinstance(settings, dict) or set(settings) - set(CONTACT_SCALE_KEYS):
        raise ValueError(f"solver.contact_scaling: expected a map of {CONTACT_SCALE_KEYS}")
    scales = {name: settings.get(name, 1.0) for name in CONTACT_SCALE_KEYS}
    for name, value in scales.items():
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"solver.contact_scaling.{name}: expected a finite positive number, got {value!r}")
    return scales


def contact_feasibility_ok(config, summary):
    """Require the contact report for scaled or velocity-based campaigns; preserve legacy gates."""
    scales = contact_scales(config)
    timed_slip = config.get("feet", {}).get("slip_reference_step_s") is not None
    if not timed_slip and all(scale == 1.0 for scale in scales.values()):
        return True
    report = summary.get("contact_feasibility")
    if not isinstance(report, dict) or report.get("valid") is not True:
        return False
    required = (["friction"] if scales["friction"] != 1.0 else []) + (["lift"] if timed_slip else [])
    return all(isinstance(report.get(name), dict) and report[name].get("valid") is True
               for name in required)


def clearance_settings(config):
    """Optional carry-only clearance and independent acceptance tolerance (metres).

    Old resolved configs have neither option and retain historical behavior.
    """
    settings = config.get("clearance", {})
    if not isinstance(settings, dict):
        raise ValueError("clearance must be a map")
    carry = settings.get("carry_min_distance_m")
    tolerance = settings.get("max_violation_m")
    if carry is not None:
        base, horizon = settings.get("min_distance_m"), settings.get("horizon_m")
        if (not all(type(v) in (int, float) and math.isfinite(v) for v in (base, carry, horizon))
                or not 0 <= base <= carry < horizon):
            raise ValueError("clearance: require 0 <= min_distance_m <= carry_min_distance_m < horizon_m")
    if tolerance is not None and (type(tolerance) not in (int, float)
                                  or not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError("clearance.max_violation_m must be a finite nonnegative number or null")
    return carry, tolerance


def clearance_feasibility_ok(config, summary):
    """New campaigns require the full-precision clearance report, not rounded violations."""
    _, tolerance = clearance_settings(config)
    if tolerance is None:
        return True
    report = summary.get("clearance_feasibility")
    excess = report.get("max_excess_m") if isinstance(report, dict) else None
    return (type(excess) in (int, float) and math.isfinite(excess)
            and 0 <= excess <= tolerance)


def terminal_tilt_feasibility_ok(config, summary):
    """Check terminal body-up bounds at the solver's tolerance, not the loose generic gate.

    The stored end angles are full precision. Older configs with neither bound are unchanged.
    """
    finish = config.get("finish", {})
    tolerance = config.get("solver", {}).get("ipopt", {}).get("constr_viol_tol", 1e-4)
    end = summary.get("end", {})
    for bound, measured in (("max_pelvis_tilt_deg", "pelvis_tilt_deg"),
                            ("max_trunk_tilt_deg", "trunk_tilt_deg")):
        limit = finish.get(bound)
        if limit is None:
            continue
        angle = end.get(measured) if isinstance(end, dict) else None
        if not (type(angle) in (int, float) and math.isfinite(angle) and 0 <= angle <= 180
                and type(limit) in (int, float) and math.isfinite(limit) and 0 < limit < 90
                and type(tolerance) in (int, float) and math.isfinite(tolerance) and tolerance >= 0
                and math.cos(math.radians(angle)) >= math.cos(math.radians(limit)) - tolerance):
            return False
    return True


def target_final_rate_scale(config):
    """E2's final smoothness multiplier; absent in historical configs means pure effort."""
    scale = config.get("objective", {}).get("target_final_rate_scale", 0.0)
    if type(scale) not in (int, float) or not math.isfinite(scale) or not 0 <= scale <= 1:
        raise ValueError("objective.target_final_rate_scale must be a finite number in [0, 1]")
    return float(scale)


def candidate_settings(config):
    """Portfolio size and dimensionless minimum motion separation; old configs replay one plan."""
    selection = config.get("selection", {})
    count = selection.get("candidate_count", 1)
    separation = selection.get("candidate_min_separation", 0.25)
    if type(count) is not int or not 1 <= count <= 20:
        raise ValueError("selection.candidate_count must be an integer in [1, 20]")
    if (type(separation) not in (int, float) or not math.isfinite(separation)
            or separation <= 0):
        raise ValueError("selection.candidate_min_separation must be finite and positive")
    return count, float(separation)
