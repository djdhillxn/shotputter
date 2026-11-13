"""
configuration.py
----------------
Every config file of the project.

JSON experiment and pose files (configs/base.json, configs/experiments/): loading, inheritance,
validation and reproducible snapshots. Paths in extends/controller/optimizer are relative to the
file declaring them. Objects merge recursively; lists and individual values replace their parents.

YAML files of the trajectory optimization and its physics playback (configs/throw/): a file may
begin with `extends: <file>` (a path relative to itself). It then states only what differs from
that file: every key it states must already exist there (a misspelt key is an error, not a
silently ignored setting), a nested map is merged key by key, and a list (keyframes, starts,
rounds, ...) replaces the whole list. The maps in OPEN_MAPS (IPOPT's own options) may also gain
new keys. Numbers are read as YAML 1.2 numbers, so 1e-3 is a float (PyYAML alone would read it as
text). Paths inside a YAML config (the scene, keyframe files, the output folder) are relative to
the repository root.
"""

from copy import deepcopy
import json
import math
from pathlib import Path
import re

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
OPTIMIZATION_YAML = CONFIG_DIR / "throw" / "optimization.yaml"
PLAYBACK_YAML = CONFIG_DIR / "throw" / "playback.yaml"
MODES = ("balance", "pelvis_supported", "arm_only", "full_body", "glide", "optimized_glide")
POSTURES = ("initial", "power", "release", "recovery")
FOOT_ORIGIN_HEIGHT_M = 0.045   # ankle-roll body origin above the flat sole (both feet, from the mesh)


# ------------------------------------------------------------------ JSON experiment and pose files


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
    """World heading (rad) of the start pose: the planted foot's, or the pelvis's when
    no foot is planted (old pelvis placement). Used to aim cameras and, for configs
    without waypoints, the balance controller's forward direction."""
    pose = settings["start_pose"]
    if pose["planted_foot"] == "none":
        return math.radians(pose["pelvis_placement"]["heading_deg"])
    return math.radians(pose["planted_foot_heading_deg"])


def _read_inherited(path, stack=()):
    path = Path(path).resolve()
    if path in stack:
        raise ValueError("Config inheritance cycle: " + " → ".join(str(p) for p in (*stack, path)))
    data = _read_json(path)
    parent = data.pop("extends", None)
    if parent is not None and not isinstance(parent, str):
        raise ValueError(f"extends in {path} must be a relative or absolute file path")
    # Resolve profiles here, before inheritance, so relative paths retain their
    # original meaning even when a child lives in another directory.
    for section in ("controller", "optimizer"):
        if isinstance(data.get(section), str):
            data[section] = _read_json(path.parent / data[section])
    if parent is not None:
        data = merge_config(_read_inherited(path.parent / parent, (*stack, path)), data)
    return data


def config_path(name_or_path):
    candidate = Path(name_or_path)
    if candidate.suffix or candidate.exists():
        return candidate.resolve()
    exp_file = CONFIG_DIR / "experiments" / f"{name_or_path}.json"
    if exp_file.exists():
        return exp_file.resolve()
    if name_or_path not in MODES:
        raise ValueError(f"Unknown experiment preset: {name_or_path}")
    return exp_file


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
    parameters = config["parameters"]
    _known_keys(parameters, defaults["parameters"], "parameters")
    if parameters["mode"] not in MODES:
        raise ValueError(f"parameters.mode must be one of {', '.join(MODES)}")
    for key, value in parameters.items():
        if key != "mode":
            _number(value, f"parameters.{key}")
    for key in ("glide_duration_s", "push_duration_s", "recovery_duration_s"):
        if parameters[key] <= 0:
            raise ValueError(f"parameters.{key} must be positive")
    if parameters["settle_duration_s"] < 0 or not 0 <= parameters["release_fraction"] <= 1:
        raise ValueError("settle_duration_s must be nonnegative and release_fraction must be in [0, 1]")
    for section in ("controller", "run", "start_pose", "balance_solve"):
        _validate_tree(config[section], defaults[section], section)
    solve = config["balance_solve"]
    if not 0 <= solve["left_foot_weight"] <= 1:
        raise ValueError("balance_solve.left_foot_weight must be in [0, 1] (fraction of weight on the left foot)")
    if solve["foot_spacing_scale"] <= 0 or solve["leg_joint_margin_rad"] < 0:
        raise ValueError("balance_solve.foot_spacing_scale must be positive and leg_joint_margin_rad nonnegative")
    pose = config["start_pose"]
    if pose["planted_foot"] not in ("right", "left", "none"):
        raise ValueError("start_pose.planted_foot must be right, left, or none")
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
        if pose["planted_foot"] == "none" or not solve["on"]:
            raise ValueError("start_pose.other_foot_xy_m places the other foot through the balance solve: it needs "
                             "a planted_foot and balance_solve.on true")
    if solve["pelvis_heading_deg"] is not None:
        _number(solve["pelvis_heading_deg"], "balance_solve.pelvis_heading_deg")
    tilt = solve["max_trunk_tilt_deg"]
    if tilt is not None:
        _number(tilt, "balance_solve.max_trunk_tilt_deg")
        if not 0 < tilt < 90:
            raise ValueError("balance_solve.max_trunk_tilt_deg must be between 0 and 90 (degrees from upright) or null")
    if pose["pelvis_placement"]["lower_onto"] not in ("auto", "left", "right", "lowest", "none"):
        raise ValueError("start_pose.pelvis_placement.lower_onto must be auto, left, right, lowest, or none")
    run = config["run"]
    if run.get("release_time_s") is not None:
        _number(run["release_time_s"], "run.release_time_s")
        if run["release_time_s"] < 0:
            raise ValueError("run.release_time_s must be nonnegative or null")
    for key in ("duration_s", "rollout_duration_s", "comparison_duration_s", "speed"):
        if run[key] <= 0:
            raise ValueError(f"run.{key} must be positive")
    if not 0 <= run["start_time_s"] <= run["duration_s"]:
        raise ValueError("run.start_time_s must be between zero and run.duration_s")
    _known_keys(config["postures"], POSTURES, "postures")
    for phase, pose in config["postures"].items():
        if not isinstance(pose, dict):
            raise ValueError(f"postures.{phase} must map joint names to angles in radians")
        for joint, angle in pose.items():
            _number(angle, f"postures.{phase}.{joint}")
    waypoints = config.get("waypoints", [])
    if not isinstance(waypoints, list):
        raise ValueError("waypoints must be a list")
    for i, wp in enumerate(waypoints):
        if not isinstance(wp, dict):
            raise ValueError(f"waypoint[{i}] must be an object")
        _known_keys(wp, ("name", "time_s", "duration_s", "hold_duration_s", "transition_duration_s",
                         "posture", "velocity", "acceleration", "support_ratio", "feet_planted", "feet",
                         "solved"), f"waypoint[{i}]")
        if "feet_planted" in wp and not isinstance(wp["feet_planted"], bool):
            raise ValueError(f"waypoint[{i}].feet_planted must be true or false")
        feet = wp.get("feet", {})
        _known_keys(feet, ("left", "right"), f"waypoint[{i}].feet")
        for side, change in feet.items():
            _known_keys(change, ("turn_deg", "heel_deg", "toe_deg"), f"waypoint[{i}].feet.{side}")
            for key, value in change.items():
                _number(value, f"waypoint[{i}].feet.{side}.{key}")
            for key in ("heel_deg", "toe_deg"):
                if not 0 <= change.get(key, 0) <= 30:
                    raise ValueError(f"waypoint[{i}].feet.{side}.{key} must be in [0, 30]")
            if change.get("heel_deg", 0) and change.get("toe_deg", 0):
                raise ValueError(f"waypoint[{i}].feet.{side}: lift the heel or the toe, not both")
        if "support_ratio" in wp and wp["support_ratio"] is not None and wp["support_ratio"] != "auto":
            _number(wp["support_ratio"], f"waypoint[{i}].support_ratio")
        for section in ("posture", "velocity", "acceleration"):
            if section in wp:
                if not isinstance(wp[section], dict):
                    raise ValueError(f"waypoint[{i}].{section} must map joint names to values")
                for joint, val in wp[section].items():
                    _number(val, f"waypoint[{i}].{section}.{joint}")
    _validate_optimizer(config["optimizer"], defaults["optimizer"], parameters)
    return config


def _validate_optimizer(search, template, parameters):
    _known_keys(search, template, "optimizer")
    for key in ("cli_max_evals", "api_max_evals"):
        if type(search[key]) is not int or search[key] < 1:
            raise ValueError(f"optimizer.{key} must be a positive integer")
    for key in ("evaluation_duration_s", "verification_duration_s"):
        _number(search[key], f"optimizer.{key}")
        if search[key] <= 0:
            raise ValueError(f"optimizer.{key} must be positive")
    specs = search["parameters"]
    if not isinstance(specs, list) or not specs:
        raise ValueError("optimizer.parameters must be a nonempty list")
    names = []
    for item in specs:
        _known_keys(item, ("name", "bounds", "step"), "optimizer parameter")
        if set(item) != {"name", "bounds", "step"}:
            raise ValueError("Each optimizer parameter needs name, bounds, and step")
        name = item["name"]
        if not isinstance(name, str) or name not in parameters or name == "mode" or name in names:
            raise ValueError(f"Unknown or repeated optimizer parameter: {name}")
        names.append(name)
        bounds = item["bounds"]
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError(f"optimizer bounds for {name} need [lower, upper]")
        for bound in bounds:
            _number(bound, f"optimizer bounds for {name}")
        _number(item["step"], f"optimizer step for {name}")
        if bounds[0] >= bounds[1] or item["step"] <= 0:
            raise ValueError(f"Invalid optimizer bounds or step for {name}")
    if not isinstance(search["candidates"], list):
        raise ValueError("optimizer.candidates must be a list")
    for candidate in search["candidates"]:
        _known_keys(candidate, names, "optimizer candidate")
        if set(candidate) != set(names):
            raise ValueError("Each optimizer candidate must give every searched parameter")
        for name, value in candidate.items():
            _number(value, f"optimizer candidate.{name}")
    order = search["refinement_order"]
    if (not isinstance(order, list) or any(not isinstance(name, str) or name not in names for name in order)
            or len(set(order)) != len(order)):
        raise ValueError("optimizer.refinement_order must list distinct searched parameter names")
    _validate_tree(search["objective"], template["objective"], "optimizer.objective")


def load_config(name_or_path):
    """Load a built-in mode name or an arbitrary JSON experiment file."""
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
    in loading this experiment (including base.json, extends chains, and profiles).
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
        for section in ("controller", "optimizer"):
            ref = data.get(section)
            if isinstance(ref, str):
                sub_path = (resolved.parent / ref).resolve()
                if sub_path.exists():
                    dependencies.add(sub_path)

    _collect(name_or_path)
    if base_file.exists():
        _collect(base_file)
    return dependencies


def apply_cli_overrides(params, overrides):
    """Apply command-line overrides to a ThrowTrajectoryParams instance."""
    if not overrides:
        return params
    for item in overrides.get("set", []):
        if isinstance(item, (tuple, list)):
            key, val = item
        else:
            key, val = item.split("=", 1)
        if key in ("mode", "settings") or key not in vars(params):
            raise ValueError(f"Unknown numeric parameter: {key}")
        setattr(params, key, float(val))
    run = params.settings["run"]
    if overrides.get("duration_s") is not None:
        run["duration_s"] = overrides["duration_s"]
    if overrides.get("speed") is not None:
        run["speed"] = overrides["speed"]
    if overrides.get("start_time_s") is not None:
        run["start_time_s"] = overrides["start_time_s"]
    if overrides.get("paused") is not None:
        run["paused"] = overrides["paused"]
    if overrides.get("hold"):
        run["hold_pose"] = True
    if overrides.get("preview"):
        run["preview"] = True
    if run.get("preview"):
        run.update(hold_pose=True, paused=True, start_time_s=0.0)
    if overrides.get("max_evals") is not None:
        params.settings["optimizer"]["cli_max_evals"] = overrides["max_evals"]
    return params



# ------------------------------------------- YAML files of the trajectory optimization and playback
OPEN_MAPS = {("solver", "ipopt"), ("solver", "warm_start")}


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


def load_playback(path=None):
    return load_yaml(path or PLAYBACK_YAML)
