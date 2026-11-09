"""
throw_config.py
---------------
The YAML config files of the throw optimization and of its physics playback (configs/throw/).

A config file may begin with `extends: <file>` (a path relative to itself). It then states only
what differs from that file: every key it states must already exist there (a misspelt key is
an error, not a silently ignored setting), a nested map is merged key by key, and a list
(keyframes, starts, rounds, ...) replaces the whole list. The maps in OPEN_MAPS (IPOPT's own
options) may also gain new keys.

Numbers are read as YAML 1.2 numbers, so 1e-3 is a float (PyYAML alone would read it as text).
Paths inside a config (the scene, keyframe files, the output folder) are relative to the
repository root.
"""

import copy
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "throw"
OPTIMIZATION = CONFIG_DIR / "optimization.yaml"
PLAYBACK = CONFIG_DIR / "playback.yaml"
OPEN_MAPS = {("solver", "ipopt"), ("solver", "warm_start")}


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads exponent-only numbers (1e-3, 3e5) as floats."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?[0-9][0-9_]*(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789"))


def merge(base, override, where=()):
    """base with override's values; override may only use keys base has (see OPEN_MAPS)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        path = where + (key,)
        if key not in out and where not in OPEN_MAPS:
            raise KeyError(f"unknown setting {'.'.join(map(str, path))} (it is not in the file this one extends)")
        if isinstance(out.get(key), dict) and isinstance(value, dict):
            out[key] = merge(out[key], value, path)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load(path):
    """The config at path as a plain dict, with its `extends` chain resolved."""
    path = Path(path).resolve()
    data = yaml.load(path.read_text(), Loader=_Loader) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a config file must be a map of settings")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    try:
        return merge(load(path.parent / parent), data)
    except KeyError as err:
        raise KeyError(f"{path}: {err.args[0]}") from None


def dump(config, path):
    """Write a resolved config (no comments) that load() reads back unchanged."""
    Path(path).write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=None, width=100))


def repo_path(relative):
    """A path from a config, which is relative to the repository root."""
    path = Path(relative)
    return path if path.is_absolute() else ROOT / path


def load_optimization(path=None):
    return load(path or OPTIMIZATION)


def load_playback(path=None):
    return load(path or PLAYBACK)
