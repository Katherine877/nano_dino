from __future__ import annotations

from pathlib import Path
from typing import Any
import os
import re

import yaml

_ENV_PATTERN = re.compile(r"\$\{env:([^,}]+),?([^}]*)\}")


def _expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, str):
        def repl(match: re.Match[str]) -> str:
            key = match.group(1)
            default = match.group(2)
            return os.environ.get(key, default)
        return _ENV_PATTERN.sub(repl, value)
    return value


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return _expand_env(data)


def load_experiment_config(exp_path: str | Path) -> dict[str, Any]:
    exp = load_yaml(exp_path)
    includes = exp.get("includes", {})
    merged = {"experiment": exp.get("experiment", {}), "paths": exp.get("paths", {}), "runtime": exp.get("runtime", {})}
    for key, rel in includes.items():
        merged[key] = load_yaml(rel)
    return merged
