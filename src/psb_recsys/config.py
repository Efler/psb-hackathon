from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, MutableMapping

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML config with optional inheritance via `base_config` key."""

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fp:
        current = yaml.safe_load(fp) or {}

    base_path = current.pop("base_config", None)
    if base_path:
        base_config = load_config(Path(base_path))
        merged = _merge_dicts(base_config, current)
    else:
        merged = current

    return _format_placeholders(merged)


def _merge_dicts(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = dict(base)
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), Mapping):
            result[key] = _merge_dicts(base[key], value)  # type: ignore[index]
        else:
            result[key] = value
    return result


def _format_placeholders(config: MutableMapping[str, Any]) -> dict[str, Any]:
    """Format strings such as '{raw_root}/retail/events' using the current config context."""

    context = {}
    data_section = config.get("data", {})
    if isinstance(data_section, Mapping):
        context.update(data_section)
    context.setdefault("raw_root", data_section.get("raw_root") if isinstance(data_section, Mapping) else None)

    def _format_value(value: Any) -> Any:
        if isinstance(value, str):
            try:
                return value.format(**{k: v for k, v in context.items() if isinstance(v, str)})
            except KeyError:
                return value
        if isinstance(value, Mapping):
            return {k: _format_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_format_value(v) for v in value]
        return value

    return _format_value(config)

