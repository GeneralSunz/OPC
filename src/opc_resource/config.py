"""Configuration loading and validation from YAML files."""

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str) -> dict[str, Any]:
    """Load YAML config, resolving _extends references."""
    path = os.path.abspath(path)
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Resolve _extends chain
    if "_extends" in config:
        base_path = os.path.join(os.path.dirname(path), config["_extends"])
        base = load_config(base_path)
        _deep_merge(base, config)
        config = base

    return config


def _deep_merge(base: dict, override: dict) -> None:
    """Recursively merge override into base (in-place)."""
    for key, value in override.items():
        if key == "_extends":
            continue
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def validate_config(config: dict[str, Any]) -> list[str]:
    """Validate config and return a list of error messages (empty if valid)."""
    errors: list[str] = []

    # ── required top-level keys ──
    required_keys = ["project", "space", "enterprise_states", "sectors",
                     "transition_matrix_baseline", "states_order",
                     "recruitment", "resources", "budget", "optimization",
                     "soft_cost"]
    for key in required_keys:
        if key not in config:
            errors.append(f"Missing required config key: {key}")

    if errors:
        return errors

    # ── transition matrix validation ──
    states = config["states_order"]
    expected_len = len(states)
    for s_key, row in config["transition_matrix_baseline"].items():
        if len(row) != expected_len:
            errors.append(
                f"Transition row {s_key} has {len(row)} elements, "
                f"expected {expected_len}"
            )
            continue
        total = sum(row)
        if abs(total - 1.0) > 1e-8:
            errors.append(f"Transition row {s_key} sums to {total}, expected 1.0")

    # ── sector shares sum to 1 ──
    total_share = sum(s["share"] for s in config["sectors"].values())
    if abs(total_share - 1.0) > 1e-6:
        errors.append(f"Sector shares sum to {total_share}, expected 1.0")

    # ── budget positive ──
    if config["budget"].get("equipment_cap_wan", 0) <= 0:
        errors.append("equipment_cap_wan must be positive")

    # ── prices positive ──
    res = config["resources"]
    if res["hardware"]["price_wan_per_set"] <= 0:
        errors.append("hardware price must be positive")
    if res["compute"]["price_wan_per_node"] <= 0:
        errors.append("compute node price must be positive")

    # ── state min/max consistency ──
    for s_key, s_cfg in config["enterprise_states"].items():
        if s_cfg["min_employees"] >= s_cfg["max_employees"]:
            errors.append(f"{s_key}: min_employees >= max_employees")

    # ── soft_cost ──
    if config["soft_cost"].get("annual_cost_per_person_wan", 0) < 0:
        errors.append("annual_cost_per_person_wan must be non-negative")

    # ── recruitment annual_targets length ──
    n_years = config["project"]["years"]
    targets = config["recruitment"]["annual_targets"]
    if len(targets) != n_years:
        errors.append(
            f"recruitment.annual_targets has {len(targets)} entries, "
            f"expected {n_years}"
        )

    return errors


def get_default_config_path() -> str:
    """Return path to the default base.yaml shipped with the package."""
    return str(
        Path(__file__).resolve().parent.parent.parent / "config" / "base.yaml"
    )
