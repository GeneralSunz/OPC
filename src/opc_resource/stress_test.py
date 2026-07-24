"""Key enterprise stress testing with scenario analysis."""

from copy import deepcopy
from typing import Any

import numpy as np

from .monte_carlo import run_monte_carlo


def run_key_enterprise_stress_test(
    config: dict[str, Any],
    base_result: dict | None = None,
    n_simulations: int = 2000,
    seed: int = 2026,
) -> dict:
    """Run stress test scenarios and return comparison data.

    Includes:
    1. No key enterprise (baseline)
    2. Normal stress (year 5, ~120 people AI firm)
    3. Extreme stress (year 5, ~200 people AI firm)
    4. Early entry (year 3, ~150 people AI firm)
    5. Optimistic scenario
    6. Pessimistic scenario
    """
    scenarios = {
        "no_key": {
            "desc": "无关键企业",
            "key_enterprises": [],
        },
        "normal_stress": {
            "desc": "一般压力(第5年~120人AI企业)",
            "key_enterprises": [
                {
                    "name": "关键企业-一般压力",
                    "enter_year": 5,
                    "probability": 0.50,
                    "sector": "AI",
                    "employee_triangular": [80, 120, 200],
                }
            ],
        },
        "extreme_stress": {
            "desc": "极端压力(第5年~200人AI企业)",
            "key_enterprises": [
                {
                    "name": "关键企业-极端压力",
                    "enter_year": 5,
                    "probability": 0.70,
                    "sector": "AI",
                    "employee_triangular": [150, 200, 300],
                }
            ],
        },
        "early_entry": {
            "desc": "提前入驻(第3年~150人AI企业)",
            "key_enterprises": [
                {
                    "name": "关键企业-提前入驻",
                    "enter_year": 3,
                    "probability": 0.60,
                    "sector": "AI",
                    "employee_triangular": [100, 150, 250],
                }
            ],
        },
    }

    # Try loading optimistic/pessimistic scenario configs
    from pathlib import Path
    config_dir = str(Path(__file__).resolve().parent.parent.parent / "config")

    for scenario_name, file_name in [("optimistic", "optimistic.yaml"), ("pessimistic", "pessimistic.yaml")]:
        import os
        fpath = os.path.join(config_dir, file_name)
        if os.path.exists(fpath):
            from .config import load_config
            try:
                scenarios[scenario_name] = {
                    "desc": f"{scenario_name}情景",
                    "config_override": fpath,
                }
            except Exception:
                pass

    results = {}
    n_years = config["project"]["years"]

    for key, scfg in scenarios.items():
        cfg = deepcopy(config)
        if "key_enterprises" in scfg:
            cfg["key_enterprises"] = scfg["key_enterprises"]
        elif "config_override" in scfg:
            try:
                from .config import load_config
                cfg = load_config(scfg["config_override"])
            except Exception:
                continue

        result = run_monte_carlo(
            cfg, scenario=scfg["desc"],
            n_simulations=n_simulations,
            seed=seed,
        )
        results[key] = result

    # Compute deltas relative to no_key baseline
    base_quant = results.get("no_key", {}).quantiles if "no_key" in results else {}
    comparison = {}
    for key in ["normal_stress", "extreme_stress", "early_entry"]:
        if key not in results:
            continue
        r = results[key]
        deltas = {}
        for metric in ["employees", "desk_demand", "hardware_hours", "compute_gpu_hours"]:
            if metric not in r.quantiles or metric not in base_quant:
                continue
            deltas[metric] = {
                "P50": [
                    r.quantiles[metric]["P50"][i]
                    - base_quant[metric]["P50"][i]
                    for i in range(len(r.years))
                ],
                "P90": [
                    r.quantiles[metric]["P90"][i]
                    - base_quant[metric]["P90"][i]
                    for i in range(len(r.years))
                ],
            }
        comparison[key] = {
            "description": scenarios[key]["desc"],
            "deltas": deltas,
        }

    # Also compare optimistic/pessimistic vs baseline
    for key in ["optimistic", "pessimistic"]:
        if key not in results:
            continue
        r = results[key]
        deltas = {}
        for metric in ["employees", "desk_demand", "hardware_hours", "compute_gpu_hours"]:
            if metric not in r.quantiles or metric not in base_quant:
                continue
            deltas[metric] = {
                "P50": [
                    r.quantiles[metric]["P50"][i]
                    - base_quant[metric]["P50"][i]
                    for i in range(len(r.years))
                ],
                "P90": [
                    r.quantiles[metric]["P90"][i]
                    - base_quant[metric]["P90"][i]
                    for i in range(len(r.years))
                ],
            }
        comparison[key] = {
            "description": scenarios[key]["desc"],
            "deltas": deltas,
        }

    return {
        "config": {
            "n_simulations": n_simulations,
            "seed": seed,
        },
        "scenarios": {
            k: {"description": v["desc"]} for k, v in scenarios.items()
        },
        "comparison": comparison,
    }
