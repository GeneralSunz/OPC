"""Key enterprise stress testing with path-by-path paired delta analysis.

Three scenarios:
  1. Y5 120p AI — Year 5, 120-person AI firm (indivisible)
  2. Y5 200p AI — Year 5, 200-person AI firm (indivisible)
  3. Y3 150p AI — Year 3, 150-person AI firm (indivisible)

Each scenario uses the same random seeds as baseline for paired comparison.
delta = stress_path - baseline_path (per simulation), then P50/P90 of deltas.

Three-level impact decomposition:
  gross_impact: Δ in total employees (before capacity)
  crowding_out: employees displaced by the key firm
  net_impact: net Δ after crowding-out and secondary growth effects
"""

from copy import deepcopy
from typing import Any

import numpy as np

from .enterprise_simulator import (
    simulate_one_path,
    simulate_one_path_unconstrained,
)
from .random_utils import seeded_generator


# ── Scenario definitions ──
STRESS_SCENARIOS = {
    "y5_120p": {
        "desc": "Y5-120人AI企业",
        "key_enterprises": [
            {
                "name": "AI压力企业-120人",
                "enter_year": 5,
                "probability": 1.0,  # Guaranteed entry
                "sector": "AI",
                "employee_triangular": [120, 120, 120],  # Fixed = indivisible
            }
        ],
    },
    "y5_200p": {
        "desc": "Y5-200人AI企业",
        "key_enterprises": [
            {
                "name": "AI压力企业-200人",
                "enter_year": 5,
                "probability": 1.0,  # Guaranteed entry
                "sector": "AI",
                "employee_triangular": [200, 200, 200],  # Fixed = indivisible
            }
        ],
    },
    "y3_150p": {
        "desc": "Y3-150人AI企业",
        "key_enterprises": [
            {
                "name": "AI压力企业-150人",
                "enter_year": 3,
                "probability": 1.0,  # Guaranteed entry
                "sector": "AI",
                "employee_triangular": [150, 150, 150],  # Fixed = indivisible
            }
        ],
    },
}


def run_single_path_pair(
    config: dict,
    scenario_key: str,
    seed: int,
    active_capacity: dict | None = None,
) -> dict:
    """Run one paired simulation (baseline + stress) for a single seed.

    Returns per-year path data for both baseline and stress, plus deltas.
    """
    rng_base = seeded_generator(seed)
    rng_stress = seeded_generator(seed)

    # Baseline: no key enterprises
    cfg_base = deepcopy(config)
    cfg_base["key_enterprises"] = []

    # Stress: with specific key enterprise
    cfg_stress = deepcopy(config)
    scfg = STRESS_SCENARIOS[scenario_key]
    cfg_stress["key_enterprises"] = scfg["key_enterprises"]

    n_years = config["project"]["years"]

    # Run both paths
    sum_base, dem_base = simulate_one_path(cfg_base, "baseline", rng_base, active_capacity)
    sum_stress, dem_stress = simulate_one_path(cfg_stress, "stress", rng_stress, active_capacity)

    # Extract per-year data
    result = {"years": list(range(1, n_years + 1))}
    for prefix, summaries, demands in [
        ("base", sum_base, dem_base),
        ("stress", sum_stress, dem_stress),
    ]:
        for yr_idx in range(n_years):
            s = summaries[yr_idx]
            d = demands[yr_idx]
            result[f"{prefix}_employees_{yr_idx}"] = d.employee_count
            result[f"{prefix}_desk_demand_{yr_idx}"] = d.desk_demand
            result[f"{prefix}_enterprises_{yr_idx}"] = s.enterprise_count
            result[f"{prefix}_rejected_{yr_idx}"] = s.rejected_enterprises
            result[f"{prefix}_overflow_{yr_idx}"] = s.overflow_employees

    return result


def run_key_enterprise_stress_test(
    config: dict[str, Any],
    base_result: dict | None = None,
    n_simulations: int = 2000,
    seed: int = 2026,
) -> dict:
    """Run stress test scenarios with path-by-path paired deltas.

    For each scenario and each simulation:
      1. Run baseline (no key enterprises) with seed S
      2. Run stress (with key enterprise) with same seed S
      3. Compute per-path delta = stress - baseline
    Then compute P50/P90 of deltas across all simulations.

    Three-level decomposition:
      gross_impact: Δ in total employees
      crowding_out: Δ in rejected enterprises × avg employees per firm
      net_impact: gross_impact - crowding_out + secondary_growth
    """
    n_years = config["project"]["years"]
    years = list(range(1, n_years + 1))

    # Get active capacity if available
    from .capacity import get_active_capacity
    op_mode = config.get("space", {}).get("operation_mode", "physical")
    active_cap = get_active_capacity(config, op_mode)

    results = {}
    base_quant = {}

    for key in STRESS_SCENARIOS:
        scfg = STRESS_SCENARIOS[key]
        print(f"  Stress test: {scfg['desc']} ({n_simulations} sims)...")

        # Pre-allocate arrays for path-by-path deltas
        # Structure: [simulation][year]
        gross_impact = np.zeros((n_simulations, n_years))
        crowding_out = np.zeros((n_simulations, n_years))
        net_impact = np.zeros((n_simulations, n_years))
        emp_stress = np.zeros((n_simulations, n_years))
        emp_base = np.zeros((n_simulations, n_years))
        rejected_stress = np.zeros((n_simulations, n_years), dtype=int)
        rejected_base = np.zeros((n_simulations, n_years), dtype=int)
        desk_stress = np.zeros((n_simulations, n_years))
        desk_base = np.zeros((n_simulations, n_years))
        overflow_stress = np.zeros((n_simulations, n_years))
        overflow_base = np.zeros((n_simulations, n_years))

        for sim_idx in range(n_simulations):
            sim_seed = seed + sim_idx
            rng_base = seeded_generator(sim_seed)
            rng_stress = seeded_generator(sim_seed)

            cfg_base = deepcopy(config)
            cfg_base["key_enterprises"] = []
            cfg_stress = deepcopy(config)
            cfg_stress["key_enterprises"] = scfg["key_enterprises"]

            sum_base, dem_base = simulate_one_path(cfg_base, "baseline", rng_base, active_cap)
            sum_stress, dem_stress = simulate_one_path(cfg_stress, "stress", rng_stress, active_cap)

            for yr_idx in range(n_years):
                e_b = dem_base[yr_idx].employee_count
                e_s = dem_stress[yr_idx].employee_count
                r_b = sum_base[yr_idx].rejected_enterprises
                r_s = sum_stress[yr_idx].rejected_enterprises
                d_b = dem_base[yr_idx].desk_demand
                d_s = dem_stress[yr_idx].desk_demand
                o_b = sum_base[yr_idx].overflow_employees
                o_s = sum_stress[yr_idx].overflow_employees

                emp_base[sim_idx, yr_idx] = e_b
                emp_stress[sim_idx, yr_idx] = e_s
                rejected_base[sim_idx, yr_idx] = r_b
                rejected_stress[sim_idx, yr_idx] = r_s
                desk_base[sim_idx, yr_idx] = d_b
                desk_stress[sim_idx, yr_idx] = d_s
                overflow_base[sim_idx, yr_idx] = o_b
                overflow_stress[sim_idx, yr_idx] = o_s

                # Gross impact = Δ total employees
                gross_impact[sim_idx, yr_idx] = e_s - e_b

                # Crowding out = Δ rejected × avg_employees_per_firm
                # Average employee count per rejected firm ≈ total_emp / total_firms
                avg_emp = (e_b / max(sum_base[yr_idx].enterprise_count, 1))
                crowding_out[sim_idx, yr_idx] = (r_s - r_b) * avg_emp

                # Net impact = gross - crowding_out + secondary_growth
                # secondary_growth captures indirect effects (remaining firms grow more)
                net_impact[sim_idx, yr_idx] = e_s - e_b - crowding_out[sim_idx, yr_idx]

        # Compute quantiles of deltas (P50 and P90)
        def _delta_q(data: np.ndarray, q: float) -> list[float]:
            return np.quantile(data, q, axis=0).tolist()

        def _abs_q(data: np.ndarray, q: float) -> list[float]:
            return np.quantile(data, q, axis=0).tolist()

        results[key] = {
            "description": scfg["desc"],
            "years": years,
            "n_simulations": n_simulations,
            "gross_impact": {
                "P50": _delta_q(gross_impact, 0.50),
                "P90": _delta_q(gross_impact, 0.90),
            },
            "crowding_out": {
                "P50": _delta_q(crowding_out, 0.50),
                "P90": _delta_q(crowding_out, 0.90),
            },
            "net_impact": {
                "P50": _delta_q(net_impact, 0.50),
                "P90": _delta_q(net_impact, 0.90),
            },
            "employees_stress": {
                "P50": _abs_q(emp_stress, 0.50),
                "P90": _abs_q(emp_stress, 0.90),
            },
            "employees_baseline": {
                "P50": _abs_q(emp_base, 0.50),
                "P90": _abs_q(emp_base, 0.90),
            },
            "desk_demand_stress": {
                "P50": _abs_q(desk_stress, 0.50),
                "P90": _abs_q(desk_stress, 0.90),
            },
            "desk_demand_baseline": {
                "P50": _abs_q(desk_base, 0.50),
                "P90": _abs_q(desk_base, 0.90),
            },
            "rejected_stress": {
                "P50": _abs_q(rejected_stress.astype(float), 0.50),
                "P90": _abs_q(rejected_stress.astype(float), 0.90),
            },
            "rejected_baseline": {
                "P50": _abs_q(rejected_base.astype(float), 0.50),
                "P90": _abs_q(rejected_base.astype(float), 0.90),
            },
            "overflow_stress": {
                "P50": _abs_q(overflow_stress, 0.50),
                "P90": _abs_q(overflow_stress, 0.90),
            },
            "overflow_baseline": {
                "P50": _abs_q(overflow_base, 0.50),
                "P90": _abs_q(overflow_base, 0.90),
            },
        }

    return {
        "config": {
            "n_simulations": n_simulations,
            "seed": seed,
        },
        "scenarios": {k: {"description": v["desc"]} for k, v in STRESS_SCENARIOS.items()},
        "results": results,
    }
