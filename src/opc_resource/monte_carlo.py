"""Monte Carlo simulation engine: run N simulations and compute quantiles.

Runs BOTH unconstrained (natural demand, no admission control) and constrained
(admission control) simulations with the same random seeds for comparability.
"""

import json
import time
from typing import Any, Optional

import numpy as np

from .capacity import get_active_capacity
from .enterprise_simulator import (
    simulate_one_path,
    simulate_one_path_unconstrained,
)
from .progress import ProgressBar
from .random_utils import seeded_generator
from .schemas import SimulationResult


def _extract_arrays(
    summaries_list, demands_list, n_years, extra_fields=None
):
    """Extract yearly arrays from a list of summary/demand lists."""
    arrays = {
        "employees": [],
        "enterprise_count": [],
        "desk_demand": [],
        "hardware_hours": [],
        "compute_gpu_hours": [],
        "soft_cost_wan": [],
        "overflow_employees": [],
        "rejected_enterprises": [],
    }

    if extra_fields:
        for f in extra_fields:
            arrays[f] = []

    for summaries, demands in zip(summaries_list, demands_list):
        for i in range(n_years):
            arrays["employees"].append(demands[i].employee_count if i < len(demands) else 0)
            arrays["enterprise_count"].append(
                summaries[i].enterprise_count if i < len(summaries) else 0
            )
            arrays["desk_demand"].append(demands[i].desk_demand)
            arrays["hardware_hours"].append(demands[i].hardware_hours)
            arrays["compute_gpu_hours"].append(demands[i].compute_gpu_hours)
            arrays["soft_cost_wan"].append(demands[i].soft_cost_wan)
            arrays["overflow_employees"].append(
                summaries[i].overflow_employees if i < len(summaries) else 0
            )
            arrays["rejected_enterprises"].append(
                summaries[i].rejected_enterprises if i < len(summaries) else 0
            )
            if extra_fields:
                for f in extra_fields:
                    arrays[f].append(getattr(demands[i], f, 0))

    n_sim = len(summaries_list)
    for k in arrays:
        arrays[k] = np.array(arrays[k], dtype=float).reshape(n_sim, n_years)

    return arrays


def _compute_quantiles(data: np.ndarray, q_values: list[float],
                       is_discrete: bool = False) -> dict[str, list[float]]:
    """Compute quantiles, using method='higher' for discrete metrics."""
    method = "higher" if is_discrete else "linear"
    labels = {0.10: "P10", 0.50: "P50", 0.90: "P90", 0.95: "P95"}
    result = {}
    for q in q_values:
        label = labels[q]
        vals = np.quantile(data, q, axis=0, method=method)
        if is_discrete:
            vals = vals.astype(int)
        result[label] = vals.tolist()
    return result


def run_monte_carlo(
    config: dict[str, Any],
    scenario: str = "baseline",
    n_simulations: int = 5000,
    seed: int = 2026,
    pbar: Optional[ProgressBar] = None,
    run_unconstrained: bool = True,
    operation_mode: str | None = None,
) -> SimulationResult:
    """Run Monte Carlo simulation with both unconstrained and constrained paths.

    Unconstrained path: no admission control — all firms are admitted,
    producing the true natural demand forecast (N_free).

    Constrained path: uses admission_control only policy from config,
    restricting new firms when space capacity is reached.

    Population identity (N_service = N_onsite + N_overflow) is derived
    by applying the active_capacity_employees limit to the constrained path.

    Parameters
    ----------
    operation_mode : str or None
        "physical" or "robust" — determines active capacity limits.
        If None, uses config["space"]["operation_mode"].
    """
    n_years = config["project"]["years"]
    quantiles_of_interest = [0.10, 0.50, 0.90, 0.95]

    # Get active capacity limits for the chosen mode
    mode = operation_mode or config.get("space", {}).get("operation_mode", "physical")
    active_cap = get_active_capacity(config, mode)

    all_summaries_c = []
    all_demands_c = []
    all_summaries_u = []
    all_demands_u = []

    base_seed = seed
    base_desc = pbar.desc if pbar else ""
    last_report = time.monotonic()

    for sim_idx in range(n_simulations):
        # Same seed for both paths so initial cohorts are identical.
        # RNG states may diverge in later years as rejection changes firm counts,
        # but the unconstrained path always represents the counterfactual where
        # every firm is admitted.
        rng_u = seeded_generator(base_seed + sim_idx)
        rng_c = seeded_generator(base_seed + sim_idx)

        # ── Unconstrained path (natural demand, no admission control) ──
        summaries_u, demands_u = simulate_one_path_unconstrained(config, rng_u, active_capacity=active_cap)
        all_summaries_u.append(summaries_u)
        all_demands_u.append(demands_u)

        # ── Constrained path (admission control) ──
        summaries_c, demands_c = simulate_one_path(config, scenario, rng_c, active_capacity=active_cap)
        all_summaries_c.append(summaries_c)
        all_demands_c.append(demands_c)

        if pbar is not None:
            pbar.update()
            now = time.monotonic()
            if now - last_report > 2.0 and summaries_c:
                yr10_emp = demands_c[-1].employee_count if demands_c else 0
                pbar.set_description(
                    f"{base_desc} (yr10: {yr10_emp} emp)"
                )
                last_report = now

    # ── Extract arrays ──
    # Old identity fields (backward compat) + new N_*/W_* from unconstrained
    uc_fields = ["total_service_employees", "onsite_employees",
                 "overflow_employees_pop", "n_free", "w_free",
                 "n_potential_gap", "w_potential_gap"]
    arrays_u = _extract_arrays(
        all_summaries_u, all_demands_u, n_years,
        extra_fields=uc_fields if run_unconstrained else None
    )
    # New population/desk fields from constrained
    c_fields = ["n_service", "n_onsite", "n_overflow",
                "w_service", "w_onsite", "w_operating_gap"]
    arrays_c = _extract_arrays(all_summaries_c, all_demands_c, n_years,
                               extra_fields=c_fields)

    # ── Compute quantiles ──
    years = list(range(1, n_years + 1))
    quantiles: dict[str, dict[str, list[float]]] = {}

    # Discrete metrics
    discrete_metrics_c = [
        "employees", "enterprise_count", "desk_demand",
        "overflow_employees", "rejected_enterprises",
    ]
    continuous_metrics = [
        "hardware_hours", "compute_gpu_hours", "soft_cost_wan",
    ]

    for metric in discrete_metrics_c:
        if metric in arrays_c:
            quantiles[metric] = _compute_quantiles(
                arrays_c[metric], quantiles_of_interest, is_discrete=True
            )

    for metric in continuous_metrics:
        if metric in arrays_c:
            quantiles[metric] = _compute_quantiles(
                arrays_c[metric], quantiles_of_interest, is_discrete=False
            )

    # Population identity from unconstrained path (old fields for backward compat)
    if run_unconstrained:
        for metric in ["total_service_employees", "onsite_employees",
                       "overflow_employees_pop"]:
            if metric in arrays_u:
                quantiles[metric] = _compute_quantiles(
                    arrays_u[metric], quantiles_of_interest, is_discrete=True
                )

        # New population metrics from unconstrained
        for metric in ["n_free", "w_free", "n_potential_gap", "w_potential_gap"]:
            if metric in arrays_u:
                quantiles[metric] = _compute_quantiles(
                    arrays_u[metric], quantiles_of_interest, is_discrete=True
                )

        # Unconstrained metrics (true natural demand)
        for metric in ["employees", "enterprise_count", "desk_demand",
                       "hardware_hours", "compute_gpu_hours", "soft_cost_wan"]:
            if metric in arrays_u:
                key = f"unconstrained_{metric}"
                is_disc = metric in ("employees", "enterprise_count", "desk_demand")
                quantiles[key] = _compute_quantiles(
                    arrays_u[metric], quantiles_of_interest, is_discrete=is_disc
                )

    # New population metrics from constrained path
    for metric in ["n_service", "n_onsite", "n_overflow",
                   "w_service", "w_onsite", "w_operating_gap"]:
        if metric in arrays_c:
            quantiles[metric] = _compute_quantiles(
                arrays_c[metric], quantiles_of_interest, is_discrete=True
            )

    # ── State and sector count quantiles (discrete, from constrained) ──
    states = [s for s in config["states_order"] if s not in ("EXIT", "GRADUATE")]
    sectors = list(config["sectors"].keys())

    raw_enterprise_counts = np.array([
        [s.enterprise_count for s in sim_summaries]
        for sim_summaries in all_summaries_c
    ])
    raw_state_counts = np.zeros((n_simulations, n_years, len(states)), dtype=int)
    raw_sector_counts = np.zeros((n_simulations, n_years, len(sectors)), dtype=int)

    for prefix, keys, raw_arr in [
        ("state", states, raw_state_counts),
        ("sector", sectors, raw_sector_counts),
    ]:
        for sim_idx in range(n_simulations):
            for yr_idx in range(n_years):
                if prefix == "state":
                    counts = all_summaries_c[sim_idx][yr_idx].state_counts
                else:
                    counts = all_summaries_c[sim_idx][yr_idx].sector_counts
                for k_idx, k in enumerate(keys):
                    raw_arr[sim_idx, yr_idx, k_idx] = counts.get(k, 0)

    for prefix, keys, raw_arr in [
        ("state", states, raw_state_counts),
        ("sector", sectors, raw_sector_counts),
    ]:
        for k_idx, k in enumerate(keys):
            metric_name = f"{prefix}_{k}"
            quantiles[metric_name] = _compute_quantiles(
                raw_arr[:, :, k_idx].astype(float),
                quantiles_of_interest, is_discrete=True
            )

    # ── Representative sample indices (from constrained) ──
    rep_indices = {}
    for yr_idx in range(n_years):
        p50 = quantiles["enterprise_count"]["P50"][yr_idx]
        diffs = np.abs(raw_enterprise_counts[:, yr_idx] - p50)
        rep_indices[yr_idx] = int(np.argmin(diffs))

    # ── Check convergence ──
    if n_simulations >= 1000:
        _check_convergence(arrays_c, n_simulations)

    # ── Checkpoint quantiles ──
    checkpoint_sizes = sorted(set(
        s for s in [500, 1000, 2000, n_simulations]
        if s <= n_simulations
    ))
    checkpoint_quantiles = {}
    for size in checkpoint_sizes:
        cq = {}
        for metric in discrete_metrics_c:
            if metric in arrays_c:
                cq[metric] = _compute_quantiles(
                    arrays_c[metric][:size], quantiles_of_interest, is_discrete=True
                )
        for metric in continuous_metrics:
            if metric in arrays_c:
                cq[metric] = _compute_quantiles(
                    arrays_c[metric][:size], quantiles_of_interest, is_discrete=False
                )
        checkpoint_quantiles[size] = cq

    # ── Raw samples for representative path ──
    raw_samples = {}
    for metric in ["employees", "enterprise_count", "desk_demand",
                   "hardware_hours", "compute_gpu_hours"]:
        if metric in arrays_c:
            raw_samples[metric] = arrays_c[metric].tolist()

    return SimulationResult(
        scenario=scenario,
        n_simulations=n_simulations,
        years=years,
        quantiles=quantiles,
        raw_samples=raw_samples,
        rep_sample_indices=rep_indices,
        checkpoint_quantiles=checkpoint_quantiles,
    )


def _check_convergence(arrays: dict, n_simulations: int) -> None:
    """Check convergence by comparing P90 at different sample sizes."""
    if n_simulations < 1000:
        return
    for sample_size in [500, 1000]:
        if n_simulations >= sample_size * 2:
            for metric in ["employees", "desk_demand", "hardware_hours", "compute_gpu_hours"]:
                if metric not in arrays:
                    continue
                p90_small = np.quantile(arrays[metric][:sample_size, -1], 0.90)
                p90_large = np.quantile(arrays[metric][:sample_size * 2, -1], 0.90)
                if p90_small > 0:
                    delta = abs(p90_large - p90_small) / p90_small
                    if delta > 0.05:
                        print(
                            f"Warning: {metric} P90 at year 10 differs by "
                            f"{delta:.1%} between {sample_size} and "
                            f"{sample_size * 2} simulations. "
                            "Sample size may be insufficient."
                        )


def _extract_rep_sample(
    all_summaries: list,
    rep_indices: dict[int, int],
    n_years: int,
    prefix: str,
    keys: list[str],
) -> list[list[float]]:
    """Extract representative sample path for state/sector counts."""
    result = []
    for yr_idx in range(n_years):
        sim_idx = rep_indices.get(yr_idx, 0)
        row = []
        if prefix == "state":
            counts = all_summaries[sim_idx][yr_idx].state_counts
        else:
            counts = all_summaries[sim_idx][yr_idx].sector_counts
        for k in keys:
            row.append(float(counts.get(k, 0)))
        result.append(row)
    return result


def save_result(result: SimulationResult, path: str) -> None:
    """Save SimulationResult to a JSON file."""
    data = {
        "scenario": result.scenario,
        "n_simulations": result.n_simulations,
        "years": result.years,
        "quantiles": result.quantiles,
        "rep_sample_indices": result.rep_sample_indices,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_result(path: str) -> SimulationResult:
    """Load SimulationResult from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return SimulationResult(
        scenario=data["scenario"],
        n_simulations=data["n_simulations"],
        years=data["years"],
        quantiles=data["quantiles"],
        rep_sample_indices=data.get("rep_sample_indices"),
    )
