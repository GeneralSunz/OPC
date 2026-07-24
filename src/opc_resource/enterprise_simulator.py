"""Enterprise-level micro-simulation for a single path (10 years).
Three modes:
  1. Unconstrained (natural demand) — no space capacity limits, no admission control
  2. Admission control — limit new firms based on capacity, record overflow, never trim existing
"""

import math
from typing import Any, Optional

import numpy as np

from .random_utils import (
    lognormal_multiplier,
    sample_state,
    seeded_generator,
    triangular_sample,
)
from .schemas import Enterprise, YearDemand, YearEnterpriseSummary


# ── Capacity policy constants ──
POLICY_NONE = "none"
POLICY_ADMISSION_ONLY = "admission_control_only"


def initialize_enterprises(
    config: dict[str, Any],
    rng: np.random.Generator,
) -> list[Enterprise]:
    """Initialize the first-year cohort of enterprises."""
    enterprises: list[Enterprise] = []
    recruitment = config["recruitment"]
    n_target = recruitment["annual_targets"][0]

    state_probs = recruitment["initial_state_probabilities"]
    states = list(state_probs.keys())
    probs = list(state_probs.values())

    sectors = list(config["sectors"].keys())
    sector_weights = np.array([config["sectors"][s]["share"] for s in sectors])
    sector_weights = sector_weights / sector_weights.sum()

    for i in range(n_target):
        state = rng.choice(states, p=probs)
        sector = rng.choice(sectors, p=sector_weights)
        tri_params = recruitment["new_employee_triangular"][state]
        employees = int(round(triangular_sample(*tri_params, rng=rng).item()))
        employees = max(employees, config["enterprise_states"][state]["min_employees"])

        enterprises.append(Enterprise(
            enterprise_id=i + 1,
            state=state,
            sector=sector,
            employees=employees,
            enter_year=1,
            age=1,
        ))

    return enterprises


def update_employees(
    enterprise: Enterprise,
    config: dict[str, Any],
    rng: np.random.Generator,
) -> int:
    """Update employee count based on new state and growth parameters."""
    s_cfg = config["enterprise_states"][enterprise.state]
    growth_mean = s_cfg["growth_mean"]
    growth_std = s_cfg["growth_std"]

    # Truncated growth factor: clip to [-0.30, 0.40]
    growth = rng.normal(growth_mean, growth_std)
    growth = max(-0.30, min(0.40, growth))

    new_emp = int(round(enterprise.employees * (1 + growth)))
    new_emp = max(s_cfg["min_employees"], min(s_cfg["max_employees"], new_emp))
    return new_emp


def create_new_enterprise(
    year: int,
    enterprise_id: int,
    config: dict[str, Any],
    rng: np.random.Generator,
    is_key: bool = False,
    key_cfg: dict | None = None,
) -> Enterprise:
    """Create a new enterprise for recruitment."""
    if is_key and key_cfg:
        sector = key_cfg["sector"]
        tri = key_cfg["employee_triangular"]
        employees = int(round(triangular_sample(*tri, rng=rng).item()))
        state = "S4" if employees <= 100 else "S5"
        return Enterprise(
            enterprise_id=enterprise_id,
            state=state,
            sector=sector,
            employees=employees,
            enter_year=year,
            age=1,
            is_key=True,
        )

    recruitment = config["recruitment"]
    state_probs = recruitment["initial_state_probabilities"]
    states = list(state_probs.keys())
    probs = list(state_probs.values())

    sectors = list(config["sectors"].keys())
    sector_weights = np.array([config["sectors"][s]["share"] for s in sectors])
    sector_weights = sector_weights / sector_weights.sum()

    state = rng.choice(states, p=probs)
    sector = rng.choice(sectors, p=sector_weights)
    tri_params = recruitment["new_employee_triangular"][state]
    employees = int(round(triangular_sample(*tri_params, rng=rng).item()))
    employees = max(employees, config["enterprise_states"][state]["min_employees"])

    return Enterprise(
        enterprise_id=enterprise_id,
        state=state,
        sector=sector,
        employees=employees,
        enter_year=year,
        age=1,
    )


def age_exit_multiplier(age: int) -> float:
    """Adjust exit probability based on enterprise age."""
    if age <= 1:
        return 1.20
    elif age <= 3:
        return 1.00
    else:
        return 0.85


def total_employees(enterprises: list[Enterprise]) -> int:
    """Sum active employees."""
    return sum(e.employees for e in enterprises if e.active)


def _evolve_active_firms(
    enterprises: list[Enterprise],
    config: dict[str, Any],
    states_order: list[str],
    trans_matrix: dict,
    rng: np.random.Generator,
) -> None:
    """Evolve all active firms: transition states, update employees, handle exits."""
    states = [s for s in states_order if s not in ("EXIT", "GRADUATE")]
    active_firms = [e for e in enterprises if e.active]
    for firm in active_firms:
        if firm.is_key:
            next_s = sample_state(firm.state, trans_matrix, states_order, rng)
            if next_s in ("EXIT", "GRADUATE"):
                if rng.random() < 0.05:
                    firm.exit_reason = next_s.lower()
                    firm.active = False
                continue
            firm.state = next_s
            new_emp = update_employees(firm, config, rng)
            firm.employees = new_emp
            firm.age += 1
            continue

        base_trans = trans_matrix.get(firm.state, trans_matrix["S1"])
        base_exit_prob = base_trans[states_order.index("EXIT")]
        age_adj = age_exit_multiplier(firm.age)

        adj_row = list(base_trans)
        exit_idx = states_order.index("EXIT")
        if abs(base_exit_prob * age_adj - base_exit_prob) > 1e-10:
            adj_exit = base_exit_prob * age_adj
            diff = adj_exit - base_exit_prob
            stay_idx = states_order.index(firm.state)
            adj_row[stay_idx] -= diff
            adj_row[exit_idx] = adj_exit
            adj_row = [max(0, p) for p in adj_row]
            total_p = sum(adj_row)
            if total_p > 0:
                adj_row = [p / total_p for p in adj_row]

        temp_trans = {firm.state: adj_row}
        next_s = sample_state(firm.state, temp_trans, states_order, rng)

        if next_s == "EXIT":
            firm.exit_reason = "exit"
            firm.active = False
            continue
        elif next_s == "GRADUATE":
            firm.exit_reason = "graduate"
            firm.active = False
            continue

        firm.state = next_s
        new_emp = update_employees(firm, config, rng)
        firm.employees = new_emp
        firm.age += 1


def _compute_summary_and_demand(
    enterprises: list[Enterprise],
    year: int,
    config: dict[str, Any],
    rng: np.random.Generator,
    max_employees: int,
    desk_sharing: float,
    new_firms_count: int,
    rejected: int,
    overflow_emp: int,
    overflow_firms: int,
    active_capacity_employees: int | None = None,
    active_capacity_desks: int | None = None,
    n_free: int = 0,
) -> tuple[YearEnterpriseSummary, YearDemand]:
    """Compute yearly summary and demand from enterprise list.

    Parameters
    ----------
    active_capacity_employees : if provided, N_onsite/N_overflow split based on this
    active_capacity_desks : if provided, W_* gap computation uses this
    n_free : unconstrained employee count (for N_potential_gap)
    """
    states = [s for s in config["states_order"] if s not in ("EXIT", "GRADUATE")]
    res = config["resources"]
    soft_cost_rate = config["soft_cost"]["annual_cost_per_person_wan"]

    active = [e for e in enterprises if e.active]
    emp_count = sum(e.employees for e in active)
    state_counts = {s: sum(1 for e in active if e.state == s) for s in states}
    sector_counts = dict(
        zip(
            list(config["sectors"].keys()),
            [sum(1 for e in active if e.sector == s) for s in config["sectors"]]
        )
    )

    summary = YearEnterpriseSummary(
        year=year,
        enterprise_count=len(active),
        employee_count=emp_count,
        state_counts=state_counts,
        sector_counts=sector_counts,
        new_enterprises=new_firms_count,
        rejected_enterprises=rejected,
        overflow_employees=overflow_emp,
        overflow_firms=overflow_firms,
    )

    # Demands
    desk_demand = math.ceil(emp_count * desk_sharing)
    hw_hours = 0.0
    cp_hours = 0.0
    for firm in active:
        base_h = res["hardware"]["base_hours_by_state"][firm.state]
        hw_mult = config["sectors"][firm.sector]["hardware_multiplier"]
        h_noise = lognormal_multiplier(
            res["hardware"]["log_normal_std"], rng=rng
        ).item()
        hw_hours += base_h * hw_mult * h_noise

        base_c = res["compute"]["base_gpu_hours_by_state"][firm.state]
        cp_mult = config["sectors"][firm.sector]["compute_multiplier"]
        c_noise = lognormal_multiplier(
            res["compute"]["log_normal_std"], rng=rng
        ).item()
        cp_hours += base_c * cp_mult * c_noise

    # ── Four population types ──
    # Use active_capacity_employees for onsite/overflow split (if provided)
    cap_emp = active_capacity_employees if active_capacity_employees is not None else max_employees
    cap_desk = active_capacity_desks if active_capacity_desks is not None else int(max_employees * desk_sharing)

    n_service = emp_count  # Constrained simulation employee count
    n_onsite = min(n_service, cap_emp)
    n_overflow = max(0, n_service - cap_emp)
    n_potential_gap = max(0, n_free - cap_emp)

    w_service = desk_demand
    w_onsite = math.ceil(n_onsite * desk_sharing)
    w_free = math.ceil(n_free * desk_sharing) if n_free > 0 else 0
    w_potential_gap = max(0, w_free - cap_desk)
    w_operating_gap = max(0, w_service - cap_desk)

    # Population identity (old fields for backward compat)
    total_service = n_service
    onsite = n_onsite
    overflow_pop = n_overflow

    demand = YearDemand(
        year=year,
        employee_count=emp_count,
        desk_demand=desk_demand,
        hardware_hours=hw_hours,
        compute_gpu_hours=cp_hours,
        soft_cost_wan=emp_count * soft_cost_rate,
        unconstrained_employees=emp_count,
        unconstrained_desk_demand=desk_demand,
        total_service_employees=total_service,
        onsite_employees=onsite,
        overflow_employees_pop=overflow_pop,
        # New four-population fields
        n_free=n_free,
        n_service=n_service,
        n_onsite=n_onsite,
        n_overflow=n_overflow,
        n_potential_gap=n_potential_gap,
        w_free=w_free,
        w_service=w_service,
        w_onsite=w_onsite,
        w_potential_gap=w_potential_gap,
        w_operating_gap=w_operating_gap,
    )
    return summary, demand


def simulate_one_path_unconstrained(
    config: dict[str, Any],
    rng: np.random.Generator,
    active_capacity: dict | None = None,
) -> tuple[list[YearEnterpriseSummary], list[YearDemand]]:
    """Run a single 10-year simulation path WITHOUT any space capacity constraints.

    No admission control, no rejection of new firms.
    This produces the TRUE natural demand forecast (N_free).
    """
    n_years = config["project"]["years"]
    space_cfg = config["space"]
    states_order = config["states_order"]
    desk_sharing = space_cfg["desk_sharing_ratio"]
    max_desks = space_cfg["max_desks"]
    max_employees = int(max_desks / desk_sharing)

    cap_emp = (active_capacity or {}).get("active_capacity_employees", max_employees)
    cap_desk = (active_capacity or {}).get("active_capacity_desks", max_desks)

    trans_matrix = config["transition_matrix_baseline"].copy()
    recruitment = config["recruitment"]
    key_enterprises = config.get("key_enterprises", [])

    enterprises = initialize_enterprises(config, rng)
    next_id = len(enterprises) + 1

    summaries: list[YearEnterpriseSummary] = []
    demands: list[YearDemand] = []

    for year in range(1, n_years + 1):
        # Step 1: evolve existing enterprises
        _evolve_active_firms(enterprises, config, states_order, trans_matrix, rng)

        # Step 2: key enterprise entry (always allowed)
        for ke in key_enterprises:
            if ke["enter_year"] == year:
                if rng.random() < ke["probability"]:
                    ke_firm = create_new_enterprise(
                        year, next_id, config, rng,
                        is_key=True, key_cfg=ke
                    )
                    enterprises.append(ke_firm)
                    next_id += 1

        # Step 3: recruitment (ALL targets admitted — no capacity check)
        n_target = recruitment["annual_targets"][
            min(year - 1, len(recruitment["annual_targets"]) - 1)
        ]
        new_firms_this_year = []
        for _ in range(n_target):
            candidate = create_new_enterprise(year, next_id, config, rng, is_key=False)
            new_firms_this_year.append(candidate)
            next_id += 1
        enterprises.extend(new_firms_this_year)

        # Step 4: compute summary and demand
        summary, demand = _compute_summary_and_demand(
            enterprises, year, config, rng,
            max_employees, desk_sharing,
            new_firms_count=len(new_firms_this_year),
            rejected=0,
            overflow_emp=0,
            overflow_firms=0,
            active_capacity_employees=cap_emp,
            active_capacity_desks=cap_desk,
            n_free=total_employees(enterprises),
        )
        summaries.append(summary)
        demands.append(demand)

    return summaries, demands


def simulate_one_path(
    config: dict[str, Any],
    scenario: str,
    rng: np.random.Generator,
    active_capacity: dict | None = None,
) -> tuple[list[YearEnterpriseSummary], list[YearDemand]]:
    """Run a single 10-year simulation path with configurable capacity policy.

    Capacity policy modes:
      - "none": no admission control, all firms admitted (true unconstrained)
      - "admission_control_only": restrict new firms when capacity reached

    NEVER applies min(total_employees, max_employees) or
    min(desk_demand, max_desks) — capacity gaps are recorded separately.

    Parameters
    ----------
    active_capacity : dict from get_active_capacity(), used for N_onsite/N_overflow split
    """
    n_years = config["project"]["years"]
    space_cfg = config["space"]
    states_order = config["states_order"]

    max_desks = space_cfg["max_desks"]
    desk_sharing = space_cfg["desk_sharing_ratio"]
    max_employees = int(max_desks / desk_sharing)

    cap_emp = (active_capacity or {}).get("active_capacity_employees", max_employees)
    cap_desk = (active_capacity or {}).get("active_capacity_desks", max_desks)

    capacity_policy = config.get("capacity_policy", {})
    policy_mode = capacity_policy.get("mode", "admission_control_only")

    trans_matrix = config["transition_matrix_baseline"].copy()
    recruitment = config["recruitment"]
    key_enterprises = config.get("key_enterprises", [])

    enterprises = initialize_enterprises(config, rng)
    next_id = len(enterprises) + 1

    summaries: list[YearEnterpriseSummary] = []
    demands: list[YearDemand] = []

    for year in range(1, n_years + 1):
        # Step 1: evolve existing enterprises
        _evolve_active_firms(enterprises, config, states_order, trans_matrix, rng)

        # Step 2: key enterprise entry
        for ke in key_enterprises:
            if ke["enter_year"] == year:
                if rng.random() < ke["probability"]:
                    ke_firm = create_new_enterprise(
                        year, next_id, config, rng,
                        is_key=True, key_cfg=ke
                    )
                    enterprises.append(ke_firm)
                    next_id += 1

        # Step 3: recruitment with or without admission control
        n_target = recruitment["annual_targets"][
            min(year - 1, len(recruitment["annual_targets"]) - 1)
        ]
        rejected = 0
        new_firms_this_year = []

        for _ in range(n_target):
            candidate = create_new_enterprise(year, next_id, config, rng, is_key=False)
            if policy_mode == POLICY_NONE:
                # Always admit
                new_firms_this_year.append(candidate)
                next_id += 1
            else:
                # Admission control
                current_total = total_employees(enterprises) + sum(
                    f.employees for f in new_firms_this_year
                )
                if current_total + candidate.employees <= max_employees:
                    new_firms_this_year.append(candidate)
                    next_id += 1
                else:
                    rejected += 1

        enterprises.extend(new_firms_this_year)

        # Step 4: compute summary and demand
        active_total = total_employees(enterprises)
        overflow_emp = max(0, active_total - max_employees)
        overflow_firms = 0

        if overflow_emp > 0:
            sorted_active = sorted([e for e in enterprises if e.active],
                                   key=lambda e: e.employees, reverse=True)
            cum = 0
            for firm in sorted_active:
                cum += firm.employees
                if cum > max_employees:
                    overflow_firms += 1

        summary, demand = _compute_summary_and_demand(
            enterprises, year, config, rng,
            max_employees, desk_sharing,
            new_firms_count=len(new_firms_this_year),
            rejected=rejected,
            overflow_emp=overflow_emp,
            overflow_firms=overflow_firms,
            active_capacity_employees=cap_emp,
            active_capacity_desks=cap_desk,
        )
        summaries.append(summary)
        demands.append(demand)

    return summaries, demands
