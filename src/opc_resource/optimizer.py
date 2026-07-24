"""Capacity planning optimizer using integer programming (PuLP).

Design:
  - Desk/space constraints are NOT in the optimizer — handled separately.
  - P50 utilization targets are soft constraints (objective penalties).
  - P90 demand satisfaction is a HARD constraint.
  - P90 max utilization (90%) is a HARD constraint.
  - External variables available every year, NOT bound to procurement years.
  - Budget 2000万 only constrains self-built equipment purchases.
  - Constraint group diagnostics: solves sequentially to identify which group causes infeasibility.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import pulp as pl

from .capacity import calculate_hardware_capacity, calculate_compute_capacity
from .schemas import CapacityPlanResult, TCOComputeResult, YearCapacityPlan


@dataclass
class DiagnosticResult:
    """Result of constraint group diagnostic."""
    overall_feasible: bool = False
    groups: list[dict] = field(default_factory=list)
    infeasible_group: Optional[str] = None
    infeasible_reason: str = ""


def diagnose_constraints(
    quantile_demand: dict[str, dict[str, list[float]]],
    config: dict[str, Any],
) -> DiagnosticResult:
    """Diagnose which constraint group causes infeasibility.

    Solves sequentially:
      1. Budget only: purchase_cost <= budget
      2. Stock accumulation
      3. P90 service level
      4. Procurement year constraints
      5. P90 max utilization (reserved mode)
      6. Minimum self-built nodes
    """
    n_years = config["project"]["years"]
    years = list(range(n_years))

    hw_demand_p90 = quantile_demand["hardware_hours"]["P90"]
    cp_demand_p90 = quantile_demand["compute_gpu_hours"]["P90"]

    hw_cap = calculate_hardware_capacity(config)
    cp_cap = calculate_compute_capacity(config)
    hw_avail = hw_cap["available_hours"]
    cp_avail = cp_cap["available_gpu_hours"]
    hw_service = hw_cap["service_hours"]
    cp_service = cp_cap["service_gpu_hours"]
    hw_max_util = hw_cap["max_utilization"]
    cp_max_util = cp_cap["max_utilization"]

    hw_price = config["resources"]["hardware"]["price_wan_per_set"]
    cp_price = config["resources"]["compute"]["price_wan_per_node"]
    ext_hw_price = config["resources"]["hardware"].get("external_price_wan_per_hour", 0.00012)
    ext_cp_price = config["resources"]["compute"]["external_price_wan_per_gpu_hour"]
    budget = config["budget"]["equipment_cap_wan"]

    compute_external_mode = config["resources"]["compute"].get("external_mode", "reserved_capacity")
    min_self_built_nodes = config["resources"]["compute"].get("minimum_self_built_nodes", 0)

    procurement_cfg = config.get("procurement", {})
    allowed_years = procurement_cfg.get("allowed_years", list(range(1, n_years + 1)))
    allowed_set = set(y - 1 for y in allowed_years if 1 <= y <= n_years)

    opt = config["optimization"]
    BIG_M = 100

    groups = [
        {
            "name": "设备采购预算",
            "description": f"∑(硬件单价×购买量 + 算力单价×购买量) ≤ {budget}万元",
            "constraints": [],
        },
        {
            "name": "存量累积",
            "description": "K_h[t] = K_h[t-1] + x_h[t], K_c[t] = K_c[t-1] + x_c[t]",
            "constraints": ["stock"],
        },
        {
            "name": "P90服务保障",
            "description": f"K_h[t]×{hw_service:.0f} + y_h[t] ≥ demand_h_P90[t]",
            "constraints": ["p90_service"],
        },
        {
            "name": "采购年份约束",
            "description": f"仅允许在年份 {allowed_years} 采购设备",
            "constraints": ["procurement_years"],
        },
        {
            "name": "P90最大利用率",
            "description": f"算力: demand_c_P90[t] ≤ {cp_max_util:.0%}×(K_c[t]×{cp_avail:.0f}+y_c[t])",
            "constraints": ["max_util"],
        },
        {
            "name": "最低自建节点",
            "description": f"∑x_c[t] ≥ {min_self_built_nodes}",
            "constraints": ["min_nodes"],
        },
    ]

    group_results = []
    current_constraints = set()

    for group in groups:
        current_constraints.update(group["constraints"])
        feasible, reason = _solve_diagnostic(
            current_constraints, quantile_demand, config,
            allowed_set, BIG_M,
        )
        group_results.append({
            "name": group["name"],
            "feasible": feasible,
            "reason": reason,
        })
        if not feasible:
            return DiagnosticResult(
                overall_feasible=False,
                groups=group_results,
                infeasible_group=group["name"],
                infeasible_reason=reason,
            )

    return DiagnosticResult(
        overall_feasible=True,
        groups=group_results,
    )


def _solve_diagnostic(
    constraint_set: set,
    quantile_demand: dict,
    config: dict,
    allowed_set: set,
    BIG_M: int,
) -> tuple[bool, str]:
    """Solve a reduced version of the optimization with selected constraint groups."""
    n_years = config["project"]["years"]
    years = list(range(n_years))

    hw_demand_p90 = quantile_demand["hardware_hours"]["P90"]
    cp_demand_p90 = quantile_demand["compute_gpu_hours"]["P90"]

    hw_cap = calculate_hardware_capacity(config)
    cp_cap = calculate_compute_capacity(config)
    hw_avail = hw_cap["available_hours"]
    cp_avail = cp_cap["available_gpu_hours"]
    hw_service = hw_cap["service_hours"]
    cp_service = cp_cap["service_gpu_hours"]
    cp_max_util = cp_cap["max_utilization"]

    hw_price = config["resources"]["hardware"]["price_wan_per_set"]
    cp_price = config["resources"]["compute"]["price_wan_per_node"]
    ext_hw_price = config["resources"]["hardware"].get("external_price_wan_per_hour", 0.00012)
    ext_cp_price = config["resources"]["compute"]["external_price_wan_per_gpu_hour"]
    budget = config["budget"]["equipment_cap_wan"]
    compute_external_mode = config["resources"]["compute"].get("external_mode", "reserved_capacity")
    min_self_built_nodes = config["resources"]["compute"].get("minimum_self_built_nodes", 0)

    prob = pl.LpProblem("Diagnostic", pl.LpMinimize)

    x_h = {t: pl.LpVariable(f"x_h_{t}", lowBound=0, cat=pl.LpInteger) for t in years}
    x_c = {t: pl.LpVariable(f"x_c_{t}", lowBound=0, cat=pl.LpInteger) for t in years}
    y_h = {t: pl.LpVariable(f"y_h_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    y_c = {t: pl.LpVariable(f"y_c_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    K_h = {t: pl.LpVariable(f"K_h_{t}", lowBound=0, cat=pl.LpInteger) for t in years}
    K_c = {t: pl.LpVariable(f"K_c_{t}", lowBound=0, cat=pl.LpInteger) for t in years}
    G_h = {t: pl.LpVariable(f"G_h_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    G_c = {t: pl.LpVariable(f"G_c_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}

    # Simple objective: minimize purchase + external + shortage
    prob += (
        pl.lpSum([hw_price * x_h[t] + cp_price * x_c[t] for t in years])
        + pl.lpSum([ext_hw_price * y_h[t] + ext_cp_price * y_c[t] for t in years])
        + pl.lpSum([10000 * G_h[t] + 10000 * G_c[t] for t in years])
    )

    if "stock" in constraint_set:
        prob += K_h[0] == x_h[0]
        prob += K_c[0] == x_c[0]
        for t in range(1, n_years):
            prob += K_h[t] == K_h[t - 1] + x_h[t]
            prob += K_c[t] == K_c[t - 1] + x_c[t]

    if "p90_service" in constraint_set:
        for t in years:
            prob += K_h[t] * hw_service + y_h[t] + G_h[t] >= hw_demand_p90[t]
            prob += K_c[t] * cp_service + y_c[t] + G_c[t] >= cp_demand_p90[t]

    if "procurement_years" in constraint_set:
        for t in years:
            if t not in allowed_set:
                prob += x_h[t] == 0
                prob += x_c[t] == 0

    if "max_util" in constraint_set and compute_external_mode == "reserved_capacity":
        for t in years:
            prob += K_c[t] * cp_avail + y_c[t] >= cp_demand_p90[t] / cp_max_util

    if "min_nodes" in constraint_set and min_self_built_nodes > 0:
        prob += pl.lpSum([x_c[t] for t in years]) >= min_self_built_nodes

    # Budget always applies as the base constraint
    prob += pl.lpSum([hw_price * x_h[t] + cp_price * x_c[t] for t in years]) <= budget

    solver = pl.PULP_CBC_CMD(msg=False, timeLimit=30)
    prob.solve(solver)

    status = pl.LpStatus[prob.status]
    feasible = status in ("Optimal", "Integer Feasible")
    return feasible, f"Solver status: {status}"


def optimize_capacity_plan(
    quantile_demand: dict[str, dict[str, list[float]]],
    config: dict[str, Any],
    scenario: str = "baseline",
    optimization_mode: str | None = None,
) -> CapacityPlanResult:
    """Optimize multi-year hardware and compute node purchasing.

    Desk/space constraints are NOT checked here — they are handled
    separately in validation. Only P90 hard constraints are enforced.
    P50 utilization is a soft constraint (objective penalty only).

    External service variables (y_h, y_c) are available every year and
    NOT bound to procurement year restrictions.

    Parameters
    ----------
    optimization_mode : str or None
        "cost_only" — minimize (equipment CAPEX + external service cost)
        "cost_plus_service" — also include shortage/idle/fixed penalties
        None — use config["optimization"]["mode"]
    """
    n_years = config["project"]["years"]
    years = list(range(n_years))

    # ── Extract P50/P90 demands ──
    hw_demand_p90 = quantile_demand["hardware_hours"]["P90"]
    cp_demand_p90 = quantile_demand["compute_gpu_hours"]["P90"]
    hw_demand_p50 = quantile_demand["hardware_hours"]["P50"]
    cp_demand_p50 = quantile_demand["compute_gpu_hours"]["P50"]

    # ── Capacity parameters ──
    hw_cap = calculate_hardware_capacity(config)
    cp_cap = calculate_compute_capacity(config)

    hw_avail = hw_cap["available_hours"]             # 3240
    hw_service = hw_cap["service_hours"]             # 3240 * 0.90 = 2916
    hw_target_util = hw_cap["target_utilization"]    # 0.70

    cp_avail = cp_cap["available_gpu_hours"]         # 63072
    cp_service = cp_cap["service_gpu_hours"]         # 63072 * 0.90 = 56764.8
    cp_max_util = cp_cap["max_utilization"]           # 0.90
    cp_target_util = cp_cap["target_utilization"]     # 0.75

    hw_price = config["resources"]["hardware"]["price_wan_per_set"]
    cp_price = config["resources"]["compute"]["price_wan_per_node"]
    ext_hw_price = config["resources"]["hardware"].get("external_price_wan_per_hour", 0.00012)
    ext_cp_price = config["resources"]["compute"]["external_price_wan_per_gpu_hour"]
    budget = config["budget"]["equipment_cap_wan"]

    compute_external_mode = config["resources"]["compute"].get("external_mode", "reserved_capacity")
    min_self_built_nodes = config["resources"]["compute"].get("minimum_self_built_nodes", 0)

    procurement_cfg = config.get("procurement", {})
    allowed_years = procurement_cfg.get("allowed_years", list(range(1, n_years + 1)))
    allowed_set = set(y - 1 for y in allowed_years if 1 <= y <= n_years)

    opt = config["optimization"]
    shortage_penalty_hw = opt["shortage_penalty_hardware"]
    shortage_penalty_cp = opt["shortage_penalty_compute"]
    idle_penalty_hw = opt["idle_penalty_hardware"]
    idle_penalty_cp = opt["idle_penalty_compute"]
    fixed_cost_hw = opt["purchase_fixed_cost_hardware"]
    fixed_cost_cp = opt["purchase_fixed_cost_compute"]

    # Resolve optimization mode
    if optimization_mode is None:
        optimization_mode = opt.get("mode", "cost_plus_service")
    is_cost_only = optimization_mode == "cost_only"

    # ── First run diagnostic ──
    diagnostic = diagnose_constraints(quantile_demand, config)
    if not diagnostic.overall_feasible:
        return CapacityPlanResult(
            feasible=False,
            infeasible_reason=(
                f"Constraint group '{diagnostic.infeasible_group}' caused infeasibility. "
                f"Diagnostic: {diagnostic.infeasible_reason}"
            ),
            solver_status="Infeasible",
        )

    # ── Problem ──
    prob = pl.LpProblem("CapacityPlanning", pl.LpMinimize)

    # ── Decision variables ──
    # Purchase variables — restricted in non-allowed years
    x_h = {}
    x_c = {}
    for t in years:
        if t in allowed_set:
            x_h[t] = pl.LpVariable(f"x_h_{t}", lowBound=0, cat=pl.LpInteger)
            x_c[t] = pl.LpVariable(f"x_c_{t}", lowBound=0, cat=pl.LpInteger)
        else:
            x_h[t] = pl.LpVariable(f"x_h_{t}", lowBound=0, upBound=0, cat=pl.LpInteger)
            x_c[t] = pl.LpVariable(f"x_c_{t}", lowBound=0, upBound=0, cat=pl.LpInteger)

    # External service variables — available EVERY year, NOT tied to procurement
    y_h = {t: pl.LpVariable(f"y_h_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    y_c = {t: pl.LpVariable(f"y_c_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}

    # Stock variables
    K_h = {t: pl.LpVariable(f"K_h_{t}", lowBound=0, cat=pl.LpInteger) for t in years}
    K_c = {t: pl.LpVariable(f"K_c_{t}", lowBound=0, cat=pl.LpInteger) for t in years}

    # Slack for P90 service level (high penalty — effectively hard constraint)
    G_h = {t: pl.LpVariable(f"G_h_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    G_c = {t: pl.LpVariable(f"G_c_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}

    # Idle penalty variables — soft constraint for P50 target utilization
    I_h_up = {t: pl.LpVariable(f"I_h_up_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    I_h_down = {t: pl.LpVariable(f"I_h_down_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    I_c_up = {t: pl.LpVariable(f"I_c_up_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    I_c_down = {t: pl.LpVariable(f"I_c_down_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}

    # Binary startup indicators
    z_h = {t: pl.LpVariable(f"z_h_{t}", cat=pl.LpBinary) for t in years}
    z_c = {t: pl.LpVariable(f"z_c_{t}", cat=pl.LpBinary) for t in years}

    BIG_M = 100

    # ── Objective ──
    purchase_cost = pl.lpSum([hw_price * x_h[t] + cp_price * x_c[t] for t in years])
    external_cost = pl.lpSum([ext_hw_price * y_h[t] + ext_cp_price * y_c[t] for t in years])

    if is_cost_only:
        # cost_only: minimize equipment CAPEX + external service cost only
        prob += purchase_cost + external_cost
    else:
        # cost_plus_service: include shortage/idle/fixed penalties
        shortage_cost = pl.lpSum(
            [shortage_penalty_hw * G_h[t] + shortage_penalty_cp * G_c[t] for t in years]
        )
        idle_cost = pl.lpSum(
            [idle_penalty_hw * (I_h_up[t] + I_h_down[t]) for t in years]
        )
        idle_cost += pl.lpSum(
            [idle_penalty_cp * (I_c_up[t] + I_c_down[t]) for t in years]
        )
        fixed_cost = pl.lpSum(
            [fixed_cost_hw * z_h[t] + fixed_cost_cp * z_c[t] for t in years]
        )
        prob += purchase_cost + external_cost + shortage_cost + fixed_cost + idle_cost

    # ── Constraints (HARD) ──

    # 1. Stock accumulation
    prob += K_h[0] == x_h[0]
    prob += K_c[0] == x_c[0]
    for t in range(1, n_years):
        prob += K_h[t] == K_h[t - 1] + x_h[t]
        prob += K_c[t] == K_c[t - 1] + x_c[t]

    # 2. P90 service level
    #    In cost_only: true hard constraint (no slack).
    #    In cost_plus_service: high penalty on slack (pseudo-hard).
    for t in years:
        if is_cost_only:
            prob += K_h[t] * hw_service + y_h[t] >= hw_demand_p90[t]
            prob += K_c[t] * cp_service + y_c[t] >= cp_demand_p90[t]
        else:
            prob += K_h[t] * hw_service + y_h[t] + G_h[t] >= hw_demand_p90[t]
            prob += K_c[t] * cp_service + y_c[t] + G_c[t] >= cp_demand_p90[t]

    # 3. Budget (only self-built equipment)
    prob += purchase_cost <= budget

    # 4. Procurement year restriction
    for t in years:
        if t not in allowed_set:
            prob += x_h[t] == 0
            prob += x_c[t] == 0

    # 5. Purchase startup (for allowed years only)
    for t in years:
        if t in allowed_set:
            prob += x_h[t] <= BIG_M * z_h[t]
            prob += x_c[t] <= BIG_M * z_c[t]

    # 6. Reserved capacity mode: P90 utilization <= max_utilization (HARD)
    #    demand_c_p90[t] <= 0.90 * (K_c[t] * 63072 + y_c[t])
    if compute_external_mode == "reserved_capacity":
        for t in years:
            prob += K_c[t] * cp_avail + y_c[t] >= cp_demand_p90[t] / cp_max_util

    # 7. Minimum self-built nodes
    if min_self_built_nodes > 0:
        prob += pl.lpSum([x_c[t] for t in years]) >= min_self_built_nodes

    # ── Constraints (SOFT — P50 target utilization, only in objective) ──
    # These define I_h_up/down = deviation from target utilization.
    # They are NOT bounded above, so they never cause infeasibility.
    for t in years:
        # Hardware: deviation from target available capacity
        # target_supply = K_h[t] * hw_avail
        # idle = max(0, supply - demand/target), deficit = max(0, demand/target - supply)
        hw_target_supply = K_h[t] * hw_avail
        prob += I_h_up[t] >= hw_target_supply - hw_demand_p50[t] / max(hw_target_util, 0.01)
        prob += I_h_down[t] >= hw_demand_p50[t] / max(hw_target_util, 0.01) - hw_target_supply
        prob += I_h_up[t] >= 0
        prob += I_h_down[t] >= 0

        cp_target_supply = K_c[t] * cp_avail + y_c[t]
        prob += I_c_up[t] >= cp_target_supply - cp_demand_p50[t] / max(cp_target_util, 0.01)
        prob += I_c_down[t] >= cp_demand_p50[t] / max(cp_target_util, 0.01) - cp_target_supply
        prob += I_c_up[t] >= 0
        prob += I_c_down[t] >= 0

    # ── Solve ──
    solver = pl.PULP_CBC_CMD(msg=False, timeLimit=120)
    prob.solve(solver)

    status = pl.LpStatus[prob.status]
    feasible = status in ("Optimal", "Integer Feasible")

    if not feasible:
        return CapacityPlanResult(
            feasible=False,
            infeasible_reason=(
                f"Solver status: {status}. "
                f"Diagnostic passed all constraint groups, but full model failed. "
                f"Check for numerical issues or constraint interactions."
            ),
            solver_status=status,
        )

    # ── Build result ──
    plans = []
    total_capex = 0.0
    total_hw_capex = 0.0
    total_cp_capex = 0.0
    total_ext_cost = 0.0
    total_ext_hw_cost = 0.0

    cum_hw = 0
    cum_cp = 0

    for t in years:
        p_h = int(round(pl.value(x_h[t]) or 0))
        p_c = int(round(pl.value(x_c[t]) or 0))
        e_c = float(pl.value(y_c[t]) or 0.0)
        e_h = float(pl.value(y_h[t]) or 0.0)
        cum_hw += p_h
        cum_cp += p_c

        capex = p_h * hw_price + p_c * cp_price
        total_capex += capex
        total_hw_capex += p_h * hw_price
        total_cp_capex += p_c * cp_price
        ext_hw_cost_val = e_h * ext_hw_price
        ext_cp_cost_val = e_c * ext_cp_price
        total_ext_cost += ext_cp_cost_val
        total_ext_hw_cost += ext_hw_cost_val

        # Utilization = demand / available capacity
        hw_total_avail = cum_hw * hw_avail + e_h
        u_hw_p50 = (hw_demand_p50[t] / hw_total_avail) if hw_total_avail > 0 else 0.0
        u_hw_p90 = (hw_demand_p90[t] / hw_total_avail) if hw_total_avail > 0 else 0.0

        if compute_external_mode == "reserved_capacity":
            cp_total_avail = cum_cp * cp_avail + e_c
            u_cp_p50 = (cp_demand_p50[t] / cp_total_avail) if cp_total_avail > 0 else 0.0
            u_cp_p90 = (cp_demand_p90[t] / cp_total_avail) if cp_total_avail > 0 else 0.0
            sl_cp = 1.0
        else:
            cp_built_avail = cum_cp * cp_avail
            u_cp_p50 = (cp_demand_p50[t] / cp_built_avail) if cp_built_avail > 0 else 0.0
            u_cp_p90 = (cp_demand_p90[t] / cp_built_avail) if cp_built_avail > 0 else 0.0
            total_supply = cp_built_avail + e_c
            sl_cp = min(total_supply / cp_demand_p90[t], 1.0) if cp_demand_p90[t] > 0 else 1.0

        # Objective decomposition
        hw_capex_val = p_h * hw_price
        cp_capex_val = p_c * cp_price
        idle_val = (
            idle_penalty_hw * (float(pl.value(I_h_up[t]) or 0) + float(pl.value(I_h_down[t]) or 0))
            + idle_penalty_cp * (float(pl.value(I_c_up[t]) or 0) + float(pl.value(I_c_down[t]) or 0))
        ) if not is_cost_only else 0.0
        short_val = (
            shortage_penalty_hw * (float(pl.value(G_h[t]) or 0))
            + shortage_penalty_cp * (float(pl.value(G_c[t]) or 0))
        ) if not is_cost_only else 0.0
        fixed_val = (
            fixed_cost_hw * (float(pl.value(z_h[t]) or 0))
            + fixed_cost_cp * (float(pl.value(z_c[t]) or 0))
        ) if not is_cost_only else 0.0
        total_obj_val = hw_capex_val + cp_capex_val + ext_hw_cost_val + ext_cp_cost_val + idle_val + short_val + fixed_val

        plans.append(YearCapacityPlan(
            year=t + 1,
            hardware_purchase=p_h,
            compute_purchase=p_c,
            hardware_stock=cum_hw,
            compute_stock=cum_cp,
            external_compute_gpu_hours=e_c,
            external_hardware_hours=e_h,
            hardware_utilization_p50=min(u_hw_p50, 2.0),
            compute_utilization_p50=min(u_cp_p50, 2.0),
            hardware_utilization_p90=min(u_hw_p90, 2.0),
            compute_utilization_p90=min(u_cp_p90, 2.0),
            annual_capex_wan=capex,
            compute_service_level=sl_cp,
            hw_capex=hw_capex_val,
            cp_capex=cp_capex_val,
            ext_hw_cost=ext_hw_cost_val,
            ext_cp_cost=ext_cp_cost_val,
            idle_penalty=idle_val,
            shortage_penalty=short_val,
            fixed_cost=fixed_val,
            total_objective=total_obj_val,
        ))

    objective_value = float(pl.value(prob.objective) or 0.0)

    return CapacityPlanResult(
        feasible=True,
        plans=plans,
        total_capex_wan=total_capex,
        total_hardware_capex=total_hw_capex,
        total_compute_capex=total_cp_capex,
        total_external_compute_cost=total_ext_cost,
        total_external_hardware_cost=total_ext_hw_cost,
        objective_value=objective_value,
        solver_status=status,
    )


def optimize_both_modes(
    quantile_demand: dict[str, dict[str, list[float]]],
    config: dict[str, Any],
    scenario: str = "baseline",
) -> tuple[CapacityPlanResult, CapacityPlanResult]:
    """Run optimization in both modes and return (cost_plus_service, cost_only)."""
    cps = optimize_capacity_plan(
        quantile_demand, config, scenario=scenario,
        optimization_mode="cost_plus_service",
    )
    co = optimize_capacity_plan(
        quantile_demand, config, scenario=scenario,
        optimization_mode="cost_only",
    )
    return cps, co


def compute_tco_summary(
    plan_result: CapacityPlanResult,
    config: dict[str, Any],
) -> TCOComputeResult:
    """Compute TCO summary after optimization."""
    if not plan_result.feasible or not plan_result.plans:
        return TCOComputeResult()

    cp = config["resources"]["compute"]
    node_price = cp["price_wan_per_node"]
    avail_ratio = cp["availability_ratio"]
    max_util = cp.get("max_utilization", 0.90)
    ext_price = cp["external_price_wan_per_gpu_hour"]
    n_years = config["project"]["years"]

    theory_per_node = cp["gpus_per_node"] * cp["hours_per_day"] * cp["days_per_year"]
    avail_per_node = theory_per_node * avail_ratio
    service_per_node = avail_per_node * max_util

    total_build_nodes = sum(p.compute_stock for p in plan_result.plans)
    total_ext_hours = sum(p.external_compute_gpu_hours for p in plan_result.plans)

    build_cost = total_build_nodes * node_price
    om_cost = build_cost * 0.05 * n_years
    residual = build_cost * 0.05
    tco_build = build_cost + om_cost - residual

    effective_hours = total_build_nodes * service_per_node * n_years
    build_unit_cost = tco_build / effective_hours if effective_hours > 0 else float('inf')

    equiv_per_year = []
    ext_equiv_per_year = []
    total_equiv_per_year = []

    for plan in plan_result.plans:
        build_nodes = plan.compute_stock
        equiv_ext = plan.external_compute_gpu_hours / service_per_node if service_per_node > 0 else 0
        equiv_per_year.append(float(build_nodes))
        ext_equiv_per_year.append(equiv_ext)
        total_equiv_per_year.append(float(build_nodes) + equiv_ext)

    return TCOComputeResult(
        build_tco_per_gpu_hour=build_unit_cost,
        external_price_per_gpu_hour=ext_price,
        breakeven_external_price=build_unit_cost,
        build_total_cost_wan=tco_build,
        build_effective_gpu_hours=effective_hours,
        build_nodes=total_build_nodes,
        equiv_nodes_per_year=equiv_per_year,
        equiv_external_nodes=ext_equiv_per_year,
        total_equiv_nodes=total_equiv_per_year,
    )
