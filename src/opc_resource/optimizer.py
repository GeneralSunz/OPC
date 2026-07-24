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
    min_self_supply_ratio = config["resources"]["hardware"].get("minimum_self_supply_ratio", 0.0)

    procurement_cfg = config.get("procurement", {})
    allowed_years = procurement_cfg.get("allowed_years", list(range(1, n_years + 1)))
    allowed_set = set(y - 1 for y in allowed_years if 1 <= y <= n_years)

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
        {
            "name": "硬件自建策略",
            "description": f"K_h[t]×{hw_service:.0f} ≥ {min_self_supply_ratio}×demand_h_P90[t] (仅core_selfbuilt模式)",
            "constraints": ["self_supply"],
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
    min_self_supply_ratio = config["resources"]["hardware"].get("minimum_self_supply_ratio", 0.0)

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

    if "self_supply" in constraint_set and min_self_supply_ratio > 0:
        for t in years:
            prob += K_h[t] * hw_service >= min_self_supply_ratio * hw_demand_p90[t]

    # Budget always applies as the base constraint
    prob += pl.lpSum([hw_price * x_h[t] + cp_price * x_c[t] for t in years]) <= budget

    solver = pl.PULP_CBC_CMD(msg=False, timeLimit=30)
    prob.solve(solver)

    status = pl.LpStatus[prob.status]
    feasible = status in ("Optimal", "Integer Feasible")
    return feasible, f"Solver status: {status}"


def build_equivalent_nodes(
    demand: list[float],
    available_hours_per_node: float,
    max_utilization: float,
) -> list[float]:
    """Compute equivalent continuous nodes: demand_P90 / (avail × max_util).

    No double discount — demand already reflects uncertainty (P90),
    so we only discount by availability and utilization.
    """
    service_per_node = available_hours_per_node * max_utilization
    return [d / service_per_node for d in demand]


def optimize_capacity_plan(
    quantile_demand: dict[str, dict[str, list[float]]],
    config: dict[str, Any],
    scenario: str = "baseline",
    optimization_mode: str | None = None,
) -> CapacityPlanResult:
    """Optimize multi-year hardware and compute node purchasing.

    Two-stage optimization:
      Stage 1: minimize cash_cost (CAPEX + external + fixed) → Z_cost_star
      Stage 2: add constraint cash_cost ≤ 1.05 × Z_cost_star,
               minimize dimensionless service_objective = Σ w × |util - target|

    Hardware self-build strategy:
      cost_only: self-build and external free competition
      core_selfbuilt: hardware_stock × service ≥ min_self_supply_ratio × hw_demand_P90[t]

    Parameters
    ----------
    optimization_mode : str or None
        "cost_only" — minimize cash cost only (no service objective stage)
        "cost_plus_service" — two-stage: cost then service objective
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
    fixed_cost_hw = opt["purchase_fixed_cost_hardware"]
    fixed_cost_cp = opt["purchase_fixed_cost_compute"]

    # Resolve optimization mode and hardware mode
    if optimization_mode is None:
        optimization_mode = opt.get("mode", "cost_plus_service")
    is_cost_only = optimization_mode == "cost_only"

    hardware_mode = opt.get("hardware_mode", "cost_only")
    min_self_supply_ratio = config["resources"]["hardware"].get("minimum_self_supply_ratio", 0.0)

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

    # ── Decision variables ──
    x_h = {}
    x_c = {}
    for t in years:
        if t in allowed_set:
            x_h[t] = pl.LpVariable(f"x_h_{t}", lowBound=0, cat=pl.LpInteger)
            x_c[t] = pl.LpVariable(f"x_c_{t}", lowBound=0, cat=pl.LpInteger)
        else:
            x_h[t] = pl.LpVariable(f"x_h_{t}", lowBound=0, upBound=0, cat=pl.LpInteger)
            x_c[t] = pl.LpVariable(f"x_c_{t}", lowBound=0, upBound=0, cat=pl.LpInteger)

    y_h = {t: pl.LpVariable(f"y_h_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    y_c = {t: pl.LpVariable(f"y_c_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    K_h = {t: pl.LpVariable(f"K_h_{t}", lowBound=0, cat=pl.LpInteger) for t in years}
    K_c = {t: pl.LpVariable(f"K_c_{t}", lowBound=0, cat=pl.LpInteger) for t in years}

    # Utilization deviation variables (for Stage 2 service objective)
    U_h_up = {t: pl.LpVariable(f"U_h_up_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    U_h_down = {t: pl.LpVariable(f"U_h_down_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    U_c_up = {t: pl.LpVariable(f"U_c_up_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}
    U_c_down = {t: pl.LpVariable(f"U_c_down_{t}", lowBound=0, cat=pl.LpContinuous) for t in years}

    # Binary startup indicators (for fixed cost)
    z_h = {t: pl.LpVariable(f"z_h_{t}", cat=pl.LpBinary) for t in years}
    z_c = {t: pl.LpVariable(f"z_c_{t}", cat=pl.LpBinary) for t in years}

    BIG_M = 100

    # ── Common constraints (applied in both stages) ──

    # 1. Stock accumulation
    prob_stock = [
        K_h[0] == x_h[0],
        K_c[0] == x_c[0],
    ]
    for t in range(1, n_years):
        prob_stock.append(K_h[t] == K_h[t - 1] + x_h[t])
        prob_stock.append(K_c[t] == K_c[t - 1] + x_c[t])

    # 2. P90 service level (hard constraint, no slack — solver must meet demand)
    prob_p90 = []
    for t in years:
        prob_p90.append(K_h[t] * hw_service + y_h[t] >= hw_demand_p90[t])
        prob_p90.append(K_c[t] * cp_service + y_c[t] >= cp_demand_p90[t])

    # 3. Budget
    purchase_cost = pl.lpSum([hw_price * x_h[t] + cp_price * x_c[t] for t in years])
    prob_budget = [purchase_cost <= budget]

    # 4. Procurement year restriction
    prob_proc_years = []
    for t in years:
        if t not in allowed_set:
            prob_proc_years.append(x_h[t] == 0)
            prob_proc_years.append(x_c[t] == 0)

    # 5. Purchase startup indicators
    prob_startup = []
    for t in years:
        if t in allowed_set:
            prob_startup.append(x_h[t] <= BIG_M * z_h[t])
            prob_startup.append(x_c[t] <= BIG_M * z_c[t])

    # 6. Reserved capacity mode: P90 utilization <= max_utilization
    prob_max_util = []
    if compute_external_mode == "reserved_capacity":
        for t in years:
            prob_max_util.append(K_c[t] * cp_avail + y_c[t] >= cp_demand_p90[t] / cp_max_util)

    # 7. Minimum self-built nodes
    prob_min_nodes = []
    if min_self_built_nodes > 0:
        prob_min_nodes.append(pl.lpSum([x_c[t] for t in years]) >= min_self_built_nodes)

    # 8. Hardware self-build strategy (core_selfbuilt mode)
    prob_self_supply = []
    if hardware_mode == "core_selfbuilt" and min_self_supply_ratio > 0:
        for t in years:
            prob_self_supply.append(K_h[t] * hw_service >= min_self_supply_ratio * hw_demand_p90[t])

    # ── Utilization deviation constraints (for Stage 2 objective) ──
    # These define U_h_up[t] = max(0, target_supply - demand_P50/target_util) etc.
    # NOTE: These NEVER cause infeasibility since deviation variables are unbounded above.
    prob_util_dev = []
    for t in years:
        hw_target_supply = K_h[t] * hw_avail
        prob_util_dev.append(U_h_up[t] >= hw_target_supply - hw_demand_p50[t] / max(hw_target_util, 0.01))
        prob_util_dev.append(U_h_down[t] >= hw_demand_p50[t] / max(hw_target_util, 0.01) - hw_target_supply)
        prob_util_dev.append(U_h_up[t] >= 0)
        prob_util_dev.append(U_h_down[t] >= 0)

        cp_target_supply = K_c[t] * cp_avail + y_c[t]
        prob_util_dev.append(U_c_up[t] >= cp_target_supply - cp_demand_p50[t] / max(cp_target_util, 0.01))
        prob_util_dev.append(U_c_down[t] >= cp_demand_p50[t] / max(cp_target_util, 0.01) - cp_target_supply)
        prob_util_dev.append(U_c_up[t] >= 0)
        prob_util_dev.append(U_c_down[t] >= 0)

    # ── Combine all common constraints ──
    all_constraints = (prob_stock + prob_p90 + prob_budget + prob_proc_years
                       + prob_startup + prob_max_util + prob_min_nodes
                       + prob_self_supply + prob_util_dev)

    # ── External service cost expression ──
    external_cost = pl.lpSum([ext_hw_price * y_h[t] + ext_cp_price * y_c[t] for t in years])

    # ── Fixed cost expression ──
    fixed_cost_expr = pl.lpSum([fixed_cost_hw * z_h[t] + fixed_cost_cp * z_c[t] for t in years])

    # ── Cash cost = CAPEX + external + fixed (all in 万元) ──
    cash_cost = purchase_cost + external_cost + fixed_cost_expr

    # ════════════════════════════════════════════════════════════════
    # STAGE 1: Minimize cash cost → Z_cost_star
    # ════════════════════════════════════════════════════════════════
    prob1 = pl.LpProblem("Stage1_CashCost", pl.LpMinimize)
    prob1 += cash_cost
    for c in all_constraints:
        prob1 += c

    solver = pl.PULP_CBC_CMD(msg=False, timeLimit=120)
    prob1.solve(solver)

    status1 = pl.LpStatus[prob1.status]
    feasible1 = status1 in ("Optimal", "Integer Feasible")

    if not feasible1:
        return CapacityPlanResult(
            feasible=False,
            infeasible_reason=(
                f"Stage 1 solver status: {status1}. "
                f"Diagnostic passed, but stage 1 failed."
            ),
            solver_status=status1,
        )

    Z_cost_star = float(pl.value(prob1.objective) or 0.0)

    # ── Build plans from Stage 1 (also used as Stage 2 starting point) ──
    def _extract_plan_values():
        """Extract all decision variable values from the current solution."""
        return {
            "x_h": {t: int(round(pl.value(x_h[t]) or 0)) for t in years},
            "x_c": {t: int(round(pl.value(x_c[t]) or 0)) for t in years},
            "y_h": {t: float(pl.value(y_h[t]) or 0.0) for t in years},
            "y_c": {t: float(pl.value(y_c[t]) or 0.0) for t in years},
            "z_h": {t: float(pl.value(z_h[t]) or 0) for t in years},
            "z_c": {t: float(pl.value(z_c[t]) or 0) for t in years},
        }

    def _build_plans(vals):
        """Build YearCapacityPlan list from extracted variable values."""
        plans = []
        total_capex = 0.0
        total_hw_capex = 0.0
        total_cp_capex = 0.0
        total_ext_cost = 0.0
        total_ext_hw_cost = 0.0

        cum_hw = 0
        cum_cp = 0

        for t in years:
            p_h = vals["x_h"][t]
            p_c = vals["x_c"][t]
            e_c = vals["y_c"][t]
            e_h = vals["y_h"][t]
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

            hw_capex_val = p_h * hw_price
            cp_capex_val = p_c * cp_price
            cash_cost_val = hw_capex_val + cp_capex_val + ext_hw_cost_val + ext_cp_cost_val

            hw_dev = abs(u_hw_p50 - hw_target_util) if hw_total_avail > 0 else 0.0
            cp_dev = abs(u_cp_p50 - cp_target_util) if cp_total_avail > 0 else 0.0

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
                idle_penalty=0.0,
                shortage_penalty=0.0,
                fixed_cost=float(vals["z_h"][t] * fixed_cost_hw + vals["z_c"][t] * fixed_cost_cp),
                total_objective=cash_cost_val,
                cash_cost=cash_cost_val,
                service_objective=hw_dev + cp_dev,
                hw_util_deviation=hw_dev,
                cp_util_deviation=cp_dev,
            ))

        return plans, total_capex, total_hw_capex, total_cp_capex, total_ext_cost, total_ext_hw_cost

    # ════════════════════════════════════════════════════════════════
    # STAGE 2: Add cash_cost ≤ 1.05 × Z_cost_star, minimize service objective
    # ════════════════════════════════════════════════════════════════
    # Only run stage 2 in cost_plus_service mode
    service_objective_val = 0.0
    if not is_cost_only and Z_cost_star > 0:
        prob2 = pl.LpProblem("Stage2_ServiceObjective", pl.LpMinimize)

        # Service objective: weighted utilization deviation (dimensionless)
        # weight_h = 1.0, weight_c = 1.0 (equal weighting)
        service_obj = pl.lpSum([U_h_up[t] + U_h_down[t] for t in years]
                               + [U_c_up[t] + U_c_down[t] for t in years])
        prob2 += service_obj

        # All common constraints
        for c in all_constraints:
            prob2 += c

        # Stage 2 cost constraint: cash_cost ≤ 1.05 × Z_cost_star
        prob2 += cash_cost <= 1.05 * Z_cost_star

        prob2.solve(solver)

        status2 = pl.LpStatus[prob2.status]
        feasible2 = status2 in ("Optimal", "Integer Feasible")

        if feasible2:
            service_objective_val = float(pl.value(prob2.objective) or 0.0)
        else:
            # Stage 2 infeasible: fall back to stage 1 solution
            pass

    # Extract the final solution (from whichever stage was used)
    vals = _extract_plan_values()
    plans, total_capex, total_hw_capex, total_cp_capex, total_ext_cost, total_ext_hw_cost = _build_plans(vals)

    return CapacityPlanResult(
        feasible=True,
        plans=plans,
        total_capex_wan=total_capex,
        total_hardware_capex=total_hw_capex,
        total_compute_capex=total_cp_capex,
        total_external_compute_cost=total_ext_cost,
        total_external_hardware_cost=total_ext_hw_cost,
        objective_value=Z_cost_star,
        solver_status=status1,
        stage1_cost_star=Z_cost_star,
        stage2_service_objective=service_objective_val,
        hardware_mode=hardware_mode,
    )


def optimize_both_modes(
    quantile_demand: dict[str, dict[str, list[float]]],
    config: dict[str, Any],
    scenario: str = "baseline",
) -> tuple[CapacityPlanResult, CapacityPlanResult]:
    """Run optimization in both modes and return (cost_plus_service, cost_only).

    cost_plus_service: two-stage optimization (cash cost → service objective)
    cost_only: single-stage (minimize cash cost only)
    """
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
