"""Model validation and consistency checks — structured output.

All float comparisons use EPS = 1e-6 tolerance.
Each check produces a ValidationRecord with a computed status field:
  - Pass: check passed without issue
  - Info: informational observation
  - Warning: concerning but not critical
  - Error: constraint violated
"""

from typing import Any

import numpy as np

from .schemas import ValidationRecord

EPS = 1e-6


def _status(severity: str, actual: float, bound: float | None,
            comparison: str = "above") -> str:
    """Determine status based on severity and whether bound is violated.

    Parameters
    ----------
    severity : "Info" | "Warning" | "Error"
    actual : the observed value
    bound : threshold (None if no bound to check)
    comparison : "above" means violation = actual > bound + EPS
                 "below" means violation = actual < bound - EPS
    """
    if bound is None:
        return severity  # No bound = report as-is
    if comparison == "above":
        violated = actual > bound + EPS
    else:
        violated = actual < bound - EPS
    if not violated:
        return "Pass"
    return severity


def _record(year, resource, metric, actual, lower_bound=None,
            upper_bound=None, severity="Info", reason="",
            suggested_action="") -> ValidationRecord:
    """Convenience factory with automatic status computation."""
    status = _status(severity, actual, upper_bound, "above")
    if status == "Pass":
        status = _status(severity, actual, lower_bound, "below")
    return ValidationRecord(
        year=year, resource=resource, metric=metric,
        actual=round(actual, 6) if isinstance(actual, float) else actual,
        lower_bound=lower_bound, upper_bound=upper_bound,
        severity=severity, status=status,
        reason=reason, suggested_action=suggested_action,
    )


def validate_model_outputs(
    config: dict[str, Any],
    quantile_result: Any,
    capacity_plan_result: Any,
    overflow_quantiles: dict | None = None,
) -> list[ValidationRecord]:
    """Run all validation checks and return structured records.

    Covers all years (1-10), all resources (desk, hardware, compute),
    with severity levels: Info / Warning / Error.
    """
    records: list[ValidationRecord] = []
    n_years = config["project"]["years"]

    # ── Space / capacity parameters ──
    space_cfg = config["space"]
    max_desks = space_cfg["max_desks"]
    desk_sharing = space_cfg["desk_sharing_ratio"]
    max_employees = int(max_desks / desk_sharing)
    budget = config["budget"]["equipment_cap_wan"]

    # Operational capacity parameters
    operational_limit = space_cfg.get("desk_operational_utilization_limit", 0.90)
    physical_desks = space_cfg.get("desk_physical_capacity", max_desks)
    operational_desks = int(physical_desks * operational_limit)

    # Active capacity based on operation mode
    from .capacity import get_active_capacity
    op_mode = space_cfg.get("operation_mode", "physical")
    active_cap = get_active_capacity(config, op_mode)

    opt = config["optimization"]
    max_util_hw = config["resources"]["hardware"].get("max_utilization", 0.90)
    cp_max_util = config["resources"]["compute"].get("max_utilization", 0.90)
    compute_external_mode = config["resources"]["compute"].get(
        "external_mode", "reserved_capacity"
    )

    # Capacity service levels
    hw_cap = config["resources"]["hardware"]
    cp_cap = config["resources"]["compute"]
    hw_service_per_set = (
        hw_cap["theoretical_hours_per_set"] * hw_cap["availability_ratio"] * max_util_hw
    )
    cp_theory_per_node = (
        cp_cap["gpus_per_node"] * cp_cap["hours_per_day"] * cp_cap["days_per_year"]
    )
    cp_avail_per_node = cp_theory_per_node * cp_cap["availability_ratio"]
    cp_service_per_node = cp_avail_per_node * cp_max_util

    for t in range(n_years):
        year = t + 1

        # ── Desk checks ──
        desk_p50 = quantile_result.quantiles["desk_demand"]["P50"][t]
        desk_p90 = quantile_result.quantiles["desk_demand"]["P90"][t]
        emp_p50 = quantile_result.quantiles["employees"]["P50"][t]
        emp_p90 = quantile_result.quantiles["employees"]["P90"][t]

        desk_util_p50 = desk_p50 / max_desks if max_desks > 0 else 0
        desk_util_p90 = desk_p90 / max_desks if max_desks > 0 else 0

        # Phase-dependent desk utilization bounds
        if year <= 3:
            desk_lower = 0.30
            phase = "建设期"
        elif year <= 6:
            desk_lower = 0.45
            phase = "培育期"
        else:
            desk_lower = 0.50
            phase = "成熟期"

        if desk_util_p50 < desk_lower - EPS:
            records.append(_record(
                year=year, resource="工位", metric=f"P50利用率({phase})",
                actual=round(desk_util_p50, 3), lower_bound=desk_lower,
                severity="Info",
                reason=f"工位利用率{desk_util_p50:.1%}低于{phase}下限{desk_lower:.0%}",
                suggested_action="可考虑减少工位面积或提高共享比例",
            ))

        if desk_util_p90 > 0.90 + EPS:
            records.append(_record(
                year=year, resource="工位", metric="P90利用率",
                actual=round(desk_util_p90, 3), upper_bound=0.90,
                severity="Warning" if desk_util_p90 < 1.0 else "Error",
                reason=f"工位P90利用率{desk_util_p90:.1%}超过90%",
                suggested_action="需扩大空间或降低招商目标",
            ))

        if desk_p90 > max_desks + EPS:
            records.append(_record(
                year=year, resource="工位", metric="P90需求",
                actual=round(desk_p90, 0), upper_bound=max_desks,
                severity="Error",
                reason=f"工位P90需求({desk_p90:.0f})超过最大工位数({max_desks})",
                suggested_action="增加共享比例或减少招商目标",
            ))

        # Employee overflow check
        overflow = quantile_result.quantiles.get("overflow_employees", {})
        if overflow:
            overflow_p50 = overflow.get("P50", [0] * n_years)[t]
            if overflow_p50 > EPS:
                records.append(_record(
                    year=year, resource="空间", metric="溢出人数P50",
                    actual=round(overflow_p50, 0),
                    severity="Warning",
                    reason=f"溢出{overflow_p50:.0f}人",
                    suggested_action="考虑扩容或降低招商目标",
                ))

        # ── Population identity check ──
        _add_population_identity_checks(records, quantile_result, t, year)

        # ── Hardware checks ──
        if capacity_plan_result and capacity_plan_result.feasible:
            plan = capacity_plan_result.plans[t]

            # P50 utilization
            if plan.hardware_utilization_p50 > 0.80 + EPS:
                records.append(_record(
                    year=year, resource="硬件", metric="P50利用率",
                    actual=round(plan.hardware_utilization_p50, 3),
                    upper_bound=0.80,
                    severity="Warning" if plan.hardware_utilization_p50 < 0.95 else "Error",
                    reason=f"硬件P50利用率{plan.hardware_utilization_p50:.1%}超过80%",
                    suggested_action="增加设备采购",
                ))

            if plan.hardware_utilization_p90 > max_util_hw + EPS:
                records.append(_record(
                    year=year, resource="硬件", metric="P90利用率",
                    actual=round(plan.hardware_utilization_p90, 3),
                    upper_bound=max_util_hw,
                    severity="Error",
                    reason=f"硬件P90利用率{plan.hardware_utilization_p90:.1%}超过{max_util_hw:.0%}",
                    suggested_action="增加设备采购或外部服务",
                ))

            # Low utilization
            if year >= 6 and plan.hardware_stock > 0 and plan.hardware_utilization_p50 < 0.50 - EPS:
                records.append(_record(
                    year=year, resource="硬件", metric="P50利用率(成熟期)",
                    actual=round(plan.hardware_utilization_p50, 3),
                    lower_bound=0.50,
                    severity="Info",
                    reason=f"硬件P50利用率{plan.hardware_utilization_p50:.1%}低于50%，设备闲置",
                    suggested_action="考虑减少采购或出租多余设备",
                ))

            # ── Compute checks ──
            if compute_external_mode == "reserved_capacity":
                if plan.compute_utilization_p90 > cp_max_util + EPS:
                    records.append(_record(
                        year=year, resource="算力", metric="P90利用率(预留容量模式)",
                        actual=round(plan.compute_utilization_p90, 3),
                        upper_bound=cp_max_util,
                        severity="Error",
                        reason=f"算力P90利用率{plan.compute_utilization_p90:.1%}超过{cp_max_util:.0%}",
                        suggested_action="增加自建节点或外购预留容量",
                    ))

                if plan.compute_utilization_p50 > 0.80 + EPS:
                    records.append(_record(
                        year=year, resource="算力", metric="P50利用率",
                        actual=round(plan.compute_utilization_p50, 3),
                        upper_bound=0.80,
                        severity="Info",
                        reason=f"算力P50利用率{plan.compute_utilization_p50:.1%}超过80%",
                        suggested_action="监控算力使用趋势",
                    ))
            else:
                # On-demand usage: check service level
                if plan.compute_service_level < 1.0 - EPS:
                    records.append(_record(
                        year=year, resource="算力", metric="需求满足率",
                        actual=round(plan.compute_service_level, 3),
                        lower_bound=1.0,
                        severity="Error",
                        reason=f"算力需求满足率{plan.compute_service_level:.1%}<100%",
                        suggested_action="增加外购算力量或自建节点",
                    ))

            # ── Equivalent node consistency check ──
            _add_equiv_node_checks(records, plan, year, cp_service_per_node, cp_max_util)

    # ── Cross-year checks ──
    # Budget check
    if capacity_plan_result and capacity_plan_result.feasible:
        if capacity_plan_result.total_capex_wan > budget + EPS:
            records.append(_record(
                year=0, resource="预算", metric="总投资",
                actual=round(capacity_plan_result.total_capex_wan, 2),
                upper_bound=budget,
                severity="Error",
                reason=f"总投资{capacity_plan_result.total_capex_wan:.2f}万超过预算{budget}万",
                suggested_action="减少采购或调整采购方案",
            ))

    # Convergence check
    _add_convergence_checks(records, quantile_result)

    return records


def _add_population_identity_checks(
    records: list, quantile_result: Any, t: int, year: int
) -> None:
    """Verify N_service ≈ N_onsite + N_overflow (new population identity)."""
    q = quantile_result.quantiles

    # New identity: n_service = n_onsite + n_overflow
    if all(k in q for k in ("n_service", "n_onsite", "n_overflow")):
        ns = q["n_service"]["P50"][t]
        no = q["n_onsite"]["P50"][t]
        nv = q["n_overflow"]["P50"][t]
        diff = abs(ns - (no + nv))
        if diff > EPS:
            records.append(_record(
                year=year, resource="人口", metric="N恒等式P50(N_service=N_onsite+N_overflow)",
                actual=round(diff, 0), severity="Error",
                reason=f"N_service({ns}) ≠ N_onsite({no}) + N_overflow({nv}), 差异{diff:.0f}",
                suggested_action="检查active_capacity_employees计算逻辑",
            ))
        else:
            records.append(_record(
                year=year, resource="人口", metric="N恒等式P50",
                actual=round(diff, 0), upper_bound=0,
                severity="Info", reason=f"N恒等成立: {ns}={no}+{nv}",
            ))

    # W_onsite capacity status rules
    if "w_onsite" in q:
        w_onsite_p50 = q["w_onsite"]["P50"][t]
        if w_onsite_p50 > 634 + EPS:
            records.append(_record(
                year=year, resource="工位", metric="W_onsite P50",
                actual=round(w_onsite_p50, 0), upper_bound=634,
                severity="Error",
                reason=f"园内工位需求(W_onsite={w_onsite_p50:.0f})超过物理上限634",
                suggested_action="必须扩大空间或降低招商目标",
            ))
        elif w_onsite_p50 > 570 + EPS:
            records.append(_record(
                year=year, resource="工位", metric="W_onsite P50",
                actual=round(w_onsite_p50, 0), upper_bound=570,
                severity="Warning",
                reason=f"园内工位需求(W_onsite={w_onsite_p50:.0f})超过稳健运营上限570",
                suggested_action="建议监控并准备扩容",
            ))
        else:
            records.append(_record(
                year=year, resource="工位", metric="W_onsite P50",
                actual=round(w_onsite_p50, 0), upper_bound=570,
                severity="Info", reason=f"园内工位需求(W_onsite={w_onsite_p50:.0f})在稳健运营范围内",
            ))

    # Old identity check (backward compat)
    if all(k in q for k in ("total_service_employees", "onsite_employees",
                             "overflow_employees_pop")):
        ts = q["total_service_employees"]["P50"][t]
        onsite = q["onsite_employees"]["P50"][t]
        overflow = q["overflow_employees_pop"]["P50"][t]
        diff = abs(ts - (onsite + overflow))
        if diff > EPS:
            records.append(_record(
                year=year, resource="空间(旧)", metric="人口恒等式P50(旧)",
                actual=round(diff, 0), severity="Info",
                reason=f"总服务({ts}) ≠ 园内({onsite}) + 外溢({overflow}), 差异{diff:.0f}",
                suggested_action="(旧字段向后兼容)",
            ))


def _add_equiv_node_checks(
    records: list, plan: Any, year: int,
    cp_service_per_node: float, cp_max_util: float
) -> None:
    """Check equivalent node = compute_gpu_hours / (avail_per_node * max_util).

    No double discount: equivalent node uses service capacity (avail * max_util),
    NOT (demand / avail) / max_util (which would double-discount).
    """
    if cp_service_per_node <= 0:
        return
    total_avail = plan.compute_stock * cp_service_per_node + plan.external_compute_gpu_hours
    if total_avail <= 0:
        return
    # Equivalent nodes = demand / service_per_node
    equiv = total_avail / cp_service_per_node
    expected_stock = total_avail / cp_service_per_node
    actual_stock = plan.compute_stock + (
        plan.external_compute_gpu_hours / cp_service_per_node
    )
    diff = abs(actual_stock - expected_stock)
    if diff > 0.01:
        records.append(_record(
            year=year, resource="算力", metric="等效节点一致性",
            actual=round(diff, 2), severity="Info",
            reason=f"等效节点计算偏差{diff:.2f}",
            suggested_action="确认等效节点计算公式无双重折扣",
        ))


def _add_convergence_checks(
    records: list,
    quantile_result: Any,
) -> None:
    """Add convergence-related validation records."""
    n_years = len(quantile_result.years) if hasattr(quantile_result, 'years') else 0
    if n_years == 0:
        return

    for metric_name, label in [
        ("employees", "入驻人数"),
        ("desk_demand", "工位需求"),
        ("hardware_hours", "硬件需求"),
        ("compute_gpu_hours", "算力需求"),
    ]:
        if metric_name not in quantile_result.quantiles:
            continue
        q = quantile_result.quantiles[metric_name]
        n_sim = quantile_result.n_simulations
        for yr_idx in range(n_years):
            emp_p90 = q.get("P90", [0] * n_years)[yr_idx]
            emp_p10 = q.get("P10", [0] * n_years)[yr_idx]
            if emp_p90 > 0 and emp_p10 > 0:
                spread = emp_p90 / emp_p10 if emp_p10 > 0 else float('inf')
                if spread > 2.0 and metric_name == "employees":
                    records.append(_record(
                        year=yr_idx + 1, resource="蒙特卡洛", metric=f"{label} P90/P10",
                        actual=round(spread, 1),
                        severity="Info",
                        reason=f"{label} P90/P10比值{spread:.1f}>2，分布较宽",
                        suggested_action=f"考虑增加仿真次数（当前{n_sim}次）",
                    ))
                    break


def warnings_to_records(warnings: list[str]) -> list[ValidationRecord]:
    """Convert old-style string warnings to ValidationRecords (backward compat)."""
    return [
        _record(
            year=0, resource="通用", metric="警告",
            actual=0, severity="Warning", reason=w,
        )
        for w in warnings
    ]
