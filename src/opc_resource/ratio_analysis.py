"""Investment ratio analysis — clear four-component breakdown."""

from typing import Any

from .schemas import RatioResult


def calculate_soft_hardware_ratio(
    annual_quantiles: dict[str, dict[str, list[float]]],
    capacity_plan: Any,
    config: dict[str, Any],
) -> RatioResult | None:
    """Calculate investment ratios with clear denominators.

    Total resource input = Soft service + Hardware purchase + Self-build compute + External compute
    Each component's ratio = component / total
    Sum of all ratios = 1.0 (within floating point tolerance).

    Returns None if capacity_plan is infeasible (no valid plan to analyze).
    """
    if not getattr(capacity_plan, "feasible", False):
        return None

    n_years = config["project"]["years"]
    soft_cost_rate = config["soft_cost"]["annual_cost_per_person_wan"]

    # ── Soft cost (P50 employment) ──
    emp_p50 = annual_quantiles["employees"]["P50"]
    total_soft_p50 = sum(e * soft_cost_rate for e in emp_p50)

    # ── Equipment purchase costs (CAPEX, budget-constrained) ──
    hw_price = config["resources"]["hardware"]["price_wan_per_set"]
    cp_price = config["resources"]["compute"]["price_wan_per_node"]

    # ── External service costs (OPEX) ──
    ext_price_cp = config["resources"]["compute"]["external_price_wan_per_gpu_hour"]
    ext_price_hw = config["resources"]["hardware"].get(
        "external_price_wan_per_hour", 0.00012
    )

    total_hw_capex = 0.0
    total_cp_capex = 0.0
    total_ext_cp_cost = 0.0
    total_ext_hw_cost = 0.0

    for plan in capacity_plan.plans:
        total_hw_capex += plan.hardware_purchase * hw_price
        total_cp_capex += plan.compute_purchase * cp_price
        total_ext_cp_cost += plan.external_compute_gpu_hours * ext_price_cp
        total_ext_hw_cost += plan.external_hardware_hours * ext_price_hw

    # ── Total resource input ──
    total_input = total_soft_p50 + total_hw_capex + total_cp_capex + total_ext_cp_cost + total_ext_hw_cost

    # ── Component ratios (sum = 1.0) ──
    soft_ratio = total_soft_p50 / total_input if total_input > 0 else 0.0
    hw_ratio = total_hw_capex / total_input if total_input > 0 else 0.0
    self_build_cp_ratio = total_cp_capex / total_input if total_input > 0 else 0.0
    ext_cp_ratio = total_ext_cp_cost / total_input if total_input > 0 else 0.0

    # ── Hardware resource internal structure (excluding soft service) ──
    hard_total = total_hw_capex + total_cp_capex + total_ext_cp_cost + total_ext_hw_cost
    hw_internal_hw = total_hw_capex / hard_total if hard_total > 0 else 0.0
    hw_internal_cp = total_cp_capex / hard_total if hard_total > 0 else 0.0
    hw_internal_ext = (total_ext_cp_cost + total_ext_hw_cost) / hard_total if hard_total > 0 else 0.0

    return RatioResult(
        total_input_wan=total_input,
        soft_service_cost_wan=total_soft_p50,
        hardware_purchase_wan=total_hw_capex,
        self_build_compute_wan=total_cp_capex,
        external_compute_cost_wan=total_ext_cp_cost,
        external_hardware_cost_wan=total_ext_hw_cost,
        soft_ratio=soft_ratio,
        hardware_ratio=hw_ratio,
        self_build_compute_ratio=self_build_cp_ratio,
        external_compute_ratio=ext_cp_ratio,
        hardware_internal_hw_ratio=hw_internal_hw,
        hardware_internal_compute_ratio=hw_internal_cp,
        hardware_internal_external_ratio=hw_internal_ext,
    )
