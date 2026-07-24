"""Space, hardware, and compute capacity calculations.
Clear three-tier definitions:
  Tier 1 — Theoretical: maximum possible under ideal conditions
  Tier 2 — Available: theoretical × availability_ratio (physical uptime)
  Tier 3 — Service (max): available × max_utilization (planning constraint)
Tier 3 is the hard constraint for P90 service level.
Target utilization (Tier 4 concept) is only used in objective function idle penalty.
"""

from typing import Any


def calculate_space_capacity(config: dict[str, Any]) -> dict:
    """Calculate maximum desks and serviceable employees.

    Returns both physical and operational (robust) capacity levels:
      - Physical: the absolute max desks (634) → max_employees (745)
      - Operational: floor(physical * operational_limit) → robust_employees
    """
    import math
    s = config["space"]
    total_area = s["total_area_m2"]
    usable_ratio = s["usable_ratio"]
    ws_ratio = s["workstation_area_ratio"]
    area_per_desk = s["area_per_desk_m2"]
    sharing_ratio = s["desk_sharing_ratio"]

    desk_area = total_area * usable_ratio * ws_ratio
    max_desks = int(desk_area / area_per_desk)
    # Physical capacity
    physical_desks = s.get("desk_physical_capacity", max_desks)
    max_employees = int(physical_desks / sharing_ratio)

    # Operational (robust) capacity
    operational_limit = s.get("desk_operational_utilization_limit", 0.90)
    operational_desks = int(physical_desks * operational_limit)
    # Robust employee capacity: max N such that ceil(sharing_ratio * N) <= operational_desks
    robust_employees = int(operational_desks / sharing_ratio)
    while math.ceil(robust_employees * sharing_ratio) > operational_desks and robust_employees > 0:
        robust_employees -= 1
    while math.ceil((robust_employees + 1) * sharing_ratio) <= operational_desks:
        robust_employees += 1

    return {
        "max_desks": max_desks,
        "physical_desks": physical_desks,
        "max_employees": max_employees,
        "operational_desks": operational_desks,
        "operational_limit": operational_limit,
        "robust_employees": robust_employees,
        "desk_area_sqm": desk_area,
        "sharing_ratio": sharing_ratio,
    }


def calculate_hardware_capacity(config: dict[str, Any]) -> dict:
    """Calculate hardware per-set capacities with clear tier separation."""
    hw = config["resources"]["hardware"]
    theoretical = hw["theoretical_hours_per_set"]
    available = theoretical * hw["availability_ratio"]
    # Service capacity = available × max_utilization (P90 service hard constraint)
    max_util = hw.get("max_utilization", 0.90)
    service = available * max_util
    # Target utilization (for objective function only, NOT capacity reduction)
    target_util = hw.get("target_utilization", 0.70)

    return {
        "theoretical_hours": theoretical,
        "available_hours": available,
        "service_hours": service,
        "max_utilization": max_util,
        "target_utilization": target_util,
        "price_wan_per_set": hw["price_wan_per_set"],
    }


def calculate_compute_capacity(config: dict[str, Any]) -> dict:
    """Calculate compute per-node capacities with clear tier separation."""
    cp = config["resources"]["compute"]
    theoretical = cp["gpus_per_node"] * cp["hours_per_day"] * cp["days_per_year"]
    available = theoretical * cp["availability_ratio"]
    max_util = cp.get("max_utilization", 0.90)
    service = available * max_util
    target_util = cp.get("target_utilization", 0.75)

    return {
        "theoretical_gpu_hours": theoretical,
        "available_gpu_hours": available,
        "service_gpu_hours": service,
        "max_utilization": max_util,
        "target_utilization": target_util,
        "price_wan_per_node": cp["price_wan_per_node"],
    }


def calculate_utilization(
    demand: float,
    stock: int,
    capacity_per_unit: float,
) -> float:
    """Calculate utilization rate (capped at 2.0 to show overshoot)."""
    if stock <= 0 or capacity_per_unit <= 0:
        return 0.0
    total_capacity = stock * capacity_per_unit
    if total_capacity <= 0:
        return 0.0
    rate = demand / total_capacity
    return min(rate, 2.0)


def get_active_capacity(
    config: dict,
    mode: str | None = None,
) -> dict:
    """Get active capacity limits based on operation mode.

    physical mode: active_capacity_desks=634, active_capacity_employees=745
    robust  mode: active_capacity_desks=570, active_capacity_employees=670

    Returns dict with active_capacity_desks, active_capacity_employees,
    and the raw space capacity info for reference.
    """
    space_cap = calculate_space_capacity(config)
    if mode is None:
        mode = config.get("space", {}).get("operation_mode", "physical")

    if mode == "robust":
        active_capacity_desks = space_cap["operational_desks"]
        active_capacity_employees = space_cap["robust_employees"]
    else:
        active_capacity_desks = space_cap["physical_desks"]
        active_capacity_employees = space_cap["max_employees"]

    return {
        "active_capacity_desks": active_capacity_desks,
        "active_capacity_employees": active_capacity_employees,
        "mode": mode,
        "physical_desks": space_cap["physical_desks"],
        "max_employees": space_cap["max_employees"],
        "operational_desks": space_cap["operational_desks"],
        "robust_employees": space_cap["robust_employees"],
        "sharing_ratio": space_cap["sharing_ratio"],
    }
