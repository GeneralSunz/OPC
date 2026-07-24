"""Resource demand calculation functions."""

import math
from typing import Any

import numpy as np

from .random_utils import lognormal_multiplier
from .schemas import Enterprise


def calculate_desk_demand(employee_count: int, sharing_ratio: float) -> int:
    """Calculate desk demand from employee count."""
    return math.ceil(employee_count * sharing_ratio)


def calculate_hardware_demand(
    enterprises: list[Enterprise],
    config: dict[str, Any],
    rng: np.random.Generator | None = None,
) -> float:
    """Calculate total hardware hours demanded by all active enterprises."""
    res = config["resources"]["hardware"]
    total = 0.0
    for firm in enterprises:
        if not firm.active:
            continue
        base = res["base_hours_by_state"][firm.state]
        mult = config["sectors"][firm.sector]["hardware_multiplier"]
        noise = 1.0
        if rng is not None:
            noise = lognormal_multiplier(res["log_normal_std"], rng=rng).item()
        total += base * mult * noise
    return total


def calculate_compute_demand(
    enterprises: list[Enterprise],
    config: dict[str, Any],
    rng: np.random.Generator | None = None,
) -> float:
    """Calculate total GPU hours demanded by all active enterprises."""
    res = config["resources"]["compute"]
    total = 0.0
    for firm in enterprises:
        if not firm.active:
            continue
        base = res["base_gpu_hours_by_state"][firm.state]
        mult = config["sectors"][firm.sector]["compute_multiplier"]
        noise = 1.0
        if rng is not None:
            noise = lognormal_multiplier(res["log_normal_std"], rng=rng).item()
        total += base * mult * noise
    return total


def calculate_soft_cost(
    employee_count: int, config: dict[str, Any]
) -> float:
    """Calculate annual soft service cost."""
    rate = config["soft_cost"]["annual_cost_per_person_wan"]
    return employee_count * rate
