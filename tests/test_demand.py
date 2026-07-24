"""Tests for demand model calculations."""

import math

import numpy as np

from opc_resource.demand_model import (
    calculate_desk_demand,
    calculate_hardware_demand,
    calculate_compute_demand,
    calculate_soft_cost,
)
from opc_resource.random_utils import seeded_generator
from opc_resource.schemas import Enterprise

from .test_config import SAMPLE_CONFIG


class TestDemand:
    def test_desk_demand(self):
        assert calculate_desk_demand(100, 0.85) == 85
        assert calculate_desk_demand(0, 0.85) == 0
        assert calculate_desk_demand(1, 1.0) == 1

    def test_desk_demand_ceil(self):
        assert calculate_desk_demand(1, 0.85) == 1  # ceil(0.85) = 1

    def test_hardware_demand_robot_s3(self):
        """Robot S3: base 320 * robot_mult 2.0 = 640 (before noise)."""
        rng = seeded_generator(42)
        firm = Enterprise(
            enterprise_id=1, state="S3", sector="ROBOT",
            employees=30, enter_year=1, age=2, active=True,
        )
        demand = calculate_hardware_demand([firm], SAMPLE_CONFIG, rng)
        # Without noise would be 640
        assert demand > 400  # With log-normal noise

    def test_compute_demand_ai_s4(self):
        """AI S4: base 10000 * ai_mult 1.8 = 18000."""
        rng = seeded_generator(42)
        firm = Enterprise(
            enterprise_id=1, state="S4", sector="AI",
            employees=60, enter_year=1, age=2, active=True,
        )
        demand = calculate_compute_demand([firm], SAMPLE_CONFIG, rng)
        assert demand > 10000

    def test_inactive_firms_excluded(self):
        """Inactive firms should not contribute to demand (use no-noise call)."""
        active = Enterprise(1, "S3", "AI", 30, 1, 1, active=True)
        inactive = Enterprise(2, "S3", "AI", 30, 1, 1, active=False)

        # Without noise (rng=None), demand depends only on firms
        d_both = calculate_hardware_demand([active, inactive], SAMPLE_CONFIG, rng=None)
        d_only = calculate_hardware_demand([active], SAMPLE_CONFIG, rng=None)
        assert abs(d_both - d_only) < 0.01

    def test_soft_cost(self):
        cost = calculate_soft_cost(100, SAMPLE_CONFIG)
        assert cost == 12.0  # 100 * 0.12

    def test_soft_cost_zero(self):
        cost = calculate_soft_cost(0, SAMPLE_CONFIG)
        assert cost == 0.0
