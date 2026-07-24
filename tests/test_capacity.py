"""Tests for capacity calculations."""

from opc_resource.capacity import (
    calculate_space_capacity,
    calculate_hardware_capacity,
    calculate_compute_capacity,
    calculate_utilization,
)

from .test_config import SAMPLE_CONFIG


class TestCapacity:
    def test_space_capacity(self):
        cap = calculate_space_capacity(SAMPLE_CONFIG)
        assert cap["max_desks"] == 634
        assert cap["max_employees"] == 745  # int(634/0.85)

    def test_hardware_capacity(self):
        cap = calculate_hardware_capacity(SAMPLE_CONFIG)
        assert cap["theoretical_hours"] == 3600
        assert cap["available_hours"] == 3240  # 3600 * 0.90
        assert cap["service_hours"] == 2916  # 3240 * 0.90 (max_util, not target)
        assert abs(cap["target_utilization"] - 0.70) < 1e-6
        assert cap["price_wan_per_set"] == 35

    def test_compute_capacity(self):
        cap = calculate_compute_capacity(SAMPLE_CONFIG)
        assert cap["theoretical_gpu_hours"] == 8 * 24 * 365  # 70080
        assert cap["available_gpu_hours"] == 70080 * 0.90  # 63072
        assert abs(cap["service_gpu_hours"] - 56764.8) < 1  # 63072 * 0.90 (max_util)
        assert abs(cap["target_utilization"] - 0.75) < 1e-6
        assert cap["price_wan_per_node"] == 150

    def test_utilization(self):
        u = calculate_utilization(1000, 10, 200)
        assert abs(u - 0.50) < 1e-6

    def test_utilization_zero_stock(self):
        u = calculate_utilization(1000, 0, 200)
        assert u == 0.0

    def test_utilization_capped(self):
        u = calculate_utilization(1000, 1, 200)
        assert u <= 2.0  # capped at 200%
