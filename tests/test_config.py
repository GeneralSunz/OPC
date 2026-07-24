"""Tests for config loading and validation."""

import copy
import os
import tempfile

import pytest
import yaml

from opc_resource.config import load_config, validate_config

SAMPLE_CONFIG = {
    "project": {"name": "Test", "years": 10, "simulations": 100, "random_seed": 42},
    "space": {
        "total_area_m2": 10000, "usable_ratio": 0.75,
        "workstation_area_ratio": 0.55, "area_per_desk_m2": 6.5,
        "desk_sharing_ratio": 0.85, "max_desks": 634,
        "desk_physical_capacity": 634,
        "desk_operational_utilization_limit": 0.90,
        "operation_mode": "physical",
    },
    "enterprise_states": {
        "S1": {"min_employees": 3, "max_employees": 8, "growth_mean": 0.05, "growth_std": 0.15},
        "S2": {"min_employees": 9, "max_employees": 20, "growth_mean": 0.08, "growth_std": 0.13},
        "S3": {"min_employees": 21, "max_employees": 50, "growth_mean": 0.12, "growth_std": 0.12},
        "S4": {"min_employees": 51, "max_employees": 100, "growth_mean": 0.15, "growth_std": 0.12},
        "S5": {"min_employees": 101, "max_employees": 200, "growth_mean": 0.08, "growth_std": 0.08},
    },
    "sectors": {
        "AI": {"name": "AI", "share": 0.40, "hardware_multiplier": 0.6, "compute_multiplier": 1.8},
        "EMBODIED": {"name": "Embodied", "share": 0.25, "hardware_multiplier": 1.5, "compute_multiplier": 1.4},
        "ROBOT": {"name": "Robot", "share": 0.25, "hardware_multiplier": 2.0, "compute_multiplier": 1.1},
        "QUANTUM": {"name": "Quantum", "share": 0.10, "hardware_multiplier": 0.5, "compute_multiplier": 0.5},
    },
    "transition_matrix_baseline": {
        "S1": [0.42, 0.30, 0.00, 0.00, 0.00, 0.28, 0.00],
        "S2": [0.08, 0.58, 0.22, 0.00, 0.00, 0.10, 0.02],
        "S3": [0.00, 0.07, 0.60, 0.22, 0.00, 0.07, 0.04],
        "S4": [0.00, 0.00, 0.06, 0.63, 0.20, 0.05, 0.06],
        "S5": [0.00, 0.00, 0.00, 0.05, 0.80, 0.04, 0.11],
    },
    "states_order": ["S1", "S2", "S3", "S4", "S5", "EXIT", "GRADUATE"],
    "recruitment": {
        "annual_targets": [30, 25, 22, 20, 18, 16, 14, 12, 10, 8],
        "initial_state_probabilities": {"S1": 0.85, "S2": 0.15, "S3": 0.0, "S4": 0.0, "S5": 0.0},
        "new_employee_triangular": {"S1": [3, 5, 8], "S2": [9, 12, 20]},
    },
    "capacity_policy": {
        "mode": "admission_control_only",
        "record_overflow": True,
    },
    "pipeline_policy": {
        "enabled": False,
        "min_s1_firms": 5,
        "min_s2_firms": 5,
        "graduation_priority": ["S5", "S4"],
    },
    "resources": {
        "desk": {"sharing_ratio": 0.85},
        "hardware": {
            "base_hours_by_state": {"S1": 100, "S2": 180, "S3": 320, "S4": 520, "S5": 800},
            "theoretical_hours_per_set": 3600, "availability_ratio": 0.90,
            "target_utilization": 0.70, "max_utilization": 0.90,
            "price_wan_per_set": 35, "log_normal_std": 0.25,
            "external_price_wan_per_hour": 0.00012,
            "minimum_self_supply_ratio": 0.0,
        },
        "compute": {
            "base_gpu_hours_by_state": {"S1": 500, "S2": 1500, "S3": 4000, "S4": 10000, "S5": 20000},
            "gpus_per_node": 8, "hours_per_day": 24, "days_per_year": 365,
            "availability_ratio": 0.90, "target_utilization": 0.75, "max_utilization": 0.90,
            "external_mode": "reserved_capacity",
            "price_wan_per_node": 150, "external_price_wan_per_gpu_hour": 0.00015,
            "log_normal_std": 0.35, "minimum_self_built_nodes": 0,
        },
    },
    "budget": {"equipment_cap_wan": 2000},
    "procurement": {
        "allowed_years": [1, 4, 7],
        "show_annual_comparison": True,
    },
    "optimization": {
        "p50_utilization_lower_bound": 0.50, "p50_utilization_upper_bound": 0.80,
        "p90_utilization_upper_bound": 0.90, "shortage_penalty_hardware": 1000,
        "shortage_penalty_compute": 1000, "idle_penalty_hardware": 1,
        "idle_penalty_compute": 1, "purchase_fixed_cost_hardware": 5,
        "purchase_fixed_cost_compute": 10, "mode": "cost_plus_service",
        "hardware_mode": "cost_only",
    },
    "soft_cost": {"annual_cost_per_person_wan": 0.12, "population_scope": "total_service"},
}


class TestConfig:
    def test_load_valid_config(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(SAMPLE_CONFIG, f)
            path = f.name
        try:
            cfg = load_config(path)
            assert cfg["project"]["years"] == 10
            assert cfg["budget"]["equipment_cap_wan"] == 2000
        finally:
            os.unlink(path)

    def test_validate_valid_config(self):
        errors = validate_config(SAMPLE_CONFIG)
        assert len(errors) == 0

    def test_validate_bad_transition_matrix(self):
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        cfg["transition_matrix_baseline"]["S1"] = [0.5, 0.3, 0.0, 0.0, 0.0, 0.1, 0.0]
        errors = validate_config(cfg)
        assert any("sums to" in e for e in errors)

    def test_validate_bad_sector_shares(self):
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        cfg["sectors"]["AI"]["share"] = 0.50
        errors = validate_config(cfg)
        assert any("sum to" in e for e in errors)

    def test_validate_negative_budget(self):
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        cfg["budget"]["equipment_cap_wan"] = -1
        errors = validate_config(cfg)
        assert any("positive" in e for e in errors)

    def test_validate_missing_key(self):
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        del cfg["budget"]
        errors = validate_config(cfg)
        assert any("budget" in e for e in errors)

    def test_validate_annual_targets_length(self):
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        cfg["recruitment"]["annual_targets"] = [10, 20]
        errors = validate_config(cfg)
        assert any("entries" in e for e in errors)
