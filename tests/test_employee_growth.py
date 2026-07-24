"""Tests for employee growth model."""

import json
import os
import tempfile

import numpy as np
import pytest
import yaml

from opc_resource.random_utils import seeded_generator
from opc_resource.enterprise_simulator import (
    create_new_enterprise,
    initialize_enterprises,
    simulate_one_path,
    total_employees,
    update_employees,
)
from opc_resource.schemas import Enterprise

from .test_config import SAMPLE_CONFIG


class TestEmployeeGrowth:
    def test_employees_are_integers(self):
        rng = seeded_generator(42)
        ent = create_new_enterprise(1, 100, SAMPLE_CONFIG, rng)
        assert isinstance(ent.employees, int)
        assert ent.employees > 0

    def test_employees_within_state_bounds(self):
        for state in ["S1", "S2"]:
            rng = seeded_generator(42)
            ent = create_new_enterprise(1, 100, SAMPLE_CONFIG, rng)
            cfg = SAMPLE_CONFIG["enterprise_states"][ent.state]
            assert cfg["min_employees"] <= ent.employees <= cfg["max_employees"]

    def test_update_employees(self):
        rng = seeded_generator(42)
        ent = Enterprise(
            enterprise_id=1, state="S3", sector="AI",
            employees=30, enter_year=1, age=2
        )
        new_emp = update_employees(ent, SAMPLE_CONFIG, rng)
        assert isinstance(new_emp, int)
        cfg = SAMPLE_CONFIG["enterprise_states"]["S3"]
        assert cfg["min_employees"] <= new_emp <= cfg["max_employees"]

    def test_total_employees(self):
        firms = [
            Enterprise(1, "S1", "AI", 5, 1, 1, active=True),
            Enterprise(2, "S2", "ROBOT", 15, 1, 1, active=True),
            Enterprise(3, "S1", "AI", 3, 1, 1, active=False),
        ]
        assert total_employees(firms) == 20

    def test_initialize_enterprises_count(self):
        rng = seeded_generator(42)
        firms = initialize_enterprises(SAMPLE_CONFIG, rng)
        n_target = SAMPLE_CONFIG["recruitment"]["annual_targets"][0]
        assert len(firms) == n_target

    def test_simulate_one_path_returns_correct_length(self):
        rng = seeded_generator(42)
        summaries, demands = simulate_one_path(SAMPLE_CONFIG, "test", rng)
        assert len(summaries) == 10
        assert len(demands) == 10
        assert all(s.year == i + 1 for i, s in enumerate(summaries))
        assert all(d.year == i + 1 for i, d in enumerate(demands))

    def test_simulate_non_negative_employees(self):
        rng = seeded_generator(42)
        summaries, _ = simulate_one_path(SAMPLE_CONFIG, "test", rng)
        for s in summaries:
            assert s.employee_count >= 0
            assert isinstance(s.employee_count, int)

    def test_deterministic_simulation(self):
        rng1 = seeded_generator(42)
        rng2 = seeded_generator(42)
        s1, d1 = simulate_one_path(SAMPLE_CONFIG, "test", rng1)
        s2, d2 = simulate_one_path(SAMPLE_CONFIG, "test", rng2)
        for i in range(10):
            assert s1[i].employee_count == s2[i].employee_count
            assert d1[i].desk_demand == d2[i].desk_demand

    def test_states_are_valid(self):
        rng = seeded_generator(42)
        valid_states = {"S1", "S2", "S3", "S4", "S5"}
        summaries, _ = simulate_one_path(SAMPLE_CONFIG, "test", rng)
        for s in summaries:
            for state in s.state_counts:
                assert state in valid_states
