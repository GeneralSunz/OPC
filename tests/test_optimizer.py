"""Tests for the PuLP capacity plan optimizer."""

import copy

from opc_resource.monte_carlo import run_monte_carlo
from opc_resource.optimizer import optimize_capacity_plan

from .test_config import SAMPLE_CONFIG


# Lower recruitment targets to keep desk demand within capacity
_LOW_RECRUITMENT_CFG = copy.deepcopy(SAMPLE_CONFIG)
_LOW_RECRUITMENT_CFG["recruitment"] = dict(_LOW_RECRUITMENT_CFG["recruitment"])
_LOW_RECRUITMENT_CFG["recruitment"]["annual_targets"] = [8, 6, 5, 4, 3, 3, 2, 2, 1, 1]


class TestOptimizer:
    def test_optimizer_returns_feasible_plan(self):
        """With feasible config, the optimizer should find a feasible plan."""
        cfg = _LOW_RECRUITMENT_CFG
        result = run_monte_carlo(cfg, "test", n_simulations=100, seed=42)
        plan = optimize_capacity_plan(result.quantiles, cfg)
        assert plan.feasible, f"Optimizer failed: {plan.infeasible_reason}"

    def test_optimizer_integer_purchases(self):
        cfg = _LOW_RECRUITMENT_CFG
        result = run_monte_carlo(cfg, "test", n_simulations=100, seed=42)
        plan = optimize_capacity_plan(result.quantiles, cfg)
        for p in plan.plans:
            assert isinstance(p.hardware_purchase, int)
            assert isinstance(p.compute_purchase, int)
            assert p.hardware_purchase >= 0
            assert p.compute_purchase >= 0

    def test_optimizer_budget_constraint(self):
        cfg = _LOW_RECRUITMENT_CFG
        result = run_monte_carlo(cfg, "test", n_simulations=100, seed=42)
        plan = optimize_capacity_plan(result.quantiles, cfg)
        assert plan.total_capex_wan <= 2000 + 1  # small tolerance

    def test_optimizer_stock_accumulation(self):
        cfg = _LOW_RECRUITMENT_CFG
        result = run_monte_carlo(cfg, "test", n_simulations=100, seed=42)
        plan = optimize_capacity_plan(result.quantiles, cfg)
        cum_hw = 0
        cum_cp = 0
        for p in plan.plans:
            cum_hw += p.hardware_purchase
            cum_cp += p.compute_purchase
            assert p.hardware_stock == cum_hw
            assert p.compute_stock == cum_cp

    def test_optimizer_p90_service_level(self):
        """Hardware and compute P90 demand should be covered."""
        cfg = _LOW_RECRUITMENT_CFG
        result = run_monte_carlo(cfg, "test", n_simulations=100, seed=42)
        plan = optimize_capacity_plan(result.quantiles, cfg)

        # Service capacity = available * max_utilization
        hw_service = 3600 * 0.90 * 0.90  # 2916
        cp_service = 8 * 24 * 365 * 0.90 * 0.90  # 56764.8 (max_util=0.90)

        for t, p in enumerate(plan.plans):
            hw_supply = p.hardware_stock * hw_service + p.external_hardware_hours
            cp_supply = p.compute_stock * cp_service + p.external_compute_gpu_hours

            hw_demand = result.quantiles["hardware_hours"]["P90"][t]
            cp_demand = result.quantiles["compute_gpu_hours"]["P90"][t]

            assert hw_supply + 1 >= hw_demand, (
                f"Year {p.year}: HW supply {hw_supply:.0f} < P90 demand {hw_demand:.0f}"
            )
            assert cp_supply + 1 >= cp_demand, (
                f"Year {p.year}: CP supply {cp_supply:.0f} < P90 demand {cp_demand:.0f}"
            )

    def test_optimizer_infeasible_with_high_demand(self):
        """With artificially low budget, should be potentially infeasible."""
        cfg = copy.deepcopy(_LOW_RECRUITMENT_CFG)
        cfg["budget"]["equipment_cap_wan"] = 1  # essentially no budget
        result = run_monte_carlo(cfg, "test", n_simulations=100, seed=42)
        plan = optimize_capacity_plan(result.quantiles, cfg)

        if plan.feasible:
            assert plan.total_capex_wan <= 1 + 0.1

    def test_known_feasible_solution(self):
        """Verify that a known feasible purchase plan passes the optimizer.

        Known feasible: Y1: HW5+CP3 (625万), Y4: HW1+CP2 (335万), Y7: CP2 (300万)
        Total: 1260万. Constraints: P90 util ≤ 90%, budget ≤ 2000万.
        """
        n_years = 10

        # HW service per set = 3600 × 0.90 × 0.90 = 2916
        # CP service per node = 8×24×365 × 0.90 × 0.90 = 56764.8
        #
        # Set P90 demands to REQUIRE at least the known stock schedule:
        #   Y1-3:  need 5 HW (13000/2916≈4.5), 3 CP (160000/56765≈2.8)
        #   Y4-6:  need 6 HW (16000/2916≈5.5), 5 CP (270000/56765≈4.8)
        #   Y7-10: need 6 HW (16000/2916≈5.5), 7 CP (380000/56765≈6.7)
        hw_demand_p90 = [13000]*3 + [16000]*3 + [16000]*4
        cp_demand_p90 = [160000]*3 + [270000]*3 + [380000]*4
        hw_demand_p50 = [int(v * 0.70) for v in hw_demand_p90]
        cp_demand_p50 = [int(v * 0.70) for v in cp_demand_p90]

        quantile_demand = {
            "hardware_hours": {"P90": hw_demand_p90, "P50": hw_demand_p50},
            "compute_gpu_hours": {"P90": cp_demand_p90, "P50": cp_demand_p50},
        }

        cfg = copy.deepcopy(SAMPLE_CONFIG)
        plan = optimize_capacity_plan(quantile_demand, cfg, "test")

        assert plan.feasible, (
            f"Known feasible solution rejected: {plan.infeasible_reason}"
        )

        # Budget constraint
        assert plan.total_capex_wan <= 2000 + 0.01, (
            f"CAPEX {plan.total_capex_wan:.2f} exceeds budget 2000"
        )

        # P90 utilization ≤ 90% for all years (within solver tolerance)
        for p in plan.plans:
            assert p.hardware_utilization_p90 <= 0.90 + 0.02, (
                f"Y{p.year} HW P90 util {p.hardware_utilization_p90:.1%} > 90%"
            )
            assert p.compute_utilization_p90 <= 0.90 + 0.02, (
                f"Y{p.year} CP P90 util {p.compute_utilization_p90:.1%} > 90%"
            )

        # Total hardware + compute stock must meet demand
        hw_service = 3600 * 0.90 * 0.90
        cp_service = 8 * 24 * 365 * 0.90 * 0.90
        for p in plan.plans:
            t = p.year - 1
            hw_supply = p.hardware_stock * hw_service + p.external_hardware_hours
            assert hw_supply + 1 >= hw_demand_p90[t], (
                f"Y{p.year}: HW supply {hw_supply:.0f} < P90 demand {hw_demand_p90[t]}"
            )
            cp_supply = p.compute_stock * cp_service + p.external_compute_gpu_hours
            assert cp_supply + 1 >= cp_demand_p90[t], (
                f"Y{p.year}: CP supply {cp_supply:.0f} < P90 demand {cp_demand_p90[t]}"
            )
