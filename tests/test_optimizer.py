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

        Two-stage optimizer minimizes cash cost (CAPEX + external + fixed).
        When external is cheaper than CAPEX, optimizer uses external hours.
        P90 HW utilization can reach 100% when using pure external supply.
        """
        n_years = 10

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

        # Budget constraint (CAPEX only)
        assert plan.total_capex_wan <= 2000 + 0.01, (
            f"CAPEX {plan.total_capex_wan:.2f} exceeds budget 2000"
        )

        # Two-stage objectives
        assert plan.stage1_cost_star > 0, "Stage 1 should have positive cost"
        assert plan.hardware_mode == "cost_only", "Default hardware mode"

        # Compute P90 utilization ≤ 90% (reserved_capacity mode constraint)
        for p in plan.plans:
            assert p.compute_utilization_p90 <= 0.90 + 0.02, (
                f"Y{p.year} CP P90 util {p.compute_utilization_p90:.1%} > 90%"
            )

        # Total hardware + compute supply must meet P90 demand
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

    def test_two_stage_objective_decomposition(self):
        """Verify two-stage optimization correctly separates cash cost from service objective."""
        cfg = _LOW_RECRUITMENT_CFG
        result = run_monte_carlo(cfg, "test", n_simulations=100, seed=42)
        plan = optimize_capacity_plan(result.quantiles, cfg, "test")
        assert plan.feasible

        # Stage 1: Z_cost_star should be positive
        assert plan.stage1_cost_star > 0, "Stage 1 cost star should be positive"

        # Check per-year cash_cost decomposition
        for p in plan.plans:
            # cash_cost = hw_capex + cp_capex + ext_hw_cost + ext_cp_cost + fixed_cost
            computed_cash = (p.hw_capex + p.cp_capex + p.ext_hw_cost
                            + p.ext_cp_cost + p.fixed_cost)
            assert abs(computed_cash - p.cash_cost) < 0.01, (
                f"Y{p.year}: cash_cost mismatch {computed_cash} vs {p.cash_cost}"
            )
            # service_objective should be dimensionless (not in 万元)
            assert not (p.service_objective > 1e6 and p.cash_cost < 1e6), (
                f"Y{p.year}: service_objective {p.service_objective:.2f} looks like cost, not dimensionless"
            )
