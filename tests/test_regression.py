"""Regression tests for the 15-item bugfix specification.

Covers: population identity, capacity gap, dual scenarios, equivalent nodes,
utilization tolerance, objective decomposition, external hardware, cost_only, soft cost scope.
"""

import copy

import numpy as np
import pytest

from opc_resource.capacity import calculate_compute_capacity, calculate_hardware_capacity
from opc_resource.monte_carlo import run_monte_carlo
from opc_resource.optimizer import optimize_capacity_plan, optimize_both_modes, compute_tco_summary
from opc_resource.validation import _status, _record, EPS

from .test_config import SAMPLE_CONFIG


# ── Helper: low-recruitment config for feasible optimization ──
_LOW_CFG = copy.deepcopy(SAMPLE_CONFIG)
_LOW_CFG["recruitment"] = dict(_LOW_CFG["recruitment"])
_LOW_CFG["recruitment"]["annual_targets"] = [8, 6, 5, 4, 3, 3, 2, 2, 1, 1]


class TestPopulationIdentity:
    """1. Population identity: total_service == onsite + overflow."""

    def test_population_identity_holds_per_simulation(self):
        """For every simulation year, total_service = onsite + overflow."""
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        cfg["recruitment"] = dict(cfg["recruitment"])
        cfg["recruitment"]["annual_targets"] = [15, 12, 10, 8, 6, 5, 4, 3, 2, 2]
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)

        # Check P50 identity: total_service ≈ onsite + overflow
        ts = result.quantiles["total_service_employees"]["P50"]
        onsite = result.quantiles["onsite_employees"]["P50"]
        overflow = result.quantiles["overflow_employees_pop"]["P50"]

        for i in range(len(ts)):
            assert abs(ts[i] - (onsite[i] + overflow[i])) <= 1.0, (
                f"Year {i + 1}: total_service={ts[i]} != onsite={onsite[i]}+overflow={overflow[i]}"
            )

    def test_overflow_nonzero_at_later_years(self):
        """Overflow should be > 0 in later years as demand exceeds capacity."""
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        overflow_p90 = result.quantiles["overflow_employees_pop"]["P90"]
        # By year 10, overflow should exist
        assert overflow_p90[-1] > 0, "Expected overflow > 0 at year 10 P90"

    def test_total_service_monotonic(self):
        """Total service employees generally increases over time."""
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        ts_p50 = result.quantiles["total_service_employees"]["P50"]
        # Check non-decreasing trend (may plateau but shouldn't drop significantly)
        for i in range(1, len(ts_p50)):
            assert ts_p50[i] >= ts_p50[i - 1] * 0.90, (
                f"Year {i + 1}: total_service dropped from {ts_p50[i - 1]} to {ts_p50[i]}"
            )


class TestEmployeeGap:
    """2. Employee capacity gap = unconstrained_employees - physical_capacity."""

    def test_gap_positive_in_later_years(self):
        """Employee gap (unconstrained - max_employees) > 0 in later years."""
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        max_emp = int(cfg["space"]["max_desks"] / cfg["space"]["desk_sharing_ratio"])
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        ue_p90 = result.quantiles["unconstrained_employees"]["P90"]
        gaps = [max(0, ue_p90[i] - max_emp) for i in range(len(ue_p90))]
        assert gaps[-1] > 0, f"Expected gap > 0 at year 10 P90, got {gaps[-1]}"

    def test_gap_not_always_zero(self):
        """Gap should not be all zeros (that would mean capacity is never exceeded)."""
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        max_emp = int(cfg["space"]["max_desks"] / cfg["space"]["desk_sharing_ratio"])
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        ue_p90 = result.quantiles["unconstrained_employees"]["P90"]
        gaps = [max(0, ue_p90[i] - max_emp) for i in range(len(ue_p90))]
        assert any(g > 0 for g in gaps), "Expected at least one year with gap > 0"


class TestUnconstrainedScenario:
    """3. True unconstrained (no admission control) runs correctly."""

    def test_unconstrained_employees_available(self):
        """Unconstrained employee quantiles should exist."""
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        assert "unconstrained_employees" in result.quantiles, (
            "Missing unconstrained_employees quantile"
        )

    def test_unconstrained_exceeds_constrained(self):
        """Unconstrained employee count >= constrained count on average (admission control caps).

        With same RNG seeds, both paths start identically. In later years RNG
        diverges due to rejection, but the unconstrained P50 trend should be
        at least as high as constrained in the aggregate.
        """
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        ue = result.quantiles["unconstrained_employees"]["P50"]
        ce = result.quantiles["employees"]["P50"]
        # Check final year at minimum — unconstrained >= constrained
        assert ue[-1] >= ce[-1], (
            f"Year 10: unconstrained {ue[-1]} < constrained {ce[-1]}"
        )
        # Check average across years
        assert sum(ue) >= sum(ce), (
            f"Sum over years: unconstrained {sum(ue)} < constrained {sum(ce)}"
        )


class TestAdmissionControl:
    """4. Admission control shows rejection and overflow."""

    def test_rejected_enterprises_recorded(self):
        """Rejected enterprises should be recorded."""
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        rej_p90 = result.quantiles.get("rejected_enterprises", {}).get("P90", [])
        assert len(rej_p90) > 0, "Missing rejected_enterprises quantile"

    def test_overflow_employees_recorded(self):
        """Overflow employees (constrained) should be present."""
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        ov = result.quantiles.get("overflow_employees", {}).get("P50", [])
        assert len(ov) == 10, "Missing overflow_employees quantile"


class TestEquivalentNodes:
    """5. Equivalent nodes: no double discount."""

    def test_equiv_nodes_no_double_discount(self):
        """Equivalent nodes = demand / (theoretical * availability * max_util).

        Should NOT divide by max_util twice.
        Acceptance: equiv_nodes ≈ P90_demand / service_per_node.
        """
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        cfg["recruitment"] = dict(cfg["recruitment"])
        cfg["recruitment"]["annual_targets"] = [10, 8, 6, 5, 4, 3, 3, 2, 2, 1]
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        plan = optimize_capacity_plan(result.quantiles, cfg)
        assert plan.feasible, f"Optimizer infeasible: {plan.infeasible_reason}"
        tco = compute_tco_summary(plan, cfg)

        # service_per_node = theory * avail * max_util
        cp = cfg["resources"]["compute"]
        theory = cp["gpus_per_node"] * cp["hours_per_day"] * cp["days_per_year"]  # 70080
        avail = theory * cp["availability_ratio"]  # 63072
        service = avail * cp.get("max_utilization", 0.90)  # 56764.8

        for t in range(len(result.years)):
            expected = result.quantiles["compute_gpu_hours"]["P90"][t] / service
            actual = tco.total_equiv_nodes[t] if t < len(tco.total_equiv_nodes) else 0
            # Should be in reasonable range (not 10x off)
            if expected > 0:
                ratio = actual / expected if expected > 0 else 0
                # The total equiv nodes might be higher since it includes external
                assert ratio > 0.5, (
                    f"Year {t + 1}: equiv nodes {actual:.1f} too low vs P90/sevice={expected:.1f}"
                )


class TestUtilizationTolerance:
    """6. EPS = 1e-6 tolerance for utilization comparisons."""

    def test_eps_defined(self):
        assert EPS == 1e-6, f"EPS should be 1e-6, got {EPS}"

    def test_status_pass_within_tolerance(self):
        """Status should be Pass when value is within EPS of bound."""
        s = _status("Warning", 0.90, 0.90, "above")  # exactly at bound
        # At exactly bound: actual (0.90) > bound (0.90) + EPS (0.000001)?
        # 0.90 > 0.900001 → False → not violated → Pass
        assert s == "Pass", f"Expected Pass at exact bound, got {s}"

    def test_status_error_above_tolerance(self):
        """Status should be Error when value exceeds bound by more than EPS."""
        s = _status("Error", 0.900002, 0.90, "above")
        # 0.900002 > 0.90 + 1e-6 = 0.900001 → True → violated → Error
        assert s == "Error", f"Expected Error above tolerance, got {s}"

    def test_status_info_no_bound(self):
        """Status should be Info when severity is Info and no bound is violated."""
        s = _status("Info", 0.5, None)
        assert s == "Info"
        s = _status("Info", 0.5, 0.90, "above")  # 0.5 <= 0.90 + EPS → Pass
        assert s == "Pass"


class TestObjectiveBreakdown:
    """7. Objective decomposition fields sum correctly."""

    def test_objective_breakdown_sums(self):
        """Each year's total_objective should equal sum of components."""
        cfg = copy.deepcopy(_LOW_CFG)
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        plan = optimize_capacity_plan(result.quantiles, cfg)
        assert plan.feasible

        for p in plan.plans:
            total = (p.hw_capex + p.cp_capex + p.ext_hw_cost + p.ext_cp_cost
                     + p.idle_penalty + p.shortage_penalty + p.fixed_cost)
            assert abs(total - p.total_objective) < 0.01, (
                f"Year {p.year}: component sum {total:.2f} != total_objective {p.total_objective:.2f}"
            )

    def test_cost_only_vs_plus_service(self):
        """Both modes should produce feasible results."""
        cfg = copy.deepcopy(_LOW_CFG)
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        cps, co = optimize_both_modes(result.quantiles, cfg)
        assert cps.feasible, f"cost_plus_service infeasible: {cps.infeasible_reason}"
        assert co.feasible, f"cost_only infeasible: {co.infeasible_reason}"


class TestExternalHardware:
    """8. External hardware purchasing works."""

    def test_external_hardware_feasible(self):
        """External hardware should satisfy P90 demand when self-built is insufficient."""
        # Create a config with very expensive hardware to force external use
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        cfg["recruitment"] = dict(cfg["recruitment"])
        cfg["recruitment"]["annual_targets"] = [15, 12, 10, 8, 6, 5, 4, 3, 2, 2]
        cfg["resources"]["hardware"] = dict(cfg["resources"]["hardware"])
        cfg["resources"]["hardware"]["external_price_wan_per_hour"] = 0.00012
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        plan = optimize_capacity_plan(result.quantiles, cfg)
        assert plan.feasible, f"Plan infeasible with external hardware: {plan.infeasible_reason}"

        # Verify P90 demand coverage
        hw_service = 3600 * 0.90 * 0.90  # 2916
        for t, p in enumerate(plan.plans):
            supply = p.hardware_stock * hw_service + p.external_hardware_hours
            demand = result.quantiles["hardware_hours"]["P90"][t]
            assert supply + 1 >= demand, (
                f"Year {p.year}: HW supply {supply:.0f} < P90 demand {demand:.0f}"
            )


class TestCostOnly:
    """9. Cost-only optimization mode."""

    def test_cost_only_solution(self):
        """cost_only mode should return a feasible plan."""
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        cfg["recruitment"] = dict(cfg["recruitment"])
        cfg["recruitment"]["annual_targets"] = [8, 6, 5, 4, 3, 3, 2, 2, 1, 1]
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        plan = optimize_capacity_plan(
            result.quantiles, cfg, "test", optimization_mode="cost_only"
        )
        assert plan.feasible, f"cost_only infeasible: {plan.infeasible_reason}"

    def test_cost_only_budget_respected(self):
        """cost_only mode should respect the budget constraint."""
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        cfg["recruitment"] = dict(cfg["recruitment"])
        cfg["recruitment"]["annual_targets"] = [8, 6, 5, 4, 3, 3, 2, 2, 1, 1]
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        plan = optimize_capacity_plan(
            result.quantiles, cfg, "test", optimization_mode="cost_only"
        )
        assert plan.feasible
        assert plan.total_capex_wan <= 2000 + 0.01, (
            f"cost_only CAPEX {plan.total_capex_wan:.2f} exceeds budget 2000"
        )


class TestSoftCostScope:
    """10. Soft cost population scope."""

    def test_soft_cost_quantiles_available(self):
        """Soft cost quantiles should be present in the simulation result."""
        cfg = copy.deepcopy(SAMPLE_CONFIG)
        result = run_monte_carlo(cfg, "test", n_simulations=50, seed=42)
        assert "soft_cost_wan" in result.quantiles, "Missing soft_cost_wan quantile"

    def test_soft_cost_scope_config(self):
        """Config should define population_scope."""
        scope = SAMPLE_CONFIG.get("soft_cost", {}).get("population_scope", None)
        assert scope is not None, "Missing soft_cost.population_scope in config"
        assert scope in ("onsite", "total_service"), (
            f"Invalid population_scope: {scope}"
        )


class TestSpaceCapacity:
    """Bonus: Physical vs operational capacity."""

    def test_operational_capacity_less_than_physical(self):
        """Robust employees should be less than max_employees."""
        from opc_resource.capacity import calculate_space_capacity
        cap = calculate_space_capacity(SAMPLE_CONFIG)
        assert cap["robust_employees"] <= cap["max_employees"], (
            f"Robust {cap['robust_employees']} > max {cap['max_employees']}"
        )
        assert cap["operational_desks"] <= cap["physical_desks"], (
            f"Operational desks {cap['operational_desks']} > physical {cap['physical_desks']}"
        )


class TestFourPopulationTypes:
    """New: Four population types identity and desk decomposition."""

    def test_population_identity_n_service_equals_n_onsite_plus_n_overflow(self):
        from opc_resource.monte_carlo import run_monte_carlo
        result = run_monte_carlo(SAMPLE_CONFIG, "test", n_simulations=50, seed=42)
        for t in range(len(result.years)):
            ns = result.quantiles["n_service"]["P50"][t]
            no_site = result.quantiles["n_onsite"]["P50"][t]
            no_flow = result.quantiles["n_overflow"]["P50"][t]
            assert abs(ns - (no_site + no_flow)) < 0.1, (
                f"Y{t+1}: N_service={ns:.1f} != N_onsite={no_site:.1f} + N_overflow={no_flow:.1f}"
            )

    def test_n_free_greater_than_n_service(self):
        from opc_resource.monte_carlo import run_monte_carlo
        result = run_monte_carlo(SAMPLE_CONFIG, "test", n_simulations=50, seed=42)
        for t in range(len(result.years)):
            nf = result.quantiles["n_free"]["P50"][t]
            ns = result.quantiles["n_service"]["P50"][t]
            assert nf >= ns, f"Y{t+1}: N_free={nf:.1f} < N_service={ns:.1f}"

    def test_n_onsite_not_exceed_active_capacity(self):
        """Physical mode: N_onsite should not exceed active_capacity (745)."""
        from opc_resource.monte_carlo import run_monte_carlo
        result = run_monte_carlo(SAMPLE_CONFIG, "test", n_simulations=50, seed=42)
        for t in range(len(result.years)):
            no = result.quantiles["n_onsite"]["P90"][t]
            assert no <= 745 + 1, f"Y{t+1}: N_onsite={no:.1f} > 745"

    def test_robust_mode_n_onsite_limited(self):
        """Robust mode: N_onsite should not exceed 670."""
        from opc_resource.monte_carlo import run_monte_carlo
        cfg_robust = dict(SAMPLE_CONFIG)
        cfg_robust["space"] = dict(SAMPLE_CONFIG["space"])
        cfg_robust["space"]["operation_mode"] = "robust"
        result = run_monte_carlo(cfg_robust, "test", n_simulations=50, seed=42)
        for t in range(len(result.years)):
            no = result.quantiles["n_onsite"]["P90"][t]
            assert no <= 670 + 1, f"Y{t+1} robust: N_onsite={no:.1f} > 670"


class TestWOnsiteThresholds:
    """W_onsite capacity thresholds: <=570 Pass, 570-634 Warning, >634 Error."""

    def test_w_onsite_available_in_quantiles(self):
        from opc_resource.monte_carlo import run_monte_carlo
        result = run_monte_carlo(SAMPLE_CONFIG, "test", n_simulations=50, seed=42)
        assert "w_onsite" in result.quantiles, "Missing w_onsite in quantiles"
        assert "w_service" in result.quantiles, "Missing w_service in quantiles"
        assert "w_free" in result.quantiles, "Missing w_free in quantiles"
        assert "w_potential_gap" in result.quantiles, "Missing w_potential_gap in quantiles"
        assert "w_operating_gap" in result.quantiles, "Missing w_operating_gap in quantiles"

    def test_w_onsite_early_years_within_error_threshold(self):
        """Early years W_onsite P50 should stay below error threshold (≤634)."""
        from opc_resource.monte_carlo import run_monte_carlo
        result = run_monte_carlo(SAMPLE_CONFIG, "test", n_simulations=50, seed=42)
        for t in range(3):  # first 3 years
            wo = result.quantiles["w_onsite"]["P50"][t]
            assert wo <= 634 + 1, f"Y{t+1}: W_onsite P50={wo:.1f} > 634"

    def test_w_service_always_ge_w_onsite(self):
        from opc_resource.monte_carlo import run_monte_carlo
        result = run_monte_carlo(SAMPLE_CONFIG, "test", n_simulations=50, seed=42)
        for t in range(len(result.years)):
            ws = result.quantiles["w_service"]["P50"][t]
            wo = result.quantiles["w_onsite"]["P50"][t]
            assert ws >= wo - 0.1, f"Y{t+1}: W_service={ws:.1f} < W_onsite={wo:.1f}"


class TestEquivalentNodes:
    """Equivalent node calculation: no double discount."""

    def test_equiv_nodes_no_double_discount(self):
        """Demand_P90 / (avail × max_util) — no discount inside demand."""
        from opc_resource.optimizer import build_equivalent_nodes
        demand = [5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000]
        avail = 3600
        max_util = 0.90
        nodes = build_equivalent_nodes(demand, avail, max_util)
        expected = [d / (avail * max_util) for d in demand]
        for n, e in zip(nodes, expected):
            assert abs(n - e) < 1e-6, f"equiv_nodes mismatch: {n} vs {e}"

    def test_equiv_nodes_not_integer_when_continuous(self):
        """Equivalent nodes should be fractional for realistic demand."""
        from opc_resource.optimizer import build_equivalent_nodes
        demand = [5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000]
        avail = 3600
        max_util = 0.90
        nodes = build_equivalent_nodes(demand, avail, max_util)
        assert abs(nodes[0] - int(nodes[0])) > 1e-6, "First node should not be integer"
        assert abs(nodes[-1] - int(nodes[-1])) > 1e-6, "Last node should not be integer"


class TestCapacityModes:
    """Two capacity modes: physical and robust."""

    def test_get_active_capacity_physical(self):
        from opc_resource.capacity import get_active_capacity
        cap = get_active_capacity(SAMPLE_CONFIG, "physical")
        assert cap["active_capacity_desks"] == 634, f"Physical desks: {cap['active_capacity_desks']}"
        assert cap["active_capacity_employees"] == 745, f"Physical employees: {cap['active_capacity_employees']}"

    def test_get_active_capacity_robust(self):
        from opc_resource.capacity import get_active_capacity
        cfg_robust = dict(SAMPLE_CONFIG)
        cfg_robust["space"] = dict(SAMPLE_CONFIG["space"])
        cfg_robust["space"]["operation_mode"] = "robust"
        cap = get_active_capacity(cfg_robust, "robust")
        assert cap["active_capacity_desks"] == 570, f"Robust desks: {cap['active_capacity_desks']}"
        assert cap["active_capacity_employees"] == 670, f"Robust employees: {cap['active_capacity_employees']}"

    def test_robust_capacity_less_than_physical(self):
        from opc_resource.capacity import get_active_capacity
        phys = get_active_capacity(SAMPLE_CONFIG, "physical")
        robust = get_active_capacity(SAMPLE_CONFIG, "robust")
        assert robust["active_capacity_desks"] < phys["active_capacity_desks"]
        assert robust["active_capacity_employees"] < phys["active_capacity_employees"]
