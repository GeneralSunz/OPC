"""Data schemas for enterprises, summaries, and plans."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Enterprise:
    """A single enterprise entity in the simulation."""
    enterprise_id: int
    state: str
    sector: str
    employees: int
    enter_year: int
    age: int
    is_key: bool = False
    active: bool = True
    exit_reason: Optional[str] = None


@dataclass
class YearEnterpriseSummary:
    """Annual enterprise and employee statistics for one simulation year."""
    year: int
    enterprise_count: int
    employee_count: int
    state_counts: dict[str, int] = field(default_factory=dict)
    sector_counts: dict[str, int] = field(default_factory=dict)
    new_enterprises: int = 0
    exited_enterprises: int = 0
    graduated_enterprises: int = 0
    rejected_enterprises: int = 0
    overflow_employees: int = 0  # employees exceeding space capacity
    overflow_firms: int = 0  # firms that would be rejected if capacity enforced


@dataclass
class YearDemand:
    """Annual resource demand for one simulation year."""
    year: int
    employee_count: int
    desk_demand: int
    hardware_hours: float
    compute_gpu_hours: float
    soft_cost_wan: float = 0.0
    # Unconstrained (natural) demand fields (kept for backward compat)
    unconstrained_employees: int = 0
    unconstrained_desk_demand: int = 0
    # Deprecated identity fields (kept for backward compat)
    total_service_employees: int = 0
    onsite_employees: int = 0
    overflow_employees_pop: int = 0
    # ── Four population types (NEW) ──
    # N_free: unconstrained total (no admission control)
    # N_service: service population (with admission control)
    # N_onsite: min(N_service, active_capacity_employees)
    # N_overflow: max(0, N_service - active_capacity_employees)
    # N_potential_gap: max(0, N_free - active_capacity_employees)
    n_free: int = 0
    n_service: int = 0
    n_onsite: int = 0
    n_overflow: int = 0
    n_potential_gap: int = 0
    # ── Desk demand decomposition (NEW) ──
    # W_free = ceil(desk_ratio * N_free)
    # W_service = ceil(desk_ratio * N_service)
    # W_onsite = ceil(desk_ratio * N_onsite)
    # W_potential_gap = max(0, W_free - active_capacity_desks)
    # W_operating_gap = max(0, W_service - active_capacity_desks)
    w_free: int = 0
    w_service: int = 0
    w_onsite: int = 0
    w_potential_gap: int = 0
    w_operating_gap: int = 0


@dataclass
class YearCapacityPlan:
    """Annual capacity planning decisions."""
    year: int
    hardware_purchase: int = 0
    compute_purchase: int = 0
    hardware_stock: int = 0
    compute_stock: int = 0
    external_compute_gpu_hours: float = 0.0
    external_hardware_hours: float = 0.0  # external hardware service hours
    hardware_utilization_p50: float = 0.0
    compute_utilization_p50: float = 0.0
    hardware_utilization_p90: float = 0.0
    compute_utilization_p90: float = 0.0
    annual_capex_wan: float = 0.0
    compute_service_level: float = 1.0  # P90 demand satisfaction rate
    # Objective decomposition fields (万元)
    hw_capex: float = 0.0
    cp_capex: float = 0.0
    ext_hw_cost: float = 0.0
    ext_cp_cost: float = 0.0
    idle_penalty: float = 0.0
    shortage_penalty: float = 0.0
    fixed_cost: float = 0.0
    total_objective: float = 0.0
    # Two-stage optimization fields (NEW)
    cash_cost: float = 0.0  # Stage 1: CAPEX + external + fixed (万元)
    service_objective: float = 0.0  # Stage 2: dimensionless utilization deviation
    hw_util_deviation: float = 0.0  # |hw_util_P50 - hw_target_util|
    cp_util_deviation: float = 0.0  # |cp_util_P50 - cp_target_util|


@dataclass
class SimulationResult:
    """Result container for one full Monte Carlo simulation."""
    scenario: str
    n_simulations: int
    years: list[int]
    quantiles: dict  # nested: metric -> quantile -> list[float]
    raw_samples: Optional[dict[str, list]] = None
    # Representative sample path indices (per year)
    rep_sample_indices: Optional[dict[int, int]] = None
    # Quantiles at different sample sizes for convergence analysis
    #   {sample_size: {metric: {quantile: [values]}}}
    checkpoint_quantiles: Optional[dict[int, dict]] = None


@dataclass
class CapacityPlanResult:
    """Result container for the optimization."""
    feasible: bool
    infeasible_reason: str = ""
    plans: list[YearCapacityPlan] = field(default_factory=list)
    total_capex_wan: float = 0.0
    total_hardware_capex: float = 0.0
    total_compute_capex: float = 0.0
    total_external_compute_cost: float = 0.0
    total_external_hardware_cost: float = 0.0
    objective_value: float = 0.0
    solver_status: str = ""
    # All-build vs hybrid comparison
    all_build_total_capex: Optional[float] = None
    hybrid_total_capex: Optional[float] = None
    # Two-stage optimization (NEW)
    stage1_cost_star: float = 0.0  # Z_cost_star from stage 1
    stage2_service_objective: float = 0.0  # Dimensionless service objective from stage 2
    hardware_mode: str = "cost_only"  # "cost_only" or "core_selfbuilt"


@dataclass
class TCOComputeResult:
    """TCO comparison for self-built vs external compute."""
    build_tco_per_gpu_hour: float = 0.0
    external_price_per_gpu_hour: float = 0.0
    breakeven_external_price: float = 0.0
    build_total_cost_wan: float = 0.0
    build_effective_gpu_hours: float = 0.0
    equiv_nodes_per_year: list[float] = field(default_factory=list)
    build_nodes: int = 0
    equiv_external_nodes: list[float] = field(default_factory=list)
    total_equiv_nodes: list[float] = field(default_factory=list)


@dataclass
class RatioResult:
    """Investment ratio analysis with clear denominators."""
    # Total resource input
    total_input_wan: float = 0.0
    # Four components
    soft_service_cost_wan: float = 0.0
    hardware_purchase_wan: float = 0.0
    self_build_compute_wan: float = 0.0
    external_compute_cost_wan: float = 0.0
    external_hardware_cost_wan: float = 0.0
    # Component ratios (sum = 1.0)
    soft_ratio: float = 0.0
    hardware_ratio: float = 0.0
    self_build_compute_ratio: float = 0.0
    external_compute_ratio: float = 0.0
    # Hardware resource internal structure (excl. soft)
    hardware_internal_hw_ratio: float = 0.0
    hardware_internal_compute_ratio: float = 0.0
    hardware_internal_external_ratio: float = 0.0


@dataclass
class ValidationRecord:
    """Structured validation check result."""
    year: int
    resource: str  # 工位/硬件/算力
    metric: str
    actual: float
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    severity: str = "Info"  # Info / Warning / Error
    status: str = "Info"  # Pass / Info / Warning / Error
    reason: str = ""
    suggested_action: str = ""
