"""Command-line interface for the OPC Resource Planning system."""

import argparse
import json
import os
import sys
from pathlib import Path

from .config import get_default_config_path, load_config, validate_config
from .monte_carlo import run_monte_carlo, save_result
from .optimizer import optimize_capacity_plan, compute_tco_summary, optimize_both_modes
from .progress import ProgressBar, ProgressManager
from .ratio_analysis import calculate_soft_hardware_ratio
from .reporting import (
    generate_all_figures,
    generate_excel_report,
    generate_json_report,
)
from .stress_test import run_key_enterprise_stress_test
from .validation import validate_model_outputs


def cmd_validate_config(args):
    """Validate configuration file."""
    config = load_config(args.config)
    errors = validate_config(config)
    if errors:
        print("Configuration errors found:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print("Configuration is valid.")


def cmd_simulate(args):
    """Run a single scenario simulation."""
    config = load_config(args.config)
    errors = validate_config(config)
    if errors:
        print("Configuration errors:", errors)
        sys.exit(1)

    print(f"\nRunning {args.runs} simulations for scenario: {args.scenario}")
    with ProgressBar(total=args.runs, desc=f"Simulating ({args.scenario})") as pbar:
        result = run_monte_carlo(
            config,
            scenario=args.scenario,
            n_simulations=args.runs,
            seed=args.seed,
            pbar=pbar,
        )

    output_dir = os.path.join(args.output_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, f"{args.scenario}_quantiles.json")
    save_result(result, json_path)
    print(f"  Saved quantile results to {json_path}")

    # Also run optimizer with both modes
    if not args.no_optimize:
        print("  Running capacity plan optimization...")
        cps_result, co_result = optimize_both_modes(result.quantiles, config, args.scenario)

        if cps_result.feasible:
            print(f"  [cost_plus_service] Optimal CAPEX: {cps_result.total_capex_wan:.2f}万")
            print(f"    Hardware: {cps_result.total_hardware_capex:.2f}万")
            print(f"    Compute: {cps_result.total_compute_capex:.2f}万")
            print(f"    External HW: {cps_result.total_external_hardware_cost:.6f}万")
            print(f"    External CP: {cps_result.total_external_compute_cost:.6f}万")
            print(f"    Objective: {cps_result.objective_value:.2f}万")
        else:
            print(f"  [cost_plus_service] Infeasible: {cps_result.infeasible_reason}")

        if co_result.feasible:
            print(f"  [cost_only] Total external cost: {co_result.total_external_compute_cost + co_result.total_external_hardware_cost:.6f}万")
            print(f"    CAPEX: {co_result.total_capex_wan:.2f}万")
            print(f"    Objective: {co_result.objective_value:.2f}万")
        else:
            print(f"  [cost_only] Infeasible: {co_result.infeasible_reason}")

        return result, cps_result, config

    return result, None, config


def cmd_simulate_all(args):
    """Run all scenarios."""
    config = load_config(args.config)
    from copy import deepcopy

    scenarios = {
        "baseline": config,
    }
    # Try loading scenario configs
    for name in ["optimistic", "pessimistic"]:
        path = os.path.join(os.path.dirname(args.config), f"{name}.yaml")
        if os.path.exists(path):
            scenarios[name] = load_config(path)

    all_results = {}
    for name, cfg in scenarios.items():
        print(f"\n--- Running {name} scenario ---")
        result = run_monte_carlo(
            cfg, scenario=name,
            n_simulations=args.runs,
            seed=args.seed,
        )
        all_results[name] = result

        output_dir = os.path.join(args.output_dir, "output")
        os.makedirs(output_dir, exist_ok=True)
        save_result(result, os.path.join(output_dir, f"{name}_quantiles.json"))
        print(f"  Employees at year 10 P50: {result.quantiles['employees']['P50'][-1]:.0f}")
        print(f"  Employees at year 10 P90: {result.quantiles['employees']['P90'][-1]:.0f}")

    return all_results


def cmd_optimize(args):
    """Run optimization on pre-computed quantiles."""
    config = load_config(args.config)

    with open(args.input, "r", encoding="utf-8") as f:
        quantile_data = json.load(f)

    from .schemas import SimulationResult
    quantile_result = SimulationResult(
        scenario=quantile_data.get("scenario", "custom"),
        n_simulations=quantile_data.get("n_simulations", 5000),
        years=quantile_data["years"],
        quantiles=quantile_data["quantiles"],
    )

    plan_result = optimize_capacity_plan(
        quantile_result.quantiles, config,
        scenario=quantile_result.scenario,
    )

    output_dir = os.path.join(args.output_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    plan_path = os.path.join(output_dir, "capacity_plan.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump({
            "feasible": plan_result.feasible,
            "infeasible_reason": plan_result.infeasible_reason,
            "total_capex_wan": plan_result.total_capex_wan,
            "total_hardware_capex": plan_result.total_hardware_capex,
            "total_compute_capex": plan_result.total_compute_capex,
            "solver_status": plan_result.solver_status,
            "plans": [
                {
                    "year": p.year,
                    "hardware_purchase": p.hardware_purchase,
                    "compute_purchase": p.compute_purchase,
                    "hardware_stock": p.hardware_stock,
                    "compute_stock": p.compute_stock,
                    "external_compute_gpu_hours": p.external_compute_gpu_hours,
                    "external_hardware_hours": p.external_hardware_hours,
                }
                for p in plan_result.plans
            ],
        }, f, ensure_ascii=False, indent=2)

    print(f"Saved capacity plan to {plan_path}")
    if plan_result.feasible:
        print(f"Total CAPEX: {plan_result.total_capex_wan:.2f}万")
    else:
        print(f"Infeasible: {plan_result.infeasible_reason}")

    return quantile_result, plan_result, config


def cmd_stress_test(args):
    """Run key enterprise stress tests."""
    config = load_config(args.config)

    print("Running key enterprise stress tests...")
    stress_result = run_key_enterprise_stress_test(
        config,
        n_simulations=min(args.runs, 2000),
        seed=args.seed,
    )

    output_dir = os.path.join(args.output_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    stress_path = os.path.join(output_dir, "stress_test.json")
    with open(stress_path, "w", encoding="utf-8") as f:
        json.dump(stress_result, f, ensure_ascii=False, indent=2)
    print(f"Saved stress test results to {stress_path}")

    return stress_result


def cmd_report(args):
    """Generate complete report (run all steps)."""
    config = load_config(args.config)
    errors = validate_config(config)
    if errors:
        print("Configuration errors:", errors)
        sys.exit(1)

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "output"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "reports", "figures"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "reports", "tables"), exist_ok=True)

    pm = ProgressManager.cli(total_steps=6)

    # Step 1: MC simulation
    def _do_sim(pbar):
        return run_monte_carlo(
            config,
            scenario="baseline",
            n_simulations=args.runs,
            seed=args.seed,
            pbar=pbar,
        )

    result = pm.run_step("Simulating enterprises", args.runs, _do_sim)
    save_result(result, os.path.join(output_dir, "output", "baseline_quantiles.json"))

    # Step 2: Optimization
    cps_plan, co_plan = pm.run_step("Optimizing capacity plan", 1, lambda p: (
        p.update() or optimize_both_modes(result.quantiles, config, "baseline")
    ))
    # Use cost_plus_service as the primary plan
    plan_result = cps_plan
    if plan_result.feasible:
        print(f"  [cost_plus_service] Optimal CAPEX: {plan_result.total_capex_wan:.2f}万")
        print(f"  [cost_plus_service] Objective: {plan_result.objective_value:.2f}万")
    else:
        print(f"  [cost_plus_service] Optimization infeasible: {plan_result.infeasible_reason}")
    if co_plan.feasible:
        print(f"  [cost_only] Total cost: {co_plan.total_capex_wan + co_plan.total_external_compute_cost + co_plan.total_external_hardware_cost:.2f}万")
        print(f"  [cost_only] Objective: {co_plan.objective_value:.2f}万")

    # Step 3: Ratio analysis
    ratio_result = pm.run_step("Computing investment ratios", 1, lambda p: (
        p.update() or calculate_soft_hardware_ratio(
            result.quantiles, plan_result, config
        )
    ))
    if ratio_result:
        print(f"  Total input: {ratio_result.total_input_wan:.2f}万")
        print(f"  Soft ratio: {ratio_result.soft_ratio:.2%}")
        print(f"  Hardware ratio: {ratio_result.hardware_ratio:.2%}")
        print(f"  Self-build compute ratio: {ratio_result.self_build_compute_ratio:.2%}")
        print(f"  External compute ratio: {ratio_result.external_compute_ratio:.2%}")
        total_r = ratio_result.soft_ratio + ratio_result.hardware_ratio + ratio_result.self_build_compute_ratio + ratio_result.external_compute_ratio
        print(f"  Sum of ratios: {total_r:.2%}")

    # Step 4: TCO
    tco_result = None
    if plan_result.feasible:
        tco_result = pm.run_step("Computing TCO", 1, lambda p: (
            p.update() or compute_tco_summary(plan_result, config)
        ))
        if tco_result:
            print(f"  Build TCO/GPU hour: {tco_result.build_tco_per_gpu_hour:.6f}万")
            print(f"  External GPU price: {tco_result.external_price_per_gpu_hour:.6f}万")
            print(f"  Build nodes: {tco_result.build_nodes}")

    # Step 5: Validation
    print("Step 5/6: Validating outputs...")
    val_records = validate_model_outputs(config, result, plan_result)
    if val_records:
        errors = [v for v in val_records if v.severity == "Error"]
        warnings = [v for v in val_records if v.severity == "Warning"]
        print(f"  Errors: {len(errors)}, Warnings: {len(warnings)}, Info: {len(val_records) - len(errors) - len(warnings)}")
        for v in val_records[:5]:
            print(f"  [{v.severity}] Y{v.year} {v.resource}: {v.reason}")
        if len(val_records) > 5:
            print(f"  ... and {len(val_records) - 5} more records")
    else:
        print("  All checks passed (no records).")

    # Step 6: Reports
    print("Step 6/6: Generating reports...")
    excel_path = os.path.join(output_dir, "reports", "final_report.xlsx")
    generate_excel_report(
        result, plan_result, config,
        output_path=excel_path,
        ratio_result=ratio_result,
        tco_result=tco_result,
        validation_records=val_records,
    )
    print(f"  Excel: {excel_path}")

    json_report_path = os.path.join(output_dir, "reports", "all_results.json")
    generate_json_report(
        result, plan_result, ratio_result, config,
        output_path=json_report_path,
    )
    print(f"  JSON: {json_report_path}")

    figures_dir = os.path.join(output_dir, "reports", "figures")
    figures = generate_all_figures(
        result, plan_result, config,
        output_dir=figures_dir,
        ratio_result=ratio_result,
    )
    for name, path in figures.items():
        print(f"  Figure: {path}")

    # Stress test (lighter runs)
    print("\nRunning stress tests...")
    stress_result = run_key_enterprise_stress_test(
        config,
        n_simulations=min(1000, args.runs),
        seed=args.seed,
    )
    stress_path = os.path.join(output_dir, "output", "stress_test.json")
    with open(stress_path, "w", encoding="utf-8") as f:
        json.dump(stress_result, f, ensure_ascii=False, indent=2)
    print(f"  Stress test: {stress_path}")

    print("\n=== Report generation complete ===")
    print(f"All outputs saved to: {output_dir}")

    return result, plan_result, ratio_result


def cmd_all(args):
    """One-command run: simulate + optimize + report."""
    return cmd_report(args)


def _make_common_parent():
    """Create a parent parser with shared arguments."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(
        "--config", "-c",
        default=get_default_config_path(),
        help="Path to YAML config file (default: config/base.yaml)"
    )
    p.add_argument(
        "--output-dir", "-o",
        default=".",
        help="Output directory (default: current dir)"
    )
    p.add_argument(
        "--runs", "-n",
        type=int, default=2000,
        help="Number of Monte Carlo simulations (default: 2000)"
    )
    p.add_argument(
        "--seed", "-s",
        type=int, default=2026,
        help="Random seed (default: 2026)"
    )
    p.add_argument(
        "--scenario", default="baseline",
        help="Scenario name (default: baseline)"
    )
    return p


def main():
    common = _make_common_parent()

    parser = argparse.ArgumentParser(
        description="OPC青年科创创业社区动态资源配置系统",
        parents=[common],
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    p = subparsers.add_parser("validate-config", parents=[common],
                              help="Validate YAML configuration")
    p.set_defaults(func=cmd_validate_config)

    p = subparsers.add_parser("simulate", parents=[common],
                              help="Run single scenario simulation")
    p.add_argument("--no-optimize", action="store_true",
                   help="Skip optimization step")
    p.set_defaults(func=cmd_simulate)

    p = subparsers.add_parser("simulate-all", parents=[common],
                              help="Run all scenarios")
    p.set_defaults(func=cmd_simulate_all)

    p = subparsers.add_parser("optimize", parents=[common],
                              help="Run optimization on pre-computed data")
    p.add_argument("--input", "-i", required=True,
                   help="Path to quantile JSON file")
    p.set_defaults(func=cmd_optimize)

    p = subparsers.add_parser("stress-test", parents=[common],
                              help="Run key enterprise stress tests")
    p.set_defaults(func=cmd_stress_test)

    p = subparsers.add_parser("report", parents=[common],
                              help="Generate complete report")
    p.set_defaults(func=cmd_report)

    p = subparsers.add_parser("all", parents=[common],
                              help="Run complete pipeline")
    p.set_defaults(func=cmd_all)

    args = parser.parse_args()

    if args.command is None:
        args.command = "all"
        args.func = cmd_all
        if not hasattr(args, "config") or not args.config:
            args.config = get_default_config_path()
        if not hasattr(args, "runs"):
            args.runs = 2000
        if not hasattr(args, "seed"):
            args.seed = 2026
        if not hasattr(args, "output_dir") or not args.output_dir:
            args.output_dir = "."
        if not hasattr(args, "scenario"):
            args.scenario = "baseline"

    if hasattr(args, "output_dir") and not args.output_dir:
        args.output_dir = "."

    result = args.func(args)
    return result


if __name__ == "__main__":
    main()
