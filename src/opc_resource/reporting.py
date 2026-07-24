"""Reporting module: Excel export, chart generation, and data tables."""

import json
import os
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from .optimizer import CapacityPlanResult, compute_tco_summary
from .schemas import RatioResult, SimulationResult, TCOComputeResult, ValidationRecord

# ── 中文字体配置 ──
_FONT_CANDIDATES = [
    "Microsoft YaHei", "Microsoft YaHei UI",
    "Noto Sans SC", "Noto Sans CJK SC",
    "SimHei", "DengXian", "Alibaba PuHuiTi",
    "STSong", "FangSong", "KaiTi",
]
for _f in _FONT_CANDIDATES:
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f] + plt.rcParams["font.sans-serif"]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# ── Style ──
plt.rcParams["font.size"] = 11
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _quantile_df(quantiles: dict, years: list[int], metric: str,
                 unit: str = "", label_prefix: str = "") -> pd.DataFrame:
    """Build a quantile DataFrame for a given metric."""
    data = {"年份": years}
    for q in ["P10", "P50", "P90", "P95"]:
        col_name = f"{label_prefix}{q}{unit}"
        data[col_name] = quantiles[metric][q]
    return pd.DataFrame(data)


# ── Figures ──

def plot_employees(
    result: SimulationResult, save_path: str | None = None
) -> plt.Figure:
    """Figure 1: Employee count forecast with quantile bands."""
    fig, ax = plt.subplots(figsize=(10, 5))
    years = result.years
    q = result.quantiles["employees"]

    ax.fill_between(years, q["P10"], q["P90"], alpha=0.25, label="P10–P90", color=COLORS[0])
    ax.fill_between(years, q["P10"], q["P95"], alpha=0.15, label="P10–P95", color=COLORS[0])
    ax.plot(years, q["P50"], "o-", label="P50", color=COLORS[0], linewidth=2)
    ax.plot(years, q["P90"], "s--", label="P90", color=COLORS[2], linewidth=1.5)
    ax.plot(years, q["P95"], "d--", label="P95", color=COLORS[3], linewidth=1.5)

    # Also plot unconstrained if available
    if "unconstrained_employees" in result.quantiles:
        uq = result.quantiles["unconstrained_employees"]
        ax.plot(years, uq["P90"], "x:", label="P90 无约束", color=COLORS[4], linewidth=1.5, alpha=0.7)

    ax.set_xlabel("年份")
    ax.set_ylabel("入驻人数")
    ax.set_title("图1：入驻人数预测（10年）")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_desk_demand(
    result: SimulationResult, config: dict, save_path: str | None = None
) -> plt.Figure:
    """Figure 4: Desk demand vs space capacity."""
    fig, ax = plt.subplots(figsize=(10, 5))
    years = result.years
    q = result.quantiles["desk_demand"]
    max_desks = config["space"]["max_desks"]

    ax.fill_between(years, q["P10"], q["P90"], alpha=0.25, color=COLORS[0])
    ax.plot(years, q["P50"], "o-", label="P50", color=COLORS[0], linewidth=2)
    ax.plot(years, q["P90"], "s--", label="P90", color=COLORS[2], linewidth=1.5)
    ax.axhline(max_desks, color="red", linestyle=":", linewidth=2, label=f"最大工位数 ({max_desks})")
    ax.fill_between(years, q["P90"], max_desks, alpha=0.1, color="red")

    # Unconstrained desk demand
    if "unconstrained_desk_demand" in result.quantiles:
        uq = result.quantiles["unconstrained_desk_demand"]
        ax.plot(years, uq["P90"], "x:", label="P90 无约束需求", color=COLORS[4], linewidth=1.5, alpha=0.7)

    ax.set_xlabel("年份")
    ax.set_ylabel("工位需求")
    ax.set_title("图4：工位需求 vs 空间容量")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_hardware_demand(
    result: SimulationResult, plan_result: CapacityPlanResult,
    config: dict, save_path: str | None = None
) -> plt.Figure:
    """Figure 5: Hardware demand vs supply capacity."""
    fig, ax = plt.subplots(figsize=(10, 5))
    years = result.years
    q = result.quantiles["hardware_hours"]
    hw_cap = config["resources"]["hardware"]
    theory = hw_cap["theoretical_hours_per_set"]
    avail = theory * hw_cap["availability_ratio"]
    max_util = hw_cap.get("max_utilization", 0.90)
    service = avail * max_util

    avail_supply = []
    for plan in plan_result.plans:
        avail_supply.append(plan.hardware_stock * service + plan.external_hardware_hours)

    ax.fill_between(years, q["P10"], q["P90"], alpha=0.25, color=COLORS[0])
    ax.plot(years, q["P50"], "o-", label="P50 需求", color=COLORS[0], linewidth=2)
    ax.plot(years, q["P90"], "s--", label="P90 需求", color=COLORS[2], linewidth=1.5)
    if avail_supply and len(avail_supply) == len(years):
        ax.plot(years, avail_supply, "^--", label="可用供给", color=COLORS[3], linewidth=2)

    ax.set_xlabel("年份")
    ax.set_ylabel("硬件工时")
    ax.set_title("图5：硬件需求 vs 供给能力")
    ax.legend()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_compute_demand(
    result: SimulationResult, plan_result: CapacityPlanResult,
    config: dict, save_path: str | None = None
) -> plt.Figure:
    """Figure 6: Compute demand vs node capacity."""
    fig, ax = plt.subplots(figsize=(10, 5))
    years = result.years
    q = result.quantiles["compute_gpu_hours"]
    cp = config["resources"]["compute"]
    theory = cp["gpus_per_node"] * cp["hours_per_day"] * cp["days_per_year"]
    avail = theory * cp["availability_ratio"]
    max_util = cp.get("max_utilization", 0.90)

    supply_built = []
    total_supply = []
    ext_mode = cp.get("external_mode", "reserved_capacity")
    for plan in plan_result.plans:
        built = plan.compute_stock * avail
        supply_built.append(built)
        if ext_mode == "reserved_capacity":
            total_supply.append(built + plan.external_compute_gpu_hours)
        else:
            total_supply.append(built + plan.external_compute_gpu_hours)

    ax.fill_between(years, q["P10"], q["P90"], alpha=0.25, color=COLORS[0])
    ax.plot(years, q["P50"], "o-", label="P50 需求", color=COLORS[0], linewidth=2)
    ax.plot(years, q["P90"], "s--", label="P90 需求", color=COLORS[2], linewidth=1.5)
    if supply_built and len(supply_built) == len(years):
        ax.plot(years, supply_built, "^-", label="自建容量", color=COLORS[3], linewidth=2)
    if plan_result.plans and any(
        p.external_compute_gpu_hours > 0 for p in plan_result.plans
    ):
        ax.plot(years, total_supply, "d--", label="总供给（含外购）", color=COLORS[4], linewidth=1.5)

    ax.set_xlabel("年份")
    ax.set_ylabel("GPU 小时")
    ax.set_title("图6：算力需求 vs 节点容量")
    ax.legend()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_utilization(
    plan_result: CapacityPlanResult, config: dict,
    save_path: str | None = None
) -> plt.Figure:
    """Figure 7: Equipment utilization rates."""
    fig, ax = plt.subplots(figsize=(10, 5))
    years = [p.year for p in plan_result.plans]

    hw_p50 = [p.hardware_utilization_p50 for p in plan_result.plans]
    hw_p90 = [p.hardware_utilization_p90 for p in plan_result.plans]
    cp_p50 = [p.compute_utilization_p50 for p in plan_result.plans]
    cp_p90 = [p.compute_utilization_p90 for p in plan_result.plans]

    ax.plot(years, hw_p50, "o-", label="硬件 P50", color=COLORS[0], linewidth=2)
    ax.plot(years, hw_p90, "s--", label="硬件 P90", color=COLORS[0], linewidth=1.5, alpha=0.7)
    ax.plot(years, cp_p50, "^-", label="算力 P50", color=COLORS[2], linewidth=2)
    ax.plot(years, cp_p90, "d--", label="算力 P90", color=COLORS[2], linewidth=1.5, alpha=0.7)

    ax.axhline(config["optimization"]["p50_utilization_lower_bound"],
               color="green", linestyle=":", alpha=0.5, label="下限 (50%)")
    ax.axhline(config["optimization"]["p90_utilization_upper_bound"],
               color="red", linestyle=":", alpha=0.5, label="上限 (90%)")

    ax.set_xlabel("年份")
    ax.set_ylabel("利用率")
    ax.set_title("图7：设备利用率")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_investment_ratio(
    plan_result: CapacityPlanResult, ratio_result: RatioResult,
    config: dict, save_path: str | None = None
) -> plt.Figure:
    """Figure 8: Investment breakdown."""
    fig, ax = plt.subplots(figsize=(8, 6))
    years = [p.year for p in plan_result.plans]
    if not years:
        ax.text(0.5, 0.5, "无可行方案",
                ha="center", va="center", transform=ax.transAxes, fontsize=14)
        if save_path:
            fig.savefig(save_path, bbox_inches="tight")
        return fig

    n_yrs = len(years)
    hw_price = config["resources"]["hardware"]["price_wan_per_set"]
    cp_price = config["resources"]["compute"]["price_wan_per_node"]

    soft_annual = [ratio_result.soft_service_cost_wan / n_yrs] * n_yrs
    hw_annual = [p.hardware_purchase * hw_price for p in plan_result.plans]
    cp_annual = [p.compute_purchase * cp_price for p in plan_result.plans]

    ax.bar(years, soft_annual, label="软性服务", color=COLORS[0])
    ax.bar(years, hw_annual, bottom=soft_annual, label="硬件设备", color=COLORS[2])
    bottom2 = [s + h for s, h in zip(soft_annual, hw_annual)]
    ax.bar(years, cp_annual, bottom=bottom2, label="算力设备", color=COLORS[3])

    ax.set_xlabel("年份")
    ax.set_ylabel("投资额（万元）")
    ax.set_title("图8：年度投资构成")
    ax.legend()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


# ── Excel Report ──

def _float_col(df: pd.DataFrame, col: str, decimals: int = 2) -> pd.DataFrame:
    if col in df.columns:
        df[col] = df[col].round(decimals)
    return df


def _int_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if col in df.columns:
        df[col] = df[col].astype(int)
    return df


def generate_excel_report(
    result: SimulationResult,
    plan_result: CapacityPlanResult,
    config: dict[str, Any],
    output_path: str,
    ratio_result: Optional[RatioResult] = None,
    tco_result: Optional[TCOComputeResult] = None,
    stress_test_result: dict | None = None,
    validation_records: list[ValidationRecord] | None = None,
    rep_path_summaries: Optional[list] = None,
) -> str:
    """Generate comprehensive Excel report with all sheets."""
    years = result.years
    n_years = len(years)
    space_cfg = config["space"]
    max_desks = space_cfg["max_desks"]
    budget = config["budget"]["equipment_cap_wan"]
    cp = config["resources"]["compute"]
    ext_mode = cp.get("external_mode", "reserved_capacity")
    desk_sharing = space_cfg["desk_sharing_ratio"]
    max_employees = int(max_desks / desk_sharing)
    physical_desks = space_cfg.get("desk_physical_capacity", max_desks)
    operational_limit = space_cfg.get("desk_operational_utilization_limit", 0.90)
    operational_desks = int(physical_desks * operational_limit)
    robust_employees = int(operational_desks / desk_sharing)
    soft_cost_scope = config.get("soft_cost", {}).get("population_scope", "total_service")
    soft_cost_rate = config.get("soft_cost", {}).get("annual_cost_per_person_wan", 0.12)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # ── Sheet 1: 参数说明 ──
        param_data = [
            ["参数", "数值", "单位"],
            ["规划周期", config["project"]["years"], "年"],
            ["仿真次数", result.n_simulations, "次"],
            ["随机种子", config["project"]["random_seed"], ""],
            ["建筑面积", space_cfg["total_area_m2"], "m²"],
            ["有效使用系数", space_cfg["usable_ratio"], ""],
            ["工位区比例", space_cfg["workstation_area_ratio"], ""],
            ["每工位面积", space_cfg["area_per_desk_m2"], "m²"],
            ["物理最大工位数", physical_desks, "个"],
            ["运营工位数上限", f"{operational_desks} (物理×{operational_limit:.0%})", "个"],
            ["工位共享系数", desk_sharing, ""],
            ["物理容量对应员工数", max_employees, "人"],
            ["稳健运营员工数", robust_employees, "人"],
            ["容量政策模式", config.get("capacity_policy", {}).get("mode", "admission_control_only"), ""],
            ["硬件单价", config["resources"]["hardware"]["price_wan_per_set"], "万元/套"],
            ["硬件理论能力", config["resources"]["hardware"]["theoretical_hours_per_set"], "小时/套·年"],
            ["硬件可用率", config["resources"]["hardware"]["availability_ratio"], ""],
            ["硬件最大利用率", config["resources"]["hardware"].get("max_utilization", 0.90), ""],
            ["硬件目标利用率", config["resources"]["hardware"].get("target_utilization", 0.70), ""],
            ["硬件外购单价", config["resources"]["hardware"].get("external_price_wan_per_hour", 0.00012), "万元/小时"],
            ["算力节点单价", cp["price_wan_per_node"], "万元/节点"],
            ["算力外购模式", ext_mode, ""],
            ["算力外购单价", cp["external_price_wan_per_gpu_hour"], "万元/GPU小时"],
            ["算力最大利用率", cp.get("max_utilization", 0.90), ""],
            ["算力目标利用率", cp.get("target_utilization", 0.75), ""],
            ["最低自建节点数", cp.get("minimum_self_built_nodes", 0), "个"],
            ["设备预算上限", budget, "万元"],
            ["人均年软性成本", soft_cost_rate, "万元/人"],
            ["软性成本口径", soft_cost_scope, ""],
            ["采购允许年份", config.get("procurement", {}).get("allowed_years", []), ""],
            ["操作模式(工位)", space_cfg.get("operation_mode", "physical"), "physical=634/745 robust=570/670"],
            ["硬件自建策略", config.get("optimization", {}).get("hardware_mode", "cost_only"), "cost_only或core_selfbuilt"],
            ["硬件最小自供比例", config["resources"]["hardware"].get("minimum_self_supply_ratio", 0.0), "仅core_selfbuilt模式生效"],
            ["优化模式", config.get("optimization", {}).get("mode", "cost_plus_service"), ""],
            ["梯队维持政策", "启用" if config.get("pipeline_policy", {}).get("enabled", False) else "禁用", ""],
        ]
        df_params = pd.DataFrame(param_data[1:], columns=param_data[0])
        df_params.to_excel(writer, sheet_name="参数说明", index=False)

        # ── Sheet 2: 无约束企业预测 (true natural demand) ──
        if "unconstrained_employees" in result.quantiles:
            ue = result.quantiles["unconstrained_employees"]
            ue_data = {"年份": years}
            for q in ["P10", "P50", "P90", "P95"]:
                ue_data[f"人数_{q}"] = [int(v) for v in ue[q]]
            if "unconstrained_enterprise_count" in result.quantiles:
                uec = result.quantiles["unconstrained_enterprise_count"]
                for q in ["P10", "P50", "P90", "P95"]:
                    ue_data[f"企业数_{q}"] = [int(v) for v in uec[q]]
            df_ue = pd.DataFrame(ue_data)
            df_ue.to_excel(writer, sheet_name="无约束企业预测", index=False)

        # ── Sheet 3: 人口恒等 (total_service = onsite + overflow) ──
        identity_keys = ["total_service_employees", "onsite_employees",
                         "overflow_employees_pop"]
        if any(k in result.quantiles for k in identity_keys):
            id_data = {"年份": years}
            # Also add physical capacity line
            id_data["物理容量(人)"] = max_employees
            id_data["运营容量(人)"] = robust_employees
            for label, key in [
                ("总服务人数", "total_service_employees"),
                ("园内人数", "onsite_employees"),
                ("外溢人数", "overflow_employees_pop"),
            ]:
                if key in result.quantiles:
                    qdata = result.quantiles[key]
                    for q in ["P10", "P50", "P90", "P95"]:
                        id_data[f"{label}_{q}"] = [int(v) for v in qdata[q]]

            # Verify identity: add check column
            if all(k in result.quantiles for k in identity_keys):
                for q in ["P50"]:
                    ts = result.quantiles["total_service_employees"]["P50"]
                    onsite = result.quantiles["onsite_employees"]["P50"]
                    overflow = result.quantiles["overflow_employees_pop"]["P50"]
                    id_data[f"恒等式验算_{q}"] = [
                        "✓" if abs(ts[i] - (onsite[i] + overflow[i])) < 1 else "✗"
                        for i in range(n_years)
                    ]

            pd.DataFrame(id_data).to_excel(writer, sheet_name="人口恒等", index=False)

        # ── Sheet 4: 容量受限运营 (admission control results) ──
        emp_c = result.quantiles["employees"]
        ent_c = result.quantiles["enterprise_count"]
        constrained_data = {"年份": years}
        for q in ["P10", "P50", "P90", "P95"]:
            constrained_data[f"园内人数_{q}"] = [int(v) for v in emp_c[q]]
            constrained_data[f"园内企业数_{q}"] = [int(v) for v in ent_c[q]]
            constrained_data[f"物理容量"] = max_employees
        if "overflow_employees" in result.quantiles:
            ov = result.quantiles["overflow_employees"]
            for q in ["P10", "P50", "P90", "P95"]:
                constrained_data[f"溢出人数(企业增长超容)_{q}"] = [int(v) for v in ov[q]]
        if "rejected_enterprises" in result.quantiles:
            rej = result.quantiles["rejected_enterprises"]
            for q in ["P10", "P50", "P90", "P95"]:
                constrained_data[f"被拒企业数_{q}"] = [int(v) for v in rej[q]]
        df_c = pd.DataFrame(constrained_data)
        df_c.to_excel(writer, sheet_name="容量受限运营", index=False)

        # ── Sheet 4b: 四类人口分解 (NEW) ──
        pop_keys = [("n_free", "N_free(无约束)"),
                     ("n_service", "N_service(服务人数)"),
                     ("n_onsite", "N_onsite(园内)"),
                     ("n_overflow", "N_overflow(外溢)"),
                     ("n_potential_gap", "N_potential_gap(潜在缺口)")]
        if any(k in result.quantiles for k, _ in pop_keys):
            pop_data = {"年份": years}
            for key, label in pop_keys:
                if key in result.quantiles:
                    for q in ["P50", "P90"]:
                        pop_data[f"{label}_{q}"] = [int(v) for v in result.quantiles[key][q]]
            # Verify identity
            if all(k in result.quantiles for k in ["n_service", "n_onsite", "n_overflow"]):
                ns = result.quantiles["n_service"]["P50"]
                no = result.quantiles["n_onsite"]["P50"]
                nv = result.quantiles["n_overflow"]["P50"]
                pop_data["恒等式验算"] = [
                    "✓" if abs(ns[i] - (no[i] + nv[i])) < 1 else "✗"
                    for i in range(n_years)
                ]
            pd.DataFrame(pop_data).to_excel(writer, sheet_name="四类人口分解", index=False)

        # ── Sheet 4c: 工位需求分解 (NEW) ──
        desk_keys = [("w_free", "W_free(无约束)"),
                      ("w_service", "W_service(服务总量)"),
                      ("w_onsite", "W_onsite(园内)"),
                      ("w_potential_gap", "W_potential_gap(潜在缺口)"),
                      ("w_operating_gap", "W_operating_gap(运营缺口)")]
        if any(k in result.quantiles for k, _ in desk_keys):
            w_data = {"年份": years}
            w_data["物理工位数上限"] = physical_desks
            w_data["运营工位数上限"] = operational_desks
            for key, label in desk_keys:
                if key in result.quantiles:
                    for q in ["P50", "P90"]:
                        w_data[f"{label}_{q}"] = [int(v) for v in result.quantiles[key][q]]
            pd.DataFrame(w_data).to_excel(writer, sheet_name="工位需求分解", index=False)
        gap_data = {"年份": years}
        gap_data["物理容量(人)"] = max_employees
        if "unconstrained_employees" in result.quantiles:
            ue = result.quantiles["unconstrained_employees"]
            for q in ["P50", "P90"]:
                gap = [max(0, ue[q][i] - max_employees) for i in range(n_years)]
                gap_data[f"员工缺口_{q}"] = [int(v) for v in gap]
        if "unconstrained_desk_demand" in result.quantiles:
            ud = result.quantiles["unconstrained_desk_demand"]
            for q in ["P50", "P90"]:
                gap = [max(0, ud[q][i] - max_desks) for i in range(n_years)]
                gap_data[f"工位缺口_{q}"] = [int(v) for v in gap]
        df_gap = pd.DataFrame(gap_data)
        if len(gap_data) > 1:
            df_gap.to_excel(writer, sheet_name="容量缺口", index=False)

        # ── Sheet 6: 企业状态结构 ──
        states = [s for s in config["states_order"] if s not in ("EXIT", "GRADUATE")]
        rep_indices = result.rep_sample_indices if hasattr(result, 'rep_sample_indices') else {}
        state_rows = []
        for yr_idx, yr in enumerate(years):
            row = {"年份": yr}
            sim_idx = rep_indices.get(yr_idx, 0) if rep_indices else 0
            row["代表性模拟索引"] = sim_idx
            for s in states:
                key = f"state_{s}"
                if key in result.quantiles:
                    row[f"{s}_P50"] = int(result.quantiles[key]["P50"][yr_idx])
            state_rows.append(row)
        if state_rows:
            pd.DataFrame(state_rows).to_excel(writer, sheet_name="企业状态结构", index=False)

        # ── Sheet 7: 产业结构 ──
        sectors = list(config["sectors"].keys())
        sector_rows = []
        for yr_idx, yr in enumerate(years):
            row = {"年份": yr}
            sim_idx = rep_indices.get(yr_idx, 0) if rep_indices else 0
            row["代表性模拟索引"] = sim_idx
            for s in sectors:
                key = f"sector_{s}"
                if key in result.quantiles:
                    row[f"{s}_P50"] = int(result.quantiles[key]["P50"][yr_idx])
            sector_rows.append(row)
        if sector_rows:
            pd.DataFrame(sector_rows).to_excel(writer, sheet_name="产业结构", index=False)

        # ── Sheet 8: 工位需求 ──
        desk_q = result.quantiles["desk_demand"]
        desk_data = {"年份": years}
        for q in ["P10", "P50", "P90", "P95"]:
            desk_data[f"工位需求_{q}"] = [int(v) for v in desk_q[q]]
        desk_data["物理最大工位数"] = max_desks
        desk_data["运营工位数上限"] = operational_desks
        desk_data["运营利用率上限"] = operational_limit
        if "unconstrained_desk_demand" in result.quantiles:
            ud = result.quantiles["unconstrained_desk_demand"]
            for q in ["P50", "P90"]:
                desk_data[f"无约束工位_{q}"] = [int(v) for v in ud[q]]
        # Utilization rates
        for q in ["P50", "P90"]:
            vals = [int(desk_data[f"工位需求_{q}"][i]) / max_desks for i in range(n_years)]
            desk_data[f"利用率_{q}"] = [f"{v:.1%}" for v in vals]
        df_desk = pd.DataFrame(desk_data)
        df_desk.to_excel(writer, sheet_name="工位需求", index=False)

        # ── Sheet 9: 硬件需求 ──
        hw = result.quantiles["hardware_hours"]
        hw_data = {"年份": years}
        for q in ["P10", "P50", "P90", "P95"]:
            hw_data[f"硬件需求_{q}"] = [round(v, 0) for v in hw[q]]
        pd.DataFrame(hw_data).to_excel(writer, sheet_name="硬件需求", index=False)

        # ── Sheet 10: 算力需求 ──
        cp_d = result.quantiles["compute_gpu_hours"]
        cp_data = {"年份": years}
        for q in ["P10", "P50", "P90", "P95"]:
            cp_data[f"算力需求_{q}"] = [round(v, 0) for v in cp_d[q]]
        pd.DataFrame(cp_data).to_excel(writer, sheet_name="算力需求", index=False)

        # ── Sheet 11: 等效节点规模 (fixed: no double discount) ──
        if plan_result.feasible and tco_result:
            eq_data = {"年份": years}
            eq_data["自建节点数"] = [
                int(tco_result.equiv_nodes_per_year[t])
                if t < len(tco_result.equiv_nodes_per_year) else 0
                for t in range(n_years)
            ]
            eq_data["外购等效节点"] = [
                round(tco_result.equiv_external_nodes[t], 1)
                if t < len(tco_result.equiv_external_nodes) else 0.0
                for t in range(n_years)
            ]
            eq_data["总等效节点"] = [
                round(tco_result.total_equiv_nodes[t], 1)
                if t < len(tco_result.total_equiv_nodes) else 0.0
                for t in range(n_years)
            ]
            # Service capacity per node (for audit)
            cp_cap = config["resources"]["compute"]
            theory = cp_cap["gpus_per_node"] * cp_cap["hours_per_day"] * cp_cap["days_per_year"]
            avail = theory * cp_cap["availability_ratio"]
            max_util = cp_cap.get("max_utilization", 0.90)
            service_per_node = avail * max_util
            eq_data["每节点服务能力(GPU小时)"] = round(service_per_node, 0)
            pd.DataFrame(eq_data).to_excel(writer, sheet_name="等效节点规模", index=False)

        # ── Sheet 12: 采购计划 ──
        if plan_result.feasible:
            plan_rows = []
            for p in plan_result.plans:
                plan_rows.append({
                    "年份": p.year,
                    "新增硬件(套)": int(p.hardware_purchase),
                    "新增算力节点": int(p.compute_purchase),
                    "硬件存量": int(p.hardware_stock),
                    "算力节点存量": int(p.compute_stock),
                    "年度投资(万元)": round(p.annual_capex_wan, 2),
                    "累计投资(万元)": round(sum(pp.annual_capex_wan for pp in plan_result.plans if pp.year <= p.year), 2),
                })
            pd.DataFrame(plan_rows).to_excel(writer, sheet_name="采购计划", index=False)

        # ── Sheet 13: 外购资源计划 ──
        if plan_result.feasible:
            ext_rows = []
            for p in plan_result.plans:
                ext_rows.append({
                    "年份": p.year,
                    "外购硬件(小时)": round(p.external_hardware_hours, 0),
                    "外购算力(GPU小时)": round(p.external_compute_gpu_hours, 0),
                    "外购模式": ext_mode,
                })
            if any(r["外购硬件(小时)"] > 0 or r["外购算力(GPU小时)"] > 0 for r in ext_rows):
                pd.DataFrame(ext_rows).to_excel(writer, sheet_name="外购资源计划", index=False)

        # ── Sheet 14: 利用率验证 ──
        if plan_result.feasible:
            util_rows = []
            for p in plan_result.plans:
                util_rows.append({
                    "年份": p.year,
                    "硬件P50利用率": f"{p.hardware_utilization_p50:.1%}",
                    "硬件P90利用率": f"{p.hardware_utilization_p90:.1%}",
                    "算力P50利用率": f"{p.compute_utilization_p50:.1%}",
                    "算力P90利用率": f"{p.compute_utilization_p90:.1%}",
                    "算力需求满足率": f"{p.compute_service_level:.1%}" if ext_mode == "on_demand_usage" else "N/A(预留模式)",
                })
            pd.DataFrame(util_rows).to_excel(writer, sheet_name="利用率验证", index=False)

        # ── Sheet 15: 投入比例 ──
        if ratio_result:
            ext_hw_cost = getattr(ratio_result, 'external_hardware_cost_wan', 0)
            ratio_rows = [
                ["指标", "数值", "说明"],
                ["总资源投入(万元)", round(ratio_result.total_input_wan, 2), "软性+硬件采购+自建算力+外购算力+外购硬件"],
                ["", "", ""],
                ["软性服务(万元)", round(ratio_result.soft_service_cost_wan, 2), "P50人数×人均年成本×10年"],
                ["科创硬件采购(万元)", round(ratio_result.hardware_purchase_wan, 2), "硬件套数×单价"],
                ["自建算力采购(万元)", round(ratio_result.self_build_compute_wan, 2), "自建节点数×单价"],
                ["外购算力(万元)", round(ratio_result.external_compute_cost_wan, 2), "外购GPU小时×单价"],
                ["外购硬件(万元)", round(ext_hw_cost, 2), "外购硬件服务小时×单价"],
                ["", "", ""],
                ["软性服务占比", f"{ratio_result.soft_ratio:.2%}", "软性服务/总投入"],
                ["科创硬件占比", f"{ratio_result.hardware_ratio:.2%}", "硬件采购/总投入"],
                ["自建算力占比", f"{ratio_result.self_build_compute_ratio:.2%}", "自建算力/总投入"],
                ["外购算力占比", f"{ratio_result.external_compute_ratio:.2%}", "外购算力/总投入"],
                ["", "", ""],
                ["硬性资源内部比例", "", "硬件+自建算力+外购资源"],
                ["  硬件占比", f"{ratio_result.hardware_internal_hw_ratio:.2%}", ""],
                ["  自建算力占比", f"{ratio_result.hardware_internal_compute_ratio:.2%}", ""],
                ["  外购资源占比", f"{ratio_result.hardware_internal_external_ratio:.2%}", ""],
                ["", "", ""],
                ["四项占比之和", f"{ratio_result.soft_ratio + ratio_result.hardware_ratio + ratio_result.self_build_compute_ratio + ratio_result.external_compute_ratio:.2%}", "应等于100%"],
            ]
            pd.DataFrame(ratio_rows[1:], columns=ratio_rows[0]).to_excel(
                writer, sheet_name="投入比例", index=False
            )

        # ── Sheet 16: 方案比较 ──
        if plan_result.feasible:
            comp_rows = []
            for p in plan_result.plans:
                comp_rows.append({
                    "年份": p.year,
                    "硬件套数": int(p.hardware_stock),
                    "算力节点数": int(p.compute_stock),
                    "外购硬件(小时)": round(p.external_hardware_hours, 0),
                    "外购算力(GPU小时)": round(p.external_compute_gpu_hours, 0),
                    "硬件利用率(P50)": f"{p.hardware_utilization_p50:.1%}",
                    "算力利用率(P50)": f"{p.compute_utilization_p50:.1%}",
                    "年度投资(万元)": round(p.annual_capex_wan, 2),
                })
            pd.DataFrame(comp_rows).to_excel(writer, sheet_name="方案比较", index=False)

        # ── Sheet 17: 压力测试 ──
        if stress_test_result:
            st_rows = []
            for scenario_name, sc_data in stress_test_result.get("comparison", {}).items():
                for metric, deltas in sc_data["deltas"].items():
                    for i, yr in enumerate(years):
                        if i < len(deltas.get("P50", [])):
                            st_rows.append({
                                "情景": sc_data.get("description", scenario_name),
                                "年份": yr,
                                "指标": metric,
                                "P50差值": round(deltas["P50"][i], 1) if i < len(deltas["P50"]) else 0,
                                "P90差值": round(deltas["P90"][i], 1) if i < len(deltas.get("P90", [])) else 0,
                            })
            if st_rows:
                pd.DataFrame(st_rows).to_excel(writer, sheet_name="压力测试", index=False)

        # ── Sheet 18: 蒙特卡洛收敛 ──
        ck = getattr(result, 'checkpoint_quantiles', None)
        if ck and len(ck) >= 2:
            sizes = sorted(ck.keys())
            conv_data: dict = {"检验指标": []}
            for s in sizes:
                conv_data[f"{s}次_P90"] = []
            if len(sizes) >= 2:
                conv_data[f"差异({sizes[-2]}→{sizes[-1]})"] = []

            _METRIC_LABELS = {
                ("employees", 2): "第3年人数",
                ("employees", 9): "第10年人数",
                ("desk_demand", None): "峰值工位需求",
                ("hardware_hours", None): "峰值硬件需求",
                ("compute_gpu_hours", None): "峰值算力需求",
            }

            for (metric, yr_idx), label in _METRIC_LABELS.items():
                if metric not in ck[sizes[0]]:
                    continue
                conv_data["检验指标"].append(label)

                vals_at_sizes = []
                for s in sizes:
                    p90 = ck[s][metric]["P90"]
                    if yr_idx is not None and yr_idx < len(p90):
                        v = p90[yr_idx]
                    elif yr_idx is None:
                        v = max(p90)
                    else:
                        v = p90[-1]
                    vals_at_sizes.append(v)
                    conv_data[f"{s}次_P90"].append(round(v, 1))

                if len(vals_at_sizes) >= 2:
                    prev, cur = vals_at_sizes[-2], vals_at_sizes[-1]
                    delta = abs(cur - prev) / max(prev, 1e-6)
                    conv_data[f"差异({sizes[-2]}→{sizes[-1]})"].append(
                        f"{delta:.1%}"
                    )

            if len(conv_data["检验指标"]) > 0:
                pd.DataFrame(conv_data).to_excel(
                    writer, sheet_name="蒙特卡洛收敛", index=False
                )

        # ── Sheet 19: 模型校验 (with Status field) ──
        val_rows = []
        if validation_records:
            for i, vr in enumerate(validation_records, 1):
                val_rows.append({
                    "#": i,
                    "年份": vr.year,
                    "资源": vr.resource,
                    "指标": vr.metric,
                    "实际值": round(vr.actual, 3) if isinstance(vr.actual, float) else vr.actual,
                    "下限": vr.lower_bound,
                    "上限": vr.upper_bound,
                    "严重程度": vr.severity,
                    "状态": getattr(vr, 'status', vr.severity),
                    "原因": vr.reason,
                    "建议": vr.suggested_action,
                })
        if not val_rows:
            val_rows.append({"#": 1, "年份": "", "资源": "", "指标": "", "实际值": "",
                            "下限": "", "上限": "", "严重程度": "Info",
                            "状态": "Pass",
                            "原因": "所有校验通过", "建议": ""})
        pd.DataFrame(val_rows).to_excel(writer, sheet_name="模型校验", index=False)

        # ── Sheet 20: 目标分解 (两阶段优化) ──
        if plan_result.feasible:
            obj_rows = []
            for p in plan_result.plans:
                obj_rows.append({
                    "年份": p.year,
                    "硬件CAPEX(万元)": round(p.hw_capex, 2),
                    "算力CAPEX(万元)": round(p.cp_capex, 2),
                    "外购硬件成本(万元)": round(p.ext_hw_cost, 6),
                    "外购算力成本(万元)": round(p.ext_cp_cost, 6),
                    "固定成本(万元)": round(p.fixed_cost, 2),
                    "现金成本合计(万元)": round(p.cash_cost, 2),
                    "硬件利用率偏差": round(p.hw_util_deviation, 4),
                    "算力利用率偏差": round(p.cp_util_deviation, 4),
                    "服务质量目标(无量纲)": round(p.service_objective, 4),
                })
            if obj_rows:
                df_obj = pd.DataFrame(obj_rows)
                df_obj.to_excel(writer, sheet_name="目标分解", index=False)

            # Add summary info sheet
            summary_rows = [
                ["两阶段优化摘要", "", ""],
                ["", "", ""],
                ["第一阶段目标值 Z*_cost (万元)", round(plan_result.stage1_cost_star, 2),
                 "min 现金成本 = CAPEX + 外购 + 固定成本"],
                ["第二阶段成本上限 (万元)", round(plan_result.stage1_cost_star * 1.05, 2),
                 "1.05 × Z*"],
                ["第二阶段服务质量目标", round(plan_result.stage2_service_objective, 4),
                 "min Σ|利用率-目标利用率| (无量纲)"],
                ["硬件采购策略", plan_result.hardware_mode, ""],
                ["总投资 (万元)", round(plan_result.total_capex_wan, 2), ""],
            ]
            pd.DataFrame(summary_rows[1:], columns=summary_rows[0]).to_excel(
                writer, sheet_name="两阶段优化摘要", index=False
            )

    return output_path


# ── All Figures ──

def generate_all_figures(
    result: SimulationResult,
    plan_result: CapacityPlanResult,
    config: dict,
    output_dir: str,
    ratio_result: Optional[RatioResult] = None,
) -> dict[str, str]:
    """Generate all standard figures and return a dict of name->path."""
    figures = {}
    d = _ensure_dir(output_dir)

    fig1 = plot_employees(result, os.path.join(d, "fig1_employees.png"))
    figures["fig1_employees"] = os.path.join(d, "fig1_employees.png")
    plt.close(fig1)

    fig4 = plot_desk_demand(result, config, os.path.join(d, "fig4_desk_demand.png"))
    figures["fig4_desk_demand"] = os.path.join(d, "fig4_desk_demand.png")
    plt.close(fig4)

    fig5 = plot_hardware_demand(result, plan_result, config,
                                os.path.join(d, "fig5_hardware_demand.png"))
    figures["fig5_hardware_demand"] = os.path.join(d, "fig5_hardware_demand.png")
    plt.close(fig5)

    fig6 = plot_compute_demand(result, plan_result, config,
                               os.path.join(d, "fig6_compute_demand.png"))
    figures["fig6_compute_demand"] = os.path.join(d, "fig6_compute_demand.png")
    plt.close(fig6)

    fig7 = plot_utilization(plan_result, config, os.path.join(d, "fig7_utilization.png"))
    figures["fig7_utilization"] = os.path.join(d, "fig7_utilization.png")
    plt.close(fig7)

    if ratio_result:
        fig8 = plot_investment_ratio(
            plan_result, ratio_result, config,
            os.path.join(d, "fig8_investment_ratio.png")
        )
        figures["fig8_investment_ratio"] = os.path.join(d, "fig8_investment_ratio.png")
        plt.close(fig8)

    return figures


def generate_json_report(
    result: SimulationResult,
    plan_result: CapacityPlanResult,
    ratio_result: Any,
    config: dict,
    output_path: str,
) -> str:
    """Save all results as a single JSON file."""
    data = {
        "scenario": result.scenario,
        "n_simulations": result.n_simulations,
        "quantiles": result.quantiles,
        "capacity_plan": {
            "feasible": plan_result.feasible,
            "total_capex_wan": plan_result.total_capex_wan,
            "total_hardware_capex": plan_result.total_hardware_capex,
            "total_compute_capex": plan_result.total_compute_capex,
            "total_external_compute_cost": plan_result.total_external_compute_cost,
            "total_external_hardware_cost": plan_result.total_external_hardware_cost,
            "objective_value": plan_result.objective_value,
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
                    "annual_capex_wan": p.annual_capex_wan,
                }
                for p in plan_result.plans
            ],
        },
    }
    if ratio_result:
        data["ratio_analysis"] = {
            "total_input_wan": ratio_result.total_input_wan,
            "soft_service_cost_wan": ratio_result.soft_service_cost_wan,
            "hardware_purchase_wan": ratio_result.hardware_purchase_wan,
            "self_build_compute_wan": ratio_result.self_build_compute_wan,
            "external_compute_cost_wan": ratio_result.external_compute_cost_wan,
            "soft_ratio": ratio_result.soft_ratio,
            "hardware_ratio": ratio_result.hardware_ratio,
            "self_build_compute_ratio": ratio_result.self_build_compute_ratio,
            "external_compute_ratio": ratio_result.external_compute_ratio,
        }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return output_path


def generate_stress_test_report(
    stress_result: dict,
    output_path: str,
) -> str:
    """Generate Excel report for stress test results with impact decomposition."""
    results = stress_result.get("results", {})
    if not results:
        return output_path

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        all_rows = []
        for key, sdata in results.items():
            desc = sdata.get("description", key)
            years = sdata.get("years", [])
            for yr_idx, yr in enumerate(years):
                row = {
                    "情景": desc,
                    "年份": yr,
                }
                for impact_type in ["gross_impact", "crowding_out", "net_impact"]:
                    if impact_type in sdata:
                        for q in ["P50", "P90"]:
                            vals = sdata[impact_type].get(q, [])
                            val = vals[yr_idx] if yr_idx < len(vals) else 0
                            row[f"{impact_type}_{q}"] = round(val, 1)
                all_rows.append(row)

        if all_rows:
            pd.DataFrame(all_rows).to_excel(writer, sheet_name="压力测试影响分解", index=False)

        # Per-scenario detail sheets
        for key, sdata in results.items():
            desc = sdata.get("description", key)
            years = sdata.get("years", [])
            # Build detail table
            detail = {"年份": years}
            for field, label in [
                ("employees_stress", "压力人数"),
                ("employees_baseline", "基准人数"),
                ("desk_demand_stress", "压力工位需求"),
                ("desk_demand_baseline", "基准工位需求"),
                ("rejected_stress", "压力被拒企业"),
                ("rejected_baseline", "基准被拒企业"),
                ("overflow_stress", "压力溢出人数"),
                ("overflow_baseline", "基准溢出人数"),
            ]:
                if field in sdata:
                    for q in ["P50", "P90"]:
                        vals = sdata[field].get(q, [])
                        detail[f"{label}_{q}"] = [int(v) for v in vals]
            # Impact decomposition
            for impact_type, ilabel in [
                ("gross_impact", "毛冲击(Δ人数)"),
                ("crowding_out", "挤出效应(Δ人数)"),
                ("net_impact", "净冲击(Δ人数)"),
            ]:
                if impact_type in sdata:
                    for q in ["P50", "P90"]:
                        vals = sdata[impact_type].get(q, [])
                        detail[f"{ilabel}_{q}"] = [round(v, 1) for v in vals]

            sheet_name = f"详情_{key}"[:31]  # Excel sheet name limit
            pd.DataFrame(detail).to_excel(writer, sheet_name=sheet_name, index=False)

    return output_path


def generate_robustness_report(
    robustness_results: dict,
    output_path: str,
) -> str:
    """Generate Excel report for robustness test results.

    robustness_results structure:
      {group_name: {subgroup: {metric: {P50: [...], P90: [...]}}}}
    """
    if not robustness_results:
        return output_path

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for group_name, subgroups in robustness_results.items():
            rows = []
            for sub_name, sub_data in subgroups.items():
                years = sub_data.get("years", [])
                row = {"情景组": group_name, "子情景": sub_name}
                for metric in ["employees", "desk_demand", "hardware_hours", "compute_gpu_hours"]:
                    if metric in sub_data:
                        for q in ["P50", "P90"]:
                            vals = sub_data[metric].get(q, [])
                            val = vals[-1] if vals else 0  # Year 10
                            row[f"{metric}_Y10_{q}"] = round(val, 0)
                rows.append(row)
            if rows:
                pd.DataFrame(rows).to_excel(
                    writer, sheet_name=f"稳健性_{group_name}"[:31], index=False
                )

    return output_path
