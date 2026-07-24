"""Streamlit 交互式仪表盘 — OPC 资源配置系统

Three independent run buttons:
  1. 运行基础模型 — Monte Carlo + optimization + ratios + TCO
  2. 运行稳健性检验 — 4 groups of robustness tests
  3. 关键企业压力测试 — 3 scenarios with impact decomposition

Separate result exports for each category.
"""

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path

import streamlit as st
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.opc_resource.config import load_config, validate_config
from src.opc_resource.monte_carlo import run_monte_carlo, save_result
from src.opc_resource.optimizer import optimize_capacity_plan, compute_tco_summary, optimize_both_modes
from src.opc_resource.ratio_analysis import calculate_soft_hardware_ratio
from src.opc_resource.reporting import (
    generate_all_figures,
    generate_excel_report,
    generate_stress_test_report,
    generate_robustness_report,
    plot_employees,
    plot_desk_demand,
    plot_utilization,
)
from src.opc_resource.stress_test import run_key_enterprise_stress_test
from src.opc_resource.validation import validate_model_outputs

# ── 页面配置 ──
st.set_page_config(
    page_title="OPC资源配置系统",
    page_icon="🏢",
    layout="wide",
)

st.title("🏢 OPC 青年科创创业社区 · 动态资源配置系统")
st.markdown("---")

# ── 会话状态初始化 ──
if "config" not in st.session_state:
    default_cfg_path = Path(__file__).resolve().parent.parent / "config" / "base.yaml"
    st.session_state.config = load_config(str(default_cfg_path))
    st.session_state.config_path = str(default_cfg_path)

# Baseline model results
if "result" not in st.session_state:
    st.session_state.result = None
if "plan_result" not in st.session_state:
    st.session_state.plan_result = None
if "cps_result" not in st.session_state:
    st.session_state.cps_result = None
if "co_result" not in st.session_state:
    st.session_state.co_result = None
if "ratio_result" not in st.session_state:
    st.session_state.ratio_result = None
if "tco_result" not in st.session_state:
    st.session_state.tco_result = None
if "val_records" not in st.session_state:
    st.session_state.val_records = []

# Robustness results
if "robustness_results" not in st.session_state:
    st.session_state.robustness_results = None

# Stress test results
if "stress_result" not in st.session_state:
    st.session_state.stress_result = None


# ── Sidebar ──
with st.sidebar:
    st.header("⚙️ 全局参数")

    n_sim = st.number_input("仿真次数", min_value=100, max_value=20000,
                            value=2000, step=100)
    seed = st.number_input("随机种子", value=2026, step=1)

    st.divider()

    # ── Button 1: 基础模型 ──
    st.subheader("① 基础模型")
    if st.button("▶ 运行基础模型", type="primary", use_container_width=True):
        config = st.session_state.config
        with st.spinner(f"正在运行 {n_sim} 次蒙特卡洛仿真…"):
            result = run_monte_carlo(config, scenario="baseline",
                                     n_simulations=int(n_sim), seed=int(seed))
        st.success(f"仿真完成（{int(n_sim)} 次）")

        with st.spinner("正在两阶段优化采购方案…"):
            cps_plan, co_plan = optimize_both_modes(result.quantiles, config, "baseline")
            plan_result = cps_plan  # cost_plus_service as primary
            if plan_result.feasible:
                st.success(f"两阶段优化可行，现金成本 Z*={plan_result.stage1_cost_star:.2f}万元")
            else:
                st.warning(f"优化不可行：{plan_result.infeasible_reason}")

        with st.spinner("正在计算投入比例…"):
            ratio_result = calculate_soft_hardware_ratio(
                result.quantiles, plan_result, config
            ) if plan_result.feasible else None

        with st.spinner("正在计算 TCO…"):
            tco_result = compute_tco_summary(plan_result, config) if plan_result.feasible else None

        val_records = validate_model_outputs(config, result, plan_result)

        st.session_state.result = result
        st.session_state.plan_result = plan_result
        st.session_state.cps_result = cps_plan
        st.session_state.co_result = co_plan
        st.session_state.ratio_result = ratio_result
        st.session_state.tco_result = tco_result
        st.session_state.val_records = val_records

    st.divider()

    # ── Button 2: 稳健性检验 ──
    st.subheader("② 稳健性检验")

    # Growth scenario
    growth_option = st.selectbox(
        "企业增长情景",
        ["baseline", "optimistic", "pessimistic"],
        key="rob_growth",
    )

    # Resource intensity factor
    intensity_factor = st.selectbox(
        "单位资源需求强度",
        [0.8, 1.0, 1.2],
        key="rob_intensity",
    )

    # External GPU price
    ext_gpu_price = st.selectbox(
        "外购算力价格(元/GPU小时)",
        [1.0, 1.5, 2.3, 3.0],
        key="rob_price",
    )

    # Desk ratio
    desk_ratio = st.selectbox(
        "工位配置系数",
        [0.75, 0.85, 0.95],
        key="rob_desk",
    )

    if st.button("▶ 运行稳健性检验", use_container_width=True):
        config = st.session_state.config
        results = {}

        # Group 1: Growth scenarios
        with st.spinner("稳健性检验: 企业增长情景…"):
            scenarios = {"pessimistic": None, "baseline": None, "optimistic": None}
            for sname in scenarios:
                cfg = deepcopy(config)
                # Try loading scenario config
                cfg_path = Path(__file__).resolve().parent.parent / "config"
                sc_path = cfg_path / f"{sname}.yaml"
                if sc_path.exists():
                    sc_cfg = load_config(str(sc_path))
                    if "recruitment" in sc_cfg and "annual_targets" in sc_cfg["recruitment"]:
                        cfg["recruitment"]["annual_targets"] = sc_cfg["recruitment"]["annual_targets"]
                r = run_monte_carlo(cfg, scenario=f"growth_{sname}",
                                    n_simulations=int(n_sim), seed=int(seed))
                results[f"growth_{sname}"] = r.quantiles

        # Group 2: Resource intensity
        with st.spinner(f"稳健性检验: 资源需求强度 factor={intensity_factor}…"):
            cfg = deepcopy(config)
            factor = float(intensity_factor)
            for sector in cfg.get("sectors", {}):
                if "hardware_multiplier" in cfg["sectors"][sector]:
                    base_hw = config["sectors"][sector]["hardware_multiplier"]
                    cfg["sectors"][sector]["hardware_multiplier"] = base_hw * factor
                if "compute_multiplier" in cfg["sectors"][sector]:
                    base_cp = config["sectors"][sector]["compute_multiplier"]
                    cfg["sectors"][sector]["compute_multiplier"] = base_cp * factor
            r = run_monte_carlo(cfg, scenario=f"intensity_{factor}",
                                n_simulations=int(n_sim), seed=int(seed))
            results[f"intensity_{factor}"] = r.quantiles

        # Group 3: External GPU price
        with st.spinner(f"稳健性检验: 外购算力价格 {ext_gpu_price}元/小时…"):
            cfg = deepcopy(config)
            price_wan = float(ext_gpu_price) * 0.0001  # 元→万元
            cfg["resources"]["compute"]["external_price_wan_per_gpu_hour"] = price_wan
            r = run_monte_carlo(cfg, scenario=f"price_{ext_gpu_price}",
                                n_simulations=int(n_sim), seed=int(seed))
            results[f"price_{ext_gpu_price}"] = r.quantiles

        # Group 4: Desk ratio
        with st.spinner(f"稳健性检验: 工位配置系数 {desk_ratio}…"):
            cfg = deepcopy(config)
            cfg["space"]["desk_sharing_ratio"] = float(desk_ratio)
            r = run_monte_carlo(cfg, scenario=f"desk_{desk_ratio}",
                                n_simulations=int(n_sim), seed=int(seed))
            results[f"desk_{desk_ratio}"] = r.quantiles

        st.session_state.robustness_results = results
        st.success("稳健性检验完成")

    st.divider()

    # ── Button 3: 压力测试 ──
    st.subheader("③ 压力测试")

    # Select which scenarios to run (multi-select)
    stress_scenarios = st.multiselect(
        "选择压力情景",
        ["y5_120p", "y5_200p", "y3_150p"],
        default=["y5_120p", "y5_200p", "y3_150p"],
        format_func=lambda x: {"y5_120p": "Y5 120人AI", "y5_200p": "Y5 200人AI",
                                "y3_150p": "Y3 150人AI"}.get(x, x),
        key="stress_scenarios",
    )

    if st.button("▶ 运行压力测试", use_container_width=True):
        with st.spinner("正在运行压力测试（配对逐路径计算）…"):
            stress_result = run_key_enterprise_stress_test(
                st.session_state.config,
                n_simulations=int(n_sim),
                seed=int(seed),
            )
            st.session_state.stress_result = stress_result
            st.success("压力测试完成")

    st.divider()

    # ── 配置上传 ──
    st.subheader("配置文件")
    uploaded = st.file_uploader("上传 YAML 配置文件", type=["yaml", "yml"])
    if uploaded:
        try:
            cfg = yaml.safe_load(uploaded)
            errors = validate_config(cfg)
            if errors:
                st.error("\n".join(errors))
            else:
                st.session_state.config = cfg
                st.success("配置文件已加载")
                st.rerun()
        except Exception as e:
            st.error(f"解析错误：{e}")

    if st.button("重置为默认配置"):
        default_cfg_path = Path(__file__).resolve().parent.parent / "config" / "base.yaml"
        st.session_state.config = load_config(str(default_cfg_path))
        st.rerun()


# ── 主区域 ──
tabs = st.tabs([
    "📊 基础模型",
    "🪑 资源需求与采购",
    "📈 利用率与校验",
    "🧪 稳健性检验",
    "📋 压力测试",
    "📥 结果导出",
])

# ── Tab 1: 基础模型 ──
with tabs[0]:
    st.header("基础模型：企业预测")

    if st.session_state.result is None:
        st.info("请先在左侧边栏点击「运行基础模型」。")
    else:
        r = st.session_state.result

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("入驻人数（容量受限）")
            emp_df = {
                "年份": r.years,
                "P10": [f"{int(v)}" for v in r.quantiles["employees"]["P10"]],
                "P50": [f"{int(v)}" for v in r.quantiles["employees"]["P50"]],
                "P90": [f"{int(v)}" for v in r.quantiles["employees"]["P90"]],
                "P95": [f"{int(v)}" for v in r.quantiles["employees"]["P95"]],
            }
            st.dataframe(emp_df, use_container_width=True)

        with col2:
            st.subheader("企业数量")
            ent_df = {
                "年份": r.years,
                "P10": [f"{int(v)}" for v in r.quantiles["enterprise_count"]["P10"]],
                "P50": [f"{int(v)}" for v in r.quantiles["enterprise_count"]["P50"]],
                "P90": [f"{int(v)}" for v in r.quantiles["enterprise_count"]["P90"]],
                "P95": [f"{int(v)}" for v in r.quantiles["enterprise_count"]["P95"]],
            }
            st.dataframe(ent_df, use_container_width=True)

        # Population decomposition (NEW)
        if "n_free" in r.quantiles:
            with st.expander("📊 四类人口分解"):
                pop_data = {
                    "年份": r.years,
                    "N_free(无约束)P50": [f"{int(v)}" for v in r.quantiles["n_free"]["P50"]],
                    "N_service(服务)P50": [f"{int(v)}" for v in r.quantiles.get("n_service", {}).get("P50", [0]*len(r.years))],
                    "N_onsite(园内)P50": [f"{int(v)}" for v in r.quantiles.get("n_onsite", {}).get("P50", [0]*len(r.years))],
                    "N_overflow(外溢)P50": [f"{int(v)}" for v in r.quantiles.get("n_overflow", {}).get("P50", [0]*len(r.years))],
                    "N_potential_gap(缺口)P50": [f"{int(v)}" for v in r.quantiles["n_potential_gap"]["P50"]],
                }
                st.dataframe(pop_data, use_container_width=True)

        fig = plot_employees(r)
        st.pyplot(fig)

# ── Tab 2: 资源需求与采购 ──
with tabs[1]:
    st.header("资源需求与采购方案")

    if st.session_state.result is None:
        st.info("请先运行基础模型。")
    else:
        r = st.session_state.result
        cfg = st.session_state.config
        max_desks = cfg["space"]["max_desks"]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("第10年工位 P50",
                      f"{int(r.quantiles['desk_demand']['P50'][-1])}")
        with col2:
            st.metric("第10年工位 P90",
                      f"{int(r.quantiles['desk_demand']['P90'][-1])}")
        with col3:
            over = r.quantiles['desk_demand']['P90'][-1] > max_desks
            st.metric("最大工位数", str(max_desks),
                      delta="超出" if over else "正常")

        fig = plot_desk_demand(r, cfg)
        st.pyplot(fig)

        # 采购方案
        pr = st.session_state.plan_result
        if pr and pr.feasible:
            st.subheader("两阶段优化采购方案")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("现金成本 Z*", f"{pr.stage1_cost_star:.2f} 万元")
            with col2:
                st.metric("服务质量目标", f"{pr.stage2_service_objective:.4f}" if pr.stage2_service_objective else "N/A")
            with col3:
                st.metric("硬件策略", pr.hardware_mode)

            plan_data = []
            for p in pr.plans:
                plan_data.append({
                    "年份": p.year,
                    "新增硬件(套)": int(p.hardware_purchase),
                    "新增算力节点": int(p.compute_purchase),
                    "硬件存量": int(p.hardware_stock),
                    "算力节点存量": int(p.compute_stock),
                    "现金成本(万元)": round(p.cash_cost, 2),
                })
            st.dataframe(plan_data, use_container_width=True)

            # TCO
            tco = st.session_state.tco_result
            if tco:
                with st.expander("💡 算力TCO分析"):
                    st.write(f"自建单位成本：{tco.build_tco_per_gpu_hour:.6f} 万元/GPU小时")
                    st.write(f"外购单价：{tco.external_price_per_gpu_hour:.6f} 万元/GPU小时")
                    st.write(f"连续等效节点(第10年)：{tco.total_equiv_nodes[-1]:.2f} 个")

# ── Tab 3: 利用率与校验 ──
with tabs[2]:
    st.header("设备利用率与模型校验")

    if st.session_state.plan_result is None:
        st.info("请先运行基础模型。")
    else:
        pr = st.session_state.plan_result
        if pr.feasible:
            fig = plot_utilization(pr, st.session_state.config)
            st.pyplot(fig)

            util_data = []
            for p in pr.plans:
                util_data.append({
                    "年份": p.year,
                    "硬件P50": f"{p.hardware_utilization_p50:.1%}",
                    "硬件P90": f"{p.hardware_utilization_p90:.1%}",
                    "算力P50": f"{p.compute_utilization_p50:.1%}",
                    "算力P90": f"{p.compute_utilization_p90:.1%}",
                })
            st.dataframe(util_data, use_container_width=True)

        # Validation records
        if st.session_state.val_records:
            with st.expander("✅ 模型校验记录"):
                vr = st.session_state.val_records
                vr_data = [{
                    "年份": v.year,
                    "资源": v.resource,
                    "指标": v.metric,
                    "实际值": v.actual,
                    "状态": v.status,
                    "说明": v.reason,
                } for v in vr[:20]]
                st.dataframe(vr_data, use_container_width=True)

# ── Tab 4: 稳健性检验 ──
with tabs[3]:
    st.header("稳健性检验结果")

    if st.session_state.robustness_results is None:
        st.info("请先在左侧边栏点击「运行稳健性检验」。")
    else:
        results = st.session_state.robustness_results
        # Display summary table
        summary = []
        for key, quantiles in results.items():
            for metric in ["employees", "desk_demand"]:
                if metric in quantiles:
                    summary.append({
                        "情景": key,
                        "指标": metric,
                        "Y10_P50": f"{int(quantiles[metric]['P50'][-1])}",
                        "Y10_P90": f"{int(quantiles[metric]['P90'][-1])}",
                    })
        st.dataframe(summary, use_container_width=True)

# ── Tab 5: 压力测试 ──
with tabs[4]:
    st.header("关键企业压力测试")

    sr = st.session_state.stress_result
    if sr is None:
        st.info("请先在左侧边栏点击「运行压力测试」。")
    else:
        results = sr.get("results", {})
        for key, sdata in results.items():
            with st.expander(f"{sdata['description']}"):
                years = sdata.get("years", [])
                impact_data = {"年份": years}
                for impact_type, label in [
                    ("gross_impact", "毛冲击(Δ人数)"),
                    ("crowding_out", "挤出效应(Δ人数)"),
                    ("net_impact", "净冲击(Δ人数)"),
                ]:
                    if impact_type in sdata:
                        impact_data[f"{label}_P50"] = [round(v, 1) for v in sdata[impact_type]["P50"]]
                        impact_data[f"{label}_P90"] = [round(v, 1) for v in sdata[impact_type]["P90"]]
                st.dataframe(impact_data, use_container_width=True)

# ── Tab 6: 结果导出 ──
with tabs[5]:
    st.header("导出结果")

    # Export 1: Baseline report
    st.subheader("基础模型报告")
    if st.session_state.result is None:
        st.info("请先运行基础模型。")
    else:
        if st.button("📥 导出基础模型Excel", key="export_baseline"):
            with tempfile.TemporaryDirectory() as tmpdir:
                r = st.session_state.result
                pr = st.session_state.plan_result
                rr = st.session_state.ratio_result
                tr = st.session_state.tco_result
                vr = st.session_state.val_records

                excel_path = os.path.join(tmpdir, "baseline_report.xlsx")
                generate_excel_report(
                    r, pr, st.session_state.config,
                    output_path=excel_path,
                    ratio_result=rr, tco_result=tr,
                    validation_records=vr,
                )
                with open(excel_path, "rb") as f:
                    st.download_button(
                        "📥 下载基础模型Excel",
                        data=f,
                        file_name="opc_baseline_report.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )

    st.divider()

    # Export 2: Robustness report
    st.subheader("稳健性检验报告")
    if st.session_state.robustness_results is None:
        st.info("请先运行稳健性检验。")
    else:
        if st.button("📥 导出稳健性Excel", key="export_robustness"):
            with tempfile.TemporaryDirectory() as tmpdir:
                excel_path = os.path.join(tmpdir, "robustness_report.xlsx")
                generate_robustness_report(
                    st.session_state.robustness_results,
                    output_path=excel_path,
                )
                with open(excel_path, "rb") as f:
                    st.download_button(
                        "📥 下载稳健性报告",
                        data=f,
                        file_name="opc_robustness_report.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )

    st.divider()

    # Export 3: Stress test report
    st.subheader("压力测试报告")
    if st.session_state.stress_result is None:
        st.info("请先运行压力测试。")
    else:
        if st.button("📥 导出压力测试Excel", key="export_stress"):
            with tempfile.TemporaryDirectory() as tmpdir:
                excel_path = os.path.join(tmpdir, "stress_report.xlsx")
                generate_stress_test_report(
                    st.session_state.stress_result,
                    output_path=excel_path,
                )
                with open(excel_path, "rb") as f:
                    st.download_button(
                        "📥 下载压力测试报告",
                        data=f,
                        file_name="opc_stress_report.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )

# ── 页脚 ──
st.markdown("---")
st.caption("OPC 青年科创创业社区 · 动态资源配置系统 v3.0")
