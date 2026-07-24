"""Streamlit 交互式仪表盘 — OPC 资源配置系统"""

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path

import streamlit as st
import yaml
from matplotlib import font_manager

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.opc_resource.config import load_config, validate_config
from src.opc_resource.monte_carlo import run_monte_carlo, save_result
from src.opc_resource.optimizer import optimize_capacity_plan, compute_tco_summary
from src.opc_resource.ratio_analysis import calculate_soft_hardware_ratio
from src.opc_resource.reporting import (
    generate_all_figures,
    generate_excel_report,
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
if "result" not in st.session_state:
    st.session_state.result = None
if "plan_result" not in st.session_state:
    st.session_state.plan_result = None
if "ratio_result" not in st.session_state:
    st.session_state.ratio_result = None
if "tco_result" not in st.session_state:
    st.session_state.tco_result = None
if "val_records" not in st.session_state:
    st.session_state.val_records = []


def run_model(config, n_sim, seed):
    """运行完整模型流水线。"""
    with st.spinner(f"正在运行 {n_sim} 次蒙特卡洛仿真…"):
        result = run_monte_carlo(config, scenario="baseline",
                                 n_simulations=n_sim, seed=seed)
    st.success(f"仿真完成（{n_sim} 次）")

    with st.spinner("正在优化采购方案…"):
        plan_result = optimize_capacity_plan(result.quantiles, config)
        if plan_result.feasible:
            st.success(f"优化可行，设备总投资：{plan_result.total_capex_wan:.2f} 万元")
        else:
            st.warning(f"优化不可行：{plan_result.infeasible_reason}")

    with st.spinner("正在计算投入比例…"):
        ratio_result = calculate_soft_hardware_ratio(
            result.quantiles, plan_result, config
        )

    with st.spinner("正在计算 TCO…"):
        tco_result = compute_tco_summary(plan_result, config) if plan_result.feasible else None

    val_records = validate_model_outputs(config, result, plan_result)

    st.session_state.result = result
    st.session_state.plan_result = plan_result
    st.session_state.ratio_result = ratio_result
    st.session_state.tco_result = tco_result
    st.session_state.val_records = val_records

    return result, plan_result, ratio_result, val_records


# ── 侧边栏 ──
with st.sidebar:
    st.header("⚙️ 参数设置")

    n_sim = st.number_input("仿真次数", min_value=100, max_value=20000,
                            value=2000, step=100)
    seed = st.number_input("随机种子", value=2026, step=1)

    if st.button("▶ 运行模型", type="primary", use_container_width=True):
        run_model(st.session_state.config, int(n_sim), int(seed))

    st.divider()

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


# ── 选项卡 ──
tabs = st.tabs([
    "📊 企业预测",
    "🪑 资源需求",
    "💰 采购方案",
    "📈 利用率",
    "🧪 压力测试",
    "📋 报告下载",
])

# ── 选项卡 1：企业预测 ──
with tabs[0]:
    st.header("企业数量与入驻人数预测")

    if st.session_state.result is None:
        st.info("请先在左侧边栏点击「运行模型」。")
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

        # 无约束需求对比
        if "unconstrained_employees" in r.quantiles:
            with st.expander("📈 无约束自然需求（已超出容量上限）"):
                uc = r.quantiles["unconstrained_employees"]
                uc_df = {
                    "年份": r.years,
                    "P10": [f"{int(v)}" for v in uc["P10"]],
                    "P50": [f"{int(v)}" for v in uc["P50"]],
                    "P90": [f"{int(v)}" for v in uc["P90"]],
                    "P95": [f"{int(v)}" for v in uc["P95"]],
                }
                st.dataframe(uc_df, use_container_width=True)

                # Overflow
                if "overflow_employees" in r.quantiles:
                    ov = r.quantiles["overflow_employees"]
                    ov_df = {
                        "年份": r.years,
                        "P50 溢出人数": [f"{int(v)}" for v in ov["P50"]],
                        "P90 溢出人数": [f"{int(v)}" for v in ov["P90"]],
                    }
                    st.subheader("容量溢出人数")
                    st.dataframe(ov_df, use_container_width=True)

        fig = plot_employees(r)
        st.pyplot(fig)

# ── 选项卡 2：资源需求 ──
with tabs[1]:
    st.header("配套资源需求")

    if st.session_state.result is None:
        st.info("请先运行模型。")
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

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("硬件需求（第10年）")
            st.metric("P50", f"{r.quantiles['hardware_hours']['P50'][-1]:.0f} 小时")
            st.metric("P90", f"{r.quantiles['hardware_hours']['P90'][-1]:.0f} 小时")
        with col2:
            st.subheader("算力需求（第10年）")
            st.metric("P50", f"{r.quantiles['compute_gpu_hours']['P50'][-1]:.0f} GPU小时")
            st.metric("P90", f"{r.quantiles['compute_gpu_hours']['P90'][-1]:.0f} GPU小时")

        # Equiv nodes
        tco = st.session_state.tco_result
        if tco:
            st.subheader("等效节点规模")
            eq_df = {
                "年份": r.years,
                "自建节点": [f"{int(tco.equiv_nodes_per_year[t])}" if t < len(tco.equiv_nodes_per_year) else "0" for t in range(len(r.years))],
                "外购等效节点": [f"{tco.equiv_external_nodes[t]:.1f}" if t < len(tco.equiv_external_nodes) else "0" for t in range(len(r.years))],
            }
            st.dataframe(eq_df, use_container_width=True)

# ── 选项卡 3：采购方案 ──
with tabs[2]:
    st.header("设备采购优化方案")

    if st.session_state.plan_result is None:
        st.info("请先运行模型。")
    else:
        pr = st.session_state.plan_result

        if not pr.feasible:
            st.error(f"优化不可行：{pr.infeasible_reason}")
        else:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("设备总投资", f"{pr.total_capex_wan:.2f} 万元")
            with col2:
                st.metric("硬件设备投资", f"{pr.total_hardware_capex:.2f} 万元")
            with col3:
                st.metric("算力设备投资", f"{pr.total_compute_capex:.2f} 万元")

            plan_data = []
            for p in pr.plans:
                plan_data.append({
                    "年份": p.year,
                    "新增硬件(套)": int(p.hardware_purchase),
                    "新增算力节点": int(p.compute_purchase),
                    "硬件存量": int(p.hardware_stock),
                    "算力节点存量": int(p.compute_stock),
                    "外购GPU小时": f"{p.external_compute_gpu_hours:.0f}",
                    "外购硬件小时": f"{p.external_hardware_hours:.0f}",
                    "年度投资(万元)": p.annual_capex_wan,
                })
            st.dataframe(plan_data, use_container_width=True)

            # TCO info
            tco = st.session_state.tco_result
            if tco:
                with st.expander("💡 算力TCO分析"):
                    st.write(f"自建单位成本：{tco.build_tco_per_gpu_hour:.6f} 万元/GPU小时")
                    st.write(f"外购单价：{tco.external_price_per_gpu_hour:.6f} 万元/GPU小时")
                    st.write(f"盈亏平衡外购价格：{tco.breakeven_external_price:.6f} 万元/GPU小时")
                    st.write(f"自建节点数：{tco.build_nodes}")
                    if tco.build_tco_per_gpu_hour > tco.external_price_per_gpu_hour:
                        st.info("当前外购价格低于自建成本，经济最优方案为外购算力。")
                    else:
                        st.info("当前自建成本低于外购价格，自建算力更经济。")

# ── 选项卡 4：利用率 ──
with tabs[3]:
    st.header("设备利用率验证")

    if st.session_state.plan_result is None:
        st.info("请先运行模型。")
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
                    "算力满足率": f"{p.compute_service_level:.1%}" if hasattr(p, 'compute_service_level') else "—",
                })
            st.dataframe(util_data, use_container_width=True)

# ── 选项卡 5：压力测试 ──
with tabs[4]:
    st.header("关键企业压力测试")

    if st.button("运行压力测试"):
        with st.spinner("正在运行压力测试（每种情景 1000 次仿真）…"):
            stress_result = run_key_enterprise_stress_test(
                st.session_state.config,
                n_simulations=1000,
                seed=int(seed) if "seed" in dir() else 2026,
            )
            st.session_state.stress_result = stress_result
            st.success("压力测试完成")

    if "stress_result" in st.session_state:
        sr = st.session_state.stress_result
        for scenario, sc_data in sr.get("comparison", {}).items():
            with st.expander(f"{sc_data['description']}"):
                for metric, deltas in sc_data["deltas"].items():
                    max_delta = max(deltas['P50']) if deltas['P50'] else 0
                    st.write(f"**{metric}** — P50 最大增量：{max_delta:.1f}")

# ── 选项卡 6：报告下载 ──
with tabs[5]:
    st.header("生成报告")

    if st.session_state.result is None:
        st.info("请先运行模型。")
    else:
        if st.button("生成 Excel 报告"):
            with tempfile.TemporaryDirectory() as tmpdir:
                result = st.session_state.result
                plan_result = st.session_state.plan_result
                ratio_result = st.session_state.ratio_result
                tco_result = st.session_state.tco_result
                config = st.session_state.config
                val_records = st.session_state.val_records

                excel_path = os.path.join(tmpdir, "final_report.xlsx")
                generate_excel_report(
                    result, plan_result, config,
                    output_path=excel_path,
                    ratio_result=ratio_result,
                    tco_result=tco_result,
                    validation_records=val_records,
                )

                with open(excel_path, "rb") as f:
                    st.download_button(
                        "📥 下载 Excel 报告",
                        data=f,
                        file_name="opc_final_report.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )

                figures_dir = os.path.join(tmpdir, "figures")
                os.makedirs(figures_dir, exist_ok=True)
                figures = generate_all_figures(
                    result, plan_result, config,
                    output_dir=figures_dir,
                    ratio_result=ratio_result,
                )
                for name, path in figures.items():
                    with open(path, "rb") as f:
                        st.download_button(
                            f"📥 {name}.png",
                            data=f,
                            file_name=f"{name}.png",
                            mime="image/png",
                        )

# ── 页脚 ──
st.markdown("---")
st.caption("OPC 青年科创创业社区 · 动态资源配置系统 v2.0")
