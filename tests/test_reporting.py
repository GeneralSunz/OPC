"""Tests for the reporting module."""

import copy
import os
import tempfile

from opc_resource.monte_carlo import run_monte_carlo
from opc_resource.optimizer import optimize_capacity_plan
from opc_resource.ratio_analysis import calculate_soft_hardware_ratio
from opc_resource.reporting import (
    generate_excel_report,
    generate_json_report,
    generate_all_figures,
)

from .test_config import SAMPLE_CONFIG


# Lower recruitment targets for feasible optimizer results
_LOW_RECRUITMENT_CFG = copy.deepcopy(SAMPLE_CONFIG)
_LOW_RECRUITMENT_CFG["recruitment"] = dict(_LOW_RECRUITMENT_CFG["recruitment"])
_LOW_RECRUITMENT_CFG["recruitment"]["annual_targets"] = [8, 6, 5, 4, 3, 3, 2, 2, 1, 1]


class TestReporting:
    def setup_method(self):
        cfg = _LOW_RECRUITMENT_CFG
        self.result = run_monte_carlo(cfg, "test", n_simulations=100, seed=42)
        self.plan = optimize_capacity_plan(self.result.quantiles, cfg)
        self.ratio = calculate_soft_hardware_ratio(
            self.result.quantiles, self.plan, cfg
        )

    def test_excel_report_creates_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "report.xlsx")
            result = generate_excel_report(
                self.result, self.plan, SAMPLE_CONFIG,
                output_path=path,
                ratio_result=self.ratio,
            )
            assert os.path.exists(result)
            assert os.path.getsize(result) > 0

    def test_json_report_creates_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "report.json")
            result = generate_json_report(
                self.result, self.plan, self.ratio,
                SAMPLE_CONFIG, output_path=path,
            )
            assert os.path.exists(result)
            assert os.path.getsize(result) > 0

    def test_generate_figures(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            figures = generate_all_figures(
                self.result, self.plan, SAMPLE_CONFIG,
                output_dir=tmpdir,
                ratio_result=self.ratio,
            )
            assert len(figures) >= 6  # at least 6 figures
            for name, path in figures.items():
                assert os.path.exists(path), f"Figure {name} not created at {path}"
