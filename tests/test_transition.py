"""Tests for state transition and enterprise evolution."""

import numpy as np

from opc_resource.random_utils import sample_state, seeded_generator, lognormal_multiplier


class TestTransitions:
    def setup_method(self):
        self.trans_matrix = {
            "S1": [0.42, 0.30, 0.00, 0.00, 0.00, 0.28, 0.00],
            "S2": [0.08, 0.58, 0.22, 0.00, 0.00, 0.10, 0.02],
        }
        self.states = ["S1", "S2", "S3", "S4", "S5", "EXIT", "GRADUATE"]

    def test_row_sum_to_one(self):
        for key, row in self.trans_matrix.items():
            assert abs(sum(row) - 1.0) < 1e-8

    def test_sample_state_returns_valid(self):
        rng = seeded_generator(42)
        for _ in range(100):
            state = sample_state("S1", self.trans_matrix, self.states, rng)
            assert state in self.states

    def test_no_illegal_skip(self):
        """S1 should not jump to S3+ in one transition."""
        rng = seeded_generator(42)
        for _ in range(1000):
            state = sample_state("S1", self.trans_matrix, self.states, rng)
            if state not in ("EXIT", "GRADUATE", "S1"):
                assert state == "S2", f"S1 jumped to {state}"

    def test_lognormal_mean_one(self):
        rng = seeded_generator(123)
        samples = np.array([lognormal_multiplier(0.25, rng=rng).item() for _ in range(100000)])
        assert abs(np.mean(samples) - 1.0) < 0.01

    def test_deterministic_seed(self):
        rng1 = seeded_generator(42)
        rng2 = seeded_generator(42)
        s1 = [sample_state("S1", self.trans_matrix, self.states, rng1) for _ in range(20)]
        s2 = [sample_state("S1", self.trans_matrix, self.states, rng2) for _ in range(20)]
        assert s1 == s2

    def test_different_seed_different_results(self):
        rng1 = seeded_generator(42)
        rng2 = seeded_generator(99)
        s1 = [sample_state("S1", self.trans_matrix, self.states, rng1) for _ in range(50)]
        s2 = [sample_state("S1", self.trans_matrix, self.states, rng2) for _ in range(50)]
        # Very unlikely to be identical
        assert s1 != s2
