"""Unit tests for LDPC Ising model generators.

These tests use tiny matrices to validate:
  * Correct number of variables (original + auxiliaries).
  * Expected h and J coefficients for simple constraint cases.
  * Constant term c from penalty additions.

Note: `pytest` is configured (see `pyproject.toml`) to look in the `tests/` folder.
Keeping tests here means you must invoke them explicitly, e.g.:
	pytest ising/generators/ldpc_generator_test.py
"""

import numpy as np
import pytest

from ising.generators.LDPC import LDPCGenerator_GM, LDPCGenerator_PCM


def test_ldpc_gm_single_variable_rows():
	"""Rows of weight 1 should only add to h, no auxiliaries."""
	# Generator matrix G: two rows, each touches a single message bit
	G = np.array([[1, 0],
				  [0, 1]], dtype=int)
	r = np.array([0.2, -0.3])  # soft info
	model = LDPCGenerator_GM(G, r)

	# Expect only original spins: M = 2
	assert model.num_variables == 2
	# h contributions: (r[i] - 0.5) for each active bit in a weight-1 row
	expected_h = np.array([0.2 - 0.5, -0.3 - 0.5], dtype=np.float32)
	np.testing.assert_allclose(model.h, expected_h)
	# No quadratic terms
	assert model.num_interactions == 0
	# Constant term untouched
	assert model.c == pytest.approx(0.0)


def test_ldpc_gm_weight_two_row():
	"""Row of weight 2 should add a single J interaction with (r - 0.5)."""
	G = np.array([[1, 1]], dtype=int)  # N=1, M=2, weight-2 constraint
	r = np.array([0.9])
	model = LDPCGenerator_GM(G, r)

	assert model.num_variables == 2
	# h stays zero (no weight-1 rows)
	np.testing.assert_allclose(model.h, np.zeros(2))
	# J[0,1] = r[0] - 0.5 = 0.4
	assert model.J[0, 1] == pytest.approx(0.9 - 0.5)
	# Only one interaction nonzero
	assert model.num_interactions == 1
	assert model.c == pytest.approx(0.0)


def test_ldpc_gm_weight_three_row_aux_structure():
	"""Row of weight 3 creates 3 product spins + 2 helper spins = 5 auxiliaries."""
	G = np.array([[1, 1, 1]], dtype=int)  # N=1, M=3, weight-3 constraint
	r = np.array([0.7])
	lambda_pen = 0.5
	model = LDPCGenerator_GM(G, r, lambda_pen=lambda_pen)

	# Original spins: 3; auxiliaries: M_i + (M_i - 1) = 3 + 2 = 5; total = 8
	assert model.num_variables == 8

	# Indices: originals 0,1,2 | product spins 3,4,5 | helper spins 6,7
	# Derived expected h values from two product constraints + ML term on final product spin.
	# First constraint (m=1): pm=4, pm_prev=3, im=1, am=6
	# Second constraint (m=2): pm=5, pm_prev=4, im=2, am=7
	# ML term added to p_Mi = index 5: (r[0] - 0.5)
	r0 = r[0]
	expected_h = np.zeros(8)
	expected_h[1] += 2 * lambda_pen
	expected_h[2] += 2 * lambda_pen
	expected_h[3] += 2 * lambda_pen
	expected_h[4] += -lambda_pen + 2 * lambda_pen  # (-0.5 + 1.0) = 0.5
	expected_h[5] += -lambda_pen + (r0 - 0.5)
	expected_h[6] += -4 * lambda_pen
	expected_h[7] += -4 * lambda_pen
	np.testing.assert_allclose(model.h, expected_h.astype(np.float32))

	# Expected J entries (stored upper-triangular):
	def J_expect(i, j):
		return model.J[i, j]

	# First constraint
	assert J_expect(3, 4) == pytest.approx(-lambda_pen)      # pm, pm_prev
	assert J_expect(1, 4) == pytest.approx(-lambda_pen)      # pm, im
	assert J_expect(1, 3) == pytest.approx(2 * lambda_pen)   # pm_prev, im
	assert J_expect(4, 6) == pytest.approx(2 * lambda_pen)   # pm, am
	assert J_expect(3, 6) == pytest.approx(-4 * lambda_pen)  # pm_prev, am
	assert J_expect(1, 6) == pytest.approx(-4 * lambda_pen)  # im, am
	# Second constraint
	assert J_expect(4, 5) == pytest.approx(-lambda_pen)
	assert J_expect(2, 5) == pytest.approx(-lambda_pen)
	assert J_expect(2, 4) == pytest.approx(2 * lambda_pen)
	assert J_expect(5, 7) == pytest.approx(2 * lambda_pen)
	assert J_expect(4, 7) == pytest.approx(-4 * lambda_pen)
	assert J_expect(2, 7) == pytest.approx(-4 * lambda_pen)

	# Constant term: 2 product constraints * (7 * lambda_pen) = 7.0
	assert model.c == pytest.approx(2 * 7 * lambda_pen)


def test_ldpc_pcm_weight_two_parity_check():
	"""PCM: weight-2 parity check adds a single J term and constant."""
	H = np.array([[1, 1, 0]], dtype=int)  # K=1, N=3
	r = np.array([0.0, 0.0, 0.0])
	lambda_pc = 0.3
	model = LDPCGenerator_PCM(H, r, lambda_pc=lambda_pc)

	# No auxiliaries since max row weight is 2
	assert model.num_variables == 3
	# ML terms: each original bit gets (r[i] - 0.5) = -0.5
	np.testing.assert_allclose(model.h[:3], -0.5 * np.ones(3))
	# Parity check weight-2 adds J[0,1] = -0.5 * lambda_pc
	assert model.J[0, 1] == pytest.approx(-0.5 * lambda_pc)
	# Constant adjusted by +0.5 * lambda_pc
	assert model.c == pytest.approx(0.5 * lambda_pc)


def test_ldpc_pcm_weight_three_parity_check_aux():
	"""PCM: weight-3 parity check introduces auxiliaries and expected penalties."""
	H = np.array([[1, 1, 1]], dtype=int)  # Single check of weight 3
	r = np.zeros(3)
	lambda_pc = 0.3
	lambda_pen = 0.5
	model = LDPCGenerator_PCM(H, r, lambda_pc=lambda_pc, lambda_pen=lambda_pen)

	# Original spins N=3; auxiliaries: weight3 => 3 product + 2 helper =5 => total 8
	assert model.num_variables == 8

	# Channel ML contributions: each original bit h[i] = -0.5
	assert model.h[0] == pytest.approx(-0.5)
	assert model.h[1] == pytest.approx(2 * lambda_pen - 0.5)  # +2*lambda_pen from first product constraint
	assert model.h[2] == pytest.approx(2 * lambda_pen - 0.5)  # +2*lambda_pen from second product constraint

	# Final product spin index = 5 gets: -lambda_pen (from second constraint) + (-0.5*lambda_pc) parity-check term
	assert model.h[5] == pytest.approx(-lambda_pen - 0.5 * lambda_pc)

	# Constant: parity check adds +0.5*lambda_pc; two product constraints add 2 * 7 * lambda_pen / 2 = 7.0
	expected_c = 0.5 * lambda_pc + 7.0
	assert model.c == pytest.approx(expected_c)


if __name__ == "__main__":  # Allow running directly via `python ldpc_generator_test.py`
	import sys
	import pytest as _pytest
	sys.exit(_pytest.main([__file__]))