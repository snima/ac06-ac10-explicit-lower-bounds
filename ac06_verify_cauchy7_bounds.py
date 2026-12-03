"""Verify exact secant dimensions (r=48, 49) in 7x16x16, Cauchy-7 K_3 rank=559,
and the 5-slice (D, M4, M5, M6, M7) K_2 rank=156 obstruction at primes 1000003 and 65521.
"""
from __future__ import annotations

from itertools import combinations
import numpy as np

from ac06_pathb_cauchy7_audit import (
    koszul_p3_rank_mod,
    rank_mod,
    terracini_rank_mod,
)
from ac06_test_cauchy_coupling import build_cauchy7_mod


def restricted_koszul(slices: list[np.ndarray]) -> np.ndarray:
    q, n = len(slices), slices[0].shape[0]
    basis = list(combinations(range(q), 2))
    target = {w: i for i, w in enumerate(combinations(range(q), 3))}
    matrix = np.zeros((len(target) * n, len(basis) * n), dtype=np.int64)
    for j, wedge in enumerate(basis):
        for k, slice_matrix in enumerate(slices):
            if k in wedge:
                continue
            i = target[tuple(sorted(wedge + (k,)))]
            sign = (-1) ** sum(u < k for u in wedge)
            matrix[n * i : n * (i + 1), n * j : n * (j + 1)] = sign * slice_matrix
    return matrix


def main() -> None:
    for prime in (1_000_003, 65_521):
        for r, expected in ((48, 1776), (49, 1792)):
            res = terracini_rank_mod(7, 16, r, prime)
            assert res == (expected, expected, 1792), f"Terracini failed at p={prime}, r={r}: {res}"
        slices = build_cauchy7_mod(16, prime)
        k3 = koszul_p3_rank_mod(slices, prime)
        assert k3 == (559, 560), f"K3 failed at p={prime}: {k3}"
        restriction = [slices[k] for k in (1, 3, 4, 5, 6)]
        k2_rk = rank_mod(restricted_koszul(restriction), prime)
        assert k2_rk == 156, f"Restricted K2 failed at p={prime}: {k2_rk}"
        print(f"prime={prime}: all 4 checks passed (r48=1776, r49=1792, K3=559/560, K2_rest=156/160)")


if __name__ == "__main__":
    main()
