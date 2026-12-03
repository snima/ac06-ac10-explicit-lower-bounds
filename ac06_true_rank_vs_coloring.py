"""Test whether the actual rank of Kronecker-Koszul M(T) on rank-q tensors is strictly
smaller than the coloring-count bound F_G(q)*rho (Dolezalek-Michalek Examples 3.6-3.7 phenomenon),
and verify why single-tuple rank rho_pi equals rho while the sum over colorings has subspace overlap.
"""
from __future__ import annotations

import itertools
import numpy as np
from ac06_kronecker_koszul_explorer import (
    build_kronecker_koszul_matrix,
    count_proper_colorings,
    matmul_2x2_tensor,
    rank_mod_prime,
    shifted_tensor,
)
from ac06_test_top_patterns import asym_cauchy_tensor, asym_shifted_tensor


def max_rank_on_rank_q(
    n: int,
    q: int,
    parts: list[list[list[int]]],
    shifts: list[list[int]],
    r_facs: list[tuple[int, int, int]],
    c_facs: list[tuple[int, int, int]],
    prime: int = 65521,
    trials: int = 8,
) -> tuple[int, int, tuple[int, int]]:
    """Sample `trials` generic rank-q tensors over F_prime and find the maximum rank of M(T)."""
    rng = np.random.default_rng(2026 + n * 100 + q)
    k = sum(len(b) for b in parts[0])
    max_rk = 0
    meta_out = None
    for _ in range(trials):
        T = np.zeros((n, n, n), dtype=np.int64)
        for _s in range(q):
            u = rng.integers(1, prime, size=n, dtype=np.int64)
            v = rng.integers(1, prime, size=n, dtype=np.int64)
            w = rng.integers(1, prime, size=n, dtype=np.int64)
            T = (T + np.einsum("i,j,k->ijk", u, v, w)) % prime
        mat, meta = build_kronecker_koszul_matrix(T, parts, shifts, r_facs, c_facs, prime)
        rk = rank_mod_prime(mat, prime)
        if rk > max_rk:
            max_rk = rk
        meta_out = meta
    fg_rho = count_proper_colorings(k, meta_out["edges"], q) * meta_out["rho"]
    return max_rk, fg_rho, meta_out["shape"]


if __name__ == "__main__":
    prime = 65521
    print("=== Testing True Rank of M(T) on Rank-q Tensors vs Coloring Bound F_G(q)*rho ===")

    # Case 1: n=4, k=2, parts=[[[0,1]], [[0],[1]], [[0],[1]]], shifts=[[0],[0,0],[0,1]] (96x96, rho=3)
    # Earlier we saw <2,2,2> and Asym2w got rank 64 out of 96, which only gave BR>=6 against F_G(q)*3.
    # What is the ACTUAL rank of M(T) when rank(T) = q?
    parts1 = [[[0, 1]], [[0], [1]], [[0], [1]]]
    shifts1 = [[0], [0, 0], [0, 1]]
    # Operator split (96x96):
    # (0,0,0)=6, (1,0,0)=4, (1,1,0)=4 -> 96
    # (0,0,1)=1, (2,0,0)=4, (2,1,0)=6, (2,1,1)=4 -> 96
    r_facs1 = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1)]
    c_facs1 = [(0, 0, 1), (2, 0, 0), (2, 1, 0), (2, 0, 1), (2, 1, 1)]
    print("\n-- Case 1: n=4, k=2, shifts=[[0],[0,0],[0,1]] (96x96, rho=3) --")
    for q in range(1, 8):
        mrk, fgr, shp = max_rank_on_rank_q(4, q, parts1, shifts1, r_facs1, c_facs1, prime, trials=6)
        print(f"  q={q}: true_max_rank(q)={mrk:3d} vs F_G({q})*rho={fgr:3d} (ratio={fgr/mrk if mrk else 0:.2f})")

    # Case 2: n=4, k=3, parts=[[[0,1],[2]], [[0,2],[1]], [[1,2],[0]]], shifts=[[0,0],[0,0],[0,0]] (144x96, rho=1)
    parts2 = [[[0, 1], [2]], [[0, 2], [1]], [[1, 2], [0]]]
    shifts2 = [[0, 0], [0, 0], [0, 0]]
    # factors of dim > 1: (m,0,0)=6, (m,1,0)=4 for m=0,1,2 -> 6*6*4=144 vs 6*4*4=96
    r_facs2 = [(0, 0, 0), (1, 0, 0), (2, 1, 0)] + [(m, b, 1) for m in range(3) for b in range(2)]
    c_facs2 = [(0, 1, 0), (1, 1, 0), (2, 0, 0)]
    print("\n-- Case 2: n=4, k=3 triangle, shifts=0 (144x96, rho=1) --")
    for q in range(1, 8):
        mrk, fgr, shp = max_rank_on_rank_q(4, q, parts2, shifts2, r_facs2, c_facs2, prime, trials=6)
        print(f"  q={q}: true_max_rank(q)={mrk:3d} vs F_G({q})*rho={fgr:3d}")
    for name, T in [("<2,2,2>", matmul_2x2_tensor(prime)), ("Holden C_4", shifted_tensor(4, prime)), ("Asym2w_4", asym_shifted_tensor(4, prime))]:
        mat, _ = build_kronecker_koszul_matrix(T, parts2, shifts2, r_facs2, c_facs2, prime)
        print(f"    {name:12s}: rank={rank_mod_prime(mat, prime)}/96")

    # Case 3: n=5, k=2, parts=[[[0,1]], [[0],[1]], [[0],[1]]], shifts=[[1],[0,0],[0,1]]
    # Block (0,0): t=2, p=1 -> C(5,3)=10, C(5,1)=5, rho0=C(3,1)=3
    # Block (2,1): t=1, p=1 -> C(5,2)=10, C(5,1)=5, rho2=C(4,1)=4
    # Others: t=1, p=0 -> 5, 1, rho=1. Total rho = 12.
    parts3 = [[[0, 1]], [[0], [1]], [[0], [1]]]
    shifts3 = [[1], [0, 0], [0, 1]]
    r_facs3 = [(0, 0, 0), (2, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (2, 0, 1)]  # 10 * 10 * 5 = 500
    c_facs3 = [(0, 0, 1), (2, 1, 1), (1, 1, 0), (2, 0, 0)]  # 5 * 5 * 5 * 5 = 625
    print("\n-- Case 3: n=5, k=2, shifts=[[1],[0,0],[0,1]] (500x625, rho=12) --")
    for q in range(1, 11):
        mrk, fgr, shp = max_rank_on_rank_q(5, q, parts3, shifts3, r_facs3, c_facs3, prime, trials=4)
        print(f"  q={q:2d}: true_max_rank(q)={mrk:3d} vs F_G({q:2d})*rho={fgr:4d}")
    for name, T in [("Holden C_5", shifted_tensor(5, prime)), ("Asym2w_5", asym_shifted_tensor(5, prime)), ("AsymCauchy_5", asym_cauchy_tensor(5, prime))]:
        mat, _ = build_kronecker_koszul_matrix(T, parts3, shifts3, r_facs3, c_facs3, prime)
        print(f"    {name:12s}: rank={rank_mod_prime(mat, prime)}/500")
