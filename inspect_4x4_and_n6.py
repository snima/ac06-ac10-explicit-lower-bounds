"""Inspect 4x4 rank-2 rigidity solutions and test n=6 Kronecker-Koszul (540x540)."""
from __future__ import annotations

import numpy as np
from ac10_rigidity_explorer import matrix_families, check_4x4_rank2_rigidity
from ac06_kronecker_koszul_explorer import build_kronecker_koszul_matrix, count_proper_colorings, rank_mod_prime, shifted_tensor
from ac06_test_top_patterns import asym_cauchy_tensor, asym_shifted_tensor


def inspect_4x4():
    mats4 = matrix_families(4)
    for name, A in mats4.items():
        res = check_4x4_rank2_rigidity(A)
        print(f"{name:20s}: R^Q(2)={res['exact_R2_Q']} | Q<=3={res['Q_rank2_with_3_changes']} | sample={res['sample_Q_sol']}")


def test_n6_k2():
    prime = 65521
    n = 6
    k = 2
    parts = [[[0, 1]], [[0], [1]], [[0], [1]]]
    shifts = [[2], [0, 0], [0, 0]]
    # Factors: (0,0,0)=C(6,4)=15, (0,0,1)=C(6,2)=15, (1,0,0)=6, (1,1,0)=6, (2,0,0)=6, (2,1,0)=6
    # Operator split (same_side=0):
    # Rows: (0,0,0)=15, (1,0,0)=6, (1,1,0)=6 -> 540
    # Cols: (0,0,1)=15, (2,0,0)=6, (2,1,0)=6 + unit factors -> 540
    r_facs = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1)]
    c_facs = [(0, 0, 1), (2, 0, 0), (2, 1, 0), (2, 0, 1), (2, 1, 1)]
    print("\n=== n=6, k=2 Kronecker-Koszul (540x540, rho=6, ordinary Koszul cap=9) ===")
    for tname, T in [
        ("Holden C_6 (sym)", shifted_tensor(6, prime)),
        ("Asym shifted 2^w", asym_shifted_tensor(6, prime)),
        ("Asym Cauchy", asym_cauchy_tensor(6, prime)),
    ]:
        mat, meta = build_kronecker_koszul_matrix(T, parts, shifts, r_facs, c_facs, prime)
        rk = rank_mod_prime(mat, prime)
        cert_lb = 1
        for q in range(1, 20):
            if rk > count_proper_colorings(k, meta["edges"], q) * meta["rho"]:
                cert_lb = q + 1
            else:
                break
        print(f"  {tname:25s}: rank={rk}/540 (rho={meta['rho']}) -> certified BR >= {cert_lb}")


if __name__ == "__main__":
    inspect_4x4()
    test_n6_k2()
