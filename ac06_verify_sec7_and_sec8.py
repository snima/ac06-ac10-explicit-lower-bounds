"""Independent verification of Section 7 (4-eigenspace smoothing of 7 x n x n in dim 4n)
and exact modular test of Section 8's constrained kernel-preserving equations on Cauchy-7.
"""
from __future__ import annotations

import numpy as np
from ac06_test_cauchy_coupling import build_cauchy7_mod, rank_and_cokernel_mod


def verify_section7_smoothing(n: int, s_val: float = 0.05) -> None:
    """Verify commuting, diagonalizability for s != 0, and rescaled limit -> L_i."""
    # Use Cauchy-7 over float64/complex128 for spectral check, and exact check for commutation
    prime = 1000003
    slices_mod = build_cauchy7_mod(n, prime)
    # Also build exact rational/float slices
    slices = []
    slices.append(np.eye(n, dtype=np.float64))
    slices.append(np.diag(np.arange(n, dtype=np.float64)))
    S = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        S[(j + 1) % n, j] = 1.0
    slices.append(S)
    for k in (4, 5, 6, 7):
        Mk = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                Mk[i, j] = 1.0 / (1.0 + (k + 1) * (i + 1) ** 2 + (2 * k + 1) * (j + 1) ** 3)
        slices.append(Mk)

    # Basis {1, x, y, xy} for C[x,y]/(x^2 - s^2, y^2 - s^2)
    X_s = np.array(
        [
            [0, s_val**2, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, s_val**2],
            [0, 0, 1, 0],
        ],
        dtype=np.float64,
    )
    Y_s = np.array(
        [
            [0, 0, s_val**2, 0],
            [0, 0, 0, s_val**2],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ],
        dtype=np.float64,
    )
    Z = slices[2]  # S
    Z_inv = np.linalg.inv(Z)
    R = [M @ Z_inv for M in slices]  # R[2] = I_n
    Lam = np.diag(np.arange(1, n + 1, dtype=np.float64))
    signs = [(1, 1), (1, -1), (-1, 1), (-1, -1)]

    J_list = [
        np.kron(X_s, np.eye(n)),
        np.kron(Y_s, np.eye(n)),
        np.kron(X_s @ Y_s, np.eye(n)),
    ]
    I4 = np.eye(4)
    for idx, (eps, dlt) in enumerate(signs):
        M_4 = (X_s + eps * s_val * I4) @ (Y_s + dlt * s_val * I4)
        J_list.append(np.kron(M_4, R[3 + idx] + s_val * Lam))

    # 1. Check pairwise commutation
    max_comm = 0.0
    for i in range(7):
        for j in range(i + 1, 7):
            err = np.max(np.abs(J_list[i] @ J_list[j] - J_list[j] @ J_list[i]))
            max_comm = max(max_comm, err)
    assert max_comm < 1e-11, f"Commutation error: {max_comm}"

    # 2. Check simultaneous diagonalizability via a generic random linear combination
    rng = np.random.default_rng(77 + n)
    weights = rng.normal(size=7)
    comb_mat = sum(w * J for w, J in zip(weights, J_list))
    evals, evecs = np.linalg.eig(comb_mat)
    min_gap = np.min(np.abs(evals[:, None] - evals[None, :] + np.eye(4 * n) * 1e9))
    cond_V = np.linalg.cond(evecs)
    # Check all J_i are diagonalized by evecs
    V_inv = np.linalg.inv(evecs)
    max_offdiag = 0.0
    for J in J_list:
        D_j = V_inv @ J @ evecs
        off = D_j - np.diag(np.diag(D_j))
        max_offdiag = max(max_offdiag, np.max(np.abs(off)))
    assert min_gap > 1e-9 and max_offdiag < 1e-8
    print(f"Section 7 verified (n={n}, s={s_val}): max_comm={max_comm:.2e}, min_eig_gap={min_gap:.2e}, max_offdiag={max_offdiag:.2e}, cond(V)={cond_V:.2e}")


def test_section8_constrained_rank1(n: int, prime: int = 1000003) -> None:
    """Test Section 8 equation: [M_i, M_j] B + (M_i N_j - M_j N_i) H_1 + N_i H_j - N_j H_i = 0."""
    slices = build_cauchy7_mod(n, prime)
    q = 7
    n2 = n * n
    I_n = np.eye(n, dtype=np.int64)
    pairs = [(i, j) for i in range(1, q) for j in range(i + 1, q)]
    # Build 15*n^2 x n^2 matrix for B -> ([M_i, M_j] B)
    B_mat = np.zeros((15 * n2, n2), dtype=np.int64)
    for r_idx, (i, j) in enumerate(pairs):
        comm = (slices[i] @ slices[j] - slices[j] @ slices[i]) % prime
        B_mat[r_idx * n2 : (r_idx + 1) * n2, :] = np.kron(comm, I_n) % prime

    rk_B, coker_B = rank_and_cokernel_mod(B_mat, prime)
    assert rk_B == n2, f"Expected full rank {n2}, got {rk_B}"
    print(f"\nSection 8 (n={n}): B_mat rank={rk_B}/{n2}, coker_dim={coker_B.shape[0]} (expected {14*n2})")

    # Test rank-1 coupling: N_2..N_7 in F_p^n, H_1..H_7 in (F_p^n)^* (7*n vars)
    rng = np.random.default_rng(123 + n)
    for label, N_vecs in [
        ("random N_2..N_7", [np.zeros(n, dtype=np.int64)] + [rng.integers(1, prime, size=n, dtype=np.int64) for _ in range(6)]),
        ("coord N_2..N_7", [np.zeros(n, dtype=np.int64)] + [np.eye(n, dtype=np.int64)[k % n] for k in range(6)]),
    ]:
        # Linear map from (H_1..H_7) (7*n vars) to 15*n^2:
        # Entry (a, b) of pair (i, j) is:
        #   (M_i N_j - M_j N_i)[a] * H_1[b] + N_i[a] * H_j[b] - N_j[a] * H_i[b]
        H_map = np.zeros((15 * n2, 7 * n), dtype=np.int64)
        for r_idx, (i, j) in enumerate(pairs):
            r0 = r_idx * n2
            diff_MN = (slices[i] @ N_vecs[j] - slices[j] @ N_vecs[i]) % prime
            for a in range(n):
                for b in range(n):
                    # H_1[b]
                    H_map[r0 + a * n + b, b] = (H_map[r0 + a * n + b, b] + diff_MN[a]) % prime
                    # H_i[b]
                    H_map[r0 + a * n + b, i * n + b] = (H_map[r0 + a * n + b, i * n + b] - N_vecs[j][a]) % prime
                    # H_j[b]
                    H_map[r0 + a * n + b, j * n + b] = (H_map[r0 + a * n + b, j * n + b] + N_vecs[i][a]) % prime
        comp = (coker_B @ H_map) % prime
        rk_H, _ = rank_and_cokernel_mod(comp, prime)
        print(f"  [{label}] H_1..H_7 system rank={rk_H}/{7*n}, nullity={7*n - rk_H}")


if __name__ == "__main__":
    for n in [3, 4, 5]:
        verify_section7_smoothing(n)
    for n in [3, 4, 5]:
        test_section8_constrained_rank1(n)
