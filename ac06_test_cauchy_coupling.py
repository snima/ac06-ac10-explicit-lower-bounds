"""Verify the 7-slice (I, D, S + 4 Cauchy) linear operator L_M nullity=7
and test the quadratic rank-1 coupling condition (-N_i H_j + N_j H_i) in im(L_M).
"""
from __future__ import annotations

import numpy as np


def build_cauchy7_mod(n: int, prime: int) -> list[np.ndarray]:
    """M1=I, M2=diag(0..n-1), M3=S, and M_{4..7} Cauchy slices mod prime."""
    slices = []
    slices.append(np.eye(n, dtype=np.int64) % prime)
    slices.append(np.diag(np.arange(n, dtype=np.int64)) % prime)
    S = np.zeros((n, n), dtype=np.int64)
    for j in range(n):
        S[(j + 1) % n, j] = 1
    slices.append(S % prime)
    for k in (4, 5, 6, 7):
        Mk = np.zeros((n, n), dtype=np.int64)
        for i in range(n):
            for j in range(n):
                denom = (1 + (k + 1) * (i + 1) ** 2 + (2 * k + 1) * (j + 1) ** 3) % prime
                assert denom != 0
                Mk[i, j] = pow(denom, -1, prime)
        slices.append(Mk)
    return slices


def build_L_matrix_mod(slices: list[np.ndarray], prime: int) -> np.ndarray:
    """Build the 15*n^2 x 7*n^2 matrix for L_M(X_2..X_7, B) with X_1=0.

    Variables: vec(X_2), ..., vec(X_7), vec(B) in row-major order (7*n^2 cols).
    Rows: pairs (i, j) with 1 <= i < j <= 6 (0-based indices for M_2..M_7), 15*n^2 rows.
    """
    n = slices[0].shape[0]
    q = len(slices)
    assert q == 7
    I_n = np.eye(n, dtype=np.int64)

    def D_mat(M: np.ndarray) -> np.ndarray:
        # vec(X M - M X) = (I kron M^T - M kron I) vec(X) ?
        # Let's check row-major vec(A X B) = (A kron B^T) vec(X)!
        # So vec(X M - M X) = (I kron M^T - M kron I) vec(X) = - D_M vec(X) where D_M = M kron I - I kron M^T.
        return (np.kron(M, I_n) - np.kron(I_n, M.T)) % prime

    D_list = [D_mat(M) for M in slices]
    pairs = [(i, j) for i in range(1, q) for j in range(i + 1, q)]
    n2 = n * n
    mat = np.zeros((len(pairs) * n2, 7 * n2), dtype=np.int64)
    for r_idx, (i, j) in enumerate(pairs):
        # Equation: [X_i, M_j] + [M_i, X_j] + [M_i, M_j] B
        # = -D_{M_j} vec(X_i) + D_{M_i} vec(X_j) + ([M_i, M_j] kron I) vec(B)
        r0 = r_idx * n2
        mat[r0 : r0 + n2, (i - 1) * n2 : i * n2] = (-D_list[j]) % prime
        mat[r0 : r0 + n2, (j - 1) * n2 : j * n2] = D_list[i]
        comm = (slices[i] @ slices[j] - slices[j] @ slices[i]) % prime
        mat[r0 : r0 + n2, 6 * n2 : 7 * n2] = np.kron(comm, I_n) % prime
    return mat


def rank_and_cokernel_mod(mat: np.ndarray, prime: int) -> tuple[int, np.ndarray]:
    """Compute rank and left-nullspace (cokernel) basis mod prime."""
    # Transpose and do RREF on mat^T to get nullspace of mat^T (= left nullspace of mat)
    work = np.array(mat, dtype=np.int64, copy=True) % prime
    rows, cols = work.shape
    # Augment with I_rows on the right to track row operations!
    aug = np.concatenate([work, np.eye(rows, dtype=np.int64)], axis=1)
    rank = 0
    for col in range(cols):
        nz = np.flatnonzero(aug[rank:, col])
        if len(nz) == 0:
            continue
        piv = rank + int(nz[0])
        if piv != rank:
            aug[[rank, piv]] = aug[[piv, rank]]
        inv = pow(int(aug[rank, col]), -1, prime)
        aug[rank, :] = (aug[rank, :] * inv) % prime
        nz_all = np.flatnonzero(aug[:, col])
        for r in nz_all:
            if r != rank:
                factor = aug[r, col]
                aug[r, :] = (aug[r, :] - factor * aug[rank, :]) % prime
        rank += 1
        if rank == rows:
            break
    coker = aug[rank:, cols:] % prime
    return rank, coker


if __name__ == "__main__":
    prime = 1000003
    for n in [3, 4, 5]:
        slices = build_cauchy7_mod(n, prime)
        L_mat = build_L_matrix_mod(slices, prime)
        rk, coker = rank_and_cokernel_mod(L_mat, prime)
        nullity = L_mat.shape[1] - rk
        print(f"n={n}: L_M shape={L_mat.shape}, rank={rk}, nullity={nullity}, coker_dim={coker.shape[0]}")
        # Check if coker @ L_mat == 0
        assert np.all((coker @ L_mat) % prime == 0)

        # Quick test: if N_1 = 0, H_1 = 0, fix random N_2..N_7 in F_p^n (shape n x 1)
        # and solve the LINEAR equations for H_2..H_7 in (F_p^n)^* (shape 1 x n)!
        # Let's check for random N_2..N_7 (and also sparse coordinate N_2..N_7) what rank the linear system for H has!
        rng = np.random.default_rng(42 + n)
        n2 = n * n
        pairs = [(i, j) for i in range(1, 7) for j in range(i + 1, 7)]
        for label, N_vecs in [
            ("random N_2..N_7", [np.zeros(n, dtype=np.int64)] + [rng.integers(1, prime, size=n, dtype=np.int64) for _ in range(6)]),
            ("coord e_0,e_1.. N", [np.zeros(n, dtype=np.int64)] + [np.eye(n, dtype=np.int64)[k % n] for k in range(6)]),
        ]:
            # Build linear map from (H_2..H_7) (6*n vars) to 15*n^2, then multiply by coker!
            H_map = np.zeros((15 * n2, 6 * n), dtype=np.int64)
            for r_idx, (i, j) in enumerate(pairs):
                # -N_i H_j + N_j H_i: (a, b) entry is -N_i[a]*H_j[b] + N_j[a]*H_i[b]
                # vec row-major: row a, col b -> index a*n + b
                r0 = r_idx * n2
                for a in range(n):
                    for b in range(n):
                        # coeff of H_i[b] is N_j[a]
                        H_map[r0 + a * n + b, (i - 1) * n + b] = (H_map[r0 + a * n + b, (i - 1) * n + b] + N_vecs[j][a]) % prime
                        # coeff of H_j[b] is -N_i[a]
                        H_map[r0 + a * n + b, (j - 1) * n + b] = (H_map[r0 + a * n + b, (j - 1) * n + b] - N_vecs[i][a]) % prime
            comp = (coker @ H_map) % prime
            rk_H, _ = rank_and_cokernel_mod(comp, prime)
            print(f"  [{label}] H_system rank={rk_H}/{6*n}, nullity_H={6*n - rk_H}")
