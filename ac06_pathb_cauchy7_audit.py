"""Path B audit for Cauchy-7 (7 x n x n) and sigma_48 in 7 x 16 x 16.

Checks:
1. Exact modular Terracini tangent-space rank of sigma_48 in C^{7 x 16 x 16} (mod p=1000003).
2. Exact modular rank of all 15 commutators [M_i, M_j] (2 <= i < j <= 7) for Cauchy-7 at n=3,4,8,16.
3. Exact modular rank of the p=3 Koszul flattening (560 x 560) of Cauchy-7 at n=16.
4. Bit-size / arithmetic complexity summary of Cauchy-7.
"""
from __future__ import annotations

import itertools
import math
import time
import numpy as np

from ac06_test_cauchy_coupling import build_cauchy7_mod

PRIME = 1_000_003


def rank_mod(mat: np.ndarray, prime: int) -> int:
    """Exact row-echelon rank of an integer matrix over F_prime."""
    A = (mat % prime).astype(np.int64, copy=True)
    m, n = A.shape
    r = 0
    for col in range(n):
        if r >= m:
            break
        piv = -1
        for i in range(r, m):
            if A[i, col] != 0:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        inv = pow(int(A[r, col]), -1, prime)
        A[r, col:] = (A[r, col:] * inv) % prime
        nz = np.nonzero(A[r + 1 :, col])[0] + (r + 1)
        if len(nz) > 0:
            factors = A[nz, col : col + 1]
            A[nz, col:] = (A[nz, col:] - factors * A[r : r + 1, col:]) % prime
        r += 1
    return r


def terracini_rank_mod(q: int, n: int, r: int, prime: int, seed: int = 42) -> tuple[int, int, int]:
    """Compute exact rank of Terracini tangent matrix for sigma_r(Seg(P^{q-1} x P^{n-1} x P^{n-1}))."""
    rng = np.random.default_rng(seed)
    A = rng.integers(1, prime, size=(r, q), dtype=np.int64)
    B = rng.integers(1, prime, size=(r, n), dtype=np.int64)
    C = rng.integers(1, prime, size=(r, n), dtype=np.int64)

    ambient = q * n * n
    cols_per_term = q + n + n
    J = np.zeros((ambient, r * cols_per_term), dtype=np.int64)

    for t in range(r):
        a = A[t]
        b = B[t]
        c = C[t]
        c0 = t * cols_per_term
        bc = np.outer(b, c).reshape(-1) % prime
        ac = np.outer(a, c).reshape(-1) % prime
        ab = np.outer(a, b).reshape(-1) % prime

        # d/da_k: e_k kron b kron c
        for k in range(q):
            J[k * n * n : (k + 1) * n * n, c0 + k] = bc

        # d/db_i: a kron e_i kron c
        for i in range(n):
            col = c0 + q + i
            for k in range(q):
                J[k * n * n + i * n : k * n * n + (i + 1) * n, col] = (a[k] * c) % prime

        # d/dc_j: a kron b kron e_j
        for j in range(n):
            col = c0 + q + n + j
            for k in range(q):
                J[k * n * n + j : (k + 1) * n * n : n, col] = (a[k] * b) % prime

    rk = rank_mod(J, prime)
    expected = min(ambient, r * (q + n + n - 2))
    return rk, expected, ambient


def koszul_p3_rank_mod(slices: list[np.ndarray], prime: int) -> tuple[int, int]:
    """Build p=3 Koszul flattening Lambda^3 C^7 x C^n -> Lambda^4 C^7 x C^n (35n x 35n)."""
    q = len(slices)
    assert q == 7
    n = slices[0].shape[0]
    basis3 = list(itertools.combinations(range(q), 3))
    basis4 = list(itertools.combinations(range(q), 4))
    idx4 = {tup: idx for idx, tup in enumerate(basis4)}
    dim3 = len(basis3)  # 35
    dim4 = len(basis4)  # 35

    M = np.zeros((dim4 * n, dim3 * n), dtype=np.int64)
    for col_b, b3 in enumerate(basis3):
        b3_set = set(b3)
        for k in range(q):
            if k in b3_set:
                continue
            # Insert k into sorted tuple b3
            lst = list(b3)
            pos = 0
            while pos < 3 and lst[pos] < k:
                pos += 1
            sign = 1 if (pos % 2 == 0) else -1
            lst.insert(pos, k)
            row_b = idx4[tuple(lst)]
            block = (sign * slices[k]) % prime
            M[row_b * n : (row_b + 1) * n, col_b * n : (col_b + 1) * n] = (
                M[row_b * n : (row_b + 1) * n, col_b * n : (col_b + 1) * n] + block
            ) % prime

    return rank_mod(M, prime), dim4 * n


def main() -> None:
    t0 = time.time()
    print(f"=== Path B & Cauchy-7 Audit (prime={PRIME}) ===")

    # 1. Terracini tangent-space rank for sigma_48 in 7 x 16 x 16
    rk_t, exp_t, amb_t = terracini_rank_mod(7, 16, 48, PRIME)
    print(f"[Terracini 7x16x16, r=48] rank = {rk_t} / expected {exp_t} (ambient {amb_t}, codim {amb_t - rk_t})")

    # 2. Commutator ranks and Koszul p=3 rank on Cauchy-7
    for n in (3, 4, 8, 16):
        slices = build_cauchy7_mod(n, PRIME)
        # Check slice invertibility
        inv_ranks = [rank_mod(M, PRIME) for M in slices]
        comm_ranks = []
        for i in range(1, 7):
            for j in range(i + 1, 7):
                C = (slices[i] @ slices[j] - slices[j] @ slices[i]) % PRIME
                comm_ranks.append(rank_mod(C, PRIME))
        max_comm = max(comm_ranks)
        min_comm = min(comm_ranks)
        # From r = n + k => rank([M_i, M_j]) <= 2k => r >= n + ceil(max_comm / 2)
        comm_bound = n + math.ceil(max_comm / 2)
        print(
            f"[Cauchy-7 n={n:2d}] slice_ranks={inv_ranks}, "
            f"comm_ranks(15 pairs)=min {min_comm}/max {max_comm} => r >= {comm_bound}"
        )

    slices16 = build_cauchy7_mod(16, PRIME)
    k_rk, k_dim = koszul_p3_rank_mod(slices16, PRIME)
    # Each rank-1 tensor in C^7 x C^n x C^n has rank binom(6, 3) = 20 in p=3 Koszul flattening
    koszul_bound = math.ceil(k_rk / 20)
    print(f"[Cauchy-7 n=16 Koszul p=3] rank = {k_rk} / {k_dim} => border rank >= ceil({k_rk}/20) = {koszul_bound}")
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
