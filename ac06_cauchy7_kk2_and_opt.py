"""Scan k=2 Kronecker-Koszul ceilings on (7, 16, 16) and test multi-start L-BFGS-B
for rank-48 approximation of Cauchy-7 (with a planted rank-48 positive control).
"""
from __future__ import annotations

import itertools
from math import comb
import time
import numpy as np
from scipy.optimize import minimize

from ac06_kronecker_koszul_explorer import count_proper_colorings


def build_cauchy7_float(n: int) -> np.ndarray:
    T = np.zeros((7, n, n), dtype=np.float64)
    T[0] = np.eye(n)
    T[1] = np.diag(np.arange(n, dtype=np.float64))
    for j in range(n):
        T[2, (j + 1) % n, j] = 1.0
    for k in (4, 5, 6, 7):
        for i in range(n):
            for j in range(n):
                T[k - 1, i, j] = 1.0 / (1.0 + (k + 1) * (i + 1) ** 2 + (2 * k + 1) * (j + 1) ** 3)
    return T


def scan_kk2_ceilings() -> None:
    dims = (7, 16, 16)
    # Partitions of {0, 1}: either [[0], [1]] (two parts of size 1) or [[0, 1]] (one part of size 2)
    parts = [([0], [1]), ([0, 1],)]
    best = []
    for g0, g1, g2 in itertools.product(parts, repeat=3):
        # For k=2, each mode m has parts of size 1 (dim d_m) or size 2 (dim d_m^2).
        # Let's check single-copy or merged shifts with reasonable dimensions <= 8000.
        # On a part of size 1, shift p in {0..d-1}, row = comb(d, p+1), col = comb(d, p).
        # t_j is the size of part j! So row = comb(d^{t_j}, p_j + t_j), col = comb(d^{t_j}, p_j).
        # Let's enumerate p_j in small range [0, 4] for each part.
        modes_options = []
        for d, g in zip(dims, (g0, g1, g2)):
            opts = []
            for p_tuple in itertools.product(range(5), repeat=len(g)):
                row_dim = 1
                col_dim = 1
                valid = True
                for part, p in zip(g, p_tuple):
                    t = len(part)
                    dt = d ** t
                    if p + t > dt:
                        valid = False
                        break
                    row_dim *= comb(dt, p + t)
                    col_dim *= comb(dt, p)
                if valid and row_dim <= 8000 and col_dim <= 8000:
                    opts.append((p_tuple, row_dim, col_dim))
            modes_options.append(opts)

        # Assign each part to row-side or col-side? In DM, the flattening is ALWAYS
        # Lambda^{p_j} -> Lambda^{p_j + t_j}, and we only get a matrix flattening when
        # all operators are put in a tensor product, with rho = prod_j comb(d^{t_j}-1, p_j)
        #  the operator split; in general, max rank of 1 term is prod_j comb(d^{t_j}-1, p_j)?
        #  Actually for G=({0},{1}) with 2 parts, a rank-1 tensor's contribution is
        #  merged part of size 2, there is NO edge in G, so F_G(1)=1, F_G(q)=q^2!)
        # Only when at least one mode has part [0, 1] is there an edge (0, 1) -> F_G(q) = q(q-1)!
        has_edge = any(len(g) == 1 for g in (g0, g1, g2))
        if not has_edge:
            continue
        for (p0, r0, c0), (p1, r1, c1), (p2, r2, c2) in itertools.product(*modes_options):
            rows = r0 * r1 * r2
            cols = c0 * c1 * c2
            if rows > 6000 or cols > 6000:
                continue
            rho = 1
            for d, g, ptup in zip(dims, (g0, g1, g2), (p0, p1, p2)):
                for part, p in zip(g, ptup):
                    rho *= comb(d ** len(part) - 1, p)
            # Rank <= q(q-1)*rho => q(q-1) >= min(rows, cols) / rho
            ratio = min(rows, cols) / rho
            # Solve q(q-1) >= ratio
            q_max = 1
            while q_max * (q_max - 1) < ratio:
                q_max += 1
            if q_max > 28:
                best.append((q_max, rows, cols, rho, (g0, g1, g2), (p0, p1, p2)))

    best.sort(reverse=True)
    print(f"[KK k=2 ceiling scan on 7x16x16, size<=6000]: found {len(best)} patterns beating 28")
    for item in best[:10]:
        print(" ", item)


def fit_rank_r(T: np.ndarray, r: int, n_restarts: int = 3, maxiter: int = 400) -> float:
    q, n, _ = T.shape
    t_norm = np.linalg.norm(T)
    best_rel = 1e9
    rng = np.random.default_rng(7)
    sA, sB, sC = q * r, n * r, n * r

    def loss_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        A = x[:sA].reshape(q, r)
        B = x[sA : sA + sB].reshape(n, r)
        C = x[sA + sB :].reshape(n, r)
        T_hat = np.einsum("ar,br,cr->abc", A, B, C)
        diff = T_hat - T
        val = 0.5 * float(np.sum(diff * diff))
        gA = np.einsum("abc,br,cr->ar", diff, B, C)
        gB = np.einsum("abc,ar,cr->br", diff, A, C)
        gC = np.einsum("abc,ar,br->cr", diff, A, B)
        return val, np.concatenate([gA.ravel(), gB.ravel(), gC.ravel()])

    for _ in range(n_restarts):
        x0 = rng.normal(0, 0.3, size=sA + sB + sC)
        res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        rel = np.sqrt(2.0 * res.fun) / t_norm
        if rel < best_rel:
            best_rel = rel
    return best_rel


def main() -> None:
    t0 = time.time()
    scan_kk2_ceilings()

    T_c7 = build_cauchy7_float(16)
    rng = np.random.default_rng(99)
    T_ctrl = np.einsum(
        "ar,br,cr->abc",
        rng.normal(size=(7, 48)),
        rng.normal(size=(16, 48)),
        rng.normal(size=(16, 48)),
    )
    rel_ctrl = fit_rank_r(T_ctrl, 48, n_restarts=2, maxiter=500)
    rel_c7 = fit_rank_r(T_c7, 48, n_restarts=3, maxiter=500)
    print(f"[L-BFGS-B r=48] Planted rank-48 control rel_err = {rel_ctrl:.3e}")
    print(f"[L-BFGS-B r=48] Cauchy-7 (7x16x16)     rel_err = {rel_c7:.3e}")
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
