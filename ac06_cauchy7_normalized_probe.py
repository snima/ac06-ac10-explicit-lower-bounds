"""Normalized-slice L-BFGS-B probe for Cauchy-7 (7x16x16) at r=48 vs r=49,
plus a balanced-split k=2 Kronecker-Koszul ceiling check on (7, 16, 16).
"""
from __future__ import annotations

import itertools
from math import comb
import time
import numpy as np
from scipy.optimize import minimize

from ac06_cauchy7_kk2_and_opt import build_cauchy7_float, fit_rank_r


def scan_kk2_balanced_ceilings() -> None:
    """Allow each mode's operator to be placed on row-side or col-side (transpose)."""
    dims = (7, 16, 16)
    parts = [([0], [1]), ([0, 1],)]
    best = []
    for g0, g1, g2 in itertools.product(parts, repeat=3):
        if not any(len(g) == 1 for g in (g0, g1, g2)):
            continue
        # For each mode, generate (p_tuple, r_part, c_part, rho_part)
        # where a part of size t can go forward (r=comb(d^t, p+t), c=comb(d^t, p))
        # or backward/transposed (swap r and c).
        mode_opts = []
        for d, g in zip(dims, (g0, g1, g2)):
            opts = []
            for p_tuple in itertools.product(range(4), repeat=len(g)):
                for dirs in itertools.product((0, 1), repeat=len(g)):
                    r_dim, c_dim, rho = 1, 1, 1
                    valid = True
                    for part, p, rev in zip(g, p_tuple, dirs):
                        t = len(part)
                        dt = d ** t
                        if p + t > dt:
                            valid = False
                            break
                        a, b = comb(dt, p + t), comb(dt, p)
                        if rev:
                            a, b = b, a
                        r_dim *= a
                        c_dim *= b
                        rho *= comb(dt - 1, p)
                    if valid and r_dim <= 6000 and c_dim <= 6000:
                        opts.append((p_tuple, dirs, r_dim, c_dim, rho))
            mode_opts.append(opts)

        for o0, o1, o2 in itertools.product(*mode_opts):
            rows = o0[2] * o1[2] * o2[2]
            cols = o0[3] * o1[3] * o2[3]
            if rows > 6000 or cols > 6000:
                continue
            rho = o0[4] * o1[4] * o2[4]
            ratio = min(rows, cols) / rho
            q_max = 1
            while q_max * (q_max - 1) < ratio:
                q_max += 1
            if q_max > 28:
                best.append((q_max, rows, cols, rho, (g0, g1, g2), (o0[:2], o1[:2], o2[:2])))

    best.sort(reverse=True)
    print(f"[KK k=2 balanced-split ceiling scan <=6000]: found {len(best)} patterns beating 28")
    for item in best[:8]:
        print(" ", item)


def main() -> None:
    t0 = time.time()
    scan_kk2_balanced_ceilings()

    T = build_cauchy7_float(16)
    # Normalize each slice to unit Frobenius norm (preserves border rank via GL_7)
    T_norm = np.stack([M / np.linalg.norm(M) for M in T], axis=0)
    for r in (48, 49):
        rel = fit_rank_r(T_norm, r, n_restarts=3, maxiter=800)
        print(f"[Normalized Cauchy-7 7x16x16] L-BFGS-B r={r}: best rel_err = {rel:.3e}")
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
