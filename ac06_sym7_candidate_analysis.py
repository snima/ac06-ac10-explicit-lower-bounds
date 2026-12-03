"""Level 2 analysis:
1. Construct the explicit rational SL_2-equivariant 7x16x16 tensor T_{SL2}
   in (S^6(C^2) x S^{15}(C^2) x S^{15}(C^2))^{SL_2} (unique up to scale, integer entries).
2. Compute exact stabilizer Lie-algebra dimension (derivative of GL_7 x GL_16 x GL_16 action)
   mod p in {65521, 1000003}, exact Koszul K_3 rank, weight-space dimensions,
   and Borel-fixed Border Apolarity problem size at r=48.
3. Run a damped Gauss-Newton / Levenberg-Marquardt numerical probe on normalized
   Cauchy-7 (7x16x16) at r=48 (strictly as a numerical clue, NOT a proof).
"""
from __future__ import annotations

from math import comb, factorial
import time
import numpy as np
from scipy.optimize import least_squares

from ac06_cauchy7_kk2_and_opt import build_cauchy7_float
from ac06_pathb_cauchy7_audit import koszul_p3_rank_mod, rank_mod


def build_sl2_transvectant_7_16_16() -> np.ndarray:
    """Build exact integer tensor T in (S^6 x S^15 x S^15)^{SL_2} via the 3-factor invariant
    (x1 y2 - y1 x2)^3 (x1 y3 - y1 x3)^3 (x2 y3 - y2 x3)^12.

    Total degrees: (3+3, 3+12, 3+12) = (6, 15, 15) -> dimensions (7, 16, 16).
    """
    a, b, c = 3, 3, 12  # a+b=6, a+c=15, b+c=15
    T = np.zeros((7, 16, 16), dtype=object)
    for k1 in range(a + 1):
        c1 = comb(a, k1) * ((-1) ** (a - k1))
        for k2 in range(b + 1):
            c2 = comb(b, k2) * ((-1) ** (b - k2))
            for k3 in range(c + 1):
                c3 = comb(c, k3) * ((-1) ** (c - k3))
                # Power of x1 is k1 + k2 in [0..6]
                # Power of x2 is (a - k1) + k3 in [0..15]
                # Power of x3 is (b - k2) + (c - k3) in [0..15]
                i1 = k1 + k2
                i2 = (a - k1) + k3
                i3 = (b - k2) + (c - k3)
                T[i1, i2, i3] += c1 * c2 * c3
    return T


def stabilizer_dim_mod(T_mod: np.ndarray, prime: int) -> tuple[int, int, int]:
    """Compute rank and nullity of d/dg|_{g=I} (g . T) for g in gl_7 x gl_16 x gl_16.

    Total algebra dimension = 7^2 + 16^2 + 16^2 = 561 (includes 2 central scalings).
    """
    q, n, m = T_mod.shape
    ambient = q * n * m
    cols = q * q + n * n + m * m
    J = np.zeros((ambient, cols), dtype=np.int64)

    col = 0
    # gl_q acting on mode 0: (E_{ab} . T)[a, j, k] = T[b, j, k]
    for a in range(q):
        for b in range(q):
            block = np.zeros((q, n, m), dtype=np.int64)
            block[a, :, :] = T_mod[b, :, :]
            J[:, col] = block.reshape(-1)
            col += 1

    # gl_n acting on mode 1: (E_{ab} . T)[i, a, k] = T[i, b, k]
    for a in range(n):
        for b in range(n):
            block = np.zeros((q, n, m), dtype=np.int64)
            block[:, a, :] = T_mod[:, b, :]
            J[:, col] = block.reshape(-1)
            col += 1

    # gl_m acting on mode 2: (E_{ab} . T)[i, j, a] = T[i, j, b]
    for a in range(m):
        for b in range(m):
            block = np.zeros((q, n, m), dtype=np.int64)
            block[:, :, a] = T_mod[:, :, b]
            J[:, col] = block.reshape(-1)
            col += 1

    rk = rank_mod(J, prime)
    return rk, cols, cols - rk


def gauss_newton_probe_cauchy7(r: int = 48, max_nfev: int = 40) -> tuple[float, float]:
    """Damped Gauss-Newton (TRF) probe on normalized Cauchy-7 (7x16x16) at rank r.
    Strictly a numerical clue (not a proof of membership or non-membership).
    """
    T = build_cauchy7_float(16)
    T_norm = np.stack([M / np.linalg.norm(M) for M in T], axis=0)
    t_flat = T_norm.ravel()
    t_frob = float(np.linalg.norm(t_flat))
    q, n = 7, 16
    sA, sB, sC = q * r, n * r, n * r

    def residuals(x: np.ndarray) -> np.ndarray:
        A = x[:sA].reshape(q, r)
        B = x[sA : sA + sB].reshape(n, r)
        C = x[sA + sB :].reshape(n, r)
        return np.einsum("ar,br,cr->abc", A, B, C).ravel() - t_flat

    def jac(x: np.ndarray) -> np.ndarray:
        A = x[:sA].reshape(q, r)
        B = x[sA : sA + sB].reshape(n, r)
        C = x[sA + sB :].reshape(n, r)
        J = np.zeros((q * n * n, sA + sB + sC), dtype=np.float64)
        for t in range(r):
            a, b, c = A[:, t], B[:, t], C[:, t]
            bc = np.outer(b, c).ravel()
            for k in range(q):
                J[k * n * n : (k + 1) * n * n, k * r + t] = bc
            for i in range(n):
                col = sA + i * r + t
                for k in range(q):
                    J[k * n * n + i * n : k * n * n + (i + 1) * n, col] = a[k] * c
            for j in range(n):
                col = sA + sB + j * r + t
                for k in range(q):
                    J[k * n * n + j : (k + 1) * n * n : n, col] = a[k] * b
        return J

    rng = np.random.default_rng(17)
    x0 = rng.normal(0, 0.25, size=sA + sB + sC)
    res = least_squares(residuals, x0, jac=jac, method="trf", max_nfev=max_nfev, verbose=0)
    rel_err = float(np.linalg.norm(res.fun)) / t_frob
    max_slice_err = max(
        float(np.linalg.norm(res.fun.reshape(q, n, n)[k])) for k in range(q)
    )
    return rel_err, max_slice_err


def main() -> None:
    t0 = time.time()
    T_int = build_sl2_transvectant_7_16_16()
    max_abs = max(abs(int(x)) for x in T_int.ravel())
    nnz = sum(1 for x in T_int.ravel() if x != 0)
    print(f"=== Symmetric Candidate S1: SL_2-equivariant T_(6,15,15) in 7x16x16 ===")
    print(f"Integer entries: max_abs={max_abs} ({max_abs.bit_length()} bits), nnz={nnz}/1792")

    for prime in (65_521, 1_000_003):
        T_mod = np.array([int(x) % prime for x in T_int.ravel()], dtype=np.int64).reshape(7, 16, 16)
        rk_stab, total_alg, null_stab = stabilizer_dim_mod(T_mod, prime)
        slices = [T_mod[k] for k in range(7)]
        k3_rk, k3_dim = koszul_p3_rank_mod(slices, prime)
        print(
            f"  [p={prime}] Stabilizer: orbit_dim={rk_stab}/{total_alg}, stab_dim={null_stab} "
            f"(proj_stab_dim={null_stab - 2}); K_3 rank={k3_rk}/{k3_dim} -> BR >= {(k3_rk + 19)//20}"
        )

    # Weight spaces and Borel-fixed Border Apolarity size at r=48
    # Under torus T subset SL_2:
    # A = S^6 has weights {-6,-4,-2,0,2,4,6} (7 distinct 1-dim weight spaces)
    # B = S^15 has weights {-15,-13,...,15} (16 distinct 1-dim weight spaces)
    # C = S^15 has weights {-15,-13,...,15} (16 distinct 1-dim weight spaces)
    # T_{SL2} has total weight 0 (i1 + i2 + i3 = 18).
    # In Border Apolarity at r=48:
    # Multigraded Hilbert function target: H(1,0,0)=7, H(0,1,0)=16, H(0,0,1)=16,
    # H(1,1,0)<=48 (out of 7*16=112), H(1,0,1)<=48 (out of 112), H(0,1,1)<=48 (out of 256).
    # Weight-space decomposition of A* x B* (dim 112) and B* x C* (dim 256):
    wA = [6 - 2 * i for i in range(7)]
    wB = [15 - 2 * i for i in range(16)]
    from collections import Counter
    wAB = Counter(a + b for a in wA for b in wB)
    wBC = Counter(b + c for b in wB for c in wB)
    print(f"  Weight spaces of A*(7): 7x1-dim; B*(16): 16x1-dim; C*(16): 16x1-dim")
    print(f"  A*xB* (112) weight-space dims (num={len(wAB)}): max_dim={max(wAB.values())}, dims={sorted(wAB.values(), reverse=True)[:8]}...")
    print(f"  B*xC* (256) weight-space dims (num={len(wBC)}): max_dim={max(wBC.values())}, dims={sorted(wBC.values(), reverse=True)[:8]}...")
    print(f"  Note: B_2 = T x U (dim 2) fixes ONLY highest-weight / Borel-fixed flags in each mode,")
    print(f"  so a B_2-fixed subspace of dim 48 in A*xB* (112) or B*xC* (256) is parametrized by")
    print(f"  choosing a partition of 48 into upper-set weights (discrete combinatorics + small U-invariance!).")

    print("\n=== Numerical Clue Only: Damped Gauss-Newton (TRF) on Normalized Cauchy-7 at r=48 ===")
    rel_err, max_s = gauss_newton_probe_cauchy7(r=48, max_nfev=35)
    print(f"  [Cauchy-7 r=48 TRF, 35 evals] rel_frob_err={rel_err:.3e}, max_slice_err={max_s:.3e}")
    print(f"  (Strictly a numerical clue; F-IN requires an exact rank-<=48 decomposition or degeneration.)")
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
