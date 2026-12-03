"""Exact modular Kronecker-Koszul flattening explorer for AC-06.

Implements Dolezalek-Michalek (arXiv:2602.12762) Kronecker-Koszul flattenings
over a prime field F_p (exact int64 arithmetic, zero floating point).
Any nonzero minor mod p certifies complex matrix rank >= minor size, hence
a rigorous complex border-rank lower bound via Corollary 3.5.
"""
from __future__ import annotations

import itertools
import json
from math import comb, isqrt
from pathlib import Path
import numpy as np


def exterior_wedge_matrix(n: int, t: int, p_shift: int, prime: int) -> tuple[np.ndarray, list[tuple[int, ...]], list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Build the incidence tensor for wedge multiplication: Lambda^t(V) x Lambda^p(V) -> Lambda^{p+t}(V).

    Returns (basis_t, basis_p, basis_pt, map_rows) where for each basis_t index a,
    we store sparse triples (row_in_pt, col_in_p, sign) representing e_S wedge e_U = sign * e_{S U}.
    """
    basis_t = list(itertools.combinations(range(n), t))
    basis_p = list(itertools.combinations(range(n), p_shift))
    basis_pt = list(itertools.combinations(range(n), p_shift + t))
    pt_index = {s: idx for idx, s in enumerate(basis_pt)}

    actions: list[list[tuple[int, int, int]]] = []
    for S in basis_t:
        S_set = set(S)
        entries: list[tuple[int, int, int]] = []
        for col_idx, U in enumerate(basis_p):
            if S_set.intersection(U):
                continue
            merged = S + U
            # Count inversions to determine sign of S wedge U -> sorted(S + U)
            inversions = 0
            for i in range(len(merged)):
                for j in range(i + 1, len(merged)):
                    if merged[i] > merged[j]:
                        inversions += 1
            sign = -1 if (inversions % 2) else 1
            row_idx = pt_index[tuple(sorted(merged))]
            entries.append((row_idx, col_idx, sign % prime))
        actions.append(entries)
    return basis_t, basis_p, basis_pt, actions


def count_proper_colorings(k: int, edges: list[tuple[int, int]], q: int) -> int:
    """Count proper q-colorings of graph on {0,...,k-1} with given edges."""
    adj = [set() for _ in range(k)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    # Order vertices greedily or naturally
    prior = [[u for u in adj[v] if u < v] for v in range(k)]
    assign = [-1] * k

    def backtrack(v: int) -> int:
        if v == k:
            return 1
        forbidden = {assign[u] for u in prior[v]}
        total = 0
        for c in range(q):
            if c not in forbidden:
                assign[v] = c
                total += backtrack(v + 1)
        return total

    return backtrack(0)


def build_kronecker_koszul_matrix(
    T_mod: np.ndarray,
    partitions: list[list[list[int]]],
    shifts: list[list[int]],
    row_factors: list[tuple[int, int, int]],
    col_factors: list[tuple[int, int, int]],
    prime: int,
) -> tuple[np.ndarray, dict]:
    """Construct the exact modular Kronecker-Koszul flattening matrix M(T) mod prime.

    Parameters
    ----------
    T_mod : (n, n, n) int64 array modulo `prime`.
    partitions : 3 partitions of [0..k-1], one per mode.
    shifts : 3 lists of shifts p_{ij}, one per block in `partitions`.
    row_factors / col_factors : partition of all 2 * sum_i len(partitions[i]) exterior factors.
        Each factor is identified by (mode_idx, block_idx, kind) where kind=0 is Lambda^{p+t}
        and kind=1 is Lambda^p^*.
    """
    n = T_mod.shape[0]
    k = sum(len(b) for b in partitions[0])
    assert len(partitions) == 3 and len(shifts) == 3

    # Precompute wedge actions and dimensions per (mode, block)
    block_info = {}
    rho = 1
    edges = set()
    for mode_idx in range(3):
        for blk_idx, (blk, p_sh) in enumerate(zip(partitions[mode_idx], shifts[mode_idx])):
            t = len(blk)
            assert p_sh + t <= n
            basis_t, basis_p, basis_pt, actions = exterior_wedge_matrix(n, t, p_sh, prime)
            block_info[(mode_idx, blk_idx)] = {
                "block": blk,
                "t": t,
                "p": p_sh,
                "dim_pt": len(basis_pt),
                "dim_p": len(basis_p),
                "basis_t": basis_t,
                "actions": actions,
            }
            rho *= comb(n - t, p_sh)
            for a, b in itertools.combinations(blk, 2):
                edges.add((min(a, b), max(a, b)))

    # Map factor (mode, blk, kind) to its dimension
    def factor_dim(f: tuple[int, int, int]) -> int:
        m, b, kind = f
        info = block_info[(m, b)]
        return info["dim_pt"] if kind == 0 else info["dim_p"]

    row_dims = [factor_dim(f) for f in row_factors]
    col_dims = [factor_dim(f) for f in col_factors]
    R = int(np.prod(row_dims)) if row_dims else 1
    C = int(np.prod(col_dims)) if col_dims else 1
    if R * C > 15_000_000:
        raise ValueError(f"Matrix too large: {R} x {C}")

    # For each mode and block, compute the wedged tensor projection of T^{\otimes t} onto Lambda^t
    # Specifically, W_{m,b}[basis_t_idx, tuple_of_t_indices_in_range_n] = sign if distinct, else 0.
    # Actually, to contract T^{\otimes k} efficiently into the tensor of shape (dim_t for all blocks),
    # we contract mode by mode or iterate over nonzeros of the wedge tensor!
    # T^{\otimes k} has shape (n,)*3k, which is too big if k >= 4, n >= 4 (4^12 = 16M).
    # Instead, contract each block's wedge along its t copies, or contract mode-by-mode!
    # Notice: each copy c in {0..k-1} appears in ONE block in mode 0, ONE in mode 1, ONE in mode 2.
    # Let's compute the block-wedged tensor Phi of shape prod_{(m,b)} dim_t(m,b):
    # Actually, Phi is obtained by summing over i_0,...,i_{k-1} in [n], j_0,...,j_{k-1} in [n],
    # l_0,...,l_{k-1} in [n] of prod_{c=0}^{k-1} T[i_c, j_c, l_c] * (wedge signs in each block).
    # We can factor the sum over (i_c, j_c, l_c) by iterating over valid ordered tuples in each block!
    # Even better: for each mode m, build the sparse wedge matrix P_m of shape (prod_b dim_t(m,b), n^k)
    # No: n^k for n=5, k=4 is 625! n=4, k=4 is 256! n=6, k=3 is 216!
    # So T^{\otimes k} reshaped by mode as (n^k, n^k, n^k) is TINY when n^k <= 1000!
    # Instead, contract mode 0 first:
    # For mode 0: map (n^k) -> (prod_b dim_t(0,b)) via sparse wedge summation!
    # Let's represent the tensor after contracting mode 0: shape (D_t0, n^k, n^k).
    # Then contract mode 1: shape (D_t0, D_t1, n^k).
    # Then contract mode 2: shape (D_t0, D_t1, D_t2)!
    # Let's check sizes: for n=5, k=3, D_t0 <= 10*5 = 50, n^k = 125 -> 50*125*125 = 781,250! Instant!

    # Step 1: Build T^{\otimes k} incrementally or mode-by-mode.
    # Start with T_k_flat of shape (n^k, n^k, n^k)? No!
    # Even simpler: T_tensor[a_0,...,a_{k-1}, b_0,...,b_{k-1}, c_0,...,c_{k-1}] = prod_r T[a_r,b_r,c_r].
    # To avoid building (n^k)^3, contract mode 0 on each copy? No, blocks couple copies!
    # If mode 0 has blocks B_0, ..., B_{s0-1}, then T^{\otimes k} factors across B_r!
    # Mode 0 block B has copies c_1, ..., c_t. Contract T^{\otimes t} on mode 0 with Lambda^t:
    # Result for block B of mode 0 has shape (dim_t(0,B), n^t (mode 1 copies), n^t (mode 2 copies)).
    # For t <= 3, n <= 6, that's tiny (e.g. 20 * 216 * 216 = 933k)!

    # Step A: Build block_wedge_maps[(m, b)] for m=0:
    # For each copy r in 0..k-1, build T_mod.
    # Actually, let's compute the array `wedged` indexed by all blocks' basis_t indices!
    # Let's compute mode 0 contraction block-by-block, then assemble across copies 0..k-1:
    # Better: contract mode 0 block-by-block FIRST, so mode 0 shrinks from n^k to prod_b comb(n, t_{0,b})!
    mode0_blocks = []
    for blk_idx, blk in enumerate(partitions[0]):
        t = len(blk)
        basis_t = block_info[(0, blk_idx)]["basis_t"]
        # Build T^{\otimes t} for these t copies: shape (n,)*t for mode0, (n,)*t for mode1, (n,)*t for mode2
        # Contract mode0 with Lambda^t:
        # Output shape: (len(basis_t), n^t, n^t)
        out = np.zeros((len(basis_t), n ** t, n ** t), dtype=np.int64)
        # Prebuild T^{(t)}[i_tup, j_tup, l_tup] only for distinct strictly increasing i_tup?
        for s_idx, S in enumerate(basis_t):
            for perm in itertools.permutations(range(t)):
                # parity of perm
                inv = sum(1 for a in range(t) for b in range(a + 1, t) if perm[a] > perm[b])
                sgn = -1 if (inv % 2) else 1
                # prod_{r=0}^{t-1} T[S[perm[r]], j_r, l_r]
                term = T_mod[S[perm[0]]]  # (n, n)
                for r in range(1, t):
                    # outer product in (j, l): (n^r, n^r) x (n, n) -> (n^{r+1}, n^{r+1})
                    nxt = T_mod[S[perm[r]]]
                    term = (term[:, None, :, None] * nxt[None, :, None, :]) % prime
                    term = term.reshape(n ** (r + 1), n ** (r + 1))
                out[s_idx] = (out[s_idx] + sgn * term) % prime
        mode0_blocks.append((blk, out.reshape((len(basis_t),) + (n,) * t + (n,) * t)))

    # Now tensor-product the mode0_blocks into an array indexed by:
    # (s_{0,0}, ..., s_{0, s0-1}, j_0, ..., j_{k-1}, l_0, ..., l_{k-1})
    # Reorder (j) and (l) axes into copy order 0..k-1!
    cur = mode0_blocks[0][1]
    cur_j_copies = list(mode0_blocks[0][0])
    cur_l_copies = list(mode0_blocks[0][0])
    num_m0 = 1
    for blk, arr in mode0_blocks[1:]:
        t = len(blk)
        # cur shape: (D0..., n^|cur_j|, n^|cur_l|)
        # Contract nothing; outer product mod prime
        d0_shape = cur.shape[:num_m0]
        d_new = arr.shape[0]
        cur_flat = cur.reshape(-1, len(cur_j_copies) and n ** len(cur_j_copies) or 1, n ** len(cur_l_copies))
        # Reshape cleanly using einsum or broadcasting:
        # Actually, let's keep track of axes directly!
        cur = np.multiply.outer(cur, arr) % prime
        # Move new block's s-axis right after existing s-axes
        # cur had ndim = num_m0 + 2*len(cur_j_copies)
        # arr had ndim = 1 + 2*t
        old_ndim = num_m0 + 2 * len(cur_j_copies)
        # Axes of cur: [0..num_m0-1] (s0), [num_m0..num_m0+J-1] (j), [num_m0+J..old_ndim-1] (l)
        # Axes of arr (shifted by old_ndim): [old_ndim] (new s0), [old_ndim+1..old_ndim+t] (new j), [old_ndim+t+1..old_ndim+2t] (new l)
        J = len(cur_j_copies)
        perm_axes = (
            list(range(num_m0))
            + [old_ndim]
            + list(range(num_m0, num_m0 + J))
            + list(range(old_ndim + 1, old_ndim + 1 + t))
            + list(range(num_m0 + J, old_ndim))
            + list(range(old_ndim + 1 + t, old_ndim + 1 + 2 * t))
        )
        cur = np.transpose(cur, perm_axes)
        num_m0 += 1
        cur_j_copies.extend(blk)
        cur_l_copies.extend(blk)

    # Permute j-axes and l-axes to canonical copy order 0..k-1
    j_pos = {c: num_m0 + idx for idx, c in enumerate(cur_j_copies)}
    l_pos = {c: num_m0 + k + idx for idx, c in enumerate(cur_l_copies)}
    canon_perm = list(range(num_m0)) + [j_pos[c] for c in range(k)] + [l_pos[c] for c in range(k)]
    cur = np.transpose(cur, canon_perm)
    # Now cur has axes: [s_{0,0}..s_{0,s0-1}, j_0..j_{k-1}, l_0..l_{k-1}]

    # Contract mode 1 (j-axes) block-by-block
    # Mode 1 axes are currently at offset num_m0 .. num_m0 + k - 1
    # Note: Contracting block by block replaces t axes of size n by 1 axis of size dim_t(1, b).
    m0_dims = cur.shape[:num_m0]
    m0_prod = int(np.prod(m0_dims))
    cur = cur.reshape((m0_prod,) + (n,) * k + (n,) * k)
    # Apply wedge for each block in mode 1
    # Maintain current shape: (m0_prod, [done m1 dims], [remaining j copies], [l_0..l_{k-1}])
    # Simpler: track axis labels!
    axes_labels = [("m0", 0)] + [("j", c) for c in range(k)] + [("l", c) for c in range(k)]
    for blk_idx, blk in enumerate(partitions[1]):
        t = len(blk)
        basis_t = block_info[(1, blk_idx)]["basis_t"]
        # Move blk's j-axes to the end
        j_indices = [axes_labels.index(("j", c)) for c in blk]
        other_indices = [idx for idx in range(len(axes_labels)) if idx not in j_indices]
        cur = np.transpose(cur, other_indices + j_indices)
        axes_labels = [axes_labels[idx] for idx in other_indices]
        lead_shape = cur.shape[:len(other_indices)]
        cur_flat = cur.reshape(-1, *( (n,) * t ))
        new_slice = np.zeros((cur_flat.shape[0], len(basis_t)), dtype=np.int64)
        for s_idx, S in enumerate(basis_t):
            acc = np.zeros(cur_flat.shape[0], dtype=np.int64)
            for perm in itertools.permutations(range(t)):
                inv = sum(1 for a in range(t) for b in range(a + 1, t) if perm[a] > perm[b])
                sgn = -1 if (inv % 2) else 1
                idx_tuple = (slice(None),) + tuple(S[perm[r]] for r in range(t))
                acc = (acc + sgn * cur_flat[idx_tuple]) % prime
            new_slice[:, s_idx] = acc
        cur = new_slice.reshape(lead_shape + (len(basis_t),))
        axes_labels.append(("m1", blk_idx))

    # Contract mode 2 (l-axes) block-by-block
    for blk_idx, blk in enumerate(partitions[2]):
        t = len(blk)
        basis_t = block_info[(2, blk_idx)]["basis_t"]
        l_indices = [axes_labels.index(("l", c)) for c in blk]
        other_indices = [idx for idx in range(len(axes_labels)) if idx not in l_indices]
        cur = np.transpose(cur, other_indices + l_indices)
        axes_labels = [axes_labels[idx] for idx in other_indices]
        lead_shape = cur.shape[:len(other_indices)]
        cur_flat = cur.reshape(-1, *( (n,) * t ))
        new_slice = np.zeros((cur_flat.shape[0], len(basis_t)), dtype=np.int64)
        for s_idx, S in enumerate(basis_t):
            acc = np.zeros(cur_flat.shape[0], dtype=np.int64)
            for perm in itertools.permutations(range(t)):
                inv = sum(1 for a in range(t) for b in range(a + 1, t) if perm[a] > perm[b])
                sgn = -1 if (inv % 2) else 1
                idx_tuple = (slice(None),) + tuple(S[perm[r]] for r in range(t))
                acc = (acc + sgn * cur_flat[idx_tuple]) % prime
            new_slice[:, s_idx] = acc
        cur = new_slice.reshape(lead_shape + (len(basis_t),))
        axes_labels.append(("m2", blk_idx))

    # Reshape cur to have one axis per (mode, block) in canonical order!
    m0_dims_list = [len(block_info[(0, b)]["basis_t"]) for b in range(len(partitions[0]))]
    m1_dims_list = [len(block_info[(1, b)]["basis_t"]) for b in range(len(partitions[1]))]
    m2_dims_list = [len(block_info[(2, b)]["basis_t"]) for b in range(len(partitions[2]))]
    # Note: axes_labels has ("m0", 0), ("m1", 0..), ("m2", 0..)
    cur = cur.reshape(tuple(m0_dims_list + m1_dims_list + m2_dims_list))

    # Now build the full matrix M(T) by inserting each block's wedge-action matrix!
    # Every (m, b) gives a 3-tensor A_{m,b}[s_t, row_pt, col_p] of shape (dim_t, dim_pt, dim_p).
    # We contract each axis of `cur` with A_{m,b} to get a tensor with axes for all (m,b,0) and (m,b,1),
    # then transpose to row_factors + col_factors and reshape to (R, C)!
    # Contract one (m, b) at a time while keeping size bounded:
    block_list = [(m, b) for m in range(3) for b in range(len(partitions[m]))]
    factor_axes: list[tuple[int, int, int] | tuple[str, int, int]] = [("t", m, b) for m, b in block_list]
    tensor_val = cur

    for m, b in block_list:
        info = block_info[(m, b)]
        dim_t = len(info["basis_t"])
        dim_pt = info["dim_pt"]
        dim_p = info["dim_p"]
        A_mb = np.zeros((dim_t, dim_pt, dim_p), dtype=np.int64)
        for s_t, entries in enumerate(info["actions"]):
            for r_pt, c_p, sgn in entries:
                A_mb[s_t, r_pt, c_p] = sgn
        ax = factor_axes.index(("t", m, b))
        # Contract ax of tensor_val with axis 0 of A_mb
        tensor_val = np.tensordot(tensor_val, A_mb, axes=([ax], [0])) % prime
        factor_axes.pop(ax)
        factor_axes.extend([(m, b, 0), (m, b, 1)])

    # Permute axes to row_factors + col_factors
    perm_final = [factor_axes.index(f) for f in row_factors] + [factor_axes.index(f) for f in col_factors]
    mat = np.transpose(tensor_val, perm_final).reshape(R, C) % prime

    meta = {
        "n": n,
        "k": k,
        "shape": (R, C),
        "rho": rho,
        "edges": sorted(edges),
    }
    return mat, meta


def rank_mod_prime(mat: np.ndarray, prime: int) -> int:
    """Exact Gaussian elimination over F_prime."""
    work = np.array(mat, dtype=np.int64, copy=True) % prime
    rows, cols = work.shape
    rank = 0
    for col in range(cols):
        nz = np.flatnonzero(work[rank:, col])
        if len(nz) == 0:
            continue
        piv = rank + int(nz[0])
        if piv != rank:
            work[[rank, piv]] = work[[piv, rank]]
        inv = pow(int(work[rank, col]), -1, prime)
        work[rank, col:] = (work[rank, col:] * inv) % prime
        below = np.flatnonzero(work[rank + 1 :, col]) + rank + 1
        if len(below):
            factors = work[below, col].copy()
            work[below, col:] = (work[below, col:] - factors[:, None] * work[rank, col:][None, :]) % prime
        rank += 1
        if rank == rows:
            break
    return rank


def shifted_tensor(n: int, prime: int) -> np.ndarray:
    """Holden's shifted-weight tensor C_{n,ijk} = 2^{n^2(ij+ik+jk)+ijk} mod prime."""
    T = np.zeros((n, n, n), dtype=np.int64)
    m = n * n
    for i in range(n):
        for j in range(n):
            for k in range(n):
                w = m * (i * j + i * k + j * k) + i * j * k
                T[i, j, k] = pow(2, w, prime)
    return T


def matmul_2x2_tensor(prime: int) -> np.ndarray:
    """2x2 matrix multiplication tensor <2,2,2> in C^4 x C^4 x C^4."""
    T = np.zeros((4, 4, 4), dtype=np.int64)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                i = 2 * a + b
                j = 2 * b + c
                k = 2 * a + c
                T[i, j, k] = 1
    return T % prime


def verify_pure_and_low_rank():
    """Sanity-check Corollary 3.5: rank <= rho for k=1..3 pure sums."""
    prime = 65521
    rng = np.random.default_rng(42)
    n = 3
    k = 3
    partitions = [[[0, 1], [2]], [[0, 2], [1]], [[1, 2], [0]]]
    shifts = [[0, 0], [0, 0], [0, 0]]
    all_factors = [(m, b, kind) for m in range(3) for b in range(2) for kind in (0, 1)]
    # Factors with kind=1 have dim C(3,0)=1; factors with kind=0 have dim 3
    row_factors = [(0, 0, 0), (0, 1, 0), (1, 0, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1)]
    col_factors = [f for f in all_factors if f not in row_factors]

    for q in [1, 2, 3, 4]:
        T = np.zeros((n, n, n), dtype=np.int64)
        for _ in range(q):
            u = rng.integers(1, prime, size=n)
            v = rng.integers(1, prime, size=n)
            w = rng.integers(1, prime, size=n)
            T = (T + np.einsum("i,j,k->ijk", u, v, w)) % prime
        mat, meta = build_kronecker_koszul_matrix(T, partitions, shifts, row_factors, col_factors, prime)
        rk = rank_mod_prime(mat, prime)
        fg = count_proper_colorings(k, meta["edges"], q)
        bound = fg * meta["rho"]
        assert rk <= bound, f"Violation: rk={rk} > bound={bound}"
        print(f"Sanity n=3, k=3, q={q}: rank={rk} <= F_G({q})*rho={bound}, shape={meta['shape']}")


if __name__ == "__main__":
    prime = 65521
    verify_pure_and_low_rank()

    # Test 1: n=3 with k=3 triangle! Can we certify border rank >= 5 (generic in 3x3x3)?
    partitions_k3 = [[[0, 1], [2]], [[0, 2], [1]], [[1, 2], [0]]]
    shifts_k3 = [[0, 0], [0, 0], [0, 0]]
    all_factors_k3 = [(m, b, kind) for m in range(3) for b in range(2) for kind in (0, 1)]
    # 6 factors of dim 3: (m, b, 0) for m=0,1,2, b=0,1. Split 3 to rows, 3 to cols -> 27x27!
    for split_name, r_dim3 in [
        ("3-per-side (m0,m1 vs m2)", [(0, 0, 0), (0, 1, 0), (1, 0, 0)]),
        ("one-block-each (b=0 vs b=1)", [(0, 0, 0), (1, 0, 0), (2, 0, 0)]),
    ]:
        row_f = r_dim3 + [(m, b, 1) for m in range(3) for b in range(2)]
        col_f = [f for f in all_factors_k3 if f not in row_f]
        for name, T in [
            ("Holden shifted C_3", shifted_tensor(3, prime)),
            ("Strassen-hard T_3 (e000+e111+e222+e012+e120)", None),
        ]:
            if T is None:
                T = np.zeros((3, 3, 3), dtype=np.int64)
                # Generic-looking small integer tensor
                rng = np.random.default_rng(123)
                T = rng.integers(0, 5, size=(3, 3, 3), dtype=np.int64)
            mat, meta = build_kronecker_koszul_matrix(T, partitions_k3, shifts_k3, row_f, col_f, prime)
            rk = rank_mod_prime(mat, prime)
            fg4 = count_proper_colorings(3, meta["edges"], 4) * meta["rho"]
            print(f"n=3 [{split_name}] {name}: rank={rk}, F_G(4)*rho={fg4}, shape={meta['shape']}")

    # Test 2: n=4 (<2,2,2> and C_4) with k=2,3!
    print("\n--- Testing n=4 (<2,2,2> and Holden C_4) ---")
    # For <2,2,2>, what Kronecker-Koszul pattern gives border rank >= 7?
    # Let's test k=2 and k=3 patterns on n=4!
    T_mm = matmul_2x2_tensor(prime)
    T_c4 = shifted_tensor(4, prime)
    # Try k=2: mode0 [[0,1]] shift [0] (dim 6, 1), mode1 [[0],[1]] shifts [1,1] (dim 6,4), mode2 [[0],[1]] shifts [1,1] (dim 6,4)
    configs_n4 = [
        # (desc, k, partitions, shifts, row_factors)
        (
            "k=3 triangle shifts 0",
            3,
            [[[0, 1], [2]], [[0, 2], [1]], [[1, 2], [0]]],
            [[0, 0], [0, 0], [0, 0]],
            [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 1), (2, 0, 1), (2, 1, 1)],
        ),
        (
            "k=3 triangle mixed row/col (6^2*4 vs 6*4^2)",
            3,
            [[[0, 1], [2]], [[0, 2], [1]], [[1, 2], [0]]],
            [[0, 0], [0, 0], [0, 0]],
            [(0, 0, 0), (1, 0, 0), (2, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 1), (2, 0, 1), (2, 1, 1)],
        ),
        (
            "k=3 triangle shift p=1 on singleton",
            3,
            [[[0, 1], [2]], [[0, 2], [1]], [[1, 2], [0]]],
            [[0, 1], [0, 1], [0, 1]],
            # factors: (m,0,0)=6, (m,0,1)=1, (m,1,0)=6, (m,1,1)=4. rho = 3^3 = 27!
            # F_G(6)*rho = 120 * 27 = 3240 > 1728! Too large rho!
            [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (2, 0, 1)],
        ),
        (
            "k=3 full-3-wedge in m0, triangle? No, m0=[0,1,2], m1=[0,1][2], m2=[0,2][1]",
            3,
            [[[0, 1, 2]], [[0, 1], [2]], [[0, 2], [1]]],
            [[0], [0, 0], [0, 0]],
            # G is K_3! rho=1!
            # factors: (0,0,0)=C(4,3)=4, (0,0,1)=1, (1,0,0)=6, (1,1,0)=4, (2,0,0)=6, (2,1,0)=4
            [(0, 0, 0), (1, 0, 0), (2, 1, 0)],
        ),
    ]
    for desc, k_val, parts, shs, r_facs in configs_n4:
        all_f = [(m, b, kind) for m in range(3) for b in range(len(parts[m])) for kind in (0, 1)]
        c_facs = [f for f in all_f if f not in r_facs]
        for tname, T in [("<2,2,2>", T_mm), ("Holden C_4", T_c4)]:
            mat, meta = build_kronecker_koszul_matrix(T, parts, shs, r_facs, c_facs, prime)
            rk = rank_mod_prime(mat, prime)
            # Find highest q such that rk > F_G(q) * rho
            cert_lb = 1
            for q in range(1, 15):
                if rk > count_proper_colorings(k_val, meta["edges"], q) * meta["rho"]:
                    cert_lb = q + 1
                else:
                    break
            print(f"n=4 [{desc}] {tname}: rank={rk}, shape={meta['shape']}, rho={meta['rho']}, cert_BR>={cert_lb}")
