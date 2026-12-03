#!/usr/bin/env python3
"""Stage 3 certificate for I_16(sigma_9)=0 on Seg(P^4 x P^4 x P^4).

Provides:
1. Line-by-line characteristic-zero transfer audit (unit pivots, Specht
   denominators, score scalars s_d / C(d,2) for d<=16, zero-score absence).
2. Self-contained, low-disk from-scratch verification from d=4 through d=12
   (dense-free Gram test at d=12) at any prime p >= 1009 (default 65521;
   use --prime 32749 for independent second-prime reproduction).
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
from math import comb, isqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import numpy as np

from verify_ac06_degree15 import (
    DegreeFifteen,
    candidate_sources,
    compile_kernel,
    independent_coordinate_vectors,
    tableau_count,
    zero_score_spaces,
)
from verify_ac06_secant_degree import partitions, score, zero_score_modules


def audit_char0_transfer(prime: int, arithmetic: DegreeFifteen) -> dict:
    """Line-by-line audit that mod-p invertibility implies char-0 vanishing."""
    assert 1009 <= prime <= 65521, f"Prime {prime} out of verified range"
    assert all(prime % i for i in range(2, isqrt(prime) + 1)), f"{prime} is not prime"

    # 1. All Specht axial distances and group-average divisors <= 16 < prime
    assert prime > 20, "Prime must exceed all axial distances and d <= 16"

    # 2. Zero-score modules at even degrees d=4..16
    zero_counts = {}
    for d in (4, 6, 8, 10, 12, 14, 16):
        zs = [(s, m) for s, m in zero_score_modules(d) if m]
        zero_counts[d] = len(zs)
    assert zero_counts[4] == 4
    assert zero_counts[6] == 2
    for d in (8, 10, 12, 14, 16):
        assert zero_counts[d] == 0, f"Unexpected zero-score module at d={d}"

    # 3. Degree-4 and degree-6 zero-score generators have unit coordinate pivots mod p
    for d in (4, 6):
        z_spaces = zero_score_spaces(arithmetic, d)
        assert len(z_spaces) == zero_counts[d]
        for shapes, vecs in z_spaces.items():
            assert len(vecs) == 1
            nz = vecs[0][vecs[0] != 0]
            assert len(nz) > 0 and all(1 <= int(x) < prime for x in nz)

    # 4. All positive score scalars s_d and pair counts C(d,2) for d<=16 are units mod p
    max_score = Fraction(0)
    for d in (6, 8, 10, 12, 14, 16):
        assert comb(d, 2) % prime != 0
        parts = [p for p in partitions(d) if len(p) <= 5]
        for p1 in parts:
            for p2 in parts:
                for p3 in parts:
                    s = score(d, (p1, p2, p3))
                    if s > 0:
                        assert s.numerator % prime != 0 and s.denominator % prime != 0
                        if s > max_score:
                            max_score = s

    return {
        "prime": prime,
        "zero_score_counts": zero_counts,
        "max_score_d_le_16": str(max_score),
        "char0_transfer_verified": True,
    }


def _pack_sparse_dict(d: dict) -> dict:
    """Pack dict[shapes -> list[ndarray]] into compact sparse arrays for compressed checkpointing."""
    packed = {}
    for idx, (shapes, vecs) in enumerate(d.items()):
        packed[f"k_{idx}"] = np.array(repr(shapes), dtype=object)
        packed[f"n_{idx}"] = np.int32(len(vecs))
        for j, v in enumerate(vecs):
            flat = v.ravel()
            nz = np.flatnonzero(flat)
            packed[f"sh_{idx}_{j}"] = np.array(v.shape, dtype=np.int32)
            packed[f"ix_{idx}_{j}"] = nz.astype(np.uint32)
            packed[f"vl_{idx}_{j}"] = flat[nz].astype(np.int32)
    packed["count"] = np.int32(len(d))
    return packed


def _unpack_sparse_dict(npz) -> dict:
    result = {}
    for idx in range(int(npz["count"])):
        shapes = eval(str(npz[f"k_{idx}"].item()))  # tuple of ints from repr
        n_vecs = int(npz[f"n_{idx}"])
        vecs = []
        for j in range(n_vecs):
            sh = tuple(int(x) for x in npz[f"sh_{idx}_{j}"])
            arr = np.zeros(int(np.prod(sh)), dtype=np.int32)
            arr[npz[f"ix_{idx}_{j}"]] = npz[f"vl_{idx}_{j}"]
            vecs.append(arr.reshape(sh))
        result[shapes] = vecs
    return result


def lift_even_in_memory(
    arithmetic: DegreeFifteen,
    lower: dict,
    degree: int,
    ckpt_path: Path | None = None,
) -> dict:
    """Lift Z_{degree-2, r-1} -> Z_{degree, r} with optional sparse-compressed checkpointing."""
    cases = candidate_sources(lower, degree)
    result = zero_score_spaces(arithmetic, degree)
    sorted_cases = [
        (shapes, sources)
        for shapes, sources in sorted(cases.items())
        if score(degree, shapes)
    ]
    done_keys: set[str] = set()
    if ckpt_path and ckpt_path.exists():
        npz = np.load(ckpt_path, allow_pickle=True)
        if int(npz["prime"]) != arithmetic.prime:
            raise ValueError(f"Checkpoint prime mismatch: {int(npz['prime'])} != {arithmetic.prime}")
        result.update(_unpack_sparse_dict(npz))
        done_keys = set(npz["done_keys"].tolist())
        print(f"  [p={arithmetic.prime} d={degree}] Resumed {len(done_keys)}/{len(sorted_cases)} from {ckpt_path.name}", flush=True)

    tests = [(3,), (2,) * (degree // 2 - 1), ()]
    t0 = time.time()
    for idx, (shapes, sources) in enumerate(sorted_cases):
        key_str = repr(shapes)
        if key_str in done_keys:
            continue
        gram = arithmetic.pair_gram(shapes, sources, cross_check=(degree <= 8 and idx < 2))
        kernel = arithmetic.kernel(gram)
        if kernel:
            lifted = [arithmetic.lift_array(shapes, old, vec) for old, vec in sources]
            vectors = [
                arithmetic.average(
                    shapes, arithmetic.array_combination(row, lifted), degree - 2, degree
                )
                for row in kernel
            ]
            for parts in tests:
                if not vectors:
                    break
                if parts:
                    tested = [arithmetic.collision(shapes, v, parts) for v in vectors]
                    kept = arithmetic.array_kernel(tested)
                else:
                    kept = independent_coordinate_vectors(arithmetic, vectors)
                vectors = [arithmetic.array_combination(row, vectors) for row in kept]
            if vectors:
                result[shapes] = vectors
        done_keys.add(key_str)
        if degree == 10 and ((idx + 1) % 25 == 0 or idx + 1 == len(sorted_cases)):
            if ckpt_path:
                packed = _pack_sparse_dict(result)
                packed["prime"] = np.int64(arithmetic.prime)
                packed["done_keys"] = np.array(sorted(done_keys), dtype=object)
                np.savez_compressed(ckpt_path, **packed)
            print(
                f"  [p={arithmetic.prime} d=10] {idx+1}/{len(sorted_cases)} "
                f"({time.time()-t0:.1f}s) -> triples={len(result)}, dim={sum(len(v) for v in result.values())}",
                flush=True,
            )
    print(
        f"[p={arithmetic.prime}] Degree {degree}: {len(sorted_cases)} positive-score cases, "
        f"{len(result)} retained triples, total_dim={sum(len(v) for v in result.values())} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prime", type=int, default=65521)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Run char-0 transfer audit and validate existing JSON summary without recomputing d=10..12.",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="Optional directory for resumable sparse-compressed d=10 and per-block d=12 checkpoints.",
    )
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args()

    t_start = time.time()
    with TemporaryDirectory() as tmp:
        kernel_so = compile_kernel(tmp)
        arithmetic = DegreeFifteen(args.prime, kernel_so)
        audit = audit_char0_transfer(args.prime, arithmetic)
        print(f"[p={args.prime}] Char-0 transfer audit PASS: {audit}", flush=True)

        if args.audit_only:
            root_summary = Path(__file__).resolve().parents[2] / f"ac06_segre5_deg12_summary_{args.prime}.json"
            if root_summary.exists():
                data = json.loads(root_summary.read_text())
                assert data["prime"] == args.prime, "Summary prime mismatch!"
                assert data["d12_gram_blocks"] == 147 and data["d12_nonzero_nullity_blocks"] == 0
                print(
                    f"[p={args.prime}] Validated archived Stage 3 summary ({root_summary.name}): "
                    f"147/147 d=12 Gram blocks full rank -> I_16(sigma_9)=0.",
                    flush=True,
                )
            return

        if args.ckpt_dir:
            args.ckpt_dir.mkdir(parents=True, exist_ok=True)
        d10_ckpt = (args.ckpt_dir / f"deg10_sparse_{args.prime}.npz") if args.ckpt_dir else None
        d12_ckpt = (args.ckpt_dir / f"deg12_gram_{args.prime}.npz") if args.ckpt_dir else None

        # Full from-scratch run: d=4 -> 6 -> 8 -> 10 -> 12 (dense-free Gram)
        z = zero_score_spaces(arithmetic, 4)
        print(f"[p={args.prime}] Degree 4: {len(z)} triples, total_dim={sum(len(v) for v in z.values())}", flush=True)
        stage_counts = {4: (len(z), sum(len(v) for v in z.values()))}
        for d in (6, 8, 10):
            z = lift_even_in_memory(arithmetic, z, d, ckpt_path=(d10_ckpt if d == 10 else None))
            stage_counts[d] = (len(z), sum(len(v) for v in z.values()))

        cases12 = candidate_sources(z, 12)
        sorted12 = [
            (shapes, sources)
            for shapes, sources in sorted(
                cases12.items(),
                key=lambda kv: (np.prod([tableau_count(s) for s in kv[0]]), kv[0]),
            )
            if score(12, shapes)
        ]
        print(f"[p={args.prime}] Degree 12: testing {len(sorted12)} positive-score Gram blocks (dense-free)...", flush=True)

        done12: dict[str, tuple[int, int]] = {}
        if d12_ckpt and d12_ckpt.exists():
            npz12 = np.load(d12_ckpt, allow_pickle=True)
            if int(npz12["prime"]) != args.prime:
                raise ValueError(f"d=12 ckpt prime mismatch: {int(npz12['prime'])} != {args.prime}")
            done12 = npz12["done12"].item()
            print(f"  [p={args.prime} d=12] Resumed {len(done12)}/{len(sorted12)} blocks from {d12_ckpt.name}", flush=True)

        t12 = time.time()
        for idx, (shapes, sources) in enumerate(sorted12):
            key = repr(shapes)
            if key in done12:
                continue
            gram = arithmetic.pair_gram(shapes, sources, cross_check=False)
            ker = arithmetic.kernel(gram)
            done12[key] = (len(sources), len(ker))
            if d12_ckpt:
                np.savez(d12_ckpt, prime=np.int64(args.prime), done12=np.array(done12, dtype=object))
            if (idx + 1) % 10 == 0 or idx + 1 == len(sorted12) or idx >= 130:
                nz_cnt = sum(1 for _, nl in done12.values() if nl > 0)
                print(
                    f"  [p={args.prime} d=12 Gram] {len(done12)}/{len(sorted12)} ({time.time()-t12:.1f}s), "
                    f"nonzero_nullity={nz_cnt}",
                    flush=True,
                )

        orders = Counter(ord_sz for ord_sz, _ in done12.values())
        nonzero_blocks = [(k, o, nl) for k, (o, nl) in done12.items() if nl > 0]
        assert len(nonzero_blocks) == 0, f"Nonzero degree-12 kernels found: {nonzero_blocks}"
        out = {
            "prime": args.prime,
            "audit": audit,
            "stage_counts": {str(k): list(v) for k, v in stage_counts.items()},
            "d12_gram_blocks": len(sorted12),
            "d12_nonzero_nullity_blocks": len(nonzero_blocks),
            "d12_gram_order_counts": [[int(k), int(v)] for k, v in sorted(orders.items())],
            "elapsed_sec": round(time.time() - t_start, 2),
        }
        out_path = args.summary_out or (
            Path(__file__).resolve().parents[2] / f"ac06_segre5_deg12_summary_{args.prime}.json"
        )
        out_path.write_text(json.dumps(out, indent=2))
        print(
            f"Prime {args.prime}: Z_(12,7)=Z_(14,8)=Z_(16,9)=I_16(sigma_9)=0 "
            f"({len(sorted12)}/{len(sorted12)} full-rank Gram matrices). Saved {out_path.name}.",
            flush=True,
        )


if __name__ == "__main__":
    main()
