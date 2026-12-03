"""Checkpointed even-degree Z-space computation (d=4, 6, 8, 10) for Segre 5x5x5.

Reproduces the (4, 31, 67) triples / (4, 32, 101) dims at degrees (4, 6, 8)
and runs degree 10 block-by-block with persistent checkpointing.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent / "ac06-segre5-initial-degree-paper" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from verify_ac06_degree15 import (  # noqa: E402
    DegreeFifteen,
    candidate_sources,
    compile_kernel,
    independent_coordinate_vectors,
    zero_score_spaces,
)
from verify_ac06_secant_degree import score  # noqa: E402


def lift_even_stage(
    arithmetic: DegreeFifteen,
    lower: dict,
    degree: int,
    ckpt_path: Path | None = None,
) -> dict:
    cases = candidate_sources(lower, degree)
    result = zero_score_spaces(arithmetic, degree)
    sorted_cases = [
        (shapes, sources)
        for shapes, sources in sorted(cases.items())
        if score(degree, shapes)
    ]

    done_keys: set[str] = set()
    if ckpt_path and ckpt_path.exists():
        data = np.load(ckpt_path, allow_pickle=True)
        saved_result = data["result"].item()
        result.update(saved_result)
        done_keys = set(data["done_keys"].tolist())
        print(f"[Resume d={degree}] loaded {len(done_keys)}/{len(sorted_cases)} cases from {ckpt_path.name}", flush=True)

    t0 = time.time()
    gram_statistics = Counter()
    tests = [(3,), (2,) * (degree // 2 - 1), ()]

    for idx, (shapes, sources) in enumerate(sorted_cases):
        key_str = repr(shapes)
        if key_str in done_keys:
            continue
        gram = arithmetic.pair_gram(shapes, sources, cross_check=idx < 2)
        kernel = arithmetic.kernel(gram)
        gram_statistics[(len(sources), len(kernel))] += 1
        if kernel:
            lifted = [arithmetic.lift_array(shapes, old, vector) for old, vector in sources]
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
        if ckpt_path and ((idx + 1) % 25 == 0 or idx + 1 == len(sorted_cases)):
            np.savez(
                ckpt_path,
                prime=np.int64(arithmetic.prime),
                result=np.array(result, dtype=object),
                done_keys=np.array(sorted(done_keys), dtype=object),
            )
            total_dim = sum(len(v) for v in result.values())
            print(
                f"[d={degree}] {idx + 1}/{len(sorted_cases)} cases "
                f"({time.time() - t0:.1f}s) -> retained triples={len(result)}, total_dim={total_dim}",
                flush=True,
            )

    total_dim = sum(len(v) for v in result.values())
    print(
        f"Degree {degree}: {len(cases)} branched cases ({len(sorted_cases)} positive-score), "
        f"{len(result)} retained triples, total_dim={total_dim}.",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prime", type=int, default=65521)
    parser.add_argument("--max-degree", type=int, default=10)
    args = parser.parse_args()

    with TemporaryDirectory() as tmp:
        kernel = compile_kernel(tmp)
        arithmetic = DegreeFifteen(args.prime, kernel)
        result = zero_score_spaces(arithmetic, 4)
        print(f"Degree 4: {len(result)} triples, total_dim={sum(len(v) for v in result.values())}", flush=True)

        for d in range(6, args.max_degree + 1, 2):
            ckpt = Path(__file__).resolve().parent / f"ac06_segre5_deg{d}_ckpt_{args.prime}.npz" if d >= 10 else None
            result = lift_even_stage(arithmetic, result, d, ckpt_path=ckpt)


if __name__ == "__main__":
    main()
