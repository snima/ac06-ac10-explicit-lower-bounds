"""Dense-free coefficient Gram test for all 147 positive-score degree-12 blocks
of Segre 5x5x5, resuming from ac06_segre5_deg10_ckpt_65521.npz.

Never materializes dense degree-12 arrays; only computes pair_gram + kernel
on the 40 degree-10 source vectors.
"""
from __future__ import annotations

import argparse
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
    tableau_count,
)
from verify_ac06_secant_degree import score  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prime", type=int, default=65521)
    parser.add_argument("--deg10-ckpt", type=Path, default=None)
    args = parser.parse_args()

    deg10_ckpt = args.deg10_ckpt or (
        Path(__file__).resolve().parent / f"ac06_segre5_deg10_ckpt_{args.prime}.npz"
    )
    if not deg10_ckpt.exists():
        raise FileNotFoundError(
            f"Missing degree-10 checkpoint for prime {args.prime}: {deg10_ckpt}. "
            f"Generate it from scratch with --prime {args.prime} first."
        )

    t0 = time.time()
    data10 = np.load(deg10_ckpt, allow_pickle=True)
    if "prime" in data10:
        ckpt_prime = int(data10["prime"])
        if ckpt_prime != args.prime:
            raise ValueError(
                f"Prime mismatch: --prime {args.prime} != checkpoint prime {ckpt_prime} ({deg10_ckpt.name})"
            )
    elif f"_{args.prime}." not in deg10_ckpt.name:
        raise ValueError(
            f"Checkpoint {deg10_ckpt.name} has no 'prime' metadata and filename does not match --prime {args.prime}"
        )
    deg10_result = data10["result"].item()
    print(
        f"Loaded deg-10 ckpt: {len(deg10_result)} triples, "
        f"total_dim={sum(len(v) for v in deg10_result.values())} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    cases = candidate_sources(deg10_result, 12)
    sorted_cases = [
        (shapes, sources)
        for shapes, sources in sorted(
            cases.items(),
            key=lambda kv: (np.prod([tableau_count(s) for s in kv[0]]), kv[0]),
        )
        if score(12, shapes)
    ]
    print(f"Degree 12: {len(cases)} branched cases, {len(sorted_cases)} positive-score blocks.", flush=True)

    ckpt_path = Path(__file__).resolve().parent / f"ac06_segre5_deg12_gram_ckpt_{args.prime}.npz"
    results = {}
    if ckpt_path.exists():
        d12 = np.load(ckpt_path, allow_pickle=True)
        results = d12["results"].item()
        print(f"Resumed {len(results)}/{len(sorted_cases)} blocks from {ckpt_path.name}", flush=True)

    with TemporaryDirectory() as tmp:
        kernel_so = compile_kernel(tmp)
        arithmetic = DegreeFifteen(args.prime, kernel_so)

        for idx, (shapes, sources) in enumerate(sorted_cases):
            key = repr(shapes)
            if key in results:
                continue
            t_b = time.time()
            gram = arithmetic.pair_gram(shapes, sources, cross_check=False)
            ker = arithmetic.kernel(gram)
            dense_elems = int(np.prod([tableau_count(s) for s in shapes]))
            results[key] = (len(sources), len(ker), ker, dense_elems)
            if len(ker) > 0:
                gb = dense_elems * 4 / (1024 ** 3)
                print(
                    f"  [NONZERO KERNEL] {idx+1}/{len(sorted_cases)} {shapes}: "
                    f"gram {len(sources)}x{len(sources)}, nullity={len(ker)}, dense={gb:.2f} GB ({time.time()-t_b:.1f}s)",
                    flush=True,
                )
            np.savez(
                ckpt_path,
                prime=np.int64(args.prime),
                results=np.array(results, dtype=object),
            )
            nonzero = sum(1 for _, null, _, _ in results.values() if null > 0)
            print(
                f"[d=12 Gram] {idx+1}/{len(sorted_cases)} done (+{time.time()-t_b:.1f}s, total {time.time()-t0:.1f}s), "
                f"blocks with nullity>0 so far: {nonzero}",
                flush=True,
            )

    nonzero_blocks = [(k, v) for k, v in results.items() if v[1] > 0]
    print(
        f"COMPLETE d=12 Gram test: {len(results)}/{len(sorted_cases)} blocks, "
        f"{len(nonzero_blocks)} blocks with nullity > 0.",
        flush=True,
    )


if __name__ == "__main__":
    main()
