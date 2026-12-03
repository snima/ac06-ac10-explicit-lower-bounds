"""Verify the short-mode block templates for AC-06 tangency saturation (s=0,1,2)
over primes 32749 and 65521, as stated in AC06_tangency_saturation.md.
"""
from itertools import combinations, product
import numpy as np


def tangency(left, right, shift):
    q, num_b, num_c_dual = left.shape
    _, num_b_dual, num_c = right.shape
    source = list(combinations(range(q), shift + 2))
    target = {ids: k for k, ids in enumerate(combinations(range(q), shift))}
    matrix = np.zeros(
        (len(target), num_b, num_c, len(source), num_b_dual, num_c_dual),
        dtype=np.int64,
    )
    for col, exterior in enumerate(source):
        for i, j in combinations(range(shift + 2), 2):
            remaining = tuple(
                idx for k, idx in enumerate(exterior) if k not in (i, j)
            )
            a, b = exterior[i], exterior[j]
            positive = np.einsum("vh,lc->vclh", left[a], right[b])
            negative = np.einsum("vh,lc->vclh", left[b], right[a])
            matrix[target[remaining], :, :, col, :, :] = (
                (-1) ** (i + j - 1) * (positive - negative)
            )
    return matrix.reshape(len(target) * num_b * num_c, -1)


def modular_rank(matrix, prime):
    reduced = matrix % prime
    rank = 0
    for col in range(reduced.shape[1]):
        pivots = np.flatnonzero(reduced[rank:, col])
        if not len(pivots):
            continue
        pivot = rank + int(pivots[0])
        reduced[[rank, pivot]] = reduced[[pivot, rank]]
        inverse = pow(int(reduced[rank, col]), -1, prime)
        reduced[rank, col:] = reduced[rank, col:] * inverse % prime
        reduced[rank + 1 :, col:] = (
            reduced[rank + 1 :, col:]
            - reduced[rank + 1 :, col : col + 1] * reduced[rank, col:]
        ) % prime
        rank += 1
        if rank == reduced.shape[0]:
            break
    return rank


if __name__ == "__main__":
    rng = np.random.Generator(np.random.PCG64(4))
    block3 = rng.integers(-2, 3, size=(7, 3, 3), dtype=np.int64)
    factors = [
        rng.integers(-2, 3, size=(dimension, 12), dtype=np.int64)
        for dimension in (7, 4, 4)
    ]
    block4 = np.einsum("ax,bx,cx->abc", *factors)
    blocks = {3: block3, 4: block4}
    for prime in (32749, 65521):
        for d, e, s in product(blocks, blocks, (0, 1, 2)):
            matrix = tangency(blocks[d], blocks[e], s)
            rank = modular_rank(matrix, prime)
            assert rank == matrix.shape[0], (prime, d, e, s, rank)
            print(prime, (d, e), s, matrix.shape, rank)
    print("PASS: All 24 tangency block saturation checks passed (12 per prime).")
