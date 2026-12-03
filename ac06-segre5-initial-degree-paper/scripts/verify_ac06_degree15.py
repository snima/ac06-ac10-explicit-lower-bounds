#!/usr/bin/env python3
"""Certify the degree-15 exclusion for the ninth secant of the 5^3 Segre."""

import argparse
import ctypes
import subprocess
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import permutations, product
from math import comb, isqrt, prod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from verify_ac06_degree14 import ModularSpecht, extensions, prefix_inclusion
from verify_ac06_secant_degree import (
    kronecker_multiplicity,
    score,
    tableaux,
    zero_score_modules,
)


@cache
def tableau_count(shape):
    return len(tableaux(shape))


def zero_score_spaces(arithmetic, degree):
    """A nonzero Reynolds column spans each enumerated multiplicity-one sector."""
    result = {}
    for shapes, multiplicity in zero_score_modules(degree):
        if not multiplicity:
            continue
        assert multiplicity == 1
        for seed in product(*(range(tableau_count(shape)) for shape in shapes)):
            vector = arithmetic.reynolds(shapes, {seed: 1}, 1, degree)
            if vector:
                result[shapes] = [make_array(shapes, vector)]
                break
        assert shapes in result
    return result


def make_array(shapes, vector):
    array = np.zeros(tuple(map(tableau_count, shapes)), dtype=np.int32)
    if vector:
        array[tuple(zip(*vector))] = list(vector.values())
    return array


def candidate_sources(lower, degree):
    cases = defaultdict(list)
    for shapes, vectors in lower.items():
        orders = {
            tuple(shapes[axis] for axis in order): order
            for order in reversed(list(permutations(range(3))))
        }
        for prefix, order in orders.items():
            for upper in product(*(extensions(shape, degree) for shape in prefix)):
                if upper == tuple(sorted(upper, reverse=True)):
                    cases[upper].extend(
                        (prefix, vector.transpose(order)) for vector in vectors
                    )
    # The bound uses the largest score among all sources of this case.
    # Keep the other sources as well, since their coefficients can be nonzero.
    return {
        shapes: sources
        for shapes, sources in cases.items()
        if score(degree, shapes)
        <= Fraction(degree, 2) + max(score(degree - 2, old) for old, _ in sources)
        and kronecker_multiplicity(shapes)
    }


class DegreeFifteen(ModularSpecht):
    def __init__(self, prime, compiled_kernel=None):
        super().__init__(prime)
        self.compiled_kernel = compiled_kernel
        self.operator = cache(self._operator)
        self.inclusion = cache(self._inclusion)
        self.contracted_rows = cache(self._contracted_rows)

    def _operator(self, shape, generator):
        columns = self.columns(shape, generator)
        diagonal = np.array([col[0][1] for col in columns], dtype=np.int64)
        partners = np.array(
            [col[1][0] if len(col) == 2 else i for i, col in enumerate(columns)],
            dtype=np.int32,
        )
        off = np.array(
            [
                columns[j][1][1] if len(columns[i]) == 2 else 0
                for i, j in enumerate(partners)
            ],
            dtype=np.int64,
        )
        return diagonal, partners, off

    def apply_generator(self, shapes, generator, vector, axes):
        for axis in axes:
            diagonal, partners, off = self.operator(shapes[axis], generator)
            front = np.moveaxis(vector, axis, 0)
            result = (
                diagonal[:, None, None] * front + off[:, None, None] * front[partners]
            ) % self.prime
            vector = np.moveaxis(result.astype(np.int32), 0, axis)
        return vector

    def average(self, shapes, vector, start, stop, axes=(0, 1, 2), offset=0):
        for degree in range(start + 1, stop + 1):
            total = vector.copy()
            term = vector
            for generator in reversed(range(offset, offset + degree - 1)):
                term = self.apply_generator(shapes, generator, term, axes)
                total += term
            vector = (total.astype(np.int64) * self.inv(degree) % self.prime).astype(
                np.int32
            )
        return vector

    def collision(self, shapes, vector, sizes):
        offset = 0
        for size in sizes:
            for axis in range(3):
                vector = self.average(shapes, vector, 1, size, (axis,), offset)
            offset += size
        return vector

    def _inclusion(self, large, small):
        """Each tableau column is included and projected onto the symmetric pair."""
        last_swap = self.columns(large, sum(large) - 2)
        half = self.inv(2)
        return tuple(
            tuple(self.combine(((half, {i: 1}), (half, dict(last_swap[i])))).items())
            for i in prefix_inclusion(large, small)
        )

    def lift_array(self, shapes, small_shapes, vector):
        axes = []
        for large, small in zip(shapes, small_shapes):
            triples = [
                (source, target, value)
                for source, column in enumerate(self.inclusion(large, small))
                for target, value in column
            ]
            axes.append(
                tuple(np.array(values, dtype=np.int64) for values in zip(*triples))
            )
        lifted = vector[np.ix_(*(axis[0] for axis in axes))].astype(np.int64)
        for i, (_, _, coefficients) in enumerate(axes):
            shape = [1, 1, 1]
            shape[i] = len(coefficients)
            lifted = lifted * coefficients.reshape(shape) % self.prime
        result = np.zeros(tuple(map(tableau_count, shapes)), dtype=np.int32)
        result[np.ix_(*(axis[1] for axis in axes))] = lifted
        return result

    def _contracted_rows(self, large, left, right, word):
        """Sparse rows of L_left^T H rho(word) L_right in one mode."""
        links = defaultdict(list)
        norms = self.norms(large)
        for i, column in enumerate(self.inclusion(large, left)):
            for j, x in column:
                links[j].append((i, x * norms[j] % self.prime))
        rows = [defaultdict(int) for _ in range(tableau_count(left))]
        for j, column in enumerate(self.inclusion(large, right)):
            vector = dict(column)
            for generator in word:
                columns = self.columns(large, generator)
                vector = self.combine((x, dict(columns[i])) for i, x in vector.items())
            for i, x in vector.items():
                for target, y in links[i]:
                    rows[target][j] += x * y
        rows = [
            {j: x % self.prime for j, x in row.items() if x % self.prime}
            for row in rows
        ]
        width = max(map(len, rows))
        inputs = np.zeros((width, len(rows)), dtype=np.int32)
        coefficients = np.zeros((width, len(rows)), dtype=np.int64)
        for i, row in enumerate(rows):
            for k, (j, x) in enumerate(row.items()):
                inputs[k, i] = j
                coefficients[k, i] = x
        return inputs, coefficients

    def contract_numpy(self, left, right, operators):
        for axis, (indices, coefficients) in enumerate(operators):
            front = np.moveaxis(right, axis, 0)
            result = np.zeros((indices.shape[1], *front.shape[1:]), dtype=np.int64)
            for source, row in zip(indices, coefficients):
                result += front[source] * row[:, None, None]
            right = np.moveaxis((result % self.prime).astype(np.int32), 0, axis)
        assert left.size * (self.prime - 1) ** 2 < 2**63
        return (
            int(left.ravel().astype(np.int64) @ right.ravel().astype(np.int64))
            % self.prime
        )

    def contract_compiled(self, points, values, right, operators):
        assert len(values) * (self.prime - 1) ** 2 < 2**64
        assert prod(op[0].shape[0] for op in operators) * (self.prime - 1) ** 3 < 2**64
        args = [
            value
            for inputs, coefficients in operators
            for value in (inputs.ctypes.data, coefficients.ctypes.data, *inputs.shape)
        ]
        return self.compiled_kernel(
            points.ctypes.data,
            values.ctypes.data,
            len(values),
            right.ctypes.data,
            *right.shape[1:],
            *args,
            self.prime,
        )

    def pair_gram(self, shapes, sources, cross_check=False):
        d = sum(shapes[0])
        words = (
            (1 - self.residue(score(d, shapes)), ()),
            (2 * (d - 2), (d - 3,)),
            (comb(d - 2, 2), (d - 3, d - 4, d - 2, d - 3)),
        )
        if self.compiled_kernel:
            arrays = [np.ascontiguousarray(v) for _, v in sources]
            indices = [
                np.ascontiguousarray(np.argwhere(v), dtype=np.int32) for v in arrays
            ]
            values = [
                np.ascontiguousarray(v[tuple(i.T)]) for v, i in zip(arrays, indices)
            ]
        rows = []
        for i, (left, vector) in enumerate(sources):
            row = []
            for j, (right, other) in enumerate(sources[: i + 1]):
                value = 0
                for coefficient, word in words:
                    if not word and left != right:
                        continue
                    operators = [
                        self.contracted_rows(shape, lshape, rshape, word)
                        for shape, lshape, rshape in zip(shapes, left, right)
                    ]
                    if any(inputs.shape[0] == 0 for inputs, _ in operators):
                        continue
                    if self.compiled_kernel:
                        dot = self.contract_compiled(
                            indices[i], values[i], arrays[j], operators
                        )
                        if cross_check:
                            assert dot == self.contract_numpy(vector, other, operators)
                    else:
                        dot = self.contract_numpy(vector, other, operators)
                    value += coefficient * dot
                row.append(value % self.prime)
            rows.append(row)
        return [
            [rows[max(i, j)][min(i, j)] for j in range(len(rows))]
            for i in range(len(rows))
        ]

    def array_kernel(self, vectors):
        """Return relations among arrays by row elimination on their coordinates."""
        matrix = np.stack([v.ravel() for v in vectors])
        change = np.eye(len(vectors), dtype=np.int64)
        p = self.prime
        rank = 0
        while rank < len(vectors):
            candidates = np.flatnonzero(np.any(matrix[rank:], axis=1))
            if not len(candidates):
                break
            i = rank + int(candidates[0])
            matrix[[rank, i]] = matrix[[i, rank]]
            change[[rank, i]] = change[[i, rank]]
            j = int(np.argmax(matrix[rank] != 0))
            factor = (
                matrix[rank + 1 :, j].astype(np.int64)
                * self.inv(int(matrix[rank, j]))
                % p
            )
            change[rank + 1 :] = (
                change[rank + 1 :] - factor[:, None] * change[rank]
            ) % p
            matrix[rank + 1 :] = (
                matrix[rank + 1 :] - factor[:, None] * matrix[rank]
            ) % p
            rank += 1
        return change[rank:].tolist()

    def array_combination(self, row, vectors):
        return (
            sum(np.int64(c) * v for c, v in zip(row, vectors) if c) % self.prime
        ).astype(np.int32)


def lift_stage(arithmetic, lower, degree):
    cases = candidate_sources(lower, degree)
    result = zero_score_spaces(arithmetic, degree)
    gram_statistics = Counter()
    for index, (shapes, sources) in enumerate(sorted(cases.items())):
        if not score(degree, shapes):
            continue
        gram = arithmetic.pair_gram(shapes, sources, cross_check=index < 2)
        kernel = arithmetic.kernel(gram)
        gram_statistics[(len(sources), len(kernel))] += 1
        if not kernel:
            continue
        if degree == 11:
            raise ArithmeticError(f"Unresolved degree-eleven case {shapes}")
        lifted = [arithmetic.lift_array(shapes, old, vector) for old, vector in sources]
        vectors = [
            arithmetic.average(
                shapes, arithmetic.array_combination(row, lifted), degree - 2, degree
            )
            for row in kernel
        ]
        tests = [(3,), (2,) * ((degree - 3) // 2), ()]
        for parts in tests:
            if not vectors:
                break
            if parts:
                tested = [arithmetic.collision(shapes, v, parts) for v in vectors]
                kept = arithmetic.array_kernel(tested)
            else:
                # Keep independent, nonzero candidates for lifting next.
                kept = independent_coordinate_vectors(arithmetic, vectors)
            vectors = [arithmetic.array_combination(row, vectors) for row in kept]
        if vectors:
            result[shapes] = vectors
    print(
        f"Degree {degree}: {len(cases)} branched cases, "
        f"{len(result)} retained unordered triples; "
        f"Gram (order, nullity) counts {dict(sorted(gram_statistics.items()))}.",
        flush=True,
    )
    return result


def independent_coordinate_vectors(arithmetic, vectors):
    """Choose a spanning independent subset from the input arrays."""
    if len(vectors) == 1:
        return [[1]] if np.any(vectors[0]) else []
    basis = []
    for i, vector in enumerate(vectors):
        trial = [vectors[j] for j in basis] + [vector]
        if not arithmetic.array_kernel(trial):
            basis.append(i)
    return [[int(j == i) for j in range(len(vectors))] for i in basis]


def verify(prime, compiled_kernel):
    assert 1009 <= prime <= 65521
    assert all(prime % i for i in range(2, isqrt(prime) + 1))
    for degree in (9, 11, 13, 15):
        assert not any(multiplicity for _, multiplicity in zero_score_modules(degree))
    arithmetic = DegreeFifteen(prime, compiled_kernel)
    result = zero_score_spaces(arithmetic, 5)
    assert len(result) == 5
    for degree, expected in ((7, 19), (9, 10), (11, 0)):
        result = lift_stage(arithmetic, result, degree)
        assert len(result) == expected
    print(
        f"Prime {prime}: Z_(11,7)=Z_(13,8)=Z_(15,9)=0. "
        "With the degree-14 certificate this proves I_15(sigma_9)=0."
    )


def compile_kernel(directory):
    source = Path(__file__).with_name("ac06_degree15_contraction.cpp")
    library = Path(directory) / "ac06_degree15_contraction.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            str(source),
            "-o",
            str(library),
        ],
        check=True,
    )
    kernel = ctypes.CDLL(str(library)).contraction_dot
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    kernel.argtypes = (
        [pointer, pointer, integer, pointer, integer, integer]
        + [pointer, pointer, integer, integer] * 3
        + [integer]
    )
    kernel.restype = integer
    return kernel


def main():
    if not __debug__:
        raise SystemExit("Run verification without Python's -O flag.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prime", type=int, default=65521)
    parser.add_argument(
        "--compiled", action="store_true", help="use the optional C++ contraction"
    )
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        verify(args.prime, compile_kernel(temp) if args.compiled else None)


if __name__ == "__main__":
    main()
