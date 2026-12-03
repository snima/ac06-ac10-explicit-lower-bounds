#!/usr/bin/env python3
"""Certify I_14(sigma_9)=0 for the 5-by-5-by-5 Segre over C."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from itertools import permutations, product
from math import comb, isqrt

import numpy as np
from verify_ac06_secant_degree import (
    cells,
    kronecker_multiplicity,
    partitions,
    score,
    seminormal_action,
    tableaux,
    zero_score_modules,
)


@cache
def extensions(shape, degree):
    """Pieri extensions by two boxes in different columns."""
    return tuple(
        new
        for new in partitions(degree)
        if len(new) <= 5
        and cells(shape) <= cells(new)
        and len({col for _, col in cells(new) - cells(shape)}) == 2
    )


@cache
def prefix_inclusion(larger, smaller):
    dimension = sum(smaller)
    first_extension = {}
    for index, tableau in enumerate(tableaux(larger)):
        prefix = tableau[:dimension]
        if frozenset(prefix) == cells(smaller):
            first_extension.setdefault(prefix, index)
    return tuple(first_extension[tableau] for tableau in tableaux(smaller))


def sources_of_cases(lower, degree, upper_score=None):
    """Keep one ordering per triple, retaining all eligible smaller modules."""
    cases = defaultdict(list)
    for old_shapes, vectors in lower.items():
        for shapes in product(*(extensions(shape, degree) for shape in old_shapes)):
            if tuple(sorted(shapes, reverse=True)) != shapes:
                continue
            if upper_score is not None and score(degree, shapes) > upper_score:
                continue
            if kronecker_multiplicity(shapes):
                cases[shapes].extend((old_shapes, vector) for vector in vectors)
    return cases


def permuted_modes(shapes, vector):
    seen = set()
    for order in permutations(range(3)):
        reordered = tuple(shapes[i] for i in order)
        if reordered not in seen:
            seen.add(reordered)
            yield (
                reordered,
                {tuple(key[i] for i in order): x for key, x in vector.items()},
            )


class ModularSpecht:
    def __init__(self, prime):
        self.prime = prime
        self.columns = cache(self._columns)
        self.norms = cache(self._norms)

    def inv(self, value):
        return pow(value % self.prime, -1, self.prime)

    def residue(self, rational):
        return rational.numerator * self.inv(rational.denominator) % self.prime

    def _columns(self, shape, generator):
        return tuple(
            tuple((target, self.residue(value)) for target, value in column)
            for column in seminormal_action(shape, generator)
        )

    def _norms(self, shape):
        """Diagonal invariant bilinear form in the rational tableau basis."""
        prime = self.prime
        weights = {0: 1}
        queue = [0]
        generators = [self.columns(shape, i) for i in range(sum(shape) - 1)]
        for i in queue:
            for columns in generators:
                column = columns[i]
                if len(column) == 2:
                    a, (j, off_diagonal) = column[0][1], column[1]
                    candidate = weights[i] * (1 - a) * self.inv(off_diagonal) % prime
                    if j in weights:
                        assert weights[j] == candidate
                    else:
                        weights[j] = candidate
                        queue.append(j)
        return tuple(weights[i] for i in range(len(tableaux(shape))))

    def combine(self, terms):
        total = defaultdict(int)
        for coefficient, vector in terms:
            for index, value in vector.items():
                total[index] += coefficient * value
        p = self.prime
        return {i: x % p for i, x in total.items() if x % p}

    def act(self, shapes, generator, vector, axes=(0, 1, 2)):
        p = self.prime
        for axis in axes:
            columns = self.columns(shapes[axis], generator)
            result = defaultdict(int)
            for key, value in vector.items():
                for target, coefficient in columns[key[axis]]:
                    image = key[:axis] + (target,) + key[axis + 1 :]
                    result[image] += coefficient * value
            vector = {i: x % p for i, x in result.items() if x % p}
        return vector

    def reynolds(self, shapes, vector, start, stop):
        for degree in range(start + 1, stop + 1):
            summands = [vector]
            for generator in reversed(range(degree - 1)):
                summands.append(self.act(shapes, generator, summands[-1]))
            vector = self.combine((self.inv(degree), term) for term in summands)
        return vector

    def lift(self, shapes, old_shapes, vector):
        last_swap = sum(shapes[0]) - 2
        inclusions = [
            prefix_inclusion(new, old) for new, old in zip(shapes, old_shapes)
        ]
        lifted = {
            tuple(mapping[i] for mapping, i in zip(inclusions, key)): value
            for key, value in vector.items()
        }
        half = self.inv(2)
        for axis in range(3):
            lifted = self.combine(
                ((half, lifted), (half, self.act(shapes, last_swap, lifted, (axis,))))
            )
        return lifted

    def restrict_word(self, shape, word, domain):
        """Apply a permutation in one mode and keep the indicated coordinates."""
        index = {tableau: offset for offset, tableau in enumerate(domain)}
        rows = [{} for _ in domain]
        steps = [self.columns(shape, generator) for generator in word]
        p = self.prime
        for source, tableau in enumerate(domain):
            vector = {tableau: 1}
            for columns in steps:
                result = defaultdict(int)
                for i, a in vector.items():
                    for j, b in columns[i]:
                        result[j] += a * b
                vector = {i: x % p for i, x in result.items() if x % p}
            for target, value in vector.items():
                if target in index:
                    rows[index[target]][source] = value
        width = max(map(len, rows))
        inputs = np.zeros((width, len(rows)), dtype=np.int32)
        coeff = np.zeros((width, len(rows)), dtype=np.int64)
        for i, row in enumerate(rows):
            for slot, (j, value) in enumerate(row.items()):
                inputs[slot, i] = j
                coeff[slot, i] = value
        return inputs, coeff

    def apply_restricted_word(self, array, operators):
        for axis, (inputs, coeff) in enumerate(operators):
            array = np.moveaxis(array, axis, 0)
            result = np.zeros_like(array)
            for i, a in zip(inputs, coeff):
                result += array[i] * a[:, None, None]
            array = np.moveaxis(result % self.prime, 0, axis)
        return array

    def gram(self, shapes, vectors):
        """Gram matrix of [binom(d,2) R - s I] on the lifted subspace."""
        degree = sum(shapes[0])
        scalar = self.residue(score(degree, shapes))
        d = degree
        words = ((d - 3,), (d - 3, d - 4, d - 2, d - 3))
        domains = [
            sorted({key[axis] for v in vectors for key in v}) for axis in range(3)
        ]
        maps = [{j: i for i, j in enumerate(domain)} for domain in domains]
        operators = [
            [
                self.restrict_word(shape, word, domain)
                for shape, domain in zip(shapes, domains)
            ]
            for word in words
        ]
        p = self.prime
        weights = [self.norms(shape) for shape in shapes]
        sparse = []
        for v in vectors:
            coords = tuple(
                np.array([map_[key[axis]] for key in v], dtype=np.int32)
                for axis, map_ in enumerate(maps)
            )
            values = np.fromiter(v.values(), np.int64)
            weighted = np.fromiter(
                (
                    x * weights[0][i] * weights[1][j] * weights[2][k] % p
                    for (i, j, k), x in v.items()
                ),
                np.int64,
            )
            # The dot products below are evaluated before reduction.
            assert (p - 1) ** 2 * len(v) < 2**63
            sparse.append((coords, values, weighted))
        result = []
        for coords, values, _ in sparse:
            base = np.zeros(tuple(map(len, domains)), dtype=np.int64)
            base[coords] = values
            adjacent, disjoint = (
                self.apply_restricted_word(base, op) for op in operators
            )
            result.append(
                [
                    (
                        (1 - scalar) * int(base[key] @ weighted)
                        + 2 * (d - 2) * int(adjacent[key] @ weighted)
                        + comb(d - 2, 2) * int(disjoint[key] @ weighted)
                    )
                    % p
                    for key, _, weighted in sparse
                ]
            )
        assert result == [list(column) for column in zip(*result)]
        return result

    def kernel(self, matrix):
        n = len(matrix)
        p = self.prime
        pivots = {}
        for row in matrix:
            values = row.copy()
            for j, pivot in sorted(pivots.items()):
                value = values[j]
                values = [(a - value * b) % p for a, b in zip(values, pivot)]
            nonzero = next((j for j, value in enumerate(values) if value), None)
            if nonzero is not None:
                inverse = self.inv(values[nonzero])
                pivots[nonzero] = [x * inverse % p for x in values]
        basis = []
        for key in sorted(set(range(n)) - pivots.keys()):
            vector = [0] * n
            vector[key] = 1
            for j, pivot in sorted(pivots.items(), reverse=True):
                vector[j] = -sum(a * b for a, b in zip(pivot, vector)) % p
            assert all(
                sum(a * b for a, b in zip(row, vector)) % p == 0 for row in matrix
            )
            basis.append(vector)
        return basis

    def direct_gram(self, shapes, vectors):
        """Independent full-Reynolds check, used only on small cases."""
        d = sum(shapes[0])
        weights = [self.norms(shape) for shape in shapes]
        scalar = self.residue(score(d, shapes))
        rows = []
        for v in vectors:
            projected = self.reynolds(shapes, v, d - 2, d)
            transformed = self.combine(((comb(d, 2), projected), (-scalar, v)))
            rows.append(
                [
                    sum(
                        x
                        * transformed.get((i, j, k), 0)
                        * weights[0][i]
                        * weights[1][j]
                        * weights[2][k]
                        for (i, j, k), x in w.items()
                    )
                    % self.prime
                    for w in vectors
                ]
            )
        return rows


def verify(prime, cross_check=False):
    assert 1009 <= prime <= 65521
    assert all(prime % i for i in range(2, isqrt(prime) + 1))
    arithmetic = ModularSpecht(prime)
    seed_coordinates = {
        ((4, 1, 1), (2, 1, 1, 1, 1), (2, 1, 1, 1, 1)): (0, 3, 4),
        ((3, 1, 1, 1), (3, 1, 1, 1), (2, 1, 1, 1, 1)): (0, 7, 4),
    }
    modules = {shapes: m for shapes, m in zero_score_modules(6) if m}
    assert modules == dict.fromkeys(seed_coordinates, 1)
    for d in (8, 10, 12, 14):
        assert not any(m for _, m in zero_score_modules(d))
    degree_six = {}
    for shapes, key in seed_coordinates.items():
        v = arithmetic.reynolds(shapes, {key: 1}, 1, 6)
        assert v
        for ordered, generator in permuted_modes(shapes, v):
            degree_six[ordered] = [generator]

    degree_eight = {}
    eight_cases = sources_of_cases(degree_six, 8, upper_score=4)
    assert len(eight_cases) == 7
    eight_rows = []
    for shapes, sources in sorted(eight_cases.items()):
        lifted = [arithmetic.lift(shapes, old, vector) for old, vector in sources]
        matrix = arithmetic.gram(shapes, lifted)
        if cross_check:
            assert matrix == arithmetic.direct_gram(shapes, lifted)
        basis = arithmetic.kernel(matrix)
        eight_rows.append((len(matrix), len(basis)))
        if basis:
            assert len(basis) == 1
            combined = arithmetic.combine(zip(basis[0], lifted))
            projected = arithmetic.reynolds(shapes, combined, 6, 8)
            assert projected
            for ordered, generator in permuted_modes(shapes, projected):
                degree_eight[ordered] = [generator]
    assert Counter(eight_rows) == {(2, 0): 2, (3, 0): 1, (3, 1): 4}
    allowable_shapes = ((4, 1, 1, 1, 1), (3, 2, 1, 1, 1))
    assert set(degree_eight) == set(product(allowable_shapes, repeat=3))

    ten_cases = sources_of_cases(degree_eight, 10)
    assert len(ten_cases) == 35
    orders = Counter()
    for shapes, sources in sorted(ten_cases.items()):
        w = [arithmetic.lift(shapes, old, vector) for old, vector in sources]
        matrix = arithmetic.gram(shapes, w)
        orders[len(matrix)] += 1
        assert not arithmetic.kernel(matrix), shapes
    assert orders == {1: 10, 2: 12, 4: 9, 8: 4}
    print(
        f"Prime {prime}. Degree 8 Gram (order, nullity) counts {dict(Counter(eight_rows))}."
    )
    print(f"Degree 10 full-rank Gram order counts {dict(sorted(orders.items()))}.")
    print("I_10(sigma_7)=I_12(sigma_8)=I_14(sigma_9)=0 in characteristic zero.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prime", type=int, default=65521)
    parser.add_argument(
        "--cross-check",
        action="store_true",
        help="compare degree-8 Gram entries using full Reynolds averages",
    )
    args = parser.parse_args()
    verify(args.prime, args.cross_check)


if __name__ == "__main__":
    main()
