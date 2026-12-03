#!/usr/bin/env python3
"""Exact finite checks for the absence of degree <=13 equations for sigma_9."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import combinations_with_replacement
from math import comb, factorial, prod


@cache
def partitions(total, largest=None):
    if total == 0:
        return ((),)
    limit = total if largest is None else min(total, largest)
    return tuple(
        (head, *tail)
        for head in range(limit, 0, -1)
        for tail in partitions(total - head, head)
    )


@cache
def cells(shape):
    return frozenset(
        (row, col) for row, size in enumerate(shape) for col in range(size)
    )


@cache
def content(shape):
    return sum(col - row for row, col in cells(shape))


@cache
def character(shape, cycles):
    """Murnaghan–Nakayama, enumerating connected skew shapes without 2x2 blocks."""
    if not cycles:
        return int(not shape)
    size, *remaining = cycles
    diagram = cells(shape)
    result = 0
    for smaller in partitions(len(diagram) - size):
        smaller_diagram = cells(smaller)
        if not smaller_diagram <= diagram:
            continue
        strip = diagram - smaller_diagram
        if any(
            {(row + 1, col), (row, col + 1), (row + 1, col + 1)} <= strip
            for row, col in strip
        ):
            continue
        visited = set()
        frontier = {min(strip)}
        while frontier:
            visited |= frontier
            frontier = {
                (row + dr, col + dc)
                for row, col in frontier
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
            } & (strip - visited)
        if len(visited) == size:
            height = len({row for row, _ in strip})
            result += (-1) ** (height - 1) * character(smaller, tuple(remaining))
    return result


def kronecker_multiplicity(shapes):
    return sum(
        Fraction(
            prod(character(shape, cycles) for shape in shapes),
            prod(
                length**count * factorial(count)
                for length, count in Counter(cycles).items()
            ),
        )
        for cycles in partitions(sum(shapes[0]))
    )


def score(degree, shapes):
    return Fraction(comb(degree, 2) + sum(map(content, shapes)), 4)


def zero_score_modules(degree):
    shapes = [shape for shape in partitions(degree) if len(shape) <= 5]
    return [
        (triple, kronecker_multiplicity(triple))
        for triple in combinations_with_replacement(shapes, 3)
        if score(degree, triple) == 0
    ]


@cache
def tableaux(shape):
    """Order tableaux by the row of their last box, recursively."""
    if not shape:
        return ((),)
    result = []
    for row, size in enumerate(shape):
        if row + 1 < len(shape) and size == shape[row + 1]:
            continue
        smaller = list(shape)
        smaller[row] -= 1
        if not smaller[row]:
            smaller.pop(row)
        result.extend(
            tableau + ((row, size - 1),) for tableau in tableaux(tuple(smaller))
        )
    return tuple(result)


@cache
def seminormal_action(shape, lower_label):
    """Sparse columns of the rational Young seminormal adjacent transposition."""
    basis = tableaux(shape)
    index = {tableau: row for row, tableau in enumerate(basis)}
    columns = []
    for source, tableau in enumerate(basis):
        first, second = tableau[lower_label : lower_label + 2]
        inverse_distance = Fraction(1, (second[1] - second[0]) - (first[1] - first[0]))
        target = index.get(
            tableau[:lower_label] + (second, first) + tableau[lower_label + 2 :]
        )
        column = [(source, inverse_distance)]
        if target is not None:
            column.append((target, 1 + inverse_distance))
        columns.append(tuple(column))
    return tuple(columns)


def act_on_three_modes(shape, lower_label, vector):
    columns = seminormal_action(shape, lower_label)
    for axis in range(3):
        result = defaultdict(Fraction)
        for position, value in vector.items():
            for target, coefficient in columns[position[axis]]:
                image = position[:axis] + (target,) + position[axis + 1 :]
                result[image] += coefficient * value
        vector = {position: value for position, value in result.items() if value}
    return vector


def extend_reynolds(shape, degree, vector):
    """Average over the left cosets of S_(degree-1) in S_degree."""
    summand = vector
    total = defaultdict(Fraction, vector)
    for lower_label in reversed(range(degree - 1)):
        summand = act_on_three_modes(shape, lower_label, summand)
        for index, value in summand.items():
            total[index] += value
    return {index: value / degree for index, value in total.items() if value}


def witness_coefficient(smaller_shape, larger_shape):
    seed = (0, 9, 14)
    vector = {seed: Fraction(1)}
    for degree in range(2, 8):
        vector = extend_reynolds(smaller_shape, degree, vector)
    assert vector[seed] == Fraction(1, 90)

    large_index = {tableau: row for row, tableau in enumerate(tableaux(larger_shape))}
    inclusion = [
        large_index[tableau + ((1, 1), (1, 2))] for tableau in tableaux(smaller_shape)
    ]
    lifted = {
        tuple(inclusion[i] for i in index): value for index, value in vector.items()
    }
    averaged = extend_reynolds(
        larger_shape, 9, extend_reynolds(larger_shape, 8, lifted)
    )
    position = (14, 23, 28)
    columns = seminormal_action(larger_shape, 7)
    # The transposition is diagonal on these tableaux. No other tableau maps
    # into them, so the same coordinate of the pair projection is unchanged.
    assert all(columns[i] == ((i, Fraction(1)),) for i in position)
    return averaged[position] - lifted.get(position, Fraction(0)) / 8


def main():
    eta = (3, 1, 1, 1, 1)
    lam = (3, 3, 1, 1, 1)
    assert [item for item in zero_score_modules(7) if item[1]] == [((eta,) * 3, 1)]
    for degree in (8, 9, 10, 11, 13):
        assert all(multiplicity == 0 for _, multiplicity in zero_score_modules(degree))

    extensions = [
        shape
        for shape in partitions(9)
        if len(shape) <= 5
        and cells(eta) <= cells(shape)
        and len({col for _, col in cells(shape) - cells(eta)}) == 2
    ]
    survivors = [
        triple
        for triple in combinations_with_replacement(extensions, 3)
        if 0 < score(9, triple) <= Fraction(9, 2)
    ]
    assert survivors == [(lam,) * 3]
    assert score(9, survivors[0]) == Fraction(9, 2)
    assert kronecker_multiplicity(survivors[0]) == 5
    coefficient = witness_coefficient(eta, lam)
    assert coefficient == Fraction(-7, 5760)
    print(f"Exact obstruction coefficient at (14, 23, 28): {coefficient}")
    print("All finite checks for I_<=13(sigma_9) = 0 passed.")


if __name__ == "__main__":
    main()
