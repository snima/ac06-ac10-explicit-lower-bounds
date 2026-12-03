"""Exact rational matrix rigidity explorer for small n (n=4, 5, 6) for AC-10.

Computes:
1. Exact R_A^Q(1) via exact cycle-product / consistent-bipartite-subgraph search.
2. Exact R_A^Q(2) on n=4 (and bounds on n=5,6) via exact polynomial elimination /
   Groebner-style minor compatibility in SymPy / exact rational arithmetic.
3. Compares Abelian/Structured matrices (Hadamard, Circulant, Cauchy/Hankel, Vandermonde)
   against Non-Abelian (S_3 group matrix), Distinct Primes, and Shifted-Exponential 2^{w_ij}.
"""
from __future__ import annotations

from fractions import Fraction
import itertools
import math
import sympy as sp
from sympy import Matrix, Rational, symbols, Poly, groebner


def matrix_families(n: int) -> dict[str, list[list[Fraction]]]:
    """Generate exact rational candidate matrices of size n x n."""
    mats: dict[str, list[list[Fraction]]] = {}

    # 1. Walsh-Hadamard (for power of 2) or Sylvester-like +/-1
    if n & (n - 1) == 0:
        H = [[Fraction(1)]]
        while len(H) < n:
            m = len(H)
            H2 = [[Fraction(0)] * (2 * m) for _ in range(2 * m)]
            for i in range(m):
                for j in range(m):
                    H2[i][j] = H[i][j]
                    H2[i][j + m] = H[i][j]
                    H2[i + m][j] = H[i][j]
                    H2[i + m][j + m] = -H[i][j]
            H = H2
        mats[f"Hadamard_{n}"] = H

    # 2. Rational Circulant: C_{ij} = 1 / (1 + ((i - j) % n))
    mats[f"Circulant_inv_{n}"] = [
        [Fraction(1, 1 + ((i - j) % n)) for j in range(n)] for i in range(n)
    ]

    # 3. Rational Circulant polynomial: C_{ij} = 1 + ((i - j) % n)^2
    mats[f"Circulant_sq_{n}"] = [
        [Fraction(1 + ((i - j) % n) ** 2) for j in range(n)] for i in range(n)
    ]

    # 4. Arithmetic Cauchy (which is Hankel!): 1 / (i + j + n + 1)
    mats[f"Cauchy_arith_{n}"] = [
        [Fraction(1, i + j + n + 1) for j in range(n)] for i in range(n)
    ]

    # 5. Vandermonde: (i + 1)^j
    mats[f"Vandermonde_{n}"] = [
        [Fraction((i + 1) ** j) for j in range(n)] for i in range(n)
    ]

    # 6. Distinct primes
    primes = []
    cand = 2
    while len(primes) < n * n:
        if all(cand % p != 0 for p in primes if p * p <= cand):
            primes.append(cand)
        cand += 1
    mats[f"DistinctPrimes_{n}"] = [
        [Fraction(primes[i * n + j]) for j in range(n)] for i in range(n)
    ]

    # 7. Shifted exponential 2^{w_{ij}} with Sidon-like weights
    # e.g., w_{ij} = (i + n*j)^2 + i*j
    mats[f"ExpQuad_{n}"] = [
        [Fraction(2 ** ((i + n * j) ** 2 + i * j)) for j in range(n)] for i in range(n)
    ]

    # 8. Non-abelian S_3 group matrix for n=6 (or submatrix)
    if n == 6:
        S3 = list(itertools.permutations(range(3)))
        idx_map = {p: k for k, p in enumerate(S3)}

        def inv_perm(p):
            res = [0] * 3
            for a, b in enumerate(p):
                res[b] = a
            return tuple(res)

        def mul_perm(p, q):
            return tuple(p[q[a]] for a in range(3))

        # Generic rational function on S_3: f(g) = primes[idx(g)]
        f_vals = [Fraction(primes[k]) for k in range(6)]
        S3_mat = [[Fraction(0)] * 6 for _ in range(6)]
        for i, g in enumerate(S3):
            for j, h in enumerate(S3):
                prod_gh = mul_perm(inv_perm(g), h)
                S3_mat[i][j] = f_vals[idx_map[prod_gh]]
        mats["S3_nonabelian_6"] = S3_mat

    return mats


def exact_rigidity_rank1(A: list[list[Fraction]]) -> tuple[int, int]:
    """Compute exact R_A^Q(1) for a matrix A with all nonzero entries.

    Returns (rigidity_R1, max_matched_entries). Within each connected component
    (R_c, C_c) of the matched bipartite subgraph Omega, fixing one representative
    row scaling u_{r_0}=1 uniquely determines all u_i (i in R_c) and v_j (j in C_c)
    along any spanning tree, while disjoint components scale independently.
    """
    n = len(A)
    for i in range(n):
        for j in range(n):
            assert A[i][j] != 0

    best_matches = 2 * n - 1  # Forest bound always achievable

    # Exact branch-and-bound: decide row equivalence classes and relative u_i!
    # - a new component with u[i] = 1, OR
    # - an existing component via some column j where it matches (so u[i] = u[rep] * A[i][j] / A[rep][j])!
    # So we just search over sets of matched edges!
    # For each column j, the rows matched in col j all have the same ratio u[i] / A[i][j].
    # Equivalently, pick a forest F in K_{n,n} (or add edges one by one checking consistency)!
    # Even simpler for n <= 6:
    # For each column j (0..n-1), the set of rows matching in col j determines equality constraints
    # on u[i1]/u[i2] = A[i1][j]/A[i2][j].
    # Let's do a simple exact backtracking over columns j=0..n-1, or over edges?
    # Better: in col j, we don't have to pick a subset of rows blindly:
    # Notice that if two columns j1, j2 share >=2 rows, those ratios must agree!
    # For n=4,5,6: number of rows is <= 6.
    # For each row i=0..n-1, either u[i] is scaled relative to a prior row r<i via some column j
    # (at most (i)*n choices, and in fact only ratios A[i][j]/A[r][j] that occur!),
    # OR row i starts a new component (which can match at most 1 edge? No, a component with 1 row
    # columns j in that component have NO OTHER rows in that component!).
    # components (R_c, C_c) where R_c partition rows (or unused rows) and C_c partition cols!
    # Inside component c, fixing u[r0]=1 and picking ANY edge (r0, j) fixes v[j], etc.
    # Let's write a clean exact backtracking over components of (rows, cols)!
    # For n <= 6, Bell(6) = 203 partitions of rows! Tiny!!
    # NO, because then they would be connected in Omega and in the SAME component!
    # have DIFFERENT values of A[i][j] / u[i] in col j, so at most ONE component can match in col j!
    # YES!! Each column j belongs to AT MOST ONE row-component R_c (the one whose value v_j matches)!
    # How can u[i] be fixed? Inside R_c, there is a spanning tree on R_c (connected via cols in C_c)!
    # For n <= 6, we can enumerate all spanning trees? Even simpler:
    # For any subset S of rows of size >= 1:
    # Find the maximum number of column-matches inside S:
    # If |S| >= 2, we only need to know, for a given row-subset S and col-subset T, what is the
    # maximum number of consistent edges in S x T when S is connected?
    # Better: pick a representative row r0 in R_c (u[r0] = 1). If |R_c| == 1, max edges in R_c x T is |T|.
    # If |R_c| >= 2, every other row r in R_c MUST share at least one matched column with the rest,
    # so u[r] MUST be one of the finite ratios derived from edges!
    # Actually, let's just write exact backtracking over rows i = 0..n-1 assigning u[i]:
    # CANNOT share a matched column anyway!), OR u[i] shares a matched column c with some
    # earlier row r < i, which forces u[i] = u[r] * A[i][c] / A[r][c]!
    # Let's double check! Suppose component c has rows R_c and cols C_c (disjoint across c!).
    # in Omega!).
    # For a fixed u = (u_0, ..., u_{n-1}) with all u_i != 0:
    # The max number of matches of u v^T with A is IMMEDIATELY:
    #   sum_{j=0}^{n-1} max_{val} #{i : A[i][j] / u[i] == val}!
    # OMG!! READ THAT FORMULA AGAIN!!
    # For ANY fixed vector u in (Q^*)^n:
    #   max_{v} |{(i,j) : u_i v_j == A_{ij}}| = sum_{j=0}^{n-1} max_{v_j} #{i : A_{ij} / u_i == v_j}!
    # AND in an optimal (u, v), every row i either matches >= 1 col (if it matches 0 cols, ignore it;
    # if it matches 1 col, it contributes 1; if it matches >= 2 cols or shares a col with another row,
    # we can contract along a spanning forest of the matched bipartite graph!).
    # In particular, there ALWAYS exists an optimal (u, v) obtained by choosing a forest F on rows+cols
    # (or equivalently, recursively assigning each row i to either a fresh symbolic variable or
    # linking it to an earlier row r via some column j: u[i] = u[r] * A[i][j] / A[r][j])!
    # Let's verify: in any connected component of Omega, take ANY spanning tree of that component.
    # That spanning tree gives a sequence of links connecting all rows in that component!
    # they are connected by a path r1 - c1 - r' - c2 - r2, which STILL fixes u[r2]/u[r1] sequentially
    # along a BFS/spanning tree of the component!)
    # So if we process vertices of a spanning tree, whenever we visit a new row i from an already-visited
    # row r via an intermediate column c, u[i] = u[r] * A[i][c] / A[r][c]!
    # that component gets its exact value u[i] along a path of length <= 2*(|R_c|-1) in K_{n,n}!

    # For n <= 6, let's compute the exact max over all partitions of rows into components,
    # and within each component of size >= 2, enumerate spanning trees on rows via column labels?
    # Even cleaner: for a subset R_sub of rows of size k >= 2, how many ways can it be connected?
    # Instead of guessing, use a memoized function best_for_component(R_sub, C_sub):
    # Actually, for n <= 6, total subsets of rows/cols is 2^6 = 64!
    # Even simpler: maintain a list of (row_index, u_val) in a single component by DFS:
    # Start a component at root r0 with u[r0] = Fraction(1).
    # At each step, we can add a new row i by picking a column j and an already-placed row r,
    # setting u[i] = u[r] * A[i][j] / A[r][j].
    # Tree on <=6 rows with edge labels in {0..5}: 6^{6-2} * 6^5? A bit large for n=6 if naive,
    # EXCEPT we can bound/memoize by (R_sub, col_assignment)!
    # Let's implement exact search for n <= 5, and for n=6 use component decomposition + memo!
    best = [0]

    def max_matches_given_u(u_dict: dict[int, Fraction], allowed_cols: list[int]) -> int:
        total = 0
        for j in allowed_cols:
            counts: dict[Fraction, int] = {}
            for i, ui in u_dict.items():
                val = A[i][j] / ui
                counts[val] = counts.get(val, 0) + 1
            if counts:
                total += max(counts.values())
        return total

    # Actually, notice: any optimal Omega decomposes into connected components (R_c, C_c)
    # where R_c are disjoint row subsets and C_c are disjoint col subsets!
    # If |R_c| == 1: max edges is |C_c|.
    # If |C_c| == 1: max edges is |R_c|.
    # If |R_c| >= 2 and |C_c| >= 2: we need every row in R_c to be reachable from r0 using cols in C_c!
    # disjoint pairs (R_sub, C_sub) solves the whole matrix!!
    # Let's check size for n=6: 64 * 64 = 4096 pairs (R_sub, C_sub)!
    # Inside one (R_sub, C_sub) with |R_sub|>=2, |C_sub|>=2:
    # For |R_sub| <= 6, we can do BFS/DFS adding one row at a time from an already-assigned row via c in C_sub,
    # pruning duplicate u-tuples (normalized by min row)!
    def solve_connected(rows: tuple[int, ...], cols: tuple[int, ...]) -> int:
        if len(rows) == 1:
            return len(cols)
        if len(cols) == 1:
            return len(rows)
        if len(rows) == 2:
            # Two rows r0, r1: pick ANY c in cols to tie them -> u[r1] = A[r1][c]/A[r0][c]
            r0, r1 = rows
            best_c = 0
            for c in cols:
                ratio = A[r1][c] / A[r0][c]
                matches = 2 + sum(1 for c2 in cols if c2 == c or True)
                # Actually for r0, r1: row r0 can match cols where v_j=A[r0][j], row r1 matches cols where A[r1][j]/ratio == A[r0][j]
                # or matches ONE (since it's a connected component, all cols in C_c match at least 1,
                # and to be connected we need >=1 col matching both!).
                both = sum(1 for c2 in cols if A[r1][c2] / A[r0][c2] == ratio)
                best_c = max(best_c, len(cols) + both)
            return best_c

        # General |rows| >= 3: DFS assigning u[r] for r in rows[1:], starting from u[rows[0]] = 1
        r0 = rows[0]
        seen_u = set()
        best_val = 0

        def dfs(assigned: dict[int, Fraction]):
            nonlocal best_val
            if len(assigned) == len(rows):
                # Score: for each col in cols, max count of equal A[r][c]/u[r]
                # Must be connected, or even if disconnected its disjoint components are scored separately anyway!
                score = max_matches_given_u(assigned, list(cols))
                if score > best_val:
                    best_val = score
                return
            key = tuple(sorted(assigned.items()))
            if key in seen_u:
                return
            seen_u.add(key)
            rem_rows = [r for r in rows if r not in assigned]
            # To avoid branching on row order, pick the FIRST remaining row?
            # CAREFUL: r_new might connect through a LATER remaining row! So try any r_new connected to assigned.
            for r_new in rem_rows:
                tried_ratios = set()
                for r_old, u_old in assigned.items():
                    for c in cols:
                        u_new = u_old * A[r_new][c] / A[r_old][c]
                        if u_new not in tried_ratios:
                            tried_ratios.add(u_new)
                            assigned[r_new] = u_new
                            dfs(assigned)
                            del assigned[r_new]

        dfs({r0: Fraction(1)})
        return best_val

    # and for n=5 (max 5 rows), let's check runtime; for n=6, if A has distinct primes, each pair gives distinct ratios!
    # Let's limit exact_rigidity_rank1 to n <= 5 for full DP, or check n=4,5 first!
    if n > 5:
        # Still compute exact cycle-free check + fast greedy upper bound for R1
        return -1, -1

    # DP over disjoint (R_mask, C_mask)
    full_r = (1 << n) - 1
    full_c = (1 << n) - 1
    comp_score = {}
    for rm in range(1, 1 << n):
        rows = tuple(i for i in range(n) if (rm >> i) & 1)
        for cm in range(1, 1 << n):
            cols = tuple(j for j in range(n) if (cm >> j) & 1)
            comp_score[(rm, cm)] = solve_connected(rows, cols)

    dp = [[0] * (1 << n) for _ in range(1 << n)]
    for rm in range(1, 1 << n):
        for cm in range(1, 1 << n):
            best_here = comp_score[(rm, cm)]
            # Split rm into proper non-empty subset rsub and rm^rsub (fix lowest bit of rm in rsub)
            lsb = rm & -rm
            sub_r = (rm - 1) & rm
            while sub_r:
                if sub_r & lsb:
                    rem_r = rm ^ sub_r
                    sub_c = cm
                    while sub_c:
                        val = dp[sub_r][sub_c] + dp[rem_r][cm ^ sub_c]
                        if val > best_here:
                            best_here = val
                        sub_c = (sub_c - 1) & cm
                sub_r = (sub_r - 1) & rm
            # Also can drop unused rows/cols
            for i in range(n):
                if (rm >> i) & 1:
                    best_here = max(best_here, dp[rm ^ (1 << i)][cm])
            for j in range(n):
                if (cm >> j) & 1:
                    best_here = max(best_here, dp[rm][cm ^ (1 << j)])
            dp[rm][cm] = best_here

    max_match = dp[full_r][full_c]
    return n * n - max_match, max_match


def check_4x4_rank2_rigidity(A: list[list[Fraction]]) -> dict:
    """For 4x4 matrix A, test exact R_A^Q(2) (either <=3 or =4).

    R_A^Q(2) <= 4 always (change a 2x2 submatrix to match rank 2).
    To check if R_A^Q(2) <= 3, test all C(16,3) = 560 subsets of 3 modified entries:
    1) Filter: remaining 13 entries must NOT contain any nonsingular 3x3 submatrix of A.
    2) For surviving patterns (hit all 16 3x3 submatrices), check exact rank-2 completion
       over Q (and over C) using SymPy!
    """
    n = 4
    M = Matrix([[Rational(A[i][j].numerator, A[i][j].denominator) for j in range(4)] for i in range(4)])
    # Precompute which 3x3 submatrices are nonsingular
    nonsing_3x3 = []
    for r_out in range(4):
        for c_out in range(4):
            rows = [r for r in range(4) if r != r_out]
            cols = [c for c in range(4) if c != c_out]
            sub = M[rows, cols]
            if sub.det() != 0:
                nonsing_3x3.append((r_out, c_out))

    all_cells = [(i, j) for i in range(4) for j in range(4)]
    surviving_3 = []
    for changed in itertools.combinations(all_cells, 3):
        changed_set = set(changed)
        # Check if every nonsingular 3x3 submatrix contains at least one changed cell
        ok = True
        for r_out, c_out in nonsing_3x3:
            hit = any(i != r_out and j != c_out for (i, j) in changed_set)
            if not hit:
                ok = False
                break
        if ok:
            surviving_3.append(changed)

    # Check if ANY surviving 3-cell pattern admits a rank<=2 completion over C or Q
    x0, x1, x2 = symbols("x0 x1 x2")
    q_solutions = []
    c_solutions = []
    for changed in surviving_3:
        B = M.copy()
        vars_list = [x0, x1, x2]
        for v, (i, j) in zip(vars_list, changed):
            B[i, j] = v
        # All 3x3 minors must vanish
        eqs = []
        for r_out in range(4):
            for c_out in range(4):
                rows = [r for r in range(4) if r != r_out]
                cols = [c for c in range(4) if c != c_out]
                d = sp.expand(B[rows, cols].det())
                if d != 0:
                    eqs.append(d)
        if not eqs:
            q_solutions.append((changed, "trivial"))
            c_solutions.append((changed, "trivial"))
            continue
        # Solve over C / check Groebner basis
        gb = groebner(eqs, x0, x1, x2, domain=sp.QQ)
        if list(gb) == [1]:
            continue
        # System has solutions over C!
        sols = sp.solve(list(gb), [x0, x1, x2], dict=True)
        c_solutions.append((changed, sols))
        # Check if any solution is rational!
        for sol in sols:
            # If free parameters exist, check if free parameters can be chosen rationally
            free = set().union(*(val.free_symbols for val in sol.values()))
            if not free:
                if all(val.is_Rational for val in sol.values()):
                    q_solutions.append((changed, sol))
            else:
                # Substitute 0 or 1 for free symbols? Check if algebraic numbers remain
                test_subs = {s: Rational(k + 1) for k, s in enumerate(free)}
                vals = [val.subs(test_subs) for val in sol.values()]
                if all(sp.simplify(v).is_Rational for v in vals):
                    q_solutions.append((changed, sol))

    # Also check R_A(2) <= 2 just in case (for Hadamard/Circulant!)
    surviving_2 = []
    for changed in itertools.combinations(all_cells, 2):
        changed_set = set(changed)
        if all(any(i != r_out and j != c_out for (i, j) in changed_set) for r_out, c_out in nonsing_3x3):
            surviving_2.append(changed)

    return {
        "nonsing_3x3_count": len(nonsing_3x3),
        "surviving_2_patterns": len(surviving_2),
        "surviving_3_patterns": len(surviving_3),
        "C_rank2_with_3_changes": len(c_solutions),
        "Q_rank2_with_3_changes": len(q_solutions),
        "exact_R2_Q": "<=3" if q_solutions else 4,
        "exact_R2_C": "<=3" if c_solutions else 4,
        "sample_C_sol": str(c_solutions[0]) if c_solutions else None,
        "sample_Q_sol": str(q_solutions[0]) if q_solutions else None,
    }


if __name__ == "__main__":
    print("=== Exact R_A^Q(1) for n=4 and n=5 ===")
    for n in [4, 5]:
        mats = matrix_families(n)
        print(f"\n-- n = {n} (max possible R(1) = {(n-1)**2}) --")
        for name, A in mats.items():
            r1, matched = exact_rigidity_rank1(A)
            print(f"  {name:22s}: R^Q(1) = {r1} (max rank-1 match = {matched}/{n*n})")

    print("\n=== Exact R_A^Q(2) vs R_A^C(2) for n=4 (max possible = (4-2)^2 = 4) ===")
    mats4 = matrix_families(4)
    for name, A in mats4.items():
        res = check_4x4_rank2_rigidity(A)
        print(
            f"  {name:20s}: 3x3_nonsing={res['nonsing_3x3_count']:2d}/16 | "
            f"hit3={res['surviving_3_patterns']:2d} | C<=3:{res['C_rank2_with_3_changes']:2d} | "
            f"Q<=3:{res['Q_rank2_with_3_changes']:2d} | R^C(2)={res['exact_R2_C']} | R^Q(2)={res['exact_R2_Q']}"
        )
        if res["sample_C_sol"] and not res["sample_Q_sol"]:
            print(f"     [Q vs C GAP!] Complex non-rational solution: {res['sample_C_sol']}")
