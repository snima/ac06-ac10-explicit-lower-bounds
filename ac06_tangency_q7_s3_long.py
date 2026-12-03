"""Test the remaining open tangency case: q=7, s=3 in the long mode (B of dim n=8).

At n=8, q=7, s=3:
Phi_3(T, T) maps Lambda^5 C^8 x C^7 x C^8 -> Lambda^3 C^8 x C^7 x C^8,
which is a square 3136 x 3136 matrix.
Uses a compiled C++ modular Gaussian elimination kernel for speed.
"""
from __future__ import annotations

import ctypes
import subprocess
from tempfile import TemporaryDirectory
import time
import numpy as np

from ac06_tangency_s3_verify import tangency

CPP_SRC = r"""
#include <cstdint>
#include <vector>

static int64_t mod_pow(int64_t a, int64_t e, int64_t p) {
    int64_t res = 1;
    a %= p;
    if (a < 0) a += p;
    while (e > 0) {
        if (e & 1) res = (res * a) % p;
        a = (a * a) % p;
        e >>= 1;
    }
    return res;
}

extern "C" int rank_mod_i64(int64_t* A, int m, int n, int64_t p) {
    int r = 0;
    for (int col = 0; col < n && r < m; ++col) {
        int piv = -1;
        for (int i = r; i < m; ++i) {
            if (A[(size_t)i * n + col] != 0) {
                piv = i;
                break;
            }
        }
        if (piv == -1) continue;
        if (piv != r) {
            for (int j = col; j < n; ++j) {
                int64_t tmp = A[(size_t)r * n + j];
                A[(size_t)r * n + j] = A[(size_t)piv * n + j];
                A[(size_t)piv * n + j] = tmp;
            }
        }
        int64_t inv = mod_pow(A[(size_t)r * n + col], p - 2, p);
        for (int j = col; j < n; ++j) {
            A[(size_t)r * n + j] = (A[(size_t)r * n + j] * inv) % p;
        }
        int64_t* row_r = &A[(size_t)r * n];
        for (int i = r + 1; i < m; ++i) {
            int64_t* row_i = &A[(size_t)i * n];
            int64_t f = row_i[col];
            if (f == 0) continue;
            for (int j = col; j < n; ++j) {
                int64_t v = (row_i[j] - f * row_r[j]) % p;
                if (v < 0) v += p;
                row_i[j] = v;
            }
        }
        ++r;
    }
    return r;
}
"""


def load_cpp_rank():
    tmpdir = TemporaryDirectory()
    cpp_path = f"{tmpdir.name}/rank.cpp"
    so_path = f"{tmpdir.name}/rank.so"
    with open(cpp_path, "w") as f:
        f.write(CPP_SRC)
    subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
    lib = ctypes.CDLL(so_path)
    lib.rank_mod_i64.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
    ]
    lib.rank_mod_i64.restype = ctypes.c_int
    return tmpdir, lib.rank_mod_i64


def main() -> None:
    t0 = time.time()
    tmpdir, rank_fn = load_cpp_rank()
    q, n = 7, 8
    rng = np.random.Generator(np.random.PCG64(123))
    for r in (2 * n, 3 * n, 40):
        A = rng.integers(-2, 3, size=(q, r), dtype=np.int64)
        B = rng.integers(-2, 3, size=(n, r), dtype=np.int64)
        C = rng.integers(-2, 3, size=(n, r), dtype=np.int64)
        T = np.einsum("ax,bx,cx->bac", A, B, C)
        M = tangency(T, T, 3)
        for prime in (32749, 65521):
            A_mod = np.ascontiguousarray(M % prime, dtype=np.int64)
            rk = rank_fn(A_mod, A_mod.shape[0], A_mod.shape[1], prime)
            print(f"n={n}, q={q}, s=3 (long), r={r:2d}, prime={prime}: shape={M.shape}, rank={rk} / {M.shape[0]}", flush=True)
    tmpdir.cleanup()
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
