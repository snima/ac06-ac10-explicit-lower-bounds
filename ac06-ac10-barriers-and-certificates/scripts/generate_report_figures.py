#!/usr/bin/env python3
"""Generate publication-grade 2D and 3D figures for the AC-06 & AC-10
barriers and finite certificates report (AMS / FoCM journal aesthetic).

All plotted values come directly from exact formulas and verified script outputs.
"""
from __future__ import annotations

from math import comb, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
FIG_DIR = SCRIPT_DIR.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Restrained academic journal palette
INK = "#1e293b"
STEEL = "#2b5b84"
BURGUNDY = "#9b2c2c"
AMBER = "#b45309"
GRAY_DARK = "#475569"
GRAY_MID = "#94a3b8"
GRAY_LIGHT = "#f8fafc"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": INK,
    "axes.linewidth": 0.75,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def make_fig1_ac06_landscape_and_3d_secant() -> None:
    """Left: AC-06 border-rank exponent ladder (log-log). Right: 3D 7 x n x n codimension surface."""
    fig = plt.figure(figsize=(10.2, 4.3))

    # Left: log-log scaling landscape for AC-06
    ax1 = fig.add_subplot(1, 2, 1)
    ns = np.logspace(np.log10(8), np.log10(256), 120)
    y_lin = 2 * ns - 1
    y_3n = 3 * ns
    y_9_8 = ns ** (9.0 / 8.0)
    y_beta = ns ** (2.0 / sqrt(3.0))
    y_gen = (ns ** 3) / (3 * ns - 2)

    ax1.loglog(ns, y_gen, "-", color=INK, lw=1.7, label=r"Generic border rank $\sim n^2/3$ (AC-06 target)")
    ax1.loglog(ns, y_beta, "--", color=STEEL, lw=1.6, label=r"Nov 2026 explicit bound $n^{2/\sqrt{3}}$")
    ax1.loglog(ns, y_9_8, ":", color=STEEL, lw=1.3, label=r"Embedded $M_{q,q,q}$ bound $n^{9/8}$")
    ax1.loglog(ns, y_3n, "-.", color=BURGUNDY, lw=1.4, label=r"Tangency / $4n$-lift barrier $3n$")
    ax1.loglog(ns, y_lin, ":", color=GRAY_DARK, lw=1.2, label=r"Linear flattening ceiling $2n-1$")

    ax1.fill_between(ns, y_beta, y_gen, color=STEEL, alpha=0.07)
    ax1.text(115, 1300, "Open deterministic\nquadratic gap", fontsize=7.8,
             color=STEEL, ha="center", va="center", style="italic")

    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlabel(r"Tensor dimension $n$ ($n\times n\times n$)", fontsize=9)
    ax1.set_ylabel(r"Complex border rank $\mathrm{br}_{\mathbb{C}}$", fontsize=9)
    ax1.set_title("AC-06 Scaling Landscape (Barriers vs. Open Gap)", fontsize=9.8)
    ax1.grid(True, which="major", linestyle=":", lw=0.6, color="#cbd5e1")
    ax1.legend(fontsize=7.1, loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cbd5e1")

    # Right: 3D surface of codimension gap 7n^2 - r(2n+5) for 7 x n x n near r = 3n
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.xaxis.pane.fill = False
    ax2.yaxis.pane.fill = False
    ax2.zaxis.pane.fill = False
    ax2.xaxis.pane.set_edgecolor("#e2e8f0")
    ax2.yaxis.pane.set_edgecolor("#e2e8f0")
    ax2.zaxis.pane.set_edgecolor("#e2e8f0")

    n_grid = np.linspace(10, 22, 25)
    ratio_grid = np.linspace(2.6, 3.2, 25)  # r / n
    N, RAT = np.meshgrid(n_grid, ratio_grid)
    R = RAT * N
    CODIM = 7.0 * (N ** 2) - R * (2.0 * N + 5.0)

    ax2.plot_surface(N, RAT, CODIM, cmap="coolwarm", alpha=0.68, edgecolor="none",
                     vmin=-250, vmax=250)
    # Zero plane (where sigma_r fills 7 x n x n)
    ax2.plot_surface(N, RAT, np.zeros_like(CODIM), color="#94a3b8", alpha=0.16, edgecolor="none")

    # Highlight the exact birth point (n=16, r/n=3 -> r=48, codim=16)
    ax2.scatter([16], [3.0], [16], color=BURGUNDY, s=55, edgecolors=INK, lw=0.8, depthshade=False, zorder=10)
    ax2.text(16.2, 3.03, 75, r"$n=16, r=48$" + "\n" + r"($\mathrm{codim}=16$)",
             fontsize=7.8, color=BURGUNDY, fontweight="bold")

    ax2.set_xlabel(r"Dimension $n$", fontsize=8.5, labelpad=4)
    ax2.set_ylabel(r"Ratio $r/n$", fontsize=8.5, labelpad=4)
    ax2.set_zlabel(r"$7n^2 - r(2n+5)$", fontsize=8.2, labelpad=4)
    ax2.set_title(r"Birth of $>3n$ Codimension in $7\times n\times n$", fontsize=9.8, pad=6)
    ax2.tick_params(labelsize=7.2)
    ax2.view_init(elev=22, azim=-128)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_ac06_exponent_and_barriers.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_ac06_exponent_and_barriers.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig2_syzygy_and_cauchy7_interval() -> None:
    """Left: Exact Koszul triple-syzygy law at n=5. Right: Certified [28, 49] interval for Cauchy-7."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))

    # Left: Exact n=5, k=2 Kronecker-Koszul triple-syzygy curve
    qs = np.arange(2, 9)
    naive = np.array([24 * comb(int(q), 2) for q in qs])
    syzygy = np.array([24 * comb(int(q), 2) - 3 * comb(int(q), 3) for q in qs])
    # Exact observed empirical max rank on generic rank-q tensors (from ac06_true_rank_vs_coloring.py)
    observed = np.array([24, 69, 132, 210, 300, 399, 480])

    ax1.plot(qs, naive, "--", color=GRAY_DARK, lw=1.35, label=r"Naive coloring bound $24\binom{q}{2}$")
    ax1.plot(qs, syzygy, "o-", color=STEEL, lw=1.6, ms=4.5, label=r"Triple-syzygy law $24\binom{q}{2}-3\binom{q}{3}$")
    ax1.plot(qs, observed, "s", color=BURGUNDY, ms=5.2, label=r"Exact observed max rank (generic $q$)")
    ax1.axhline(500, color=INK, linestyle=":", lw=1.2, label="AsymCauchy_5 / Asym2w_5 rank = 500")

    ax1.annotate("Rank 480 < 500 at $q=8$\n" + r"($\Rightarrow \mathrm{br}_{\mathbb{C}} \geq 9$)",
                 xy=(8, 480), xytext=(4.8, 465),
                 fontsize=7.6, color=BURGUNDY,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=GRAY_LIGHT, edgecolor=GRAY_DARK, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=BURGUNDY, lw=1.0))

    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlabel(r"Tensor rank $q$ ($5\times 5\times 5$ format)", fontsize=9)
    ax1.set_ylabel(r"Flattening rank (max $500$)", fontsize=9)
    ax1.set_title(r"Koszul Triple-Syzygy Law ($n=5$, $500\times 625$)", fontsize=9.8)
    ax1.set_ylim(0, 720)
    ax1.grid(True, linestyle=":", lw=0.6, color="#cbd5e1")
    ax1.legend(fontsize=7.1, loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cbd5e1")

    # Right: Certified interval [28, 49] and barrier thresholds for Cauchy-7 in 7x16x16
    labels = [
        "Commutator defect\n(15 full-rank pairs)",
        r"Central Koszul $K_3$" + "\n(exact rank 559/560)",
        r"Long tangency $\Phi_3$" + "\n(closed at rank 32)",
        r"Secant $\sigma_{48}$ target" + "\n(dim 1776, codim 16)",
        r"Secant $\sigma_{49}$ ceiling" + "\n" + r"(fills $\mathbb{C}^{1792}$)",
    ]
    vals = [24, 28, 32, 48, 49]
    bar_colors = [STEEL, STEEL, GRAY_MID, BURGUNDY, INK]
    y_pos = np.arange(len(labels))

    ax2.barh(y_pos, vals, height=0.52, color=bar_colors, edgecolor=INK, lw=0.6, alpha=0.88)
    ax2.axvspan(28, 49, color=AMBER, alpha=0.10, zorder=0)
    ax2.text(38.5, 0.35, "Certified open interval\n$[28, 49]$", ha="center", va="center",
             fontsize=7.8, color=AMBER, fontweight="bold")

    for y, v in zip(y_pos, vals):
        ax2.text(v + 0.8, y, str(v), va="center", ha="left", fontsize=8.4, fontweight="bold", color=INK)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 56)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlabel(r"Complex border rank threshold ($7\times 16\times 16$)", fontsize=9)
    ax2.set_title(r"Finite Milestone $\mathrm{Cauchy\text{-}7}_{16}$ (Node F-49)", fontsize=9.8)
    ax2.grid(True, axis="x", linestyle=":", lw=0.6, color="#cbd5e1")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ac06_cauchy7_and_syzygy.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_ac06_cauchy7_and_syzygy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig3_ac10_fourier_and_rigidity() -> None:
    """Left: Non-abelian group-circulant AC-10 exponent barriers. Right: Exact R^Q(1) at n=4, 5."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))

    # Left: Proved AC-10 exponent upper bounds delta <= theta_H
    groups = [
        r"Abelian subgrp." + "\n" + r"(bdd exp, $N^{o(1)}$)",
        "Class functions\n" + r"on $H^k$",
        r"$D_4^k$ and $Q_8^k$" + "\n" + r"($\theta = 1/6$)",
        r"$S_3^k$" + "\n" + r"($\theta_{S_3}\approx 0.258$)",
    ]
    thetas = [0.0, 0.0, 1.0 / 6.0, 0.257902]
    x_pos = np.arange(len(groups))

    bars = ax1.bar(x_pos, thetas, width=0.52, color=[GRAY_MID, GRAY_MID, STEEL, STEEL],
                   edgecolor=INK, lw=0.7, alpha=0.88)
    for x, val in zip(x_pos, thetas):
        lbl = "0 (ruled out)" if val == 0 else f"{val:.3f}"
        ax1.text(x, val + 0.012, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold",
                 color=BURGUNDY if val == 0 else INK)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(groups, fontsize=7.6)
    ax1.set_ylim(0, 0.34)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_ylabel(r"Max unruled AC-10 exponent $\delta$", fontsize=9)
    ax1.set_title(r"AC-10 Group-Circulant Fourier Barriers ($G = H^k$)", fontsize=9.8)
    ax1.grid(True, axis="y", linestyle=":", lw=0.6, color="#cbd5e1")

    # Right: Exact rational rank-1 rigidity R^Q_A(1) at n=4 (max 9) and n=5 (max 16)
    families = [
        "Circulant_sq",
        "Cauchy_arith",
        "Circulant_inv",
        "Vandermonde",
        "ExpQuad",
        "DistinctPrimes",
    ]
    r1_n4 = [6, 7, 8, 8, 8, 9]
    r1_n5 = [12, 14, 14, 15, 13, 16]
    idx = np.arange(len(families))
    w = 0.36

    ax2.bar(idx - w / 2, r1_n4, width=w, color=GRAY_MID, edgecolor=INK, lw=0.6, label=r"$n=4$ (max $(n-1)^2=9$)")
    ax2.bar(idx + w / 2, r1_n5, width=w, color=STEEL, edgecolor=INK, lw=0.6, label=r"$n=5$ (max $(n-1)^2=16$)")
    ax2.axhline(16, color=BURGUNDY, linestyle=":", lw=1.1, label="Optimal $n=5$ forest ceiling (16)")

    ax2.set_xticks(idx)
    ax2.set_xticklabels(families, rotation=24, ha="right", fontsize=7.6)
    ax2.set_ylim(0, 19.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_ylabel(r"Exact rational rigidity $R_A^{\mathbb{Q}}(1)$", fontsize=9)
    ax2.set_title(r"Exact Rank-$1$ Rational Rigidity ($n=4,5$)", fontsize=9.8)
    ax2.grid(True, axis="y", linestyle=":", lw=0.6, color="#cbd5e1")
    ax2.legend(fontsize=7.2, loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cbd5e1")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_ac10_fourier_and_rigidity.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_ac10_fourier_and_rigidity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_ac06_landscape_and_3d_secant()
    make_fig2_syzygy_and_cauchy7_interval()
    make_fig3_ac10_fourier_and_rigidity()
    print("Generated all 3 journal-style report figures in", FIG_DIR)
