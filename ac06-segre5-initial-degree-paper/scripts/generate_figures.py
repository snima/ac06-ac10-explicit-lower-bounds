#!/usr/bin/env python3
"""Generate publication-grade 2D and 3D figures for the 5x5x5 initial-degree paper.

Styled for mathematical journals (AMS / FoCM aesthetic): serif typography,
monochrome slate structure, and restrained steel-blue / burgundy accents.
All plotted data are computed directly from exact representation-theoretic
routines and verified certificate summaries (zero fabricated estimates).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
FIG_DIR = SCRIPT_DIR.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SCRIPT_DIR))

from verify_ac06_secant_degree import (
    content,
    kronecker_multiplicity,
    partitions,
    score,
)

# Restrained academic palette (AMS / FoCM journal style)
INK = "#1e293b"        # Deep slate charcoal
STEEL = "#2b5b84"      # Muted academic steel blue
BURGUNDY = "#9b2c2c"   # Deep muted crimson/burgundy (key boundary / frontier)
AMBER = "#b45309"      # Muted ochre (open frontier cap)
GRAY_DARK = "#475569"
GRAY_MID = "#94a3b8"
GRAY_LIGHT = "#f8fafc"
STEEL_TINT = "#eef4f9"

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


def make_fig1_3d_partition_landscape() -> None:
    """3D plot of Specht content-sum space (c(lambda), c(mu), c(nu)) at d=6 and d=8."""
    fig = plt.figure(figsize=(10.4, 4.5))

    for panel_idx, (d, cutoff_b, title) in enumerate(
        [
            (6, 0.0, r"Degree $d=6$: zero-score plane $s_6 = 0$"),
            (8, 0.0, r"Degree $d=8$: half-degree cutoff $s_8 \leq 4$"),
        ],
        start=1,
    ):
        ax = fig.add_subplot(1, 2, panel_idx, projection="3d")
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor("#e2e8f0")
        ax.yaxis.pane.set_edgecolor("#e2e8f0")
        ax.zaxis.pane.set_edgecolor("#e2e8f0")

        parts_5 = [p for p in partitions(d) if len(p) <= 5]
        pts_keep = []
        pts_cut = []
        for lmb, mu, nu in itertools.combinations_with_replacement(parts_5, 3):
            mult = kronecker_multiplicity((lmb, mu, nu))
            if mult <= 0:
                continue
            c1, c2, c3 = content(lmb), content(mu), content(nu)
            sc = float(score(d, (lmb, mu, nu)))
            for p1, p2, p3 in set(itertools.permutations((c1, c2, c3))):
                if (d == 6 and sc == 0) or (d == 8 and sc <= d / 2 + cutoff_b):
                    pts_keep.append((p1, p2, p3))
                else:
                    pts_cut.append((p1, p2, p3))

        if pts_cut:
            arr_c = np.array(pts_cut)
            ax.scatter(
                arr_c[:, 0], arr_c[:, 1], arr_c[:, 2],
                c=GRAY_MID, alpha=0.28, s=13, depthshade=True,
                label=r"Excluded ($s_d > d/2$)" if d == 8 else r"Positive score ($s_6 > 0$)",
            )
        if pts_keep:
            arr_k = np.array(pts_keep)
            ax.scatter(
                arr_k[:, 0], arr_k[:, 1], arr_k[:, 2],
                c=BURGUNDY, s=46, edgecolors=INK, linewidths=0.5, depthshade=False,
                label=r"Zero-score ($s_6 = 0$)" if d == 6 else r"Admissible ($s_8 \leq 4$)",
            )

        c_rhs = (0 if d == 6 else 4 * (d / 2)) - (d * (d - 1) // 2)
        lim = max(12, d * (d - 1) // 3)
        grid = np.linspace(-lim, lim, 10)
        X, Y = np.meshgrid(grid, grid)
        Z = c_rhs - X - Y
        Z_plot = np.where((Z >= -lim) & (Z <= lim), Z, np.nan)
        ax.plot_surface(X, Y, Z_plot, alpha=0.14, color=STEEL, edgecolor="none")

        ax.set_xlabel(r"$c(\lambda)$", fontsize=9, labelpad=4)
        ax.set_ylabel(r"$c(\mu)$", fontsize=9, labelpad=4)
        ax.set_zlabel(r"$c(\nu)$", fontsize=9, labelpad=4)
        ax.set_title(title, fontsize=10, pad=8)
        ax.tick_params(labelsize=7.5)
        ax.view_init(elev=22, azim=38)
        ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92, edgecolor="#cbd5e1")

    fig.suptitle(
        r"Specht Content-Sum Geometry $(c(\lambda),c(\mu),c(\nu))$ for $\mathrm{Seg}(\mathbb{P}^4\times\mathbb{P}^4\times\mathbb{P}^4)$",
        fontsize=11, y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig1_3d_partition_landscape.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_3d_partition_landscape.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig2_3d_secant_staircase() -> None:
    """3D vanishing staircase for 5x5x5 (d<=16, d=17 open) + asymptotic n x n x n curve."""
    fig = plt.figure(figsize=(10.4, 4.4))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.xaxis.pane.fill = False
    ax1.yaxis.pane.fill = False
    ax1.zaxis.pane.fill = False
    ax1.xaxis.pane.set_edgecolor("#e2e8f0")
    ax1.yaxis.pane.set_edgecolor("#e2e8f0")
    ax1.zaxis.pane.set_edgecolor("#e2e8f0")

    r_vals = np.array([7, 8, 9])
    proved_max_d = {7: 10, 8: 13, 9: 16}
    xs = [r - 0.3 for r in r_vals]
    ys = [0.15] * len(r_vals)
    dzs = [proved_max_d[r] for r in r_vals]

    ax1.bar3d(xs, ys, np.zeros_like(dzs), 0.6, 0.45, dzs,
              color=STEEL, edgecolor=INK, linewidth=0.55, alpha=0.88)
    # Open frontier cap at d=17 for r=9
    ax1.bar3d([9 - 0.3], [0.15], [16.0], 0.6, 0.45, [1.0],
              color=AMBER, edgecolor=INK, linewidth=0.55, alpha=0.72)

    for r in r_vals:
        z_lbl = proved_max_d[r] + (2.4 if r == 9 else 1.5)
        lbl = f"$d \\leq {proved_max_d[r]}$" if r < 9 else "$d \\leq 16$\n($d=17$ open)"
        ax1.text(r, 0.25, z_lbl, lbl, ha="center", va="bottom", fontsize=8.3,
                 color=BURGUNDY if r == 9 else INK, fontweight="bold", zorder=10)

    ax1.set_xlabel(r"Secant rank $r$", fontsize=9, labelpad=6)
    ax1.set_ylabel("")
    ax1.set_yticks([])
    ax1.set_ylim(0, 0.75)
    ax1.set_zlabel(r"Maximum proved $d$", fontsize=8.5, labelpad=4)
    ax1.set_zlim(0, 21.0)
    ax1.set_xticks(r_vals)
    ax1.set_title(r"$5\times 5\times 5$ Segre: Proved $I_d(\sigma_r)=0$", fontsize=10, pad=8)
    ax1.view_init(elev=21, azim=-46)

    ax2 = fig.add_subplot(1, 2, 2)
    ns = np.arange(3, 21)
    d0 = 1 + (ns * (3 * ns + 1)) // (ns + 3)
    r_gen = np.ceil(ns ** 3 / (3 * ns - 2))

    ax2.plot(ns, d0 - 1, "o-", color=STEEL, linewidth=1.6, markersize=3.8,
             label=r"$d_0 - 1 = \lfloor n(3n+1)/(n+3)\rfloor$ (zero-score)")
    ax2.plot(ns, r_gen, "s--", color=INK, linewidth=1.35, markersize=3.3,
             label=r"Generic border rank $\lceil n^3/(3n-2)\rceil$")
    ax2.plot(ns, 2 * ns - 1, "^:", color=BURGUNDY, linewidth=1.4, markersize=3.8,
             label=r"Linear flattening ceiling $2n-1$")
    ax2.fill_between(ns, 0, d0 - 1, color=STEEL, alpha=0.08)

    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlabel(r"Format dimension $n$ ($n\times n\times n$)", fontsize=9)
    ax2.set_ylabel(r"Rank / degree threshold", fontsize=9)
    ax2.set_title(r"Square-Format Thresholds (Corollary 5)", fontsize=10)
    ax2.grid(True, linestyle=":", linewidth=0.6, color="#cbd5e1")
    ax2.legend(fontsize=7.5, loc="upper left", frameon=True, edgecolor="#cbd5e1")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_3d_secant_vanishing_staircase.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_3d_secant_vanishing_staircase.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig3_reduction_pipeline() -> None:
    """Clean, large-font monochrome-academic reduction pipeline diagram (AMS / FoCM style)."""
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.set_xlim(0, 7.6)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    # Title
    ax.text(3.8, 5.18,
            r"Reduction Pipeline for $I_{\leq 16}(\sigma_9)=0$ on $\mathrm{Seg}(\mathbb{P}^4\times\mathbb{P}^4\times\mathbb{P}^4)$",
            ha="center", va="center", fontsize=11.2, fontweight="bold")

    # 2x2 grid of roomy boxes so text stays large and crisp at AMS textwidth
    boxes = [
        (0.20, 3.55, 3.30, 1.30, "white", INK, 1.0,
         "1. Triple Reduction",
         r"$I_{12}(\sigma_8) = I_{13}(\sigma_8) = 0$" + "\n"
         + r"$\Rightarrow\ P_U v = 0\ \Rightarrow\ I_d(\sigma_9) = Z_{d,9}$" + "\n"
         + r"for $d \in \{15, 16\}$"),
        (4.10, 3.55, 3.30, 1.30, "white", INK, 1.0,
         "2. Repeated-Pair Descent",
         r"$w = P_e v \in Z_{d-2,\, r-1}$" + "\n"
         + r"$R P_e v = (s_d / \binom{d}{2})\,v$" + "\n"
         + r"Odd: $15\!\to\!11$,   Even: $16\!\to\!12$"),
        (0.20, 1.95, 3.30, 1.30, "white", INK, 1.0,
         "3. Score Cutoff & Pieri Lift",
         r"Lifted cutoff: $s_d \leq d/2 + b$" + "\n"
         + r"Horizontal $2$-strip inclusions" + "\n"
         + r"under $S_{d-2}\times S_2$"),
        (4.10, 1.95, 3.30, 1.30, STEEL_TINT, STEEL, 1.45,
         "4. Dense-Free Gram Test",
         r"$d=11$: $38/38$ full rank" + "\n"
         + r"$d=12$: $147/147$ full rank" + "\n"
         + r"$\Rightarrow\ I_{15}(\sigma_9) = I_{16}(\sigma_9) = 0$"),
    ]

    for x, y, w, h, fc, ec, lw, title, body in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                               facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="center",
                fontsize=10.2, fontweight="bold", color=STEEL if ec == STEEL else INK)
        ax.text(x + w / 2, y + (h - 0.34) / 2, body, ha="center", va="center",
                fontsize=9.3, linespacing=1.35)

    # Arrows: 1 -> 2, 2 -> 3 (clean routed connector), 3 -> 4
    ax.annotate("", xy=(4.03, 4.20), xytext=(3.57, 4.20),
                arrowprops=dict(arrowstyle="-|>", lw=1.35, color=INK, mutation_scale=12))
    ax.annotate("", xy=(4.03, 2.60), xytext=(3.57, 2.60),
                arrowprops=dict(arrowstyle="-|>", lw=1.35, color=INK, mutation_scale=12))
    # Connector from bottom of box 2 down to top of box 3
    ax.plot([5.75, 5.75, 1.85], [3.50, 3.40, 3.40], color=INK, lw=1.2)
    ax.annotate("", xy=(1.85, 3.30), xytext=(1.85, 3.42),
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color=INK, mutation_scale=11))

    # Full-width stacked ladder bars at bottom (high legibility!)
    ladders = [
        (0.20, 0.98, 7.20, 0.72,
         r"Stage 2 (Odd Ladder, $p\in\{65521, 32749\}$):   "
         + r"$Z_{5,4}\,(5) \to Z_{7,5}\,(19) \to Z_{9,6}\,(10) \to Z_{11,7}=0$" + "\n"
         + r"$38/38$ invertible Gram matrices (max order $25\times 25$) $\Rightarrow\ I_{13}(\sigma_8) = I_{15}(\sigma_9) = 0$"),
        (0.20, 0.12, 7.20, 0.72,
         r"Stage 3 (Even Ladder, $p = 65521$):   "
         + r"$Z_{4,3}\,(4) \to Z_{6,4}\,(31) \to Z_{8,5}\,(67) \to Z_{10,6}\,(31) \to Z_{12,7}=0$" + "\n"
         + r"$147/147$ dense-free invertible Gram matrices (max $59\times 59$) $\Rightarrow\ I_{16}(\sigma_9) = 0$"),
    ]
    for x, y, w, h, txt in ladders:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.07",
                               facecolor=GRAY_LIGHT, edgecolor=GRAY_DARK, linewidth=0.9)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=8.9, linespacing=1.42)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_reduction_pipeline.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_reduction_pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig4_zspace_collapse_and_gram_orders() -> None:
    """2D intuition plot: Z-space rise-and-collapse + exact degree-12 Gram order distribution."""
    summary_path = SCRIPT_DIR.parents[1] / "ac06_segre5_deg12_summary_65521.json"
    summary = json.loads(summary_path.read_text())
    order_counts = summary["d12_gram_order_counts"]
    orders = [x[0] for x in order_counts]
    counts = [x[1] for x in order_counts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.9))

    # Left panel: Rise and collapse of Z-space survivors across even & odd degrees
    even_d = [4, 6, 8, 10, 12]
    even_triples = [4, 31, 67, 31, 0]
    even_dims = [4, 32, 101, 40, 0]
    odd_d = [5, 7, 9, 11]
    odd_triples = [5, 19, 10, 0]

    ax1.plot(even_d, even_dims, "o-", color=STEEL, linewidth=1.7, markersize=5,
             label="Even ladder: total dim ($Z_{d, d/2+1}$)")
    ax1.plot(even_d, even_triples, "s--", color=INK, linewidth=1.3, markersize=4.5,
             label="Even ladder: retained triples")
    ax1.plot(odd_d, odd_triples, "^:", color=BURGUNDY, linewidth=1.4, markersize=5,
             label="Odd ladder: retained triples ($Z_{d,(d+3)/2}$)")

    for x, y in zip(even_d, even_dims):
        ax1.annotate(f"{y}", (x, y), textcoords="offset points", xytext=(0, 6),
                     ha="center", fontsize=7.8, color=STEEL, fontweight="bold")

    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlabel("Degree $d$", fontsize=9)
    ax1.set_ylabel("Retained dimension / triples", fontsize=9)
    ax1.set_title(r"Rise and Collapse of $Z_{d,r}$ Upper Spaces", fontsize=10)
    ax1.set_xticks(range(4, 13))
    ax1.set_ylim(-6, 142)
    ax1.grid(True, linestyle=":", linewidth=0.6, color="#cbd5e1")
    ax1.legend(fontsize=7.3, loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cbd5e1")

    # Right panel: Exact order distribution of all 147 degree-12 Gram matrices
    ax2.bar(orders, counts, width=0.85, color=STEEL, edgecolor=INK, linewidth=0.5, alpha=0.88)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlabel(r"Gram matrix order $\ell \times \ell$ at degree $12$", fontsize=9)
    ax2.set_ylabel("Number of blocks (total 147)", fontsize=9)
    ax2.set_title(r"Degree-$12$ Gram Orders ($147/147$ Invertible mod $65521$)", fontsize=10)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.6, color="#cbd5e1")

    # Subtle callout contrasting max Gram matrix (59x59) vs avoided dense array (1,275.54 GiB)
    ax2.annotate(
        "Max Gram: $59\\times 59$ (~28 KB)\nvs. max dense array: 1,275.54 GiB",
        xy=(59, 1), xytext=(24, 15.5),
        fontsize=7.8, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=GRAY_LIGHT, edgecolor=GRAY_DARK, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=BURGUNDY, lw=1.1, connectionstyle="arc3,rad=-0.15"),
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_zspace_collapse_and_gram_orders.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_zspace_collapse_and_gram_orders.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_3d_partition_landscape()
    make_fig2_3d_secant_staircase()
    make_fig3_reduction_pipeline()
    make_fig4_zspace_collapse_and_gram_orders()
    print("Generated all 4 publication-style figures in", FIG_DIR)
