# AC-06 and AC-10: Segre Initial-Degree Bounds, Structural Barriers, and Finite Certificates

**Author:** Nima Sahraneshinsamani

Companion code, manuscripts, and reproducible finite-field / rational certificates addressing Open Problems in Numerical Linear Algebra (**AC-06** and **AC-10**).

> **Epistemic Status:** As of the November 29, 2026 upstream update to `OpenProblemsInNLA`, both **AC-06** and **AC-10** are classified as *Partially resolved* (superlinear explicit border rank $\Omega_\beta(n^\beta)$ for $\beta < 2/\sqrt{3}$ in AC-06 via the matrix-multiplication exponent $9/4$; deterministic Cauchy rigidity $\Omega(n\log\log n\log\log\log n)$ at $r_n = \lfloor n/\log\log n\rfloor$ in AC-10). The core deterministic targets—quadratic border rank $\underline{R}_{\mathbb{C}}(T_n) \ge c n^2$ for AC-06 and rational rigidity $R_{A_n}^{\mathbb{Q}}(r_n) \ge n^{1+\delta}$ for AC-10—remain **open**.

---

## Standalone Deliverables

1. **[`ac06-segre5-initial-degree-paper/`](ac06-segre5-initial-degree-paper/paper.pdf)** (`paper.pdf`, 12 pages)
   *An Initial-Degree Bound of Seventeen for the Ninth Secant Ideal of the $5\times 5\times 5$ Segre*
   - Proves $I_d(\sigma_7)=0$ ($d\le 10$), $I_d(\sigma_8)=0$ ($d\le 13$), and $I_d(\sigma_9)=0$ ($d\le 16$) for $\operatorname{Seg}(\mathbb{P}^4\times\mathbb{P}^4\times\mathbb{P}^4)$, plus Corollary 5 for $n\times n\times n$ square formats.
   - Stage 3 closes degree $16$ via exact dense-free evaluation of all $147$ degree-$12$ Gram matrices (orders $1\dots 59$, avoiding dense arrays up to $1{,}275.54\text{ GiB}$) modulo $65521$ ([`ac06_segre5_deg12_summary_65521.json`](ac06_segre5_deg12_summary_65521.json)).
   - **Reproduce:**
     ```bash
     cd ac06-segre5-initial-degree-paper
     bash reproduce.sh
     ```

2. **[`ac06-ac10-barriers-and-certificates/`](ac06-ac10-barriers-and-certificates/report.pdf)** (`report.pdf`)
   *Why Classical Methods Stall: Structural Barriers and Exact Finite Certificates for Explicit Tensor Border Rank and Matrix Rigidity (AC-06 and AC-10)*
   - **AC-06 Method Barriers ($\le 3n$):** $O(N^{4/3})$ ceiling on Lovitz's $T_{e,m}$; logarithmic-degree truncated border apolarity barrier; full row-rank saturation of tangency flattenings $\Phi_s(T,T)$ ($s=1,2,3$ in growing rectangular formats and all admissible short/long shifts in $7\times 16\times 16$); unconstrained $4n$ square-zero smoothings ($q\le 2m-1$); universal $r\ge 2n$ nilpotent kernel-preserving commuting arcs; and the $V(J:f^\infty)$ commutator-defect lemma.
   - **AC-06 Finite Certificates:** Small-$n$ Kronecker–Koszul bounds ($\underline{R}_{\mathbb{C}}\ge 5,7,9,10$ at $n=3..6$); exact Koszul triple-syzygy law at $n=5$; exact secant dimensions for $7\times 16\times 16$ ($\dim\sigma_{48}=1776$, $\sigma_{49}=\mathbb{C}^{1792}$, $I_{\le 68}(\sigma_{48})=0$) and certified bounds $28\le\underline{R}_{\mathbb{C}}(\mathrm{Cauchy\text{-}7}_{16})\le 49$; plus an explicit $SL_2$-equivariant integer alternative $T_{(6,15,15)}$.
   - **AC-10 Fourier & Rational Rigidity Results:** Non-abelian group-circulant Fourier exponent barriers ($G=H^k$, class functions, bounded-exponent abelian subgroups of index $N^{o(1)}$) and exact rational Gröbner-basis determinations of $R_A^{\mathbb{Q}}(1)$ and $R_A^{\mathbb{Q}}(2)$ at $n=4,5,6$.
   - **Reproduce:**
     ```bash
     cd ac06-ac10-barriers-and-certificates
     bash reproduce_barriers.sh
     ```

---

## AI-Assistance Disclosure

Substantial AI assistance was used in drafting the manuscripts, developing modular/rational verification scripts, and generating figures. Every theorem, modular Gram check, and finite-dimensional certificate was independently verified by deterministic exact integer, modular, rational, or Gröbner-basis computations. No external human peer review or Lean 4 formalization was performed.
