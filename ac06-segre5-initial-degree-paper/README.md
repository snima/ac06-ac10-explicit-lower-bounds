# An Initial-Degree Bound of Seventeen for the Ninth Secant Ideal of the 5×5×5 Segre

Self-contained manuscript and exact verification suite proving:

$$I_d(\sigma_7) = 0 \ (d \le 10), \qquad I_d(\sigma_8) = 0 \ (d \le 13), \qquad I_d(\sigma_9) = 0 \ (d \le 16)$$

for $X = \operatorname{Seg}(\mathbb{P}^4 \times \mathbb{P}^4 \times \mathbb{P}^4)$ over $\mathbb{C}$.

## Repository Layout

- `paper.tex` / `paper.pdf`: Standalone AMS-LaTeX manuscript (9 pages) with 3D Specht content-sum geometry, vanishing staircase, and reduction pipeline diagrams.
- `scripts/verify_ac06_secant_degree.py`: Exact rational check of $I_{\le 13}(\sigma_9) = 0$ and core character/tableau routines.
- `scripts/verify_ac06_degree14.py`: Stage 1 modular Specht certificate ($I_{10}(\sigma_7) = I_{12}(\sigma_8) = I_{14}(\sigma_9) = 0$) at $p \in \{65521, 32749\}$.
- `scripts/verify_ac06_degree15.py` (+ `scripts/ac06_degree15_contraction.cpp`): Stage 2 modular Specht certificate ($Z_{11,7} = Z_{13,8} = Z_{15,9} = 0 \implies I_{13}(\sigma_8) = I_{15}(\sigma_9) = 0$) at $p \in \{65521, 32749\}$.
- `../ac06_segre5_deg10_zspace.py` & `../ac06_segre5_deg12_gram_only.py`: Stage 3 even-degree $Z$-space lift ($d=4,6,8,10$) and dense-free degree-12 Gram invertibility certificate ($147/147$ full rank at $p = 65521 \implies Z_{12,7}=Z_{14,8}=Z_{16,9}=I_{16}(\sigma_9)=0$).
- `scripts/generate_figures.py`: Generates `figures/*.pdf` and `figures/*.png` directly from the exact representation-theoretic routines.
- `reproduce.sh`: One-command full verification and PDF build.

## Quick Reproduction

```bash
pip install -r requirements.txt
bash reproduce.sh
```
