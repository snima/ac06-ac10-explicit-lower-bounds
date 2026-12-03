#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Rational check for I_<=13(sigma_9)=0 ==="
python3 scripts/verify_ac06_secant_degree.py

echo "=== 2. Stage 1 modular certificate (p=65521 with --cross-check, and p=32749) ==="
python3 scripts/verify_ac06_degree14.py --cross-check
python3 scripts/verify_ac06_degree14.py --prime 32749

echo "=== 3. Stage 2 modular certificate for degree 15 (p=65521 and p=32749) ==="
python3 scripts/verify_ac06_degree15.py
python3 scripts/verify_ac06_degree15.py --prime 32749

echo "=== 4. Stage 3 char-0 transfer audit & degree-16 verification ==="
if [[ "${1:-}" == "--full-deg16" ]]; then
  python3 scripts/verify_ac06_degree16.py --prime 65521
  python3 scripts/verify_ac06_degree16.py --prime 32749
else
  python3 scripts/verify_ac06_degree16.py --prime 65521 --audit-only
  python3 scripts/verify_ac06_degree16.py --prime 32749 --audit-only
fi

echo "=== 5. Regenerate figures ==="
python3 scripts/generate_figures.py

echo "=== 6. Compile paper.pdf ==="
latexmk -pdf -interaction=nonstopmode paper.tex

echo "=== ALL CHECKS AND BUILD SUCCEEDED ==="
