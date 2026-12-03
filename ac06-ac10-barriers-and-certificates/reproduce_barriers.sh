#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1. Verifying Cauchy-7 (7x16x16) secant dimensions & Koszul bounds ==="
python3 "$ROOT_DIR/ac06_verify_cauchy7_bounds.py"

echo "=== 2. Verifying tangency saturation (s=1,2,3) ==="
python3 "$ROOT_DIR/ac06_tangency_saturation_verify.py"
python3 "$ROOT_DIR/ac06_tangency_s3_verify.py"

echo "=== 3. Verifying Section 7 & 8 smoothability and rank-1 coupling ==="
python3 "$ROOT_DIR/ac06_verify_sec7_and_sec8.py"

echo "=== 4. Verifying KK k=2 ceiling scan on 7x16x16 ==="
python3 "$ROOT_DIR/ac06_cauchy7_normalized_probe.py"

echo "=== 5. Verifying small-n Kronecker-Koszul & 4x4 rational rigidity ==="
python3 "$ROOT_DIR/inspect_4x4_and_n6.py"

echo "=== 6. Regenerating journal-style figures & compiling report.pdf ==="
cd "$HERE_DIR"
python3 scripts/generate_report_figures.py
latexmk -pdf -interaction=nonstopmode report.tex
echo "=== ALL BARRIER & CERTIFICATE CHECKS PASSED ==="
