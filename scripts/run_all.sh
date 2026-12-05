#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p build models docs/images

echo "=== 1. Configure & build ==="
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

echo
echo "=== 2. Run unit tests ==="
ctest --test-dir build --output-on-failure

echo
echo "=== 3. Export models ==="
python3 python/export_models.py

echo
echo "=== 4. Numerical parity vs PyTorch ==="
python3 python/check_correctness.py

echo
echo "=== 5. Before / after optimization table ==="
python3 python/benchmark.py

echo
echo "=== 6. Roofline plots (written into docs/images/) ==="
python3 python/plot_roofline.py \
  --report build/tiny_cnn_report.json \
  --out docs/images/roofline_tiny_cnn.png
python3 python/plot_roofline.py \
  --report build/tiny_transformer_report.json \
  --out docs/images/roofline_tiny_transformer.png

echo
echo "All done. Roofline plots in docs/images/ — commit them once so GitHub renders the README."