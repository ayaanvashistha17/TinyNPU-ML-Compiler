#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== 1. Configure & build ==="
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

echo
echo "=== 2. Run unit tests ==="
ctest --test-dir build --output-on-failure

echo
echo "=== 3. Export models (requires: pip install -r requirements.txt) ==="
python3 python/export_models.py

echo
echo "=== 4. Numerical parity vs PyTorch ==="
python3 python/check_correctness.py

echo
echo "=== 5. Before / after optimization table ==="
python3 python/benchmark.py

echo
echo "=== 6. Roofline plots ==="
python3 python/plot_roofline.py --report build/tiny_cnn_report.json \
                                 --out build/roofline_tiny_cnn.png
python3 python/plot_roofline.py --report build/tiny_transformer_report.json \
                                 --out build/roofline_tiny_transformer.png

echo
echo "All done. Reports in build/, plots in build/*.png"