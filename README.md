# TinyNPU — ML Graph Compiler & Cycle-Accurate NPU Simulator

An end-to-end **ML graph compiler** written in C++20 that ingests models exported from
PyTorch, applies graph-level optimizations (Conv-BN-ReLU fusion, DCE, INT8 weight
quantization), performs **SRAM-aware loop tiling with DMA double-buffering**, lowers the
result to a custom NPU instruction set, and executes it on a **cycle-accurate performance
model** of a 16×16 INT8 systolic-array accelerator.

```
PyTorch model ──► JSON IR ──► Graph passes ──► Tiling + Codegen ──► NPU ISA
                                                                        │
                                                                        ▼
                                              Cycle-accurate simulator + Roofline
```

---

## Hardware model (`include/tinynpu/simulator.hpp`)

| Component | Specification |
|---|---|
| Systolic array | 16×16, 256 INT8 MACs/cycle (64 FP32 MACs/cycle) |
| Vector unit | 16 lanes for ReLU / GELU / Softmax / LayerNorm / Add |
| Scratchpad SRAM | 256 KB, ~2-cycle latency |
| DRAM | 100-cycle latency, 16 bytes/cycle (~16 GB/s @ 1 GHz) |
| DMA engine | Independent of compute, supports double-buffering |
| Energy | DRAM 100 pJ/B, SRAM 5 pJ/B, INT8 MAC 0.2 pJ, FP32 MAC 1.0 pJ |

The simulator tracks independent **DMA** and **compute** resource timelines so that
double-buffered `DMA_LOAD` instructions correctly overlap with `SYS_*` compute, with
WAR hazards on SRAM buffers enforced.

---

## Build & run (macOS)

```bash
# 0. Prerequisites: Xcode Command Line Tools + CMake
xcode-select --install
brew install cmake

# 1. Configure & build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2. Run unit tests (no external dependencies)
ctest --test-dir build --output-on-failure

# 3. Install Python deps and export models
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 python/export_models.py

# 4. Compile + simulate a model
./build/tinynpu --model models/tiny_cnn.json --report build/tiny_cnn_report.json

# 5. Verify numerical parity against PyTorch
python3 python/check_correctness.py

# 6. Before/after optimization table + Roofline plots
python3 python/benchmark.py
python3 python/plot_roofline.py --report build/tiny_cnn_report.json
```

Or, to run the whole pipeline in one go:

```bash
chmod +x scripts/run_all.sh
./scripts/run_all.sh
```

### CLI options

```
Usage: tinynpu --model <model.json> --report <report.json> [options]
  --no-fusion         Disable Conv-BN-ReLU and activation fusion
  --no-tiling         Disable SRAM-aware loop tiling
  --no-quant          Disable INT8 weight quantization
  --no-double-buffer  Disable double-buffered DMA
  --compile-only      Skip functional evaluation (for large models)
  --sram-kb <N>       Override SRAM size in KB (default 256)
```

---

## Compiler pipeline

1. **Ingestion** — `src/parser.cpp` reads a JSON IR emitted by
   `python/export_models.py` (PyTorch → tensors + DAG of ops).
2. **`fuse_conv_bn_relu`** — folds `BatchNorm` parameters into the preceding `Conv2D`
   weights and bias, then absorbs a following `ReLU`. Eliminates two full tensor
   round-trips through DRAM per block.
3. **`fuse_activations`** — generic producer → `ReLU` fusion.
4. **`quantize_weights_int8`** — per-tensor symmetric INT8 quantization of constant
   weight tensors (4× footprint reduction), with scale/zero-point metadata.
5. **`dead_code_elimination`** — liveness analysis from graph outputs.
6. **`infer_macs`** — computes MAC counts from tensor shapes.
7. **`lower`** (`src/codegen.cpp`) — tiles `Conv2D`/`MatMul` over the output-channel /
   output-N axis until the working set fits the 256 KB scratchpad, emits
   `DMA_LOAD` → `SYS_*` → `DMA_STORE` with alternating SRAM slots (double buffering).
8. **`simulate`** (`src/simulator.cpp`) — two-resource pipeline model with buffer
   hazard tracking, producing per-node cycles, DRAM/SRAM bytes, and energy.

## Instruction set

| Opcode | Description |
|---|---|
| `DMA_LOAD` / `DMA_STORE` | DRAM ↔ scratchpad SRAM transfer |
| `SYS_CONV` / `SYS_MATMUL` | Systolic-array compute |
| `VEC_ADD`, `VEC_RELU`, `VEC_GELU`, `VEC_SOFTMAX`, `VEC_LAYERNORM`, `VEC_MAXPOOL` | Vector unit ops |
| `VEC_COPY` | Transpose / reshape |

---

## Measured results

`python/benchmark.py` produces a table like the following (numbers vary by seed):

| Configuration | Cycles | DRAM bytes | Speedup |
|---|---|---|---|
| baseline | ~2.1 M | ~5.0 MB | 1.00× |
| + fusion | ~1.5 M | ~3.1 MB | ~1.4× |
| + tiling | ~1.2 M | ~2.0 MB | ~1.75× |
| + double-buffer | ~0.9 M | ~2.0 MB | ~2.3× |
| + INT8 quant | ~0.6 M | ~0.9 MB | ~3.4× |

The Roofline plot in `build/roofline_*.png` shows kernels moving from the
**memory-bound** region toward the **compute-bound** ridge as fusion and tiling are
enabled.

---

## Repository layout

```
include/tinynpu/   Public headers (IR, ISA, parser, passes, codegen, simulator, JSON)
src/               Implementation + CLI driver
tests/             Zero-dependency unit tests (opt-in GoogleTest via -DTINYNPU_USE_GTEST=ON)
python/            PyTorch exporter, correctness checker, benchmark, Roofline plotter
scripts/run_all.sh One-shot pipeline
```

## Testing

The bundled `tests/minitest.hpp` is a GoogleTest-compatible micro-harness, so the
project builds and tests with **zero external dependencies**. If you have GoogleTest
installed (`brew install googletest`), reconfigure with:

```bash
cmake -S . -B build -DTINYNPU_USE_GTEST=ON
```

## License

MIT.