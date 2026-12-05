#!/usr/bin/env python3
"""Roofline plot of per-node arithmetic intensity vs achieved performance."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "build")

# Peak values matching include/tinynpu/simulator.hpp
PEAK_MACS_INT8 = 256          # MACs / cycle
DRAM_BYTES_PER_CYCLE = 16.0
PEAK_BYTES_PER_CYCLE = 512.0  # SRAM

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=os.path.join(OUT, "tiny_cnn_report.json"))
    ap.add_argument("--out", default=os.path.join(OUT, "roofline.png"))
    args = ap.parse_args()

    with open(args.report) as f:
        rep = json.load(f)

    nodes = rep["nodes"]
    ai, perf, labels = [], [], []
    for n in nodes:
        macs = n["macs"]
        cycles = n["cycles"]
        dram = n["dram_bytes"]
        if macs <= 0 or cycles <= 0 or dram <= 0:
            continue
        ai.append(macs / dram)             # MACs / byte
        perf.append(macs / cycles)         # MACs / cycle
        labels.append(n["name"][:18])

    ai = np.array(ai); perf = np.array(perf)

    # Roofline bounds
    xs = np.logspace(np.log10(max(ai.min() * 0.5, 1e-3)),
                     np.log10(ai.max() * 5 + 1), 200)
    mem_bound = xs * DRAM_BYTES_PER_CYCLE
    roof = np.minimum(mem_bound, PEAK_MACS_INT8)

    plt.figure(figsize=(9, 6))
    plt.loglog(xs, roof, "k--", label="Roofline (16x16 INT8 systolic array)")
    plt.loglog(xs, mem_bound, "b:", alpha=0.6, label="DRAM bandwidth limit")
    plt.scatter(ai, perf, s=70, c="crimson", zorder=5, label="Compiled kernel")

    for x, y, l in zip(ai, perf, labels):
        plt.annotate(l, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)

    plt.xlabel("Arithmetic Intensity (MACs / DRAM byte)")
    plt.ylabel("Performance (MACs / cycle)")
    plt.title(f"Roofline: {rep['model']}")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(args.out, dpi=160)
    print(f"[plot] wrote {args.out}")


if __name__ == "__main__":
    main()