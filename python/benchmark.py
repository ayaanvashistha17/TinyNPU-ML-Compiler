#!/usr/bin/env python3
"""Produce the 'before vs after optimization' table for the README."""
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
BIN = os.path.join(ROOT, "build", "tinynpu")
MODELS = os.path.join(ROOT, "models")
OUT = os.path.join(ROOT, "build")

CONFIGS = [
    ("baseline",           ["--no-fusion", "--no-tiling", "--no-quant", "--no-double-buffer"]),
    ("+ fusion",           ["--no-tiling", "--no-quant", "--no-double-buffer"]),
    ("+ tiling",           ["--no-quant", "--no-double-buffer"]),
    ("+ double-buffer",    ["--no-quant"]),
    ("+ INT8 quant (full)", []),
]


def run(model_name, flags):
    model = os.path.join(MODELS, f"{model_name}.json")
    report = os.path.join(OUT, f"{model_name}_bench.json")
    subprocess.run([BIN, "--model", model, "--report", report, *flags],
                   check=True, stdout=subprocess.DEVNULL)
    with open(report) as f:
        return json.load(f)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in ["tiny_cnn", "tiny_transformer"]:
        if not os.path.exists(os.path.join(MODELS, f"{name}.json")):
            print(f"[skip] {name}.json not found; run export_models.py first")
            continue
        print(f"\n### {name}\n")
        print(f"| Configuration | Cycles | DRAM bytes | Energy (uJ) | Speedup | DRAM reduction |")
        print(f"|---|---|---|---|---|---|")
        base = None
        for label, flags in CONFIGS:
            rep = run(name, flags)
            t = rep["totals"]
            if base is None:
                base = t
            speedup = base["cycles"] / max(t["cycles"], 1e-9)
            dram_red = 100.0 * (1.0 - t["dram_bytes"] / max(base["dram_bytes"], 1.0))
            print(f"| {label} | {t['cycles']:.0f} | {t['dram_bytes']:.0f} | "
                  f"{t['energy_pj']/1e6:.2f} | {speedup:.2f}x | {dram_red:.1f}% |")
        print()


if __name__ == "__main__":
    main()