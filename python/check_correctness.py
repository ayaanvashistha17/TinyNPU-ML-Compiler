#!/usr/bin/env python3
"""Compare the TinyNPU compiler+simulator functional output against PyTorch."""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
BIN = os.path.join(ROOT, "build", "tinynpu")
MODELS = os.path.join(ROOT, "models")
OUT = os.path.join(ROOT, "build")


def run_model(name, extra=()):
    model = os.path.join(MODELS, f"{name}.json")
    report = os.path.join(OUT, f"{name}_report.json")
    cmd = [BIN, "--model", model, "--report", report, *extra]
    print("[check] $ " + " ".join(cmd))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    with open(report) as f:
        return json.load(f)


def compare(name, tol=1e-4):
    ref_path = os.path.join(MODELS, f"{name}_ref.json")
    if not os.path.exists(ref_path):
        print(f"[check] no reference for {name}; skipping")
        return True
    with open(ref_path) as f:
        ref = json.load(f)
    rep = run_model(name, extra=["--no-quant"])
    out_key = list(rep["outputs"].keys())[0]
    got = np.array(rep["outputs"][out_key]["data"], dtype=np.float64)
    exp = np.array(ref["out"]["data"], dtype=np.float64)

    if got.shape != exp.shape:
        print(f"[FAIL] {name}: shape {got.shape} != {exp.shape}")
        return False

    max_err = float(np.max(np.abs(got - exp)))
    cos = float(np.dot(got, exp) / (np.linalg.norm(got) * np.linalg.norm(exp) + 1e-12))
    print(f"[check] {name:18s} max_abs_err={max_err:.3e}  cosine={cos:.8f}")

    ok = max_err < tol or cos > 0.999
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return ok


def compare_quantized(name):
    ref_path = os.path.join(MODELS, f"{name}_ref.json")
    if not os.path.exists(ref_path):
        return True
    with open(ref_path) as f:
        ref = json.load(f)
    rep = run_model(name)
    out_key = list(rep["outputs"].keys())[0]
    got = np.array(rep["outputs"][out_key]["data"], dtype=np.float64)
    exp = np.array(ref["out"]["data"], dtype=np.float64)
    cos = float(np.dot(got, exp) /
                (np.linalg.norm(got) * np.linalg.norm(exp) + 1e-12))
    print(f"[check] {name:18s} (INT8) cosine={cos:.6f}")
    return cos > 0.99


def main():
    if not os.path.exists(BIN):
        print(f"error: {BIN} not found. Build first (see README).")
        return 1
    os.makedirs(OUT, exist_ok=True)

    ok = True
    ok &= compare("tiny_cnn", tol=1e-4)
    ok &= compare("tiny_transformer", tol=1e-4)
    ok &= compare_quantized("tiny_cnn")
    ok &= compare_quantized("tiny_transformer")

    print()
    if ok:
        print("All numerical parity checks passed.")
        return 0
    print("Some checks FAILED.")
    return 1


if __name__ == "__main__":
    sys.exit(main())