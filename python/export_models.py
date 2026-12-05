#!/usr/bin/env python3
"""
Export small PyTorch reference models into TinyNPU's JSON IR format,
and save PyTorch reference outputs for numerical parity checking.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.abspath(os.path.join(HERE, "..", "models"))


# --------------------------------------------------------------------------
def tensor_entry(shape, data=None, dtype="fp32"):
    d = {"shape": [int(s) for s in shape], "dtype": dtype}
    if data is not None:
        d["data"] = np.asarray(data, dtype=np.float32).ravel().tolist()
    return d


# --------------------------------------------------------------------------
# Tiny CNN: Conv-BN-ReLU x2 -> Conv-BN  (fusion targets)
# --------------------------------------------------------------------------
class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 8, 3, padding=1)
        self.b1 = nn.BatchNorm2d(8)
        self.c2 = nn.Conv2d(8, 16, 3, padding=1)
        self.b2 = nn.BatchNorm2d(16)
        self.c3 = nn.Conv2d(16, 8, 3, padding=1)
        self.b3 = nn.BatchNorm2d(8)

    def forward(self, x):
        x = torch.relu(self.b1(self.c1(x)))
        x = torch.relu(self.b2(self.c2(x)))
        return self.b3(self.c3(x))


def export_tiny_cnn(path_json, path_ref):
    torch.manual_seed(0)
    model = TinyCNN().eval()
    # Randomize BN stats so they are non-trivial
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_(0.0, 0.1)
                m.running_var.uniform_(0.9, 1.2)
                m.weight.normal_(1.0, 0.1)
                m.bias.normal_(0.0, 0.1)

    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        y = model(x)

    T, N = {}, []

    def add_conv_bn(xname, conv, bn, name, relu):
        w = conv.weight.detach().numpy()
        b = conv.bias.detach().numpy()
        g = bn.weight.detach().numpy()
        be = bn.bias.detach().numpy()
        mu = bn.running_mean.detach().numpy()
        va = bn.running_var.detach().numpy()
        T[f"{name}.w"] = tensor_entry(w.shape, w)
        T[f"{name}.b"] = tensor_entry(b.shape, b)
        T[f"{name}.g"] = tensor_entry(g.shape, g)
        T[f"{name}.be"] = tensor_entry(be.shape, be)
        T[f"{name}.mu"] = tensor_entry(mu.shape, mu)
        T[f"{name}.va"] = tensor_entry(va.shape, va)
        cin = w.shape[1]; cout, k = w.shape[0], w.shape[2]
        # shape bookkeeping
        if name == "c1":
            h = wdt = 32
        else:
            h = wdt = prev_h
        oh = (h + 2 * (k // 2) - k) + 1
        ow = (wdt + 2 * (k // 2) - k) + 1
        cshape = [1, cout, oh, ow]
        T[f"{name}.conv_out"] = tensor_entry(cshape)
        T[f"{name}.bn_out"] = tensor_entry(cshape)
        N.append({"op": "Conv2D", "inputs": [xname, f"{name}.w", f"{name}.b"],
                  "outputs": [f"{name}.conv_out"],
                  "attrs": {"stride": [1, 1], "padding": [k // 2, k // 2]}})
        N.append({"op": "BatchNorm",
                  "inputs": [f"{name}.conv_out", f"{name}.g", f"{name}.be",
                             f"{name}.mu", f"{name}.va"],
                  "outputs": [f"{name}.bn_out"], "attrs": {"eps": [1e-5]}})
        if relu:
            T[f"{name}.relu_out"] = tensor_entry(cshape)
            N.append({"op": "ReLU", "inputs": [f"{name}.bn_out"],
                      "outputs": [f"{name}.relu_out"]})
            return f"{name}.relu_out", oh, ow
        return f"{name}.bn_out", oh, ow

    T["input"] = tensor_entry([1, 3, 32, 32], x.numpy())
    prev_h = 32
    cur, h, w = add_conv_bn("input", model.c1, model.b1, "c1", True)
    prev_h = h
    cur, h, w = add_conv_bn(cur, model.c2, model.b2, "c2", True)
    prev_h = h
    cur, h, w = add_conv_bn(cur, model.c3, model.b3, "c3", False)
    doc = {"name": "tiny_cnn", "inputs": ["input"], "outputs": [cur],
           "tensors": T, "nodes": N}
    with open(path_json, "w") as f:
        json.dump(doc, f)

    ref = {"input": {"shape": list(x.shape), "data": x.numpy().ravel().tolist()},
           "out":   {"shape": list(y.shape), "data": y.numpy().ravel().tolist()}}
    with open(path_ref, "w") as f:
        json.dump(ref, f)

    print(f"[export] tiny_cnn  nodes={len(N)}  params="
          f"{sum(v.numel() for v in model.parameters())}  -> {path_json}")


# --------------------------------------------------------------------------
# Tiny Transformer attention block + FFN
# --------------------------------------------------------------------------
class TinyTransformer(nn.Module):
    def __init__(self, d=64, seq=16, ffn=128):
        super().__init__()
        self.d, self.seq = d, seq
        self.Wq = nn.Linear(d, d, bias=True)
        self.Wk = nn.Linear(d, d, bias=True)
        self.Wv = nn.Linear(d, d, bias=True)
        self.W1 = nn.Linear(d, ffn, bias=True)
        self.W2 = nn.Linear(ffn, d, bias=True)
        self.ln = nn.LayerNorm(d, eps=1e-5)

    def forward(self, x):  # x: [1, S, D]
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)
        kt = k.transpose(1, 2)
        scores = torch.matmul(q, kt) / (self.d ** 0.5)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v)
        h = F.gelu(self.W1(ctx), approximate="tanh")
        out = self.W2(h)
        return self.ln(out)


def export_tiny_transformer(path_json, path_ref):
    torch.manual_seed(1)
    model = TinyTransformer().eval()
    x = torch.randn(1, 16, 64)
    with torch.no_grad():
        y = model(x)

    T, N = {}, []
    S, D, F_ = 16, 64, 128

    T["input"] = tensor_entry([1, S, D], x.numpy())

    def linear(xname, lin, name, out_shape):
        w = lin.weight.detach().numpy().astype(np.float32)  # [out, in]
        b = lin.bias.detach().numpy().astype(np.float32)
        T[f"{name}.w"] = tensor_entry(w.T.shape, w.T)   # store as [in, out]
        T[f"{name}.b"] = tensor_entry(b.shape, b)
        mm = f"{name}.mm"
        T[mm] = tensor_entry(out_shape)
        N.append({"op": "MatMul", "inputs": [xname, f"{name}.w"], "outputs": [mm]})
        out = f"{name}.out"
        T[out] = tensor_entry(out_shape)
        N.append({"op": "Add", "inputs": [mm, f"{name}.b"], "outputs": [out]})
        return out

    q = linear("input", model.Wq, "q", [1, S, D])
    k = linear("input", model.Wk, "k", [1, S, D])
    v = linear("input", model.Wv, "v", [1, S, D])

    T["kT"] = tensor_entry([1, D, S])
    N.append({"op": "Transpose", "inputs": [k], "outputs": ["kT"]})

    # Fold the 1/sqrt(d) scaling into q's weight and bias
    scale = 1.0 / (D ** 0.5)
    T["q.w"]["data"] = [val * scale for val in T["q.w"]["data"]]
    T["q.b"]["data"] = [val * scale for val in T["q.b"]["data"]]

    T["scores"] = tensor_entry([1, S, S])
    N.append({"op": "MatMul", "inputs": [q, "kT"], "outputs": ["scores"]})

    T["attn"] = tensor_entry([1, S, S])
    N.append({"op": "Softmax", "inputs": ["scores"], "outputs": ["attn"]})

    T["ctx"] = tensor_entry([1, S, D])
    N.append({"op": "MatMul", "inputs": ["attn", v], "outputs": ["ctx"]})

    h1 = linear("ctx", model.W1, "ffn1", [1, S, F_])
    T["gelu"] = tensor_entry([1, S, F_])
    N.append({"op": "GELU", "inputs": [h1], "outputs": ["gelu"]})
    h2 = linear("gelu", model.W2, "ffn2", [1, S, D])

    T["gamma"] = tensor_entry([D], model.ln.weight.detach().numpy())
    T["beta"] = tensor_entry([D], model.ln.bias.detach().numpy())
    T["out"] = tensor_entry([1, S, D])
    N.append({"op": "LayerNorm", "inputs": [h2, "gamma", "beta"], "outputs": ["out"],
              "attrs": {"eps": [1e-5]}})

    doc = {"name": "tiny_transformer", "inputs": ["input"], "outputs": ["out"],
           "tensors": T, "nodes": N}
    with open(path_json, "w") as f:
        json.dump(doc, f)

    ref = {"input": {"shape": list(x.shape), "data": x.numpy().ravel().tolist()},
           "out":   {"shape": list(y.shape), "data": y.numpy().ravel().tolist()}}
    with open(path_ref, "w") as f:
        json.dump(ref, f)

    print(f"[export] tiny_transformer  nodes={len(N)}  -> {path_json}")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mobilenet", action="store_true",
                    help="Also export torchvision MobileNetV2 (compile/profile only)")
    args = ap.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    export_tiny_cnn(os.path.join(MODELS_DIR, "tiny_cnn.json"),
                    os.path.join(MODELS_DIR, "tiny_cnn_ref.json"))
    export_tiny_transformer(os.path.join(MODELS_DIR, "tiny_transformer.json"),
                            os.path.join(MODELS_DIR, "tiny_transformer_ref.json"))

    if args.mobilenet:
        try:
            from torchvision.models import mobilenet_v2
        except ImportError:
            print("[warn] torchvision not installed; skipping MobileNetV2")
            return
        net = mobilenet_v2(weights=None).eval()
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            net(x)
        # Only export the feature-extractor convs (skip classifier head)
        T, N = {}, []
        T["input"] = tensor_entry([1, 3, 224, 224])
        prev = "input"
        idx = 0
        for m in net.features.modules():
            if isinstance(m, nn.Conv2d):
                w = m.weight.detach().numpy()
                b = m.bias.detach().numpy() if m.bias is not None else np.zeros(w.shape[0], np.float32)
                name = f"conv{idx}"
                T[f"{name}.w"] = tensor_entry(w.shape, w)
                T[f"{name}.b"] = tensor_entry(b.shape, b)
                out = f"{name}.out"
                T[out] = tensor_entry([1, w.shape[0], 1, 1])   # placeholder shape
                N.append({"op": "Conv2D", "inputs": [prev, f"{name}.w", f"{name}.b"],
                          "outputs": [out],
                          "attrs": {"stride": [m.stride[0], m.stride[1]],
                                    "padding": [m.padding[0], m.padding[1]]}})
                prev = out
                idx += 1
        T["out"] = tensor_entry([1, 1, 1, 1])
        N.append({"op": "ReLU", "inputs": [prev], "outputs": ["out"]})
        doc = {"name": "mobilenet_v2", "inputs": ["input"], "outputs": ["out"],
               "tensors": T, "nodes": N}
        with open(os.path.join(MODELS_DIR, "mobilenetv2.json"), "w") as f:
            json.dump(doc, f)
        print(f"[export] mobilenetv2  conv_layers={idx} -> "
              f"{os.path.join(MODELS_DIR, 'mobilenetv2.json')}")


if __name__ == "__main__":
    main()