#include "tinynpu/passes.hpp"
#include "tinynpu/functional.hpp"
#include <cmath>
#include <map>
#include <set>
#include <vector>

namespace tinynpu {

static std::map<std::string, std::vector<int>> build_consumers(const Graph& g) {
    std::map<std::string, std::vector<int>> cons;
    for (size_t i = 0; i < g.nodes.size(); ++i)
        for (auto& in : g.nodes[i].inputs) cons[in].push_back((int)i);
    return cons;
}

// ---------------------------------------------------------------------------
// Conv2D -> BatchNorm (-> ReLU) folding
// ---------------------------------------------------------------------------
int fuse_conv_bn_relu(Graph& g) {
    int fused = 0;
    std::vector<bool> removed(g.nodes.size(), false);
    auto cons = build_consumers(g);

    for (size_t i = 0; i < g.nodes.size(); ++i) {
        if (removed[i] || g.nodes[i].op != "Conv2D") continue;
        Node& conv = g.nodes[i];
        if (conv.outputs.size() != 1 || conv.inputs.size() < 3) continue;
        const std::string c_out = conv.outputs[0];
        if (cons[c_out].size() != 1) continue;
        int bn_i = cons[c_out][0];
        if (removed[bn_i]) continue;
        Node& bn = g.nodes[bn_i];
        if (bn.op != "BatchNorm" || bn.inputs.size() < 5) continue;

        auto itW = g.tensors.find(conv.inputs[1]);
        auto itB = g.tensors.find(conv.inputs[2]);
        if (itW == g.tensors.end() || itB == g.tensors.end()) continue;
        Tensor& wt = itW->second;
        Tensor& bt = itB->second;
        if (!wt.is_constant || !bt.is_constant || wt.shape.empty()) continue;

        const Tensor& gamma = g.tensors.at(bn.inputs[1]);
        const Tensor& beta  = g.tensors.at(bn.inputs[2]);
        const Tensor& mean  = g.tensors.at(bn.inputs[3]);
        const Tensor& var   = g.tensors.at(bn.inputs[4]);

        float eps = 1e-5f;
        if (bn.fattrs.count("eps") && !bn.fattrs.at("eps").empty())
            eps = bn.fattrs.at("eps")[0];

        const int64_t OC = wt.shape[0];
        std::vector<float> scale(OC), shift(OC);
        for (int64_t c = 0; c < OC; ++c) {
            float s = gamma.fp32_data[c] / std::sqrt(var.fp32_data[c] + eps);
            scale[c] = s;
            shift[c] = beta.fp32_data[c] - mean.fp32_data[c] * s;
        }

        int64_t per_ch = 1;
        for (size_t d = 1; d < wt.shape.size(); ++d) per_ch *= wt.shape[d];

        std::vector<float> nw(wt.fp32_data.size());
        for (int64_t c = 0; c < OC; ++c)
            for (int64_t k = 0; k < per_ch; ++k)
                nw[c * per_ch + k] = wt.fp32_data[c * per_ch + k] * scale[c];
        wt.fp32_data = nw;

        std::vector<float> nb(OC);
        for (int64_t c = 0; c < OC; ++c)
            nb[c] = bt.fp32_data[c] * scale[c] + shift[c];

        std::string nbname = conv.inputs[2] + "_fused_bn";
        Tensor nbt;
        nbt.name = nbname;
        nbt.shape = {OC};
        nbt.is_constant = true;
        nbt.fp32_data = nb;
        g.tensors[nbname] = nbt;
        conv.inputs[2] = nbname;

        removed[bn_i] = true;

        // Only mark fused_activation=true if we actually absorbed a ReLU
        const std::string bn_out = bn.outputs[0];
        bool absorbed_relu = false;
        if (cons.count(bn_out) && cons[bn_out].size() == 1) {
            int relu_i = cons[bn_out][0];
            if (!removed[relu_i] && g.nodes[relu_i].op == "ReLU") {
                conv.outputs[0] = g.nodes[relu_i].outputs[0];
                removed[relu_i] = true;
                absorbed_relu = true;
            } else {
                conv.outputs[0] = bn_out;
            }
        } else {
            conv.outputs[0] = bn_out;
        }
        conv.fused_activation = absorbed_relu;
        ++fused;
    }

    std::vector<Node> kept;
    for (size_t i = 0; i < g.nodes.size(); ++i)
        if (!removed[i]) kept.push_back(std::move(g.nodes[i]));
    g.nodes = std::move(kept);
    return fused;
}

// ---------------------------------------------------------------------------
// Generic producer -> ReLU fusion
// ---------------------------------------------------------------------------
int fuse_activations(Graph& g) {
    int fused = 0;
    std::vector<bool> removed(g.nodes.size(), false);
    auto cons = build_consumers(g);

    for (size_t i = 0; i < g.nodes.size(); ++i) {
        if (removed[i]) continue;
        Node& p = g.nodes[i];
        if (p.outputs.size() != 1) continue;
        const std::string out = p.outputs[0];
        if (!cons.count(out) || cons[out].size() != 1) continue;
        int r = cons[out][0];
        if (removed[r] || g.nodes[r].op != "ReLU") continue;
        if (g.nodes[r].outputs.size() != 1) continue;
        p.fused_activation = true;
        p.outputs[0] = g.nodes[r].outputs[0];
        removed[r] = true;
        ++fused;
    }

    std::vector<Node> kept;
    for (size_t i = 0; i < g.nodes.size(); ++i)
        if (!removed[i]) kept.push_back(std::move(g.nodes[i]));
    g.nodes = std::move(kept);
    return fused;
}

// ---------------------------------------------------------------------------
// Dead code elimination
// ---------------------------------------------------------------------------
int dead_code_elimination(Graph& g) {
    std::map<std::string, int> producer;
    for (size_t i = 0; i < g.nodes.size(); ++i)
        for (auto& o : g.nodes[i].outputs) producer[o] = (int)i;

    std::set<int> live;
    std::vector<int> stack;
    for (auto& o : g.outputs)
        if (producer.count(o)) stack.push_back(producer[o]);

    while (!stack.empty()) {
        int idx = stack.back(); stack.pop_back();
        if (live.count(idx)) continue;
        live.insert(idx);
        for (auto& in : g.nodes[idx].inputs)
            if (producer.count(in)) stack.push_back(producer[in]);
    }

    int before = (int)g.nodes.size();
    std::vector<Node> kept;
    for (size_t i = 0; i < g.nodes.size(); ++i)
        if (live.count((int)i)) kept.push_back(std::move(g.nodes[i]));
    g.nodes = std::move(kept);
    return before - (int)g.nodes.size();
}

// ---------------------------------------------------------------------------
// Constant folding (Add / Mul with all-constant inputs)
// ---------------------------------------------------------------------------
int constant_folding(Graph& g) {
    int folded = 0;
    for (auto& n : g.nodes) {
        if (n.op != "Add" && n.op != "Mul") continue;
        if (n.inputs.size() != 2 || n.outputs.size() != 1) continue;
        auto a = g.tensors.find(n.inputs[0]);
        auto b = g.tensors.find(n.inputs[1]);
        if (a == g.tensors.end() || b == g.tensors.end()) continue;
        if (!a->second.is_constant || !b->second.is_constant) continue;
        if (a->second.numel() != b->second.numel()) continue;

        Tensor out;
        out.name = n.outputs[0];
        out.shape = a->second.shape;
        out.is_constant = true;
        out.fp32_data.resize(a->second.fp32_data.size());
        for (size_t i = 0; i < out.fp32_data.size(); ++i)
            out.fp32_data[i] = (n.op == "Add")
                ? a->second.fp32_data[i] + b->second.fp32_data[i]
                : a->second.fp32_data[i] * b->second.fp32_data[i];
        g.tensors[out.name] = out;
        n.op = "Constant";
        ++folded;
    }
    return folded;
}

// ---------------------------------------------------------------------------
// Post-training INT8 weight quantization
// ---------------------------------------------------------------------------
int quantize_weights_int8(Graph& g) {
    std::set<std::string> weights;
    for (auto& n : g.nodes)
        for (size_t k = 1; k < n.inputs.size(); ++k) {
            auto it = g.tensors.find(n.inputs[k]);
            if (it != g.tensors.end() && it->second.is_constant && it->second.numel() >= 64)
                weights.insert(n.inputs[k]);
        }

    int quantized = 0;
    for (auto& name : weights) {
        Tensor& t = g.tensors[name];
        if (t.dtype == "int8" || t.fp32_data.empty()) continue;
        float maxabs = 0.f;
        for (float v : t.fp32_data) maxabs = std::max(maxabs, std::fabs(v));
        if (maxabs <= 0.f) continue;
        float scale = maxabs / 127.f;
        t.int8_data.resize(t.fp32_data.size());
        for (size_t i = 0; i < t.fp32_data.size(); ++i) {
            float q = std::round(t.fp32_data[i] / scale);
            q = std::max(-127.f, std::min(127.f, q));
            t.int8_data[i] = static_cast<int8_t>(q);
        }
        t.scale = scale;
        t.zero_point = 0;
        t.dtype = "int8";
        ++quantized;
    }
    return quantized;
}

// ---------------------------------------------------------------------------
// MAC counting
// ---------------------------------------------------------------------------
void infer_macs(Graph& g) {
    for (auto& n : g.nodes) {
        n.macs = 0;
        if (n.op == "MatMul" && n.inputs.size() >= 2) {
            auto a = g.tensors.find(n.inputs[0]);
            auto b = g.tensors.find(n.inputs[1]);
            if (a != g.tensors.end() && b != g.tensors.end() &&
                a->second.shape.size() >= 2 && b->second.shape.size() >= 2) {
                int64_t K = a->second.shape.back();
                int64_t N = b->second.shape.back();
                int64_t M = 1;
                for (size_t d = 0; d + 1 < a->second.shape.size(); ++d)
                    M *= a->second.shape[d];
                n.macs = M * K * N;
            }
        } else if (n.op == "Conv2D" && n.inputs.size() >= 2) {
            auto w = g.tensors.find(n.inputs[1]);
            auto y = g.tensors.find(n.outputs[0]);
            if (w != g.tensors.end() && y != g.tensors.end() &&
                w->second.shape.size() == 4 && y->second.shape.size() == 4) {
                int64_t OC = w->second.shape[0];
                int64_t IC = w->second.shape[1];
                int64_t KH = w->second.shape[2];
                int64_t KW = w->second.shape[3];
                int64_t OH = y->second.shape[2];
                int64_t OW = y->second.shape[3];
                int64_t N  = y->second.shape[0];
                n.macs = N * OC * OH * OW * IC * KH * KW;
            }
        } else if (!n.outputs.empty()) {
            auto y = g.tensors.find(n.outputs[0]);
            if (y != g.tensors.end()) n.macs = y->second.numel();
        }
    }
}

} // namespace tinynpu