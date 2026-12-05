#include "tinynpu/functional.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

namespace tinynpu {

namespace {

using ShapeMap = std::map<std::string, std::vector<int64_t>>;

std::vector<float> get_val(const Graph& g, const ValueMap& vals, const std::string& name, const std::string& ctx) {
    auto it = vals.find(name);
    if (it != vals.end()) return it->second;
    auto t = g.tensors.find(name);
    if (t == g.tensors.end()) {
        throw std::runtime_error("functional (" + ctx + "): missing tensor '" + name + "'");
    }
    return t->second.dequant();
}

std::vector<int64_t> get_shape(const Graph& g, const ShapeMap& shapes, const std::string& name, const std::string& ctx) {
    auto sit = shapes.find(name);
    if (sit != shapes.end()) return sit->second;
    auto tit = g.tensors.find(name);
    if (tit != g.tensors.end()) return tit->second.shape;
    throw std::runtime_error("functional (" + ctx + "): missing shape for tensor '" + name + "'");
}

void conv2d(const std::vector<float>& x, const std::vector<int64_t>& xs,
            const std::vector<float>& w, const std::vector<int64_t>& ws,
            const std::vector<float>* b,
            int stride, int pad,
            std::vector<float>& y, std::vector<int64_t>& ys) {
    if (xs.size() < 4 || ws.size() < 4) {
        throw std::runtime_error("Conv2D: expected 4D input and weight tensors");
    }
    int64_t N = xs[0], IC = xs[1], H = xs[2], W = xs[3];
    int64_t OC = ws[0], KH = ws[2], KW = ws[3];
    int64_t OH = (H + 2 * pad - KH) / stride + 1;
    int64_t OW = (W + 2 * pad - KW) / stride + 1;
    ys = {N, OC, OH, OW};
    y.assign((size_t)(N * OC * OH * OW), 0.f);
    for (int64_t n = 0; n < N; ++n)
      for (int64_t oc = 0; oc < OC; ++oc)
        for (int64_t oh = 0; oh < OH; ++oh)
          for (int64_t ow = 0; ow < OW; ++ow) {
            float acc = b ? (*b)[oc] : 0.f;
            for (int64_t ic = 0; ic < IC; ++ic)
              for (int64_t kh = 0; kh < KH; ++kh)
                for (int64_t kw = 0; kw < KW; ++kw) {
                  int64_t ih = oh * stride - pad + kh;
                  int64_t iw = ow * stride - pad + kw;
                  if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                  acc += x[(size_t)(((n * IC + ic) * H + ih) * W + iw)] *
                         w[(size_t)(((oc * IC + ic) * KH + kh) * KW + kw)];
                }
            y[(size_t)(((n * OC + oc) * OH + oh) * OW + ow)] = acc;
          }
}

std::vector<float> eval_node_impl(const Node& n,
                                  const Graph& g,
                                  const ValueMap& vals,
                                  const ShapeMap& shapes,
                                  std::vector<int64_t>& out_shape) {
    const std::string ctx = n.op + (n.outputs.empty() ? "" : " -> " + n.outputs[0]);
    auto require_in = [&](size_t i) {
        if (i >= n.inputs.size()) {
            throw std::runtime_error("functional (" + ctx + "): expected input index " + std::to_string(i));
        }
    };
    auto in = [&](size_t i) {
        require_in(i);
        return get_val(g, vals, n.inputs[i], ctx);
    };
    auto shape_of = [&](size_t i) {
        require_in(i);
        return get_shape(g, shapes, n.inputs[i], ctx);
    };

    if (n.op == "Conv2D") {
        auto x = in(0);
        auto w = in(1);
        std::vector<float> b;
        const std::vector<float>* b_ptr = nullptr;
        if (n.inputs.size() >= 3) {
            b = in(2);
            b_ptr = &b;
        }
        int stride = (n.iattrs.count("stride") && !n.iattrs.at("stride").empty())
                   ? (int)n.iattrs.at("stride")[0] : 1;
        int pad    = (n.iattrs.count("padding") && !n.iattrs.at("padding").empty())
                   ? (int)n.iattrs.at("padding")[0] : 0;
        std::vector<float> y;
        conv2d(x, shape_of(0), w, shape_of(1), b_ptr, stride, pad, y, out_shape);
        return y;
    }
    if (n.op == "MatMul") {
        auto a = in(0);
        auto b = in(1);
        auto as = shape_of(0);
        auto bs = shape_of(1);
        if (as.empty() || bs.empty()) {
            throw std::runtime_error("MatMul (" + ctx + "): empty operand shape");
        }
        int64_t K = as.back();
        int64_t N = bs.back();
        int64_t M = 1;
        for (size_t d = 0; d + 1 < as.size(); ++d) M *= as[d];
        out_shape = as;
        out_shape.back() = N;
        std::vector<float> y((size_t)(M * N), 0.f);
        for (int64_t m = 0; m < M; ++m)
          for (int64_t nn = 0; nn < N; ++nn) {
            float acc = 0.f;
            for (int64_t k = 0; k < K; ++k)
              acc += a[(size_t)(m * K + k)] * b[(size_t)(k * N + nn)];
            y[(size_t)(m * N + nn)] = acc;
          }
        return y;
    }
    if (n.op == "Add" || n.op == "Mul") {
        auto a = in(0);
        auto b = in(1);
        auto as = shape_of(0);
        out_shape = as;
        std::vector<float> y(a.size());
        if (a.size() == b.size()) {
            for (size_t i = 0; i < a.size(); ++i)
                y[i] = (n.op == "Add") ? a[i] + b[i] : a[i] * b[i];
        } else if (!as.empty() && b.size() == (size_t)as.back()) {
            int64_t R = as.back();
            for (size_t i = 0; i < a.size(); ++i) {
                float bv = b[i % (size_t)R];
                y[i] = (n.op == "Add") ? a[i] + bv : a[i] * bv;
            }
        } else {
            throw std::runtime_error(n.op + " (" + ctx + "): unsupported broadcast");
        }
        return y;
    }
    if (n.op == "ReLU") {
        auto a = in(0);
        out_shape = shape_of(0);
        for (auto& v : a) v = std::max(0.f, v);
        return a;
    }
    if (n.op == "GELU") {
        auto a = in(0);
        out_shape = shape_of(0);
        for (auto& v : a) {
            float t = std::tanh(0.7978845608f * (v + 0.044715f * v * v * v));
            v = 0.5f * v * (1.f + t);
        }
        return a;
    }
    if (n.op == "BatchNorm") {
        auto a = in(0);
        auto gamma = in(1);
        auto beta  = in(2);
        auto mean  = in(3);
        auto var   = in(4);
        out_shape = shape_of(0);
        float eps = 1e-5f;
        if (n.fattrs.count("eps") && !n.fattrs.at("eps").empty()) eps = n.fattrs.at("eps")[0];
        int64_t C = out_shape[1];
        int64_t HW = 1;
        for (size_t d = 2; d < out_shape.size(); ++d) HW *= out_shape[d];
        for (int64_t c = 0; c < C; ++c) {
            float s = gamma[c] / std::sqrt(var[c] + eps);
            for (int64_t i = 0; i < HW; ++i) {
                size_t idx = (size_t)(c * HW + i);
                a[idx] = a[idx] * s + (beta[c] - mean[c] * s);
            }
        }
        return a;
    }
    if (n.op == "Softmax") {
        auto a = in(0);
        out_shape = shape_of(0);
        int64_t R = out_shape.back();
        int64_t rows = (int64_t)a.size() / R;
        for (int64_t r = 0; r < rows; ++r) {
            float mx = -1e30f;
            for (int64_t i = 0; i < R; ++i) mx = std::max(mx, a[(size_t)(r * R + i)]);
            float sum = 0.f;
            for (int64_t i = 0; i < R; ++i) {
                float e = std::exp(a[(size_t)(r * R + i)] - mx);
                a[(size_t)(r * R + i)] = e;
                sum += e;
            }
            for (int64_t i = 0; i < R; ++i) a[(size_t)(r * R + i)] /= sum;
        }
        return a;
    }
    if (n.op == "LayerNorm") {
        auto a = in(0);
        auto gamma = in(1);
        auto beta  = in(2);
        out_shape = shape_of(0);
        float eps = 1e-5f;
        if (n.fattrs.count("eps") && !n.fattrs.at("eps").empty()) eps = n.fattrs.at("eps")[0];
        int64_t R = out_shape.back();
        int64_t rows = (int64_t)a.size() / R;
        for (int64_t r = 0; r < rows; ++r) {
            float mu = 0.f;
            for (int64_t i = 0; i < R; ++i) mu += a[(size_t)(r * R + i)];
            mu /= (float)R;
            float var = 0.f;
            for (int64_t i = 0; i < R; ++i) {
                float d = a[(size_t)(r * R + i)] - mu;
                var += d * d;
            }
            var /= (float)R;
            float inv = 1.f / std::sqrt(var + eps);
            for (int64_t i = 0; i < R; ++i)
                a[(size_t)(r * R + i)] = (a[(size_t)(r * R + i)] - mu) * inv * gamma[i] + beta[i];
        }
        return a;
    }
    if (n.op == "MaxPool2d") {
        auto a = in(0);
        auto s = shape_of(0);
        int k = (n.iattrs.count("kernel") && !n.iattrs.at("kernel").empty())
              ? (int)n.iattrs.at("kernel")[0] : 2;
        int64_t N = s[0], C = s[1], H = s[2], W = s[3];
        int64_t OH = H / k, OW = W / k;
        out_shape = {N, C, OH, OW};
        std::vector<float> y((size_t)(N * C * OH * OW), -1e30f);
        for (int64_t nn = 0; nn < N; ++nn)
          for (int64_t c = 0; c < C; ++c)
            for (int64_t oh = 0; oh < OH; ++oh)
              for (int64_t ow = 0; ow < OW; ++ow) {
                float mx = -1e30f;
                for (int kh = 0; kh < k; ++kh)
                  for (int kw = 0; kw < k; ++kw)
                    mx = std::max(mx, a[(size_t)((((nn*C+c)*H + oh*k+kh)*W) + ow*k+kw)]);
                y[(size_t)((((nn*C+c)*OH + oh)*OW) + ow)] = mx;
              }
        return y;
    }
    if (n.op == "Transpose") {
        auto a = in(0);
        auto s = shape_of(0);
        if (s.size() < 2) { out_shape = s; return a; }
        int64_t R = s[s.size()-2], C2 = s[s.size()-1];
        int64_t outer = (int64_t)a.size() / (R * C2);
        out_shape = s;
        std::swap(out_shape[out_shape.size()-2], out_shape[out_shape.size()-1]);
        std::vector<float> y(a.size());
        for (int64_t o = 0; o < outer; ++o)
          for (int64_t r = 0; r < R; ++r)
            for (int64_t c = 0; c < C2; ++c)
              y[(size_t)((o*C2 + c)*R + r)] = a[(size_t)((o*R + r)*C2 + c)];
        return y;
    }
    if (n.op == "Reshape") {
        auto a = in(0);
        out_shape = n.iattrs.count("shape") ? n.iattrs.at("shape") : shape_of(0);
        return a;
    }

    out_shape = shape_of(0);
    return in(0);
}

} // anonymous namespace

std::vector<float> eval_node(const Node& n,
                             const Graph& g,
                             const ValueMap& vals,
                             std::vector<int64_t>& out_shape) {
    ShapeMap empty_shapes;
    auto y = eval_node_impl(n, g, vals, empty_shapes, out_shape);
    if (n.fused_activation)
        for (auto& v : y) v = std::max(0.f, v);
    return y;
}

ValueMap evaluate(const Graph& g) {
    ValueMap vals;
    ShapeMap shapes;
    for (auto& kv : g.tensors) {
        shapes[kv.first] = kv.second.shape;
        if (kv.second.is_constant) vals[kv.first] = kv.second.dequant();
    }
    for (auto& n : g.nodes) {
        if (n.op == "Constant") continue;
        std::vector<int64_t> shape;
        auto out = eval_node_impl(n, g, vals, shapes, shape);
        if (n.fused_activation)
            for (auto& v : out) v = std::max(0.f, v);
        for (size_t k = 0; k < n.outputs.size(); ++k) {
            vals[n.outputs[k]] = out;
            shapes[n.outputs[k]] = shape;
        }
    }
    return vals;
}

} // namespace tinynpu