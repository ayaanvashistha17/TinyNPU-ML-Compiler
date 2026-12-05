#pragma once
#include "tinynpu/json.hpp"
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace tinynpu {

struct Tensor {
    std::string name;
    std::vector<int64_t> shape;
    std::string dtype = "fp32";
    bool is_constant = false;

    std::vector<float>  fp32_data;
    std::vector<int8_t> int8_data;
    float scale = 1.0f;
    int32_t zero_point = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
    size_t bytes() const {
        size_t elem = (dtype == "int8") ? 1u : 4u;
        return static_cast<size_t>(numel()) * elem;
    }
    std::vector<float> dequant() const {
        if (dtype != "int8") return fp32_data;
        std::vector<float> out(int8_data.size());
        for (size_t i = 0; i < int8_data.size(); ++i)
            out[i] = static_cast<float>(int8_data[i] - zero_point) * scale;
        return out;
    }
};

struct Node {
    int id = 0;
    std::string op;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::map<std::string, std::vector<int64_t>> iattrs;
    std::map<std::string, std::vector<float>>   fattrs;
    std::map<std::string, std::string>          sattrs;

    bool fused_activation = false;
    int64_t macs = 0;
};

struct Graph {
    std::string name;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::map<std::string, Tensor> tensors;
    std::vector<Node> nodes;

    Tensor& tensor(const std::string& n) { return tensors.at(n); }
    const Tensor& tensor(const std::string& n) const { return tensors.at(n); }
};

} // namespace tinynpu