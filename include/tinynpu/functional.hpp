#pragma once
#include "tinynpu/ir.hpp"
#include <map>
#include <vector>

namespace tinynpu {
using ValueMap = std::map<std::string, std::vector<float>>;

ValueMap evaluate(const Graph& g);

std::vector<float> eval_node(const Node& n,
                             const Graph& g,
                             const ValueMap& vals,
                             std::vector<int64_t>& out_shape);
}