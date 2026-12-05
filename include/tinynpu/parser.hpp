#pragma once
#include "tinynpu/ir.hpp"
namespace tinynpu {
Graph parse_model_json(const Json& j);
Graph load_model(const std::string& path);
}