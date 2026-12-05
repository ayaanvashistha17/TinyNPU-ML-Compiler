#pragma once
#include "tinynpu/ir.hpp"
#include "tinynpu/isa.hpp"

namespace tinynpu {

struct CodegenOptions {
    int64_t sram_bytes = 256 * 1024;
    bool enable_tiling = true;
    bool enable_double_buffering = true;
};

Program lower(const Graph& g, const CodegenOptions& opt);

}