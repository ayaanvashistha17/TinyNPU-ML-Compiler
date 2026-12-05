#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace tinynpu {

enum class Opcode {
    DMA_LOAD, DMA_STORE,
    SYS_CONV, SYS_MATMUL,
    VEC_ADD, VEC_RELU, VEC_GELU, VEC_SOFTMAX, VEC_LAYERNORM, VEC_MAXPOOL, VEC_COPY
};

inline const char* opcode_name(Opcode o) {
    switch (o) {
        case Opcode::DMA_LOAD:     return "DMA_LOAD";
        case Opcode::DMA_STORE:    return "DMA_STORE";
        case Opcode::SYS_CONV:     return "SYS_CONV";
        case Opcode::SYS_MATMUL:   return "SYS_MATMUL";
        case Opcode::VEC_ADD:      return "VEC_ADD";
        case Opcode::VEC_RELU:     return "VEC_RELU";
        case Opcode::VEC_GELU:     return "VEC_GELU";
        case Opcode::VEC_SOFTMAX:  return "VEC_SOFTMAX";
        case Opcode::VEC_LAYERNORM:return "VEC_LAYERNORM";
        case Opcode::VEC_MAXPOOL:  return "VEC_MAXPOOL";
        case Opcode::VEC_COPY:     return "VEC_COPY";
    }
    return "?";
}

struct Instruction {
    Opcode op = Opcode::VEC_COPY;
    std::string node_name;   // IR node this belongs to
    std::string in_buf;
    std::string w_buf;
    std::string out_buf;
    std::string src_tensor;
    int64_t bytes = 0;
    int64_t macs = 0;
    int64_t elems = 0;
    int64_t sram_bytes = 0;
    int tile = 0;
    int ntiles = 1;
    bool int8 = false;
};

struct Program {
    std::vector<Instruction> instructions;
    std::vector<std::string> order;
    std::map<std::string, std::string> node_op;
    std::map<std::string, int64_t>     node_macs;
    std::map<std::string, int64_t>     node_dram_bytes;
};

} // namespace tinynpu