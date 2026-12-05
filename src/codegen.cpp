#include "tinynpu/codegen.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace tinynpu {

static Opcode opcode_for(const std::string& op) {
    if (op == "Conv2D")    return Opcode::SYS_CONV;
    if (op == "MatMul")    return Opcode::SYS_MATMUL;
    if (op == "Add")       return Opcode::VEC_ADD;
    if (op == "ReLU")      return Opcode::VEC_RELU;
    if (op == "GELU")      return Opcode::VEC_GELU;
    if (op == "Softmax")   return Opcode::VEC_SOFTMAX;
    if (op == "LayerNorm") return Opcode::VEC_LAYERNORM;
    if (op == "MaxPool2d") return Opcode::VEC_MAXPOOL;
    return Opcode::VEC_COPY;
}

static const Tensor& require_tensor(const Graph& g, const std::string& name, const std::string& ctx) {
    auto it = g.tensors.find(name);
    if (it == g.tensors.end()) {
        throw std::runtime_error("codegen (" + ctx + "): missing tensor '" + name + "'");
    }
    return it->second;
}

Program lower(const Graph& g, const CodegenOptions& opt) {
    Program prog;

    auto tbytes = [&](const std::string& name) -> int64_t {
        auto it = g.tensors.find(name);
        return it == g.tensors.end() ? 0 : (int64_t)it->second.bytes();
    };
    auto telems = [&](const std::string& name) -> int64_t {
        auto it = g.tensors.find(name);
        return it == g.tensors.end() ? 0 : it->second.numel();
    };
    auto is_int8 = [&](const std::string& name) {
        auto it = g.tensors.find(name);
        return it != g.tensors.end() && it->second.dtype == "int8";
    };

    for (const auto& node : g.nodes) {
        std::string key = node.outputs.empty()
            ? ("node" + std::to_string(node.id))
            : node.outputs[0];

        prog.order.push_back(key);
        prog.node_op[key] = node.op;
        prog.node_macs[key] = node.macs;

        const bool is_conv   = (node.op == "Conv2D");
        const bool is_matmul = (node.op == "MatMul");
        const bool tiled_op  = (is_conv || is_matmul) && node.inputs.size() >= 2;

        int64_t tile_axis = 1;
        if (tiled_op) {
            const Tensor& wt = require_tensor(g, node.inputs[1], node.op + " -> " + key);
            if (wt.shape.empty()) {
                throw std::runtime_error("codegen (" + key + "): weight tensor '" + node.inputs[1] + "' has empty shape");
            }
            tile_axis = is_conv ? wt.shape[0] : wt.shape.back();
        }

        int64_t total_bytes = 0;
        for (auto& in : node.inputs)  total_bytes += tbytes(in);
        for (auto& o  : node.outputs) total_bytes += tbytes(o);

        int64_t ntiles = 1;
        if (opt.enable_tiling && tiled_op && total_bytes > opt.sram_bytes && tile_axis > 1) {
            ntiles = std::min<int64_t>(tile_axis,
                         (total_bytes + opt.sram_bytes - 1) / opt.sram_bytes);
        }
        int64_t per_tile = tiled_op ? (tile_axis + ntiles - 1) / ntiles : tile_axis;
        ntiles = tiled_op ? (tile_axis + per_tile - 1) / per_tile : 1;

        bool any_int8 = false;
        for (auto& in : node.inputs) any_int8 = any_int8 || is_int8(in);

        if (!tiled_op) {
            const std::string in_buf = "sram_a";
            const std::string w_buf  = "sram_b";
            const std::string a_buf  = "sram_d";
            const std::string out_buf= "sram_c";

            for (size_t k = 0; k < node.inputs.size(); ++k) {
                Instruction ld;
                ld.op = Opcode::DMA_LOAD;
                ld.node_name = key;
                ld.src_tensor = node.inputs[k];
                ld.out_buf = (k == 0) ? in_buf : (k == 1 ? w_buf : a_buf);
                ld.bytes = tbytes(node.inputs[k]);
                prog.instructions.push_back(ld);
                prog.node_dram_bytes[key] += ld.bytes;
            }

            Instruction ci;
            ci.op = opcode_for(node.op);
            ci.node_name = key;
            ci.in_buf = in_buf;
            ci.w_buf = node.inputs.size() > 1 ? w_buf : "";
            ci.out_buf = out_buf;
            ci.macs = node.macs;
            ci.elems = node.outputs.empty() ? 0 : telems(node.outputs[0]);
            ci.int8 = any_int8;
            for (auto& in : node.inputs) ci.sram_bytes += tbytes(in);
            for (auto& o  : node.outputs) ci.sram_bytes += tbytes(o);
            prog.instructions.push_back(ci);

            if (!node.outputs.empty()) {
                Instruction st;
                st.op = Opcode::DMA_STORE;
                st.node_name = key;
                st.in_buf = out_buf;
                st.out_buf = "dram_" + node.outputs[0];
                st.bytes = tbytes(node.outputs[0]);
                prog.instructions.push_back(st);
                prog.node_dram_bytes[key] += st.bytes;
            }
        } else {
            const std::string in_buf = "sram_act";
            const std::string out_slot = "sram_out";

            Instruction ld_act;
            ld_act.op = Opcode::DMA_LOAD;
            ld_act.node_name = key;
            ld_act.src_tensor = node.inputs[0];
            ld_act.out_buf = in_buf;
            ld_act.bytes = tbytes(node.inputs[0]);
            prog.instructions.push_back(ld_act);
            prog.node_dram_bytes[key] += ld_act.bytes;

            const int64_t wbytes_total = tbytes(node.inputs[1]);
            const int64_t obytes_total = node.outputs.empty() ? 0 : tbytes(node.outputs[0]);
            const int64_t macs_total   = node.macs;
            const int64_t elems_total  = node.outputs.empty() ? 0 : telems(node.outputs[0]);

            for (int64_t t = 0; t < ntiles; ++t) {
                int slot = opt.enable_double_buffering ? (int)(t % 2) : 0;
                std::string w_buf   = "sram_w_"   + std::to_string(slot);
                std::string out_buf = out_slot    + "_" + std::to_string(slot);

                Instruction ldw;
                ldw.op = Opcode::DMA_LOAD;
                ldw.node_name = key;
                ldw.src_tensor = node.inputs[1];
                ldw.out_buf = w_buf;
                ldw.bytes = wbytes_total / ntiles + (t == ntiles - 1 ? wbytes_total % ntiles : 0);
                ldw.tile = (int)t; ldw.ntiles = (int)ntiles;
                prog.instructions.push_back(ldw);
                prog.node_dram_bytes[key] += ldw.bytes;

                Instruction ci;
                ci.op = opcode_for(node.op);
                ci.node_name = key;
                ci.in_buf = in_buf;
                ci.w_buf = w_buf;
                ci.out_buf = out_buf;
                ci.macs = macs_total / ntiles + (t == ntiles - 1 ? macs_total % ntiles : 0);
                ci.elems = elems_total / ntiles + (t == ntiles - 1 ? elems_total % ntiles : 0);
                ci.int8 = any_int8;
                ci.tile = (int)t; ci.ntiles = (int)ntiles;
                ci.sram_bytes = tbytes(node.inputs[0])
                              + wbytes_total / ntiles
                              + (node.outputs.empty() ? 0 : obytes_total / ntiles);
                prog.instructions.push_back(ci);

                if (!node.outputs.empty()) {
                    Instruction st;
                    st.op = Opcode::DMA_STORE;
                    st.node_name = key;
                    st.in_buf = out_buf;
                    st.out_buf = "dram_" + node.outputs[0];
                    st.bytes = obytes_total / ntiles + (t == ntiles - 1 ? obytes_total % ntiles : 0);
                    st.tile = (int)t; st.ntiles = (int)ntiles;
                    prog.instructions.push_back(st);
                    prog.node_dram_bytes[key] += st.bytes;
                }
            }
        }
    }

    return prog;
}

} // namespace tinynpu