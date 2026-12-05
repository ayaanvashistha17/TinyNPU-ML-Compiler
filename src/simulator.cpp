#include "tinynpu/simulator.hpp"
#include <algorithm>
#include <cmath>

namespace tinynpu {

static double compute_cycles_for(const Instruction& ins, const HwConfig& cfg) {
    if (ins.op == Opcode::SYS_CONV || ins.op == Opcode::SYS_MATMUL) {
        int64_t rate = ins.int8 ? cfg.int8_macs_per_cycle : cfg.fp32_macs_per_cycle;
        return std::ceil((double)ins.macs / (double)rate) + cfg.pipeline_fill_cycles;
    }
    return std::ceil((double)ins.elems / (double)cfg.vector_width);
}

SimResult simulate(const Program& prog, const HwConfig& cfg) {
    SimResult r;

    std::map<std::string, double> ready;       // buffer -> cycle when data available
    std::map<std::string, double> buffer_free; // buffer -> cycle when it may be overwritten
    std::map<std::string, double> node_start;
    std::map<std::string, double> node_end;

    double dma_free  = 0.0;
    double comp_free = 0.0;

    auto touch = [&](const std::string& n, double s, double e) {
        if (!node_start.count(n) || s < node_start[n]) node_start[n] = s;
        if (!node_end.count(n)   || e > node_end[n])   node_end[n]   = e;
    };

    for (const auto& ins : prog.instructions) {
        if (ins.op == Opcode::DMA_LOAD || ins.op == Opcode::DMA_STORE) {
            double dur = cfg.dma_latency_cycles + (double)ins.bytes / cfg.dram_bytes_per_cycle;
            double start = dma_free;

            if (ins.op == Opcode::DMA_STORE) {
                start = std::max(start, ready[ins.in_buf]);
            } else {
                // WAR hazard: cannot overwrite a buffer still in use
                start = std::max(start, buffer_free[ins.out_buf]);
            }
            double end = start + dur;
            dma_free = end;
            ready[ins.out_buf] = end;
            if (ins.op == Opcode::DMA_STORE) buffer_free[ins.in_buf] = end;

            touch(ins.node_name, start, end);

            r.node_dram_bytes[ins.node_name] += ins.bytes;
            r.dram_bytes_total += ins.bytes;
            double e = (double)ins.bytes * cfg.e_dram_byte;
            r.node_energy_pj[ins.node_name] += e;
            r.energy_pj_total += e;
        } else {
            double start = comp_free;
            start = std::max(start, ready[ins.in_buf]);
            if (!ins.w_buf.empty()) start = std::max(start, ready[ins.w_buf]);

            double dur = compute_cycles_for(ins, cfg);
            double end = start + dur;
            comp_free = end;

            ready[ins.out_buf] = end;
            buffer_free[ins.in_buf] = end;
            if (!ins.w_buf.empty()) buffer_free[ins.w_buf] = end;

            touch(ins.node_name, start, end);

            r.total_macs += ins.macs;
            double e = (double)ins.macs * (ins.int8 ? cfg.e_mac_int8 : cfg.e_mac_fp32)
                     + (double)ins.sram_bytes * cfg.e_sram_byte;
            r.node_energy_pj[ins.node_name] += e;
            r.energy_pj_total += e;

            r.node_sram_bytes[ins.node_name] += ins.sram_bytes;
            r.sram_bytes_total += ins.sram_bytes;
        }
    }

    r.dma_cycles = dma_free;
    r.compute_cycles = comp_free;
    r.total_cycles = std::max(dma_free, comp_free);

    for (auto& kv : node_start)
        r.node_cycles[kv.first] = node_end[kv.first] - kv.second;

    return r;
}

} // namespace tinynpu