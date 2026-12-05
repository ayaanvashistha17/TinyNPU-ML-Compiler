#pragma once
#include "tinynpu/isa.hpp"
#include <map>
#include <string>

namespace tinynpu {

struct HwConfig {
    int64_t sram_bytes = 256 * 1024;
    double  dma_latency_cycles  = 100.0;
    double  dram_bytes_per_cycle = 16.0;    // 16 GB/s @ 1 GHz
    int64_t int8_macs_per_cycle = 256;      // 16x16 systolic array
    int64_t fp32_macs_per_cycle = 64;
    int64_t vector_width = 16;
    double  pipeline_fill_cycles = 8.0;

    // energy (picojoules)
    double e_dram_byte = 100.0;
    double e_sram_byte = 5.0;
    double e_mac_int8  = 0.2;
    double e_mac_fp32  = 1.0;
};

struct SimResult {
    double total_cycles = 0.0;
    double dma_cycles = 0.0;
    double compute_cycles = 0.0;

    int64_t total_macs = 0;
    int64_t dram_bytes_total = 0;
    int64_t sram_bytes_total = 0;
    double  energy_pj_total = 0.0;

    std::map<std::string, double>  node_cycles;
    std::map<std::string, int64_t> node_dram_bytes;
    std::map<std::string, int64_t> node_sram_bytes;
    std::map<std::string, double>  node_energy_pj;
};

SimResult simulate(const Program& prog, const HwConfig& cfg);

}