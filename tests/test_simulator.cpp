#include "test_common.hpp"
#include "tinynpu/codegen.hpp"
#include "tinynpu/simulator.hpp"

using namespace tinynpu;

TEST(Simulator, FewerCyclesWithDoubleBuffering) {
    Program p;
    // Two tiles, each: load weights, compute, store
    for (int t = 0; t < 2; ++t) {
        std::string slot = std::to_string(t % 2);
        Instruction lw; lw.op = Opcode::DMA_LOAD; lw.node_name = "n";
        lw.src_tensor = "w"; lw.out_buf = "sram_w_" + slot; lw.bytes = 1024;
        p.instructions.push_back(lw);

        Instruction ci; ci.op = Opcode::SYS_MATMUL; ci.node_name = "n";
        ci.in_buf = "sram_act"; ci.w_buf = "sram_w_" + slot; ci.out_buf = "sram_out_" + slot;
        ci.macs = 4096; ci.sram_bytes = 2048;
        p.instructions.push_back(ci);

        Instruction st; st.op = Opcode::DMA_STORE; st.node_name = "n";
        st.in_buf = "sram_out_" + slot; st.out_buf = "dram_y"; st.bytes = 512;
        p.instructions.push_back(st);
    }
    HwConfig hw;
    SimResult r = simulate(p, hw);
    EXPECT_GT(r.total_cycles, 0.0);
    EXPECT_GT(r.dma_cycles, 0.0);
    EXPECT_GT(r.compute_cycles, 0.0);
    // Pipelined: total should be closer to max(dma, compute) than their sum
    EXPECT_TRUE(r.total_cycles <= r.dma_cycles + r.compute_cycles + 1e-6);
    EXPECT_NEAR(r.total_cycles, std::max(r.dma_cycles, r.compute_cycles), 1e-6);
}

TEST(Simulator, EnergyIsPositive) {
    Program p;
    Instruction ci; ci.op = Opcode::VEC_RELU; ci.node_name = "n";
    ci.in_buf = "a"; ci.out_buf = "b"; ci.elems = 1024; ci.sram_bytes = 4096;
    p.instructions.push_back(ci);
    HwConfig hw;
    SimResult r = simulate(p, hw);
    EXPECT_GT(r.energy_pj_total, 0.0);
    EXPECT_GT(r.total_cycles, 0.0);
}