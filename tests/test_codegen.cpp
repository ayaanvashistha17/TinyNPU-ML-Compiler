#include "test_common.hpp"
#include "tinynpu/codegen.hpp"
#include "tinynpu/parser.hpp"

using namespace tinynpu;

static Graph make_matmul_graph(int64_t K, int64_t N) {
    Graph g;
    g.name = "mm";
    g.inputs = {"x"};
    g.outputs = {"y"};
    Tensor x;  x.name = "x";  x.shape = {1, K};
    Tensor w;  w.name = "w";  w.shape = {K, N}; w.is_constant = true;
    w.fp32_data.assign((size_t)(K * N), 0.f);
    Tensor y;  y.name = "y";  y.shape = {1, N};
    g.tensors = {{"x", x}, {"w", w}, {"y", y}};
    Node n; n.id = 0; n.op = "MatMul"; n.inputs = {"x", "w"}; n.outputs = {"y"};
    n.macs = K * N;
    g.nodes = {n};
    return g;
}

TEST(Codegen, SingleTileWhenFitsSram) {
    Graph g = make_matmul_graph(16, 16);
    CodegenOptions co; co.sram_bytes = 256 * 1024;
    Program p = lower(g, co);
    int compute_ops = 0;
    for (auto& i : p.instructions)
        if (i.op == Opcode::SYS_MATMUL) ++compute_ops;
    EXPECT_EQ(compute_ops, 1);
}

TEST(Codegen, TilesWhenExceedingSram) {
    Graph g = make_matmul_graph(64, 64);
    CodegenOptions co; co.sram_bytes = 1024;   // force tiling
    Program p = lower(g, co);
    int compute_ops = 0;
    for (auto& i : p.instructions)
        if (i.op == Opcode::SYS_MATMUL) ++compute_ops;
    EXPECT_GT(compute_ops, 1);
}

TEST(Codegen, EmitsLoadsAndStores) {
    Graph g = make_matmul_graph(8, 8);
    CodegenOptions co;
    Program p = lower(g, co);
    int loads = 0, stores = 0;
    for (auto& i : p.instructions) {
        if (i.op == Opcode::DMA_LOAD)  ++loads;
        if (i.op == Opcode::DMA_STORE) ++stores;
    }
    EXPECT_GT(loads, 0);
    EXPECT_EQ(stores, 1);
}