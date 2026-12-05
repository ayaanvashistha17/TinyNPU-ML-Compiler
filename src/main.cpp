#include "tinynpu/codegen.hpp"
#include "tinynpu/functional.hpp"
#include "tinynpu/ir.hpp"
#include "tinynpu/parser.hpp"
#include "tinynpu/passes.hpp"
#include "tinynpu/simulator.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace tinynpu;

static void usage() {
    std::printf(
        "Usage: tinynpu --model <model.json> --report <report.json> [options]\n"
        "  --no-fusion         Disable Conv-BN-ReLU and activation fusion passes\n"
        "  --no-tiling         Disable SRAM-aware loop tiling\n"
        "  --no-quant          Disable INT8 weight quantization\n"
        "  --no-double-buffer  Disable double-buffered DMA\n"
        "  --compile-only      Skip functional evaluation (for large models)\n"
        "  --sram-kb <N>       Override SRAM size in KB (default 256)\n");
}

int main(int argc, char** argv) {
    std::string model_path, report_path;
    bool no_fusion = false, no_tiling = false, no_quant = false;
    bool no_dbuf = false, compile_only = false;
    int64_t sram_kb = 256;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc)              model_path = argv[++i];
        else if (a == "--report" && i + 1 < argc)        report_path = argv[++i];
        else if (a == "--no-fusion")                     no_fusion = true;
        else if (a == "--no-tiling")                     no_tiling = true;
        else if (a == "--no-quant")                      no_quant = true;
        else if (a == "--no-double-buffer")              no_dbuf = true;
        else if (a == "--compile-only")                  compile_only = true;
        else if (a == "--sram-kb" && i + 1 < argc)       sram_kb = std::stoll(argv[++i]);
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); usage(); return 1; }
    }

    if (model_path.empty() || report_path.empty()) { usage(); return 1; }

    try {
        Graph g = load_model(model_path);
        std::printf("[tiny-npu] loaded '%s': %zu nodes, %zu tensors\n",
                    g.name.c_str(), g.nodes.size(), g.tensors.size());

        // ---- compiler passes -------------------------------------------------
        int n_fused = 0, n_relu = 0, n_dce = 0, n_quant = 0;
        if (!no_fusion) {
            n_fused = fuse_conv_bn_relu(g);
            n_relu  = fuse_activations(g);
        }
        if (!no_quant) n_quant = quantize_weights_int8(g);
        n_dce = dead_code_elimination(g);

        std::printf("[tiny-npu] passes: fused_conv_bn=%d fused_act=%d "
                    "quantized_weights=%d dce_removed=%d\n",
                    n_fused, n_relu, n_quant, n_dce);

        infer_macs(g);

        int64_t total_macs = 0;
        for (auto& n : g.nodes) total_macs += n.macs;
        std::printf("[tiny-npu] %zu nodes after optimization, %lld MACs\n",
                    g.nodes.size(), (long long)total_macs);

        // ---- lowering --------------------------------------------------------
        CodegenOptions co;
        co.sram_bytes = sram_kb * 1024;
        co.enable_tiling = !no_tiling;
        co.enable_double_buffering = !no_dbuf;

        Program prog = lower(g, co);
        std::printf("[tiny-npu] emitted %zu instructions\n", prog.instructions.size());

        // ---- simulation ------------------------------------------------------
        HwConfig hw;
        hw.sram_bytes = co.sram_bytes;
        SimResult res = simulate(prog, hw);

        std::printf("\n%-28s %-14s %12s %12s %12s\n",
                    "Node", "Op", "MACs", "Cycles", "DRAM (B)");
        std::printf("%s\n", std::string(82, '-').c_str());
        for (auto& key : prog.order) {
            auto op = prog.node_op.count(key) ? prog.node_op.at(key) : "?";
            std::printf("%-28s %-14s %12lld %12.0f %12lld\n",
                        key.size() > 28 ? key.substr(0, 28).c_str() : key.c_str(),
                        op.c_str(),
                        (long long)prog.node_macs[key],
                        res.node_cycles.count(key) ? res.node_cycles.at(key) : 0.0,
                        (long long)(res.node_dram_bytes.count(key) ? res.node_dram_bytes.at(key) : 0));
        }
        std::printf("%s\n", std::string(82, '-').c_str());
        std::printf("%-43s %12lld %12.0f %12lld\n", "TOTAL",
                    (long long)res.total_macs, res.total_cycles,
                    (long long)res.dram_bytes_total);
        std::printf("\n[summary] cycles=%.0f  (dma=%.0f, compute=%.0f)  DRAM=%lld B  "
                    "SRAM=%lld B  energy=%.3f uJ\n",
                    res.total_cycles, res.dma_cycles, res.compute_cycles,
                    (long long)res.dram_bytes_total,
                    (long long)res.sram_bytes_total,
                    res.energy_pj_total / 1e6);

        // ---- report ----------------------------------------------------------
        Json report = Json::object();
        report["model"] = g.name;
        report["optimizations"] = Json::object();
        report["optimizations"]["fused_conv_bn"]   = n_fused;
        report["optimizations"]["fused_activation"]= n_relu;
        report["optimizations"]["quantized_weights"]=n_quant;
        report["optimizations"]["dce_removed"]     = n_dce;
        report["optimizations"]["tiling"]          = !no_tiling;
        report["optimizations"]["double_buffering"]= !no_dbuf;
        report["optimizations"]["quantization"]    = !no_quant;

        Json totals = Json::object();
        totals["macs"]        = (double)res.total_macs;
        totals["cycles"]      = res.total_cycles;
        totals["dma_cycles"]  = res.dma_cycles;
        totals["compute_cycles"] = res.compute_cycles;
        totals["dram_bytes"]  = (double)res.dram_bytes_total;
        totals["sram_bytes"]  = (double)res.sram_bytes_total;
        totals["energy_pj"]   = res.energy_pj_total;
        report["totals"] = totals;

        Json nodes = Json::array();
        for (auto& key : prog.order) {
            Json n = Json::object();
            n["name"] = key;
            n["op"]   = prog.node_op.count(key) ? prog.node_op.at(key) : "?";
            n["macs"] = (double)prog.node_macs[key];
            n["cycles"] = res.node_cycles.count(key) ? res.node_cycles.at(key) : 0.0;
            n["dram_bytes"] = (double)(res.node_dram_bytes.count(key) ? res.node_dram_bytes.at(key) : 0);
            n["sram_bytes"] = (double)(res.node_sram_bytes.count(key) ? res.node_sram_bytes.at(key) : 0);
            n["energy_pj"]  = res.node_energy_pj.count(key) ? res.node_energy_pj.at(key) : 0.0;
            nodes.push(n);
        }
        report["nodes"] = nodes;

        if (!compile_only) {
            ValueMap vals = evaluate(g);
            Json outs = Json::object();
            for (auto& oname : g.outputs) {
                auto it = vals.find(oname);
                if (it == vals.end()) continue;
                Json o = Json::object();
                auto& t = g.tensors.at(oname);
                Json shp = Json::array();
                for (auto s : t.shape) shp.push((double)s);
                o["shape"] = shp;
                Json data = Json::array();
                for (float v : it->second) data.push((double)v);
                o["data"] = data;
                outs[oname] = o;
            }
            report["outputs"] = outs;
        }

        report.save_file(report_path, 2);
        std::printf("[tiny-npu] report written to %s\n", report_path.c_str());

    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}