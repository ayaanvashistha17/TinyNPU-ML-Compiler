#pragma once
#include "tinynpu/ir.hpp"
namespace tinynpu {
int  fuse_conv_bn_relu(Graph& g);
int  fuse_activations(Graph& g);
int  dead_code_elimination(Graph& g);
int  constant_folding(Graph& g);
int  quantize_weights_int8(Graph& g);
void infer_macs(Graph& g);
}