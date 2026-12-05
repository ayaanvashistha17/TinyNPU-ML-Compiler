#include "test_common.hpp"
#include "tinynpu/passes.hpp"
#include "tinynpu/parser.hpp"

using namespace tinynpu;

static const char* kConvBn = R"({
  "name": "convbn",
  "inputs": ["x"],
  "outputs": ["y"],
  "tensors": {
    "x":  {"shape": [1,1,4,4]},
    "w":  {"shape": [1,1,3,3], "data": [1,0,0,0,1,0,0,0,1]},
    "b":  {"shape": [1], "data": [0.5]},
    "g":  {"shape": [1], "data": [2.0]},
    "be": {"shape": [1], "data": [0.0]},
    "mu": {"shape": [1], "data": [1.0]},
    "va": {"shape": [1], "data": [1.0]},
    "c":  {"shape": [1,1,2,2]},
    "y":  {"shape": [1,1,2,2]}
  },
  "nodes": [
    {"op":"Conv2D","inputs":["x","w","b"],"outputs":["c"],"attrs":{"stride":[1,1],"padding":[0,0]}},
    {"op":"BatchNorm","inputs":["c","g","be","mu","va"],"outputs":["y"],"attrs":{"eps":[1e-5]}}
  ]
})";

TEST(Passes, FusesConvBatchNorm) {
    Graph g = parse_model_json(Json::parse(kConvBn));
    int fused = fuse_conv_bn_relu(g);
    EXPECT_EQ(fused, 1);
    EXPECT_EQ(g.nodes.size(), (size_t)1);
    EXPECT_EQ(g.nodes[0].op, std::string("Conv2D"));
    EXPECT_FALSE(g.nodes[0].fused_activation);
    EXPECT_EQ(g.nodes[0].outputs[0], std::string("y"));
    // w * gamma / sqrt(var+eps) with gamma=2, var=1, eps tiny -> ~2x
    EXPECT_NEAR(g.tensors.at("w").fp32_data[0], 2.0f, 1e-3);
}

TEST(Passes, FusesConvBatchNormRelu) {
    Graph g = parse_model_json(Json::parse(R"({
      "name": "convbnrelu",
      "inputs": ["x"],
      "outputs": ["z"],
      "tensors": {
        "x":  {"shape": [1,1,4,4]},
        "w":  {"shape": [1,1,3,3], "data": [1,0,0,0,1,0,0,0,1]},
        "b":  {"shape": [1], "data": [0.5]},
        "g":  {"shape": [1], "data": [2.0]},
        "be": {"shape": [1], "data": [0.0]},
        "mu": {"shape": [1], "data": [1.0]},
        "va": {"shape": [1], "data": [1.0]},
        "c":  {"shape": [1,1,2,2]},
        "y":  {"shape": [1,1,2,2]},
        "z":  {"shape": [1,1,2,2]}
      },
      "nodes": [
        {"op":"Conv2D","inputs":["x","w","b"],"outputs":["c"],"attrs":{"stride":[1,1],"padding":[0,0]}},
        {"op":"BatchNorm","inputs":["c","g","be","mu","va"],"outputs":["y"],"attrs":{"eps":[1e-5]}},
        {"op":"ReLU","inputs":["y"],"outputs":["z"]}
      ]
    })"));
    int fused = fuse_conv_bn_relu(g);
    EXPECT_EQ(fused, 1);
    EXPECT_EQ(g.nodes.size(), (size_t)1);
    EXPECT_EQ(g.nodes[0].op, std::string("Conv2D"));
    EXPECT_TRUE(g.nodes[0].fused_activation);
    EXPECT_EQ(g.nodes[0].outputs[0], std::string("z"));
}

TEST(Passes, QuantizeWeights) {
    Graph g = parse_model_json(Json::parse(R"({
      "name":"q","inputs":["x"],"outputs":["y"],
      "tensors":{
        "x":{"shape":[1,8]},
        "w":{"shape":[8,8],"data":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,
                                    0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,
                                    0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,
                                    0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,
                                    0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,
                                    0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,
                                    0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,
                                    0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8]},
        "y":{"shape":[1,8]}
      },
      "nodes":[{"op":"MatMul","inputs":["x","w"],"outputs":["y"]}]
    })"));
    int q = quantize_weights_int8(g);
    EXPECT_EQ(q, 1);
    EXPECT_EQ(g.tensors.at("w").dtype, std::string("int8"));
    EXPECT_EQ(g.tensors.at("w").bytes(), (size_t)64);
}

TEST(Passes, DeadCodeElimination) {
    Graph g = parse_model_json(Json::parse(R"({
      "name":"dce","inputs":["x"],"outputs":["y"],
      "tensors":{"x":{"shape":[1,4]},"y":{"shape":[1,4]},"z":{"shape":[1,4]}},
      "nodes":[
        {"op":"ReLU","inputs":["x"],"outputs":["y"]},
        {"op":"ReLU","inputs":["x"],"outputs":["z"]}
      ]
    })"));
    int removed = dead_code_elimination(g);
    EXPECT_EQ(removed, 1);
    EXPECT_EQ(g.nodes.size(), (size_t)1);
    EXPECT_EQ(g.nodes[0].outputs[0], std::string("y"));
}