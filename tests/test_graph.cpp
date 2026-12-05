#include "test_common.hpp"
#include "tinynpu/parser.hpp"

using namespace tinynpu;

static const char* kModel = R"({
  "name": "unit",
  "inputs": ["x"],
  "outputs": ["y"],
  "tensors": {
    "x": {"shape": [1,4], "dtype": "fp32"},
    "w": {"shape": [4,3], "dtype": "fp32", "data": [1,0,0, 0,1,0, 0,0,1, 1,1,1]},
    "y": {"shape": [1,3], "dtype": "fp32"}
  },
  "nodes": [
    {"op": "MatMul", "inputs": ["x","w"], "outputs": ["y"]}
  ]
})";

TEST(Graph, ParsesTensorsAndNodes) {
    Graph g = parse_model_json(Json::parse(kModel));
    EXPECT_EQ(g.name, std::string("unit"));
    EXPECT_EQ(g.nodes.size(), (size_t)1);
    EXPECT_EQ(g.tensors.size(), (size_t)3);
    EXPECT_EQ(g.nodes[0].op, std::string("MatMul"));
    EXPECT_EQ(g.tensors.at("w").numel(), (int64_t)12);
    EXPECT_EQ(g.tensors.at("w").bytes(), (size_t)48);
    EXPECT_TRUE(g.tensors.at("w").is_constant);
    EXPECT_FALSE(g.tensors.at("x").is_constant);
}

TEST(Graph, JsonRoundTrip) {
    Json j = Json::object();
    j["a"] = 1;
    j["b"] = "hello";
    Json arr = Json::array();
    arr.push(1.5); arr.push(2.5);
    j["c"] = arr;
    Json parsed = Json::parse(j.dump());
    EXPECT_EQ(parsed.at("a").as_int(), (int64_t)1);
    EXPECT_EQ(parsed.at("b").as_string(), std::string("hello"));
    EXPECT_NEAR(parsed.at("c").at(1).as_double(), 2.5, 1e-9);
}