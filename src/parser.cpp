#include "tinynpu/parser.hpp"

namespace tinynpu {

Graph parse_model_json(const Json& j) {
    Graph g;
    g.name = j.has("name") ? j.at("name").as_string() : "graph";

    if (j.has("inputs"))
        for (auto& v : j.at("inputs").arr_v) g.inputs.push_back(v.as_string());
    if (j.has("outputs"))
        for (auto& v : j.at("outputs").arr_v) g.outputs.push_back(v.as_string());

    if (j.has("tensors")) {
        for (auto& kv : j.at("tensors").obj_v) {
            const Json& tj = kv.second;
            Tensor t;
            t.name = kv.first;
            if (tj.has("shape"))
                for (auto& d : tj.at("shape").arr_v) t.shape.push_back(d.as_int());
            if (tj.has("dtype")) t.dtype = tj.at("dtype").as_string();
            if (tj.has("data")) {
                t.is_constant = true;
                for (auto& d : tj.at("data").arr_v)
                    t.fp32_data.push_back(static_cast<float>(d.as_double()));
            }
            if (tj.has("scale"))      t.scale = static_cast<float>(tj.at("scale").as_double());
            if (tj.has("zero_point")) t.zero_point = static_cast<int32_t>(tj.at("zero_point").as_int());
            g.tensors[t.name] = std::move(t);
        }
    }

    int nid = 0;
    if (j.has("nodes")) {
        for (auto& nj : j.at("nodes").arr_v) {
            Node n;
            n.id = nid++;
            n.op = nj.at("op").as_string();
            for (auto& s : nj.at("inputs").arr_v)  n.inputs.push_back(s.as_string());
            for (auto& s : nj.at("outputs").arr_v) n.outputs.push_back(s.as_string());
            if (nj.has("attrs")) {
                for (auto& kv : nj.at("attrs").obj_v) {
                    const Json& v = kv.second;
                    if (v.is_array()) {
                        bool all_int = true;
                        for (auto& e : v.arr_v)
                            if (e.as_double() != static_cast<double>(e.as_int())) all_int = false;
                        if (all_int) {
                            std::vector<int64_t> iv;
                            for (auto& e : v.arr_v) iv.push_back(e.as_int());
                            n.iattrs[kv.first] = iv;
                        } else {
                            std::vector<float> fv;
                            for (auto& e : v.arr_v) fv.push_back(static_cast<float>(e.as_double()));
                            n.fattrs[kv.first] = fv;
                        }
                    } else if (v.is_string()) {
                        n.sattrs[kv.first] = v.as_string();
                    } else if (v.is_number()) {
                        n.iattrs[kv.first] = { v.as_int() };
                    }
                }
            }
            g.nodes.push_back(std::move(n));
        }
    }
    return g;
}

Graph load_model(const std::string& path) {
    return parse_model_json(Json::parse_file(path));
}

} // namespace tinynpu