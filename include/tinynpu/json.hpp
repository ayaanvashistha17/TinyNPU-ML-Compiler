#pragma once
#include <cctype>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace tinynpu {

class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bool_v = false;
    double num_v = 0.0;
    std::string str_v;
    std::vector<Json> arr_v;
    std::map<std::string, Json> obj_v;

    Json() = default;
    Json(bool v) : type(Type::Bool), bool_v(v) {}
    template <typename T,
              typename = std::enable_if_t<std::is_arithmetic_v<T> && !std::is_same_v<T, bool>>>
    Json(T v) : type(Type::Number), num_v(static_cast<double>(v)) {}
    Json(const char* v) : type(Type::String), str_v(v) {}
    Json(const std::string& v) : type(Type::String), str_v(v) {}

    static Json array()  { Json j; j.type = Type::Array;  return j; }
    static Json object() { Json j; j.type = Type::Object; return j; }

    bool is_null()   const { return type == Type::Null; }
    bool is_bool()   const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array()  const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    bool has(const std::string& k) const {
        return is_object() && obj_v.find(k) != obj_v.end();
    }
    bool has(const char* k) const { return has(std::string(k)); }

    const Json& at(const std::string& k) const {
        auto it = obj_v.find(k);
        if (it == obj_v.end()) throw std::runtime_error("Json: missing key '" + k + "'");
        return it->second;
    }
    const Json& at(const char* k) const { return at(std::string(k)); }
    const Json& at(size_t i) const {
        if (i >= arr_v.size()) throw std::runtime_error("Json: index out of range");
        return arr_v[i];
    }

    Json& operator[](const std::string& k) {
        if (type != Type::Object) { type = Type::Object; obj_v.clear(); }
        return obj_v[k];
    }
    void push(const Json& v) {
        if (type != Type::Array) { type = Type::Array; arr_v.clear(); }
        arr_v.push_back(v);
    }
    size_t size() const { return is_array() ? arr_v.size() : obj_v.size(); }

    double as_double() const { return num_v; }
    int64_t as_int() const { return static_cast<int64_t>(num_v); }
    const std::string& as_string() const { return str_v; }
    bool as_bool() const { return bool_v; }

    std::string dump(int indent = 0) const {
        std::ostringstream os;
        dump_impl(os, indent, 0);
        return os.str();
    }

    static Json parse(const std::string& text) {
        size_t pos = 0;
        Json j = parse_value(text, pos);
        return j;
    }
    static Json parse_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        std::ostringstream ss; ss << f.rdbuf();
        return parse(ss.str());
    }
    void save_file(const std::string& path, int indent = 0) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write " + path);
        f << dump(indent);
    }

private:
    static void skip_ws(const std::string& s, size_t& p) {
        while (p < s.size() && (s[p]==' '||s[p]=='\t'||s[p]=='\n'||s[p]=='\r')) ++p;
    }
    static Json parse_value(const std::string& s, size_t& p) {
        skip_ws(s, p);
        if (p >= s.size()) throw std::runtime_error("Json: unexpected EOF");
        char c = s[p];
        if (c == '{') return parse_object(s, p);
        if (c == '[') return parse_array(s, p);
        if (c == '"') { Json j; j.type = Type::String; j.str_v = parse_string(s, p); return j; }
        if (c == 't') { expect(s, p, "true");  Json j; j.type = Type::Bool; j.bool_v = true;  return j; }
        if (c == 'f') { expect(s, p, "false"); Json j; j.type = Type::Bool; j.bool_v = false; return j; }
        if (c == 'n') { expect(s, p, "null");  return Json(); }
        return parse_number(s, p);
    }
    static void expect(const std::string& s, size_t& p, const char* lit) {
        size_t n = std::string(lit).size();
        if (s.compare(p, n, lit) != 0) throw std::runtime_error("Json: bad literal");
        p += n;
    }
    static Json parse_number(const std::string& s, size_t& p) {
        size_t start = p;
        if (p < s.size() && (s[p] == '-' || s[p] == '+')) ++p;
        while (p < s.size() && (std::isdigit((unsigned char)s[p]) || s[p]=='.' ||
                                s[p]=='e' || s[p]=='E' || s[p]=='-' || s[p]=='+')) ++p;
        Json j; j.type = Type::Number;
        j.num_v = std::stod(s.substr(start, p - start));
        return j;
    }
    static std::string parse_string(const std::string& s, size_t& p) {
        if (s[p] != '"') throw std::runtime_error("Json: expected string");
        ++p;
        std::string out;
        while (p < s.size() && s[p] != '"') {
            char c = s[p++];
            if (c == '\\' && p < s.size()) {
                char e = s[p++];
                switch (e) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case '"': out += '"';  break;
                    case '\\': out += '\\';break;
                    case '/': out += '/';  break;
                    case 'u': p += 4; out += '?'; break;
                    default:  out += e;
                }
            } else out += c;
        }
        if (p < s.size() && s[p] == '"') ++p;
        return out;
    }
    static Json parse_array(const std::string& s, size_t& p) {
        ++p;
        Json j = Json::array();
        skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return j; }
        while (true) {
            j.arr_v.push_back(parse_value(s, p));
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == ']') { ++p; break; }
            throw std::runtime_error("Json: expected , or ]");
        }
        return j;
    }
    static Json parse_object(const std::string& s, size_t& p) {
        ++p;
        Json j = Json::object();
        skip_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return j; }
        while (true) {
            skip_ws(s, p);
            std::string key = parse_string(s, p);
            skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') throw std::runtime_error("Json: expected :");
            ++p;
            j.obj_v[key] = parse_value(s, p);
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == '}') { ++p; break; }
            throw std::runtime_error("Json: expected , or }");
        }
        return j;
    }
    static void write_escaped(std::ostringstream& os, const std::string& s) {
        os << '"';
        for (char c : s) {
            switch (c) {
                case '"':  os << "\\\""; break;
                case '\\': os << "\\\\"; break;
                case '\n': os << "\\n";  break;
                case '\t': os << "\\t";  break;
                case '\r': os << "\\r";  break;
                default:   os << c;
            }
        }
        os << '"';
    }
    void dump_impl(std::ostringstream& os, int indent, int level) const {
        std::string pad(indent * (level + 1), ' ');
        std::string padc(indent * level, ' ');
        switch (type) {
            case Type::Null: os << "null"; break;
            case Type::Bool: os << (bool_v ? "true" : "false"); break;
            case Type::Number: {
                std::ostringstream n; n.precision(17); n << num_v; os << n.str(); break;
            }
            case Type::String: write_escaped(os, str_v); break;
            case Type::Array: {
                os << "[";
                for (size_t i = 0; i < arr_v.size(); ++i) {
                    if (i) os << ",";
                    if (indent) os << "\n" << pad;
                    arr_v[i].dump_impl(os, indent, level + 1);
                }
                if (indent && !arr_v.empty()) os << "\n" << padc;
                os << "]";
                break;
            }
            case Type::Object: {
                os << "{";
                bool first = true;
                for (auto& kv : obj_v) {
                    if (!first) os << ",";
                    first = false;
                    if (indent) os << "\n" << pad;
                    write_escaped(os, kv.first);
                    os << (indent ? ": " : ":");
                    kv.second.dump_impl(os, indent, level + 1);
                }
                if (indent && !obj_v.empty()) os << "\n" << padc;
                os << "}";
                break;
            }
        }
    }
};

} // namespace tinynpu