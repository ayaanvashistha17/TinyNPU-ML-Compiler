#pragma once
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace minitest {

struct TestCase { std::string name; std::function<void()> fn; };

inline std::vector<TestCase>& registry() { static std::vector<TestCase> r; return r; }
inline int& failures() { static int f = 0; return f; }
inline int& checks()   { static int c = 0; return c; }

struct Registrar {
    Registrar(const std::string& n, std::function<void()> f) {
        registry().push_back({n, std::move(f)});
    }
};

inline void report_failure(const char* file, int line, const std::string& msg) {
    std::printf("    FAIL %s:%d  %s\n", file, line, msg.c_str());
    ++failures();
}

inline int run_all() {
    std::printf("Running %zu test cases\n", registry().size());
    for (auto& tc : registry()) {
        int before = failures();
        std::printf("  [ RUN  ] %s\n", tc.name.c_str());
        try {
            tc.fn();
        } catch (const std::exception& e) {
            report_failure("<exception>", 0, std::string("uncaught: ") + e.what());
        }
        if (failures() == before)
            std::printf("  [  OK  ] %s\n", tc.name.c_str());
        else
            std::printf("  [ FAIL ] %s\n", tc.name.c_str());
    }
    std::printf("\n%d failure(s)\n", failures());
    return failures() == 0 ? 0 : 1;
}

} // namespace minitest

#define TEST(suite, name)                                                  \
    static void suite##_##name##_fn();                                     \
    static ::minitest::Registrar suite##_##name##_reg(                     \
        #suite "." #name, suite##_##name##_fn);                            \
    static void suite##_##name##_fn()

#define EXPECT_TRUE(x)                                                     \
    do { ++::minitest::checks();                                           \
         if (!(x)) ::minitest::report_failure(__FILE__, __LINE__,          \
             "EXPECT_TRUE(" #x ")"); } while (0)

#define EXPECT_FALSE(x)                                                    \
    do { ++::minitest::checks();                                           \
         if ((x)) ::minitest::report_failure(__FILE__, __LINE__,           \
             "EXPECT_FALSE(" #x ")"); } while (0)

#define EXPECT_EQ(a, b)                                                    \
    do { ++::minitest::checks(); auto _a = (a); auto _b = (b);             \
         if (!(_a == _b)) ::minitest::report_failure(__FILE__, __LINE__,   \
             "EXPECT_EQ(" #a ", " #b ")"); } while (0)

#define EXPECT_NEAR(a, b, eps)                                             \
    do { ++::minitest::checks();                                           \
         double _a = (double)(a), _b = (double)(b);                        \
         if (std::fabs(_a - _b) > (eps))                                   \
             ::minitest::report_failure(__FILE__, __LINE__,                \
                 "EXPECT_NEAR(" #a ", " #b ")"); } while (0)

#define EXPECT_GT(a, b)                                                    \
    do { ++::minitest::checks(); auto _a = (a); auto _b = (b);             \
         if (!(_a > _b)) ::minitest::report_failure(__FILE__, __LINE__,    \
             "EXPECT_GT(" #a ", " #b ")"); } while (0)