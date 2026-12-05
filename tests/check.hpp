// Minimal self-registering test harness (no external dependency).
//   TEST(name) { CHECK(cond); CHECK_NEAR(a, b, tol); }
// Run: algo_tests [substring-filter]
#pragma once
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace check {

struct Case {
    const char* name;
    std::function<void()> fn;
};
inline std::vector<Case>& registry() {
    static std::vector<Case> r;
    return r;
}
inline int& failures() {
    static int f = 0;
    return f;
}
inline int& checks() {
    static int c = 0;
    return c;
}
struct Registrar {
    Registrar(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); }
};

inline void fail(const char* file, int line, const std::string& msg) {
    ++failures();
    std::printf("    FAIL %s:%d  %s\n", file, line, msg.c_str());
}

}  // namespace check

#define CHECK_CAT2(a, b) a##b
#define CHECK_CAT(a, b) CHECK_CAT2(a, b)
#define TEST(name)                                                                  \
    static void CHECK_CAT(test_fn_, name)();                                        \
    static check::Registrar CHECK_CAT(test_reg_, name)(#name, CHECK_CAT(test_fn_, name)); \
    static void CHECK_CAT(test_fn_, name)()

#define CHECK(cond)                                                       \
    do {                                                                  \
        ++check::checks();                                                \
        if (!(cond)) check::fail(__FILE__, __LINE__, "CHECK(" #cond ")"); \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                       \
    do {                                                                                            \
        ++check::checks();                                                                          \
        const double va_ = (a), vb_ = (b);                                                          \
        if (!(std::abs(va_ - vb_) <= (tol))) {                                                      \
            char buf_[256];                                                                         \
            std::snprintf(buf_, sizeof buf_, "CHECK_NEAR(" #a ", " #b ")  %.10g vs %.10g (tol %g)", \
                          va_, vb_, static_cast<double>(tol));                                      \
            check::fail(__FILE__, __LINE__, buf_);                                                  \
        }                                                                                           \
    } while (0)
