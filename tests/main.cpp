#include <chrono>
#include <cstring>

#include "check.hpp"

int main(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : "";
    int ran = 0, failed_tests = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (auto& c : check::registry()) {
        if (*filter && !std::strstr(c.name, filter)) continue;
        const int before = check::failures();
        const auto s = std::chrono::steady_clock::now();
        c.fn();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count();
        const bool ok = check::failures() == before;
        std::printf("%s %-48s %8.1f ms\n", ok ? "  ok  " : " FAIL ", c.name, ms);
        ++ran;
        if (!ok) ++failed_tests;
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\n%d tests, %d checks, %d failed tests (%.2f s)\n", ran, check::checks(), failed_tests, sec);
    return failed_tests ? 1 : 0;
}
