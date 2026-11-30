// tests/lib/check.hpp - the five-line harness every test in tests/ shares.
//
// A test is a program with one job: print why it failed and exit non-zero.  It never prints a pass
// message per check (the panel reports the count), never touches the GPU, and finishes in under a
// second.  Anything that needs a model file, a card or a server belongs in livetesting/, not here.
#pragma once

#include <cstdio>
#include <cstring>
#include <string>

namespace strata::test {

inline int checks = 0;
inline int failures = 0;

inline void check(bool got, const char* what) {
    ++checks;
    if (got) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s\n", what);
}

inline void check_eq(long long got, long long want, const char* what) {
    ++checks;
    if (got == want) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s: got %lld, want %lld\n", what, got, want);
}

inline void check_near(double got, double want, double tol, const char* what) {
    ++checks;
    const double d = got > want ? got - want : want - got;
    if (d <= tol) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s: got %.9g, want %.9g +- %.3g\n", what, got, want, tol);
}

inline void check_text(const std::string& got, const std::string& want, const char* what) {
    ++checks;
    if (got == want) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s: got \"%s\", want \"%s\"\n", what, got.c_str(), want.c_str());
}

inline void check_has(const std::string& text, const std::string& part, const char* what) {
    ++checks;
    if (text.find(part) != std::string::npos) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s: \"%s\" does not contain \"%s\"\n", what, text.c_str(), part.c_str());
}

inline void check_lacks(const std::string& text, const std::string& part, const char* what) {
    ++checks;
    if (text.find(part) == std::string::npos) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s: \"%s\" contains \"%s\"\n", what, text.c_str(), part.c_str());
}

inline int report(const char* suite) {
    if (failures == 0) {
        std::printf("%s: %d checks\n", suite, checks);
        return 0;
    }
    std::fprintf(stderr, "%s: %d of %d checks failed\n", suite, failures, checks);
    return 1;
}

}  // namespace strata::test
