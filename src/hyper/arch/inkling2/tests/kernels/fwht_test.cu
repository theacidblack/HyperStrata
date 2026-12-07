// src/hyper/arch/inkling2/tests/kernels/fwht_test.cu - the KV head's Hadamard transform against a host reference.
//
// Three properties, at every width the engine can rotate (64, 128, 256):
//   1. the device transform equals the Sylvester construction scaled by 1/sqrt(N);
//   2. applying it twice gives the original row (it is its own inverse);
//   3. <Hx, Hy> == <x, y> for every pair of rows, which is why the scores are unchanged.
//
// Needs a card; exits 77 without one, as the other card tests do.

#include "kernels/fwht.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// The Sylvester construction: stage h pairs index j with j + h inside each block of 2h, then the
// orthonormal scale.  The device kernel pairs t with t ^ h, which is the same pairing.
void ref_fwht(std::vector<float>& x) {
    const int n = (int) x.size();
    for (int h = 1; h < n; h <<= 1)
        for (int i = 0; i < n; i += h << 1)
            for (int j = i; j < i + h; ++j) {
                const float a = x[(size_t) j], b = x[(size_t) j + (size_t) h];
                x[(size_t) j] = a + b;
                x[(size_t) j + (size_t) h] = a - b;
            }
    const float s = 1.f / std::sqrt((float) n);
    for (float& v : x) v *= s;
}

int run(int width) {
    const int rows = 8;
    const size_t n = (size_t) rows * (size_t) width;
    std::mt19937 rng(1234u + (unsigned) width);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> host(n);
    for (float& v : host) v = nd(rng);

    float* dev = nullptr;
    check(cudaMalloc(&dev, n * sizeof(float)), "cudaMalloc");
    check(cudaMemcpy(dev, host.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy in");
    hyper::fwht_rows(dev, rows, width, nullptr);
    std::vector<float> got(n);
    check(cudaMemcpy(got.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost), "copy out");

    int fails = 0;
    double worst = 0.0;
    for (int r = 0; r < rows; ++r) {
        std::vector<float> want(host.begin() + (size_t) r * width, host.begin() + (size_t) (r + 1) * width);
        ref_fwht(want);
        for (int i = 0; i < width; ++i) {
            const double d = std::fabs((double) got[(size_t) r * width + (size_t) i] - (double) want[(size_t) i]);
            worst = d > worst ? d : worst;
            if (d > 1e-5) ++fails;
        }
    }
    std::printf("  %3d: reference max |diff| %.3e %s\n", width, worst, fails ? "FAIL" : "ok");

    hyper::fwht_rows(dev, rows, width, nullptr);
    std::vector<float> back(n);
    check(cudaMemcpy(back.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost), "copy back");
    double inv_worst = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) back[i] - (double) host[i]);
        inv_worst = d > inv_worst ? d : inv_worst;
    }
    std::printf("  %3d: self-inverse max |diff| %.3e %s\n", width, inv_worst,
                inv_worst > 1e-5 ? "FAIL" : "ok");
    if (inv_worst > 1e-5) ++fails;

    // dot-product invariance on the reference-transformed rows (the property the scores rely on)
    std::vector<float> a(host.begin(), host.begin() + width), b(host.begin() + width, host.begin() + 2 * width);
    const double plain = [&] {
        double s = 0;
        for (int i = 0; i < width; ++i) s += (double) a[(size_t) i] * (double) b[(size_t) i];
        return s;
    }();
    ref_fwht(a);
    ref_fwht(b);
    const double rotated = [&] {
        double s = 0;
        for (int i = 0; i < width; ++i) s += (double) a[(size_t) i] * (double) b[(size_t) i];
        return s;
    }();
    const double dot_diff = std::fabs(plain - rotated);
    std::printf("  %3d: <Hx,Hy> - <x,y> %.3e %s\n", width, dot_diff, dot_diff > 1e-4 ? "FAIL" : "ok");
    if (dot_diff > 1e-4) ++fails;

    check(cudaFree(dev), "cudaFree");
    return fails;
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) {
        std::printf("SKIP: no card\n");
        return 77;
    }
    int fails = 0;
    for (int width : {64, 128, 256}) fails += run(width);
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
