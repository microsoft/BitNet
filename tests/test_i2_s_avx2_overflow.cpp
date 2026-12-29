// Regression test for signed int16_t accumulator overflow in AVX2 I2_S x I8
// dot-product kernels (src/ggml-bitnet-mad.cpp).
//
// Build & run (x86-64 with AVX2):
//   clang++ -O3 -mavx2 -std=c++17 -Wall -Wextra -Iinclude -I3rdparty/llama.cpp/ggml/include -I3rdparty/llama.cpp/ggml/src -I3rdparty/llama.cpp/ggml/src/ggml-cpu tests/test_i2_s_avx2_overflow.cpp src/ggml-bitnet-mad.cpp -o test_i2_s_avx2_overflow
//   ./test_i2_s_avx2_overflow

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gemm-config.h"

extern "C" {
void ggml_vec_dot_i2_i8_s(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
size_t ggml_row_size(int type, int64_t ne) {
    (void)type;
    return (size_t)ne;
}
}

void ggml_vec_dot_i2_i8_s_1x1(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_i2_i8_s_1x4_32W(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_i2_i8_s_1xN(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_i2_i8_s_Nx1(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

namespace {

// Pack ternary codes {0, 1, 2} into the QK_I2_S=128 AVX2 layout used by 1x1, 1xN, Nx1.
void pack_i2_act_par(const uint8_t * q, uint8_t * dst, int n) {
    if (n <= 0) {
        return;
    }
    memset(dst, 0, (size_t)n / 4);
    for (int blk = 0; blk < n / 128; blk++) {
        for (int j = 0; j < 128; j++) {
            const int grp = j / 32;
            const int pos = j % 32;
            dst[blk * 32 + pos] |= (uint8_t)((q[blk * 128 + j] & 0x03) << (6 - 2 * grp));
        }
    }
}

// Pack 4 rows per byte into the layout used by ggml_vec_dot_i2_i8_s_1x4_32W.
void pack_i2_1x4(const uint8_t * q_rows, uint8_t * dst, int nrow, int n) {
    if (nrow <= 0 || n <= 0) {
        return;
    }
    memset(dst, 0, (size_t)nrow * (size_t)n / 4);
    for (int rg = 0; rg < nrow / 4; rg++) {
        for (int col = 0; col < n; col++) {
            uint8_t b = 0;
            for (int rb = 0; rb < 4; rb++) {
                const uint8_t v = q_rows[(size_t)(rg * 4 + rb) * (size_t)n + (size_t)col] & 0x03;
                b |= (uint8_t)(v << (6 - 2 * rb));
            }
            dst[(size_t)rg * (size_t)n + (size_t)col] = b;
        }
    }
}

int64_t ref_dot(const uint8_t * q, const int8_t * y, int n) {
    int64_t sum = 0;
    for (int i = 0; i < n; i++) {
        sum += (int64_t)q[i] * (int64_t)y[i];
    }
    return sum;
}

uint64_t splitmix64(uint64_t & state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

enum Pattern {
    PAT_ALL2_Y127,       // w=2, y=+127 (positive int16 overflow for nb >= 17)
    PAT_ALL2_YM128,      // w=2, y=-128 (negative int16 overflow for nb >= 17; hits INT16_MIN at nb=16)
    PAT_SPARSE_Y127,     // mostly ternary 0 (code=1) with a few +1 (code=2), y=+127
    PAT_SPARSE_YM128,    // mostly ternary 0 (code=1) with one +1 (code=2) per lane, y=-128
    PAT_RAND_TERNARY,    // deterministic pseudo-random ternary weights & i8 activations
};

struct TestCase {
    const char * name;
    int n;
    Pattern pat;
};

int check_all_kernels(const TestCase & tc, uint64_t & rng) {
    const int n = tc.n;
    const int nrc = PARALLEL_SIZE * 2; // multiple of both 4 and PARALLEL_SIZE
    const float canary = -1234567.0f;

    std::vector<uint8_t> q((size_t)nrc * (size_t)n);
    std::vector<uint8_t> x_act((size_t)nrc * (size_t)(n / 4));
    std::vector<uint8_t> x_1x4((size_t)nrc * (size_t)(n / 4));
    std::vector<int8_t>  y((size_t)nrc * (size_t)n);

    for (int r = 0; r < nrc; r++) {
        for (int i = 0; i < n; i++) {
            uint8_t w = 1;
            switch (tc.pat) {
                case PAT_ALL2_Y127:
                case PAT_ALL2_YM128:
                    w = 2;
                    break;
                case PAT_SPARSE_Y127:
                    w = (i < 128) ? 2 : 1;
                    break;
                case PAT_SPARSE_YM128:
                    w = (i < 64) ? 2 : 1;
                    break;
                case PAT_RAND_TERNARY:
                    w = (uint8_t)(splitmix64(rng) % 3);
                    break;
            }
            q[(size_t)r * (size_t)n + (size_t)i] = w;
        }
        pack_i2_act_par(&q[(size_t)r * (size_t)n], &x_act[(size_t)r * (size_t)(n / 4)], n);
    }
    pack_i2_1x4(q.data(), x_1x4.data(), nrc, n);

    for (int c = 0; c < nrc; c++) {
        for (int i = 0; i < n; i++) {
            int8_t v = 0;
            switch (tc.pat) {
                case PAT_ALL2_Y127:
                case PAT_SPARSE_Y127:
                    v = 127;
                    break;
                case PAT_ALL2_YM128:
                case PAT_SPARSE_YM128:
                    v = -128;
                    break;
                case PAT_RAND_TERNARY:
                    v = (int8_t)((int)(splitmix64(rng) & 0xFF) - 128);
                    break;
            }
            y[(size_t)c * (size_t)n + (size_t)i] = v;
        }
    }

    // Add 1-element guard canaries around output buffers.
    std::vector<float> s_1x1((size_t)nrc + 2, canary);
    std::vector<float> s_1x4((size_t)nrc + 2, canary);
    std::vector<float> s_1xN((size_t)nrc + 2, canary);
    const size_t bs_stride = 3;
    std::vector<float> s_Nx1((size_t)nrc * bs_stride + 2, canary);
    std::vector<float> s_disp((size_t)nrc * bs_stride + 2, canary);

    ggml_vec_dot_i2_i8_s_1x1(n, s_1x1.data() + 1, 1, x_act.data(), (size_t)n, y.data(), 0, nrc);
    ggml_vec_dot_i2_i8_s_1x4_32W(n, s_1x4.data() + 1, 1, x_1x4.data(), (size_t)n, y.data(), 0, nrc);
    ggml_vec_dot_i2_i8_s_1xN(n, s_1xN.data() + 1, 1, x_act.data(), (size_t)n, y.data(), 0, nrc);
    ggml_vec_dot_i2_i8_s_Nx1(n, s_Nx1.data() + 1, bs_stride, x_act.data(), (size_t)n, y.data(), (size_t)n, nrc);
#if defined(ACT_PARALLEL)
    ggml_vec_dot_i2_i8_s(n, s_disp.data() + 1, bs_stride, x_act.data(), (size_t)n, y.data(), (size_t)n, nrc);
#else
    ggml_vec_dot_i2_i8_s(n, s_disp.data() + 1, 1, x_act.data(), (size_t)n, y.data(), 0, nrc);
#endif

    // Also exercise the nrc=1 dispatch path (nrc % PARALLEL_SIZE != 0 -> 1x1).
    float s_single[3] = {canary, canary, canary};
    ggml_vec_dot_i2_i8_s(n, &s_single[1], 1, x_act.data(), (size_t)n, y.data(), 0, 1);

    int errs = 0;
    auto check_val = [&](const char * kname, int idx, float got, int64_t expected) {
        if ((int64_t)got != expected) {
            if (idx == 0 || errs < 4) {
                fprintf(stderr, "FAIL %-22s %-8s n=%-5d idx=%d: got=%.0f expected=%lld (diff=%lld)\n",
                        tc.name, kname, n, idx, got, (long long)expected,
                        (long long)((int64_t)got - expected));
            }
            errs++;
        }
    };

    for (int r = 0; r < nrc; r++) {
        const int64_t ref_r = ref_dot(&q[(size_t)r * (size_t)n], y.data(), n);
        check_val("1x1",     r, s_1x1[(size_t)r + 1], ref_r);
        check_val("1x4_32W", r, s_1x4[(size_t)r + 1], ref_r);
        check_val("1xN",     r, s_1xN[(size_t)r + 1], ref_r);
#if !defined(ACT_PARALLEL)
        check_val("dispatch", r, s_disp[(size_t)r + 1], ref_r);
#endif
    }
    check_val("disp_1", 0, s_single[1], ref_dot(q.data(), y.data(), n));

    for (int c = 0; c < nrc; c++) {
        const int64_t ref_c = ref_dot(q.data(), &y[(size_t)c * (size_t)n], n);
        check_val("Nx1", c, s_Nx1[(size_t)c * bs_stride + 1], ref_c);
#if defined(ACT_PARALLEL)
        check_val("dispatch", c, s_disp[(size_t)c * bs_stride + 1], ref_c);
#endif
    }

    if (s_1x1.front() != canary || s_1x1.back() != canary ||
        s_1x4.front() != canary || s_1x4.back() != canary ||
        s_1xN.front() != canary || s_1xN.back() != canary ||
        s_Nx1.front() != canary || s_Nx1.back() != canary ||
        s_single[0] != canary || s_single[2] != canary) {
        fprintf(stderr, "FAIL %-22s canary overwritten\n", tc.name);
        errs++;
    }

    return errs;
}

} // namespace

int main() {
#if !defined(__AVX2__)
    printf("SKIP: compiled without __AVX2__\n");
    return 0;
#else
    const TestCase cases[] = {
        {"n128_all2_y127",      128,  PAT_ALL2_Y127},
        {"n256_all2_ym128",     256,  PAT_ALL2_YM128},
        {"n1024_rand",         1024,  PAT_RAND_TERNARY},
        {"n1920_all2_y127",    1920,  PAT_ALL2_Y127},
        {"n2048_all2_y127",    2048,  PAT_ALL2_Y127},
        {"n2048_all2_ym128",   2048,  PAT_ALL2_YM128},
        {"n2176_tail_y127",    2176,  PAT_ALL2_Y127},
        {"n2176_tail_ym128",   2176,  PAT_ALL2_YM128},
        {"n3072_tail_y127",    3072,  PAT_ALL2_Y127},
        {"n3968_maxtail_y127", 3968,  PAT_ALL2_Y127},
        {"n4096_main_y127",    4096,  PAT_ALL2_Y127},
        {"n4096_main_ym128",   4096,  PAT_ALL2_YM128},
        {"n4096_sparse_y127",  4096,  PAT_SPARSE_Y127},
        {"n4096_sparse_ym128", 4096,  PAT_SPARSE_YM128},
        {"n4224_both_y127",    4224,  PAT_ALL2_Y127},
        {"n6912_main_y127",    6912,  PAT_ALL2_Y127},
        {"n6912_rand",         6912,  PAT_RAND_TERNARY},
        {"n8192_main_y127",    8192,  PAT_ALL2_Y127},
        {"n8192_main_ym128",   8192,  PAT_ALL2_YM128},
        {"n8320_both_y127",    8320,  PAT_ALL2_Y127},
        {"n8320_rand",         8320,  PAT_RAND_TERNARY},
    };

    uint64_t rng = 0x517cc1b727220a95ULL;
    int total_errs = 0;
    int failed_cases = 0;

    for (const auto & tc : cases) {
        const int e = check_all_kernels(tc, rng);
        if (e > 0) {
            failed_cases++;
            total_errs += e;
        }
    }

    const size_t ncases = sizeof(cases) / sizeof(cases[0]);
    if (total_errs == 0) {
        printf("PASS: all %zu AVX2 I2_S x I8 regression cases exact\n", ncases);
        return 0;
    }
    fprintf(stderr, "FAILED: %d / %zu cases failed (%d total mismatches)\n",
            failed_cases, ncases, total_errs);
    return 1;
#endif
}
