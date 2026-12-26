// Compare identical synthetic matrices in separate processes with the prefill
// flag off and on. Standard output contains only the raw result bytes.
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <chrono>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

static void measure(ggml_backend_t backend, ggml_type type, int m, int n, int k) {
    auto *ctx = ggml_init({4 * 1024 * 1024, nullptr, true});
    auto *a = ggml_new_tensor_2d(ctx, type, k, m);
    auto *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto *c = ggml_mul_mat(ctx, a, b);
    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, c);
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer || !ggml_backend_supports_op(backend, c)) {
        throw std::runtime_error("CUDA matrix operation unavailable");
    }
    std::mt19937 gen(731);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(k * m), y(k * n), z(m * n);
    for (float &v : x) {
        v = dist(gen);
    }
    for (float &v : y) {
        v = dist(gen);
    }
    std::vector<unsigned char> packed(ggml_nbytes(a));
    if (ggml_quantize_chunk(type, x.data(), packed.data(), 0, m, k, nullptr) != packed.size()) {
        throw std::runtime_error("unexpected synthetic matrix size");
    }
    ggml_backend_tensor_set(a, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(b, y.data(), 0, ggml_nbytes(b));
    auto run = [&](int iters) {
        for (int i = 0; i < iters; ++i) {
            if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("CUDA graph failed");
            }
        }
        ggml_backend_synchronize(backend);
    };
    run(12);
    const auto start = std::chrono::steady_clock::now();
    run(100);
    const auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start);
    std::fprintf(stderr, "%s %d %d %d %.3f us\n", ggml_type_name(type), m, n, k, us.count() / 100);
    ggml_backend_tensor_get(c, z.data(), 0, ggml_nbytes(c));
    if (std::fwrite(z.data(), sizeof(float), z.size(), stdout) != z.size()) {
        throw std::runtime_error("output write failed");
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    auto *backend = ggml_backend_cuda_init(0);
    if (!backend) {
        return 2;
    }
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        for (int m : {1280, 1408, 2560, 2944, 4096}) {
            measure(backend, type, m, 2048, 1024);
        }
    }
    ggml_backend_free(backend);
    return std::fflush(stdout) != 0;
}
