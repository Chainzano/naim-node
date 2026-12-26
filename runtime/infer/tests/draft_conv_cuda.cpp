#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include <stdexcept>
#include <vector>

#include <algorithm>
#include <chrono>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

static ggml_tensor *reference(ggml_context *ctx, ggml_tensor *hidden, ggml_tensor *dynamic, ggml_tensor *base,
                              int64_t block_size, int64_t group_size, int side) {
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens = hidden->ne[1];
    const int64_t n_blocks = n_tokens / block_size;
    const int64_t kernel_size = base->ne[1];
    const int64_t groups = hidden_size / group_size;
    auto *blocks = ggml_reshape_3d(ctx, hidden, hidden_size, block_size, n_blocks);
    auto *coeffs = ggml_reshape_4d(ctx, dynamic, groups, kernel_size, 2, n_tokens);
    auto *coeff_all = ggml_view_4d(ctx, coeffs, 1, groups, kernel_size, n_tokens, coeffs->nb[0],
                                   coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);
    coeff_all = ggml_repeat_4d(ctx, coeff_all, group_size, groups, kernel_size, n_tokens);
    auto *base_side =
        ggml_reshape_4d(ctx, ggml_view_1d(ctx, base, hidden_size * kernel_size, side * base->nb[2]),
                        group_size, groups, kernel_size, 1);
    auto *weights = ggml_add(ctx, coeff_all, base_side);

    ggml_tensor *result = nullptr;
    for (int64_t tap = 0; tap < std::min(kernel_size, block_size); ++tap) {
        auto *values = blocks;
        if (tap > 0) {
            auto *previous = ggml_view_3d(ctx, blocks, hidden_size, block_size - tap, n_blocks, blocks->nb[1],
                                          blocks->nb[2], 0);
            values = ggml_pad_ext(ctx, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx, values, hidden_size, n_tokens);
        auto *weight =
            ggml_view_2d(ctx, weights, hidden_size, n_tokens, weights->nb[3], tap * weights->nb[2]);
        auto *term = ggml_mul(ctx, weight, values);
        result = result ? ggml_add(ctx, result, term) : term;
    }
    return result;
}

static void test(ggml_backend_t backend, int64_t group_size, int64_t groups, int64_t block_size,
                 int64_t blocks, int64_t taps, int side) {
    ggml_context *ctx = ggml_init({8 * 1024 * 1024, nullptr, true});
    assert(ctx);
    const int64_t width = group_size * groups;
    const int64_t tokens = block_size * blocks;
    auto *hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
    auto *dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, groups * taps * 2, tokens);
    auto *base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, taps, 2);

    auto *expected = reference(ctx, hidden, dynamic, base, block_size, group_size, side);
    static char id[] = "ggml_internal_dflash2_conv";
    ggml_tensor *args[] = {hidden, dynamic, base};
    auto *actual =
        ggml_custom_4d(ctx, GGML_TYPE_F32, width, tokens, 1, 1, args, 3, nullptr, GGML_N_TASKS_MAX, id);
    actual->op_params[GGML_INTERNAL_OP_PARAMS + 0] = block_size;
    actual->op_params[GGML_INTERNAL_OP_PARAMS + 1] = group_size;
    actual->op_params[GGML_INTERNAL_OP_PARAMS + 2] = side;

    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, expected);
    ggml_build_forward_expand(graph, actual);
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer || !ggml_backend_supports_op(backend, actual)) {
        throw std::runtime_error("CUDA convolution unavailable");
    }
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> value(-10.0f, 10.0f);
    for (auto *tensor : {hidden, dynamic, base}) {
        std::vector<float> data(ggml_nelements(tensor));
        for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
            data[i] = value(rng);
        }
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    }

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("graph failed");
    }
    std::vector<float> ref(ggml_nelements(expected)), result(ggml_nelements(actual));
    ggml_backend_tensor_get(expected, ref.data(), 0, ggml_nbytes(expected));
    ggml_backend_tensor_get(actual, result.data(), 0, ggml_nbytes(actual));
    if (ref.size() != result.size() || std::memcmp(ref.data(), result.data(), ggml_nbytes(actual))) {
        throw std::runtime_error("fused output differs");
    }
    if (side == 0 && block_size == 16 && taps == 2) {
        auto *original = ggml_new_graph(ctx);
        auto *fused = ggml_new_graph(ctx);
        ggml_build_forward_expand(original, expected);
        ggml_build_forward_expand(fused, actual);
        for (auto *g : {original, fused, fused, original}) {
            auto run = [&](int count) {
                for (int i = 0; i < count; ++i) {
                    if (ggml_backend_graph_compute_async(backend, g) != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error("graph timing failed");
                    }
                }
                ggml_backend_synchronize(backend);
            };
            run(32);
            const auto start = std::chrono::steady_clock::now();
            run(1000);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            std::printf("%d blocks %s %.3f us per graph\n", int(blocks), g == original ? "original" : "fused",
                        std::chrono::duration<double, std::micro>(elapsed).count() / 1000.0);
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

// The unique maximum in each row depends on the selected predecessor.
// Equal row maxima make the expected suffix length independent of the path.
static void test_path(ggml_backend_t backend, int k, int length, int blocks) {
    auto *ctx = ggml_init({4 * 1024 * 1024, nullptr, true});
    const int width = std::max(length, k * (k + 1));
    auto *lattice = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, length, blocks);
    static char id[] = "ggml_internal_draft_path";
    auto *selected = ggml_custom_inplace(ctx, lattice, nullptr, 0, nullptr, 1, id);
    selected->op_params[GGML_INTERNAL_OP_PARAMS] = k;
    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, selected);
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer || !ggml_backend_supports_op(backend, selected)) {
        throw std::runtime_error("CUDA path selection unavailable");
    }
    const auto next = [k](int b, int i, int prev) { return (prev + b + i) % k; };
    std::vector<float> input(ggml_nelements(lattice), 0.0f);
    for (int b = 0; b < blocks; ++b) {
        for (int i = 1; i < length; ++i) {
            for (int j = 0; j < k; ++j) {
                input[(b * length + i) * width + j] = float(b * 10000 + i * 100 + j);
            }
            for (int p = 0; p < k; ++p) {
                input[(b * length + i) * width + k + p * k + next(b, i, p)] = 6.0f;
            }
        }
    }
    ggml_backend_tensor_set(lattice, input.data(), 0, ggml_nbytes(lattice));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("CUDA selection failed");
    }
    auto expected = input;
    for (int b = 0; b < blocks; ++b) {
        const int offset = b * length * width;
        expected[offset] = -15001.0f;
        int prev = 0;
        for (int i = 1; i < length; ++i) {
            prev = next(b, i, prev);
            expected[offset + i] = float(prev);
            if (width >= 2 * length - 1) {
                expected[offset + length + i - 1] = input[offset + i * width + prev];
            }
        }
    }
    ggml_backend_tensor_get(selected, input.data(), 0, ggml_nbytes(selected));
    if (input != expected) {
        throw std::runtime_error("incorrect path or modified scores");
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    auto *backend = ggml_backend_cuda_init(0);
    if (!backend) {
        return 2;
    }
    for (int side : {0, 1}) {
        test(backend, 1, 1, 1, 1, 1, side);
        test(backend, 4, 3, 5, 3, 7, side);
        test(backend, 33, 9, 4, 5, 3, side);
        test(backend, 32, 48, 15, 2, 4, side);
        test(backend, 16, 160, 15, 2, 4, side);
        test(backend, 16, 160, 16, 1, 2, side);
        test(backend, 16, 160, 16, 8, 2, side);
        test(backend, 16, 160, 16, 12, 2, side);
    }
    for (int k : {2, 7, 16, 32, 64}) {
        for (int length : {2, 15, 16, 64}) {
            test_path(backend, k, length, 12);
        }
    }
    std::puts("20 exact CUDA path cases passed");
    ggml_backend_free(backend);
    std::puts("16 exact CUDA parity cases passed");
}
