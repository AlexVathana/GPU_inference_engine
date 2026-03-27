#include "mlp.h"
#include <random>
#include <cmath>
#include <cassert>
#include <algorithm>
using namespace std;

void cuda_gemm(const float* A, const float* B, float* C, size_t N, size_t K, size_t M);

MLP::MLP(const MLPConfig& cfg_) : cfg(cfg_) {
    w1_.resize(cfg.in_dim * cfg.hidden_dim);
    b1_.resize(cfg.hidden_dim);
    w2_.resize(cfg.hidden_dim * cfg.out_dim);
    b2_.resize(cfg.out_dim);
}

void MLP::init_random(unsigned seed) {
    mt19937 rng(seed);
    uniform_real_distribution<float> d(-0.1f, 0.1f);
    for (auto &x : w1_) x = d(rng);
    for (auto &x : b1_) x = d(rng);
    for (auto &x : w2_) x = d(rng);
    for (auto &x : b2_) x = d(rng);
}

static void relu_inplace(float* data, size_t N) {
    for (size_t i = 0; i < N; ++i) if (data[i] < 0.0f) data[i] = 0.0f;
}

static void add_bias(float* data, const float* bias, size_t N, size_t D) {
    for (size_t i = 0; i < N; ++i) {
        float* row = data + i * D;
        for (size_t j = 0; j < D; ++j) row[j] += bias[j];
    }
}

static void softmax_inplace(float* data, size_t N, size_t D) {
    for (size_t i = 0; i < N; ++i) {
        float* row = data + i * D;
        float mx = *max_element(row, row + D);
        float sum = 0.0f;
        for (size_t j = 0; j < D; ++j) {
            row[j] = exp(row[j] - mx);
            sum += row[j];
        }
        for (size_t j = 0; j < D; ++j) row[j] /= sum;
    }
}

void MLP::forward(const vector<float>& input, size_t N, vector<float>& output) {
    assert(input.size() == N * cfg.in_dim);
    output.assign(N * cfg.out_dim, 0.0f);
    vector<float> hidden(N * cfg.hidden_dim, 0.0f);

    cuda_gemm(input.data(), w1_.data(), hidden.data(), N, cfg.in_dim, cfg.hidden_dim);
    add_bias(hidden.data(), b1_.data(), N, cfg.hidden_dim);
    relu_inplace(hidden.data(), N * cfg.hidden_dim);

    cuda_gemm(hidden.data(), w2_.data(), output.data(), N, cfg.hidden_dim, cfg.out_dim);
    add_bias(output.data(), b2_.data(), N, cfg.out_dim);
    softmax_inplace(output.data(), N, cfg.out_dim);
}

/// cpu

static void cpu_gemm(const float* A, const float* B, float* C,
                     size_t N, size_t K, size_t M)
{
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < M; ++j) {
            float sum = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                sum += A[i*K + k] * B[k*M + j];
            }
            C[i*M + j] = sum;
        }
    }
}

void MLP::forward_cpu(const vector<float>& input,
                      size_t N,
                      vector<float>& output)
{
    assert(input.size() == N * cfg.in_dim);

    output.assign(N * cfg.out_dim, 0.0f);
    vector<float> hidden(N * cfg.hidden_dim, 0.0f);

    // Input × W1
    cpu_gemm(input.data(), w1_.data(),
             hidden.data(),
             N, cfg.in_dim, cfg.hidden_dim);

    add_bias(hidden.data(), b1_.data(), N, cfg.hidden_dim);
    relu_inplace(hidden.data(), N * cfg.hidden_dim);

    // Hidden × W2
    cpu_gemm(hidden.data(), w2_.data(),
             output.data(),
             N, cfg.hidden_dim, cfg.out_dim);

    add_bias(output.data(), b2_.data(), N, cfg.out_dim);
    softmax_inplace(output.data(), N, cfg.out_dim);
}


