// Qwen4: the routed experts a decode / check pass misses in the GPU's hot-expert cache, computed on the CPU from the
// pinned host copies (the CPU reads system RAM ~3x faster than the GPU over PCIe). Formats: the repacked expert
// layouts (IQ3_XXSR / IQ3_SR / IQ4_XSR / Q4_KE / Q5_KE / Q6_KE), int8 activations as the GPU kernels use.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace ink::qwen4 {

class CpuMoe {
public:
    explicit CpuMoe(int threads = 0);  // 0: Q4_CPU_THREADS, else the physical cores (hardware threads / 2)
    ~CpuMoe();
    CpuMoe(const CpuMoe &) = delete;
    CpuMoe & operator=(const CpuMoe &) = delete;

    static bool supports(uint32_t gate_fmt, uint32_t down_fmt);

    struct BatchExpert {
        int32_t expert;
        int32_t off;
        int32_t cnt;
    };

    struct Layer {
        uint32_t gfmt, dfmt;              // gate / up and down formats
        const uint8_t * g, * u, * d;      // expert 0's matrices; expert e at + e * gs / us / ds
        size_t gs, us, ds;
        int D, FF;                        // hidden size (gate cols, down rows), expert FF (gate rows, down cols)
    };
    // y[t * D + i] = sum_j w[j * ldw + t] * down_j(act_jt)[i], act_jt = silu(gate_j . x_t) * (up_j . x_t), for the n
    // experts ids[j] and T tokens (w = 0: token t did not choose expert j); x [T][D] floats (quantized here, int8 with
    // a scale per 256 values)
    void run(const Layer & L, int n, const int32_t * ids, const float * w, int ldw, int T, const float * x, float * y);
    // Batch MoE offload (e.g. short prompts): exps[0..n_exp-1] group (token, weight) pairs for each uncached expert.
    void run_batch(const Layer & L, int T, const float * x, int n_exp, const BatchExpert * exps, const int32_t * toks,
                   const float * wts, float * y);
    int threads() const { return (int) workers_.size() + 1; }

private:
    void parallel(int n, const std::function<void(int, int)> & fn);
    void parallel_static(int n, const std::function<void(int, int)> & fn);
    void worker(int tid, int nth);

    std::vector<std::thread> workers_;
    std::function<void(int, int)> job_;
    int job_n_ = 0, job_chunk_ = 1;
    bool job_static_ = false;
    alignas(64) std::atomic<uint32_t> gen_{0};
    alignas(64) std::atomic<int> sleeping_{0};
    alignas(64) std::atomic<int> next_{0};
    alignas(64) std::atomic<int> done_{0};
    alignas(64) std::atomic<bool> stop_{false};
    std::vector<float> act_, xd_, ad_, xfs_, afs_, xds_, ads_, by_;
    std::vector<int8_t> xq_, aq_;
    std::vector<int16_t> xb_, ab_, xb32_, ab32_;
};

}  // namespace ink::qwen4
