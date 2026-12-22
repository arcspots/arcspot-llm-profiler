#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "config.hpp"
#include "llama.h"
#include "tracer.hpp"

namespace arcspot {

struct Phase {
    std::int64_t start_ns = 0;
    std::int64_t end_ns = 0;
    double seconds() const { return static_cast<double>(end_ns - start_ns) / 1e9; }
};

struct Repetition {
    Phase prefill;             // the whole prompt of every sequence, first tokens included
    double ttft_seconds = 0;   // until the first token of the first sequence
    std::vector<Phase> steps;  // one token for every sequence
    Trace trace;               // empty unless the repetition was recorded

    double decode_seconds() const;
    std::int64_t end_ns() const { return steps.empty() ? prefill.end_ns : steps.back().end_ns; }
};

struct Speeds {
    double prefill_tokens_per_second = 0;
    double decode_tokens_per_second = 0;
    double total_tokens_per_second = 0;  // generated tokens over the whole repetition
    double get(Metric metric) const;
};
Speeds speeds(const Repetition & repetition, const Config & config, const Workload & workload);

struct DeviceInfo {
    std::string name;
    std::string description;
    std::string type;
    std::string pci_id;  // empty if the backend does not know it
};

struct EngineInfo {
    std::string model_file;
    std::string model_description;
    std::uint64_t model_bytes = 0;
    int layers = 0;
    int threads = 0;
    std::vector<DeviceInfo> devices;
    std::string first_gpu_pci_id;  // the GPU the monitor watches
    // Allocated by llama.cpp for the KV cache, by where it lives.
    std::uint64_t kv_host_bytes = 0;
    std::uint64_t kv_gpu_bytes = 0;
    std::uint64_t model_gpu_bytes = 0;
};

// One loaded model with one context.
class Engine {
public:
    Engine(const std::string & model_path, const Config & config, const Workload & workload);
    ~Engine();

    Repetition run(bool record);
    const EngineInfo & info() const { return info_; }

private:
    struct Output {
        std::int32_t batch_index;
        std::size_t sequence;
    };

    void make_prompts(int count, int length);
    void add_token(std::size_t sequence, llama_token token, llama_pos position, bool output);
    void compute();
    void reset_batch();

    struct ModelDeleter {
        void operator()(llama_model * model) const { llama_model_free(model); }
    };
    struct ContextDeleter {
        void operator()(llama_context * context) const { llama_free(context); }
    };
    struct BatchDeleter {
        void operator()(llama_batch_ext * batch) const { llama_batch_ext_free(batch); }
    };

    Config config_;
    Workload workload_;
    EngineInfo info_;
    std::unique_ptr<llama_model, ModelDeleter> model_;
    std::unique_ptr<llama_context, ContextDeleter> context_;
    std::unique_ptr<llama_batch_ext, BatchDeleter> batch_;
    std::vector<std::vector<llama_token>> prompts_;
    std::vector<llama_token> next_;
    std::vector<Output> outputs_;
    std::vector<const float *> logits_;
    int batch_size_ = 0;
    int vocabulary_ = 0;
};

// Loads the backends and installs the hooks. Call it once, first.
void initialize_runtime();

}  // namespace arcspot
