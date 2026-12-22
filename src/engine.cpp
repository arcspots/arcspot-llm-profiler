#include "engine.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <thread>

#include "ggml-backend.h"
#include "llama-ext.h"  // internal header, for the memory breakdown

namespace arcspot {
namespace {

ggml_type kv_ggml_type(const std::string & name) {
    if (name == "f32") return GGML_TYPE_F32;
    if (name == "f16") return GGML_TYPE_F16;
    if (name == "q8_0") return GGML_TYPE_Q8_0;
    if (name == "q4_0") return GGML_TYPE_Q4_0;
    throw std::invalid_argument("unsupported KV cache type: " + name);
}

std::string device_type_name(ggml_backend_dev_t device) {
    switch (ggml_backend_dev_type(device)) {
        case GGML_BACKEND_DEVICE_TYPE_CPU: return "cpu";
        case GGML_BACKEND_DEVICE_TYPE_GPU: return "gpu";
        case GGML_BACKEND_DEVICE_TYPE_IGPU: return "integrated gpu";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "accelerator";
        default: return "other";
    }
}

void log_errors_only(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

}  // namespace

void initialize_runtime() {
    llama_log_set(log_errors_only, nullptr);
    llama_backend_init();
    install_backend_hooks();
}

double Repetition::decode_seconds() const {
    double total = 0;
    for (const auto & step : steps) {
        total += step.seconds();
    }
    return total;
}

double Speeds::get(Metric metric) const {
    switch (metric) {
        case Metric::Prefill: return prefill_tokens_per_second;
        case Metric::Decode: return decode_tokens_per_second;
        case Metric::Total: return total_tokens_per_second;
    }
    return 0;
}

Speeds speeds(const Repetition & repetition, const Config & config, const Workload & workload) {
    const double sequences = config.parallel;
    const double prefill = repetition.prefill.seconds();
    const double decode = repetition.decode_seconds();
    return {sequences * workload.prompt_tokens / prefill,
            // The prefill already produced the first token.
            sequences * (workload.gen_tokens - 1) / decode,
            sequences * workload.gen_tokens / (prefill + decode)};
}

Engine::Engine(const std::string & model_path, const Config & config, const Workload & workload)
    : config_(config), workload_(workload) {
    info_.threads = config.threads > 0
                        ? config.threads
                        : static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1U, 8U));

    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = config.gpu_layers;
    model_.reset(llama_model_load_from_file(model_path.c_str(), model_params));
    if (!model_) {
        throw std::runtime_error("could not load the model '" + model_path + "'");
    }

    const int needed = workload.prompt_tokens + workload.gen_tokens;
    if (needed > llama_model_n_ctx_train(model_.get())) {
        throw std::runtime_error("prompt and output exceed the model's trained context");
    }

    auto params = llama_context_default_params();
    const auto sequences = static_cast<std::uint32_t>(config.parallel);
    params.n_ctx = sequences * ((static_cast<std::uint32_t>(needed) + 255) / 256 * 256);
    params.n_batch = static_cast<std::uint32_t>(config.ubatch);
    params.n_ubatch = params.n_batch;
    params.n_seq_max = sequences;
    params.n_outputs_max = sequences;
    params.n_threads = info_.threads;
    params.n_threads_batch = info_.threads;
    params.type_k = kv_ggml_type(config.kv_type);
    params.type_v = params.type_k;
    params.offload_kqv = config.kv_offload;
    params.no_perf = true;
    params.kv_unified = false;
    context_.reset(llama_init_from_model(model_.get(), params));
    if (!context_) {
        throw std::runtime_error("could not create a context for " + to_string(config));
    }
    batch_.reset(llama_batch_ext_init(context_.get()));
    if (!batch_) {
        throw std::runtime_error("could not allocate a batch");
    }

    vocabulary_ = llama_vocab_n_tokens(llama_model_get_vocab(model_.get()));
    make_prompts(config.parallel, workload.prompt_tokens);

    // Only the file name is kept: a full path can reveal a user name.
    info_.model_file = std::filesystem::path(model_path).filename().string();
    char description[128] = {};
    llama_model_desc(model_.get(), description, sizeof(description));
    info_.model_description = description;
    info_.model_bytes = llama_model_size(model_.get());
    info_.layers = llama_model_n_layer(model_.get());
    for (std::size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * device = ggml_backend_dev_get(i);
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(device, &props);
        const std::string pci_id = props.device_id == nullptr ? "" : props.device_id;
        info_.devices.push_back({ggml_backend_dev_name(device), ggml_backend_dev_description(device),
                                 device_type_name(device), pci_id});
        if (info_.first_gpu_pci_id.empty() &&
            ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            info_.first_gpu_pci_id = pci_id;
        }
    }
    for (const auto & [type, memory] : llama_get_memory_breakdown(context_.get())) {
        const bool host = ggml_backend_buft_is_host(type);
        (host ? info_.kv_host_bytes : info_.kv_gpu_bytes) += memory.context;
        if (!host) {
            info_.model_gpu_bytes += memory.model;
        }
    }
}

Engine::~Engine() = default;

void Engine::make_prompts(int count, int length) {
    const auto * vocab = llama_model_get_vocab(model_.get());
    std::vector<llama_token> usable;
    for (llama_token token = 0; token < vocabulary_; ++token) {
        if (!llama_vocab_is_control(vocab, token) && !llama_vocab_is_eog(vocab, token)) {
            usable.push_back(token);
        }
    }
    if (usable.empty()) {
        throw std::runtime_error("the model vocabulary has no ordinary tokens");
    }
    // mt19937 output is fixed by the C++ standard, so every platform and every
    // configuration processes the same tokens.
    std::mt19937 random(42);
    prompts_.resize(static_cast<std::size_t>(count));
    for (auto & prompt : prompts_) {
        for (int i = 0; i < length; ++i) {
            prompt.push_back(usable[random() % usable.size()]);
        }
    }
}

void Engine::add_token(std::size_t sequence, llama_token token, llama_pos position, bool output) {
    const auto index =
        llama_batch_ext_add_token(batch_.get(), static_cast<llama_seq_id>(sequence), token);
    if (index < 0 || !llama_batch_ext_set_pos(batch_.get(), index, &position) ||
        !llama_batch_ext_set_output_logits(batch_.get(), index, output)) {
        throw std::runtime_error("could not add a token to the batch");
    }
    if (output) {
        outputs_.push_back({index, sequence});
    }
    ++batch_size_;
}

void Engine::compute() {
    const int status = llama_process(context_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get());
    if (status != 0) {
        throw std::runtime_error("llama_process failed with status " + std::to_string(status));
    }
    // GPU backends return before the work is done.
    llama_synchronize(context_.get());

    // Reading the logits may wait for the backend, so it is not part of the
    // sampling time.
    logits_.clear();
    for (const auto & output : outputs_) {
        logits_.push_back(llama_get_logits_ith(context_.get(), output.batch_index));
        if (logits_.back() == nullptr) {
            throw std::runtime_error("no logits for a requested output");
        }
    }
    if (outputs_.empty()) {
        return;
    }
    const auto start = now_ns();
    for (std::size_t i = 0; i < outputs_.size(); ++i) {
        next_[outputs_[i].sequence] = static_cast<llama_token>(
            std::max_element(logits_[i], logits_[i] + vocabulary_) - logits_[i]);
    }
    record_span(Activity::Sampling, start, now_ns());
}

void Engine::reset_batch() {
    llama_batch_ext_clear(batch_.get());
    outputs_.clear();
    batch_size_ = 0;
}

Repetition Engine::run(bool record) {
    Repetition result;
    llama_memory_clear(llama_get_memory(context_.get()), false);
    next_.assign(prompts_.size(), 0);
    result.steps.reserve(static_cast<std::size_t>(workload_.gen_tokens));

    // Discards the recording if a step throws.
    struct Recording {
        bool open;
        ~Recording() {
            if (open) stop_recording();
        }
    } recording{record};
    if (record) {
        start_recording();
    }

    result.prefill.start_ns = now_ns();
    const auto flush = [&] {
        compute();
        if (!outputs_.empty() && result.ttft_seconds == 0) {
            result.ttft_seconds = static_cast<double>(now_ns() - result.prefill.start_ns) / 1e9;
        }
        reset_batch();
    };
    reset_batch();
    for (std::size_t s = 0; s < prompts_.size(); ++s) {
        for (std::size_t i = 0; i < prompts_[s].size(); ++i) {
            add_token(s, prompts_[s][i], static_cast<llama_pos>(i), i + 1 == prompts_[s].size());
            if (batch_size_ == config_.ubatch) {
                flush();
            }
        }
    }
    if (batch_size_ > 0) {
        flush();
    }
    result.prefill.end_ns = now_ns();

    for (int step = 0; step + 1 < workload_.gen_tokens; ++step) {
        Phase phase;
        phase.start_ns = now_ns();
        for (std::size_t s = 0; s < next_.size(); ++s) {
            add_token(s, next_[s], workload_.prompt_tokens + step, true);
        }
        compute();
        reset_batch();
        phase.end_ns = now_ns();
        result.steps.push_back(phase);
    }

    if (record) {
        recording.open = false;
        result.trace = stop_recording();
    }
    return result;
}

}  // namespace arcspot
