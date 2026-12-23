#include "config.hpp"

#include <charconv>
#include <locale>
#include <sstream>

namespace arcspot {
namespace {

int parse_int(const std::string & name, const std::string & text, int min, int max) {
    int value = 0;
    const char * end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc() || result.ptr != end || value < min || value > max) {
        throw UsageError(name + " must be a whole number from " + std::to_string(min) + " to " +
                         std::to_string(max) + ", got '" + text + "'");
    }
    return value;
}

double parse_percent(const std::string & name, const std::string & text) {
    std::istringstream input(text);
    input.imbue(std::locale::classic());
    double value = 0;
    if (!(input >> value) || !input.eof() || !(value > 0 && value < 100)) {
        throw UsageError(name + " must be a percentage above 0 and below 100, got '" + text + "'");
    }
    return value;
}

Metric parse_metric(const std::string & text) {
    if (text == "prefill") return Metric::Prefill;
    if (text == "decode") return Metric::Decode;
    if (text == "total") return Metric::Total;
    throw UsageError("--metric must be prefill, decode or total, got '" + text + "'");
}

}  // namespace

Config parse_config(const std::string & text, Config config) {
    std::istringstream items(text);
    std::string item;
    while (std::getline(items, item, ',')) {
        const auto equals = item.find('=');
        if (equals == std::string::npos) {
            throw UsageError("expected key=value in a configuration, got '" + item + "'");
        }
        const auto key = item.substr(0, equals);
        const auto value = item.substr(equals + 1);
        if (key == "gpu-layers") {
            config.gpu_layers = parse_int(key, value, 0, 9999);
        } else if (key == "threads") {
            config.threads = parse_int(key, value, 1, 512);
        } else if (key == "ubatch") {
            config.ubatch = parse_int(key, value, 1, 8192);
        } else if (key == "parallel") {
            config.parallel = parse_int(key, value, 1, 64);
        } else if (key == "kv-type") {
            if (value != "f32" && value != "f16" && value != "q8_0" && value != "q4_0") {
                throw UsageError("kv-type must be f32, f16, q8_0 or q4_0, got '" + value + "'");
            }
            config.kv_type = value;
        } else if (key == "kv-offload") {
            config.kv_offload = parse_int(key, value, 0, 1) == 1;
        } else {
            throw UsageError("unknown configuration key '" + key + "'");
        }
    }
    if (config.ubatch < config.parallel) {
        throw UsageError("ubatch must be at least as large as parallel");
    }
    return config;
}

std::string to_string(const Config & config) {
    return "gpu-layers=" + std::to_string(config.gpu_layers) +
           ",threads=" + (config.threads > 0 ? std::to_string(config.threads) : "auto") +
           ",ubatch=" + std::to_string(config.ubatch) +
           ",parallel=" + std::to_string(config.parallel) + ",kv-type=" + config.kv_type +
           ",kv-offload=" + (config.kv_offload ? "1" : "0");
}

std::string to_string(Metric metric) {
    switch (metric) {
        case Metric::Prefill: return "prefill";
        case Metric::Decode: return "decode";
        case Metric::Total: return "total";
    }
    return "unknown";
}

Options parse_options(const std::vector<std::string> & args) {
    Options options;
    if (args.empty() || args[0] == "--help" || args[0] == "-h" || args[0] == "help") {
        return options;
    }
    if (args[0] == "--version") {
        options.command = Command::Version;
        return options;
    }
    if (args[0] == "profile") {
        options.command = Command::Profile;
    } else if (args[0] == "compare") {
        options.command = Command::Compare;
    } else {
        throw UsageError("unknown command '" + args[0] + "'");
    }
    const bool compare = options.command == Command::Compare;
    bool has_baseline = false;
    bool has_candidate = false;

    for (std::size_t i = 1; i < args.size(); ++i) {
        const auto & name = args[i];
        if (name == "--help" || name == "-h") {
            return {};
        }
        if (i + 1 == args.size()) {
            throw UsageError(name + " needs a value");
        }
        const auto & value = args[++i];
        if (name == "--model") {
            options.model_path = value;
        } else if (name == "--output-dir") {
            options.output_dir = value;
        } else if (name == "--hardware") {
            options.hardware = value;
        } else if (name == "--prompt-tokens") {
            options.workload.prompt_tokens = parse_int(name, value, 1, 1 << 20);
        } else if (name == "--gen-tokens") {
            options.workload.gen_tokens = parse_int(name, value, 2, 1 << 20);
        } else if (name == "--warmup") {
            options.warmup = parse_int(name, value, 0, 100);
        } else if (name == "--repetitions") {
            options.repetitions = parse_int(name, value, 1, 1000);
        } else if (name == "--config" && !compare) {
            options.config = parse_config(value);
        } else if (name == "--baseline" && compare) {
            options.baseline = parse_config(value);
            has_baseline = true;
        } else if (name == "--candidate" && compare) {
            options.candidate = parse_config(value);
            has_candidate = true;
        } else if (name == "--candidate-model" && compare) {
            options.candidate_model_path = value;
        } else if (name == "--max-slowdown" && compare) {
            options.max_slowdown_percent = parse_percent(name, value);
        } else if (name == "--metric" && compare) {
            options.metric = parse_metric(value);
        } else if (name == "--rounds" && compare) {
            options.rounds = parse_int(name, value, 3, 200);
        } else {
            throw UsageError("unknown option '" + name + "' for " + args[0]);
        }
    }
    if (options.model_path.empty()) {
        throw UsageError("--model is required");
    }
    if (compare && !has_baseline) {
        throw UsageError("compare needs --baseline");
    }
    if (compare && !has_candidate) {
        // Another model with the same settings is a complete candidate.
        if (options.candidate_model_path.empty()) {
            throw UsageError("compare needs --candidate or --candidate-model");
        }
        options.candidate = options.baseline;
    }
    return options;
}

std::string usage() {
    return R"(arcspot-llm-profiler: find what limits llama.cpp inference and prove a gain

  arcspot-llm-profiler profile --model FILE [options]
  arcspot-llm-profiler compare --model FILE --baseline CONFIG [--candidate CONFIG] [options]

  arcspot-llm-profiler --version

CONFIG is a comma-separated list of key=value:
  gpu-layers=N    layers placed on the GPU (default 0, 99 for all)
  threads=N       CPU threads (default: from the hardware, at most 8)
  ubatch=N        physical batch size (default 512)
  parallel=N      sequences processed together (default 1)
  kv-type=T       f32, f16, q8_0 or q4_0 (default f16)
  kv-offload=0|1  keep the KV cache of GPU layers on the GPU (default 1)

Both commands:
  --model FILE         GGUF model
  --prompt-tokens N    prompt length of each sequence (default 256)
  --gen-tokens N       generated tokens of each sequence, at least 2 (default 32)
  --repetitions N      measured repetitions, per round in compare (default 5)
  --warmup N           discarded repetitions after each load (default 1)
  --hardware TEXT      description stored in the report
  --output-dir DIR     where the files are written (default results/local)

profile:
  --config CONFIG      settings to profile

compare:
  --metric M           what the verdict is about: prefill, decode or total (default decode)
  --rounds N           baseline/candidate pairs, at least 3 (default 8)
  --candidate-model FILE
                       model of the candidate, if it is not the same
  --max-slowdown P     regression gate: fail if the candidate is more than P percent slower

Exit codes:
  0  success; with --max-slowdown, the candidate is within the limit
  1  the run failed
  2  wrong options
  3  the candidate is slower than the limit allows
  4  the measurements cannot tell
)";
}

}  // namespace arcspot
