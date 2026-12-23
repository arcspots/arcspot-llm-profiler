#pragma once

#include <stdexcept>
#include <string>
#include <vector>

namespace arcspot {

// The settings that can differ between two runs of the same workload.
struct Config {
    int gpu_layers = 0;
    int threads = 0;  // 0 selects a default from the hardware
    int ubatch = 512;
    int parallel = 1;
    std::string kv_type = "f16";
    bool kv_offload = true;
};

struct Workload {
    int prompt_tokens = 256;
    int gen_tokens = 32;
};

enum class Command { Help, Version, Profile, Compare };
enum class Metric { Prefill, Decode, Total };

struct Options {
    Command command = Command::Help;
    std::string model_path;
    std::string output_dir = "results/local";
    std::string hardware = "Not specified";
    Workload workload;
    Config config;     // profile
    Config baseline;   // compare
    Config candidate;  // compare
    std::string candidate_model_path;  // compare; empty means the same model
    double max_slowdown_percent = 0;   // compare; 0 means that there is no gate
    Metric metric = Metric::Decode;
    int repetitions = 5;
    int warmup = 1;
    int rounds = 8;
};

class UsageError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// "gpu-layers=99,kv-type=q8_0"; keys that are left out keep the value in `base`.
Config parse_config(const std::string & text, Config base = {});
std::string to_string(const Config & config);
std::string to_string(Metric metric);

Options parse_options(const std::vector<std::string> & args);
std::string usage();

}  // namespace arcspot
