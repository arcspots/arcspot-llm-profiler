#include "analysis.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace arcspot {
namespace {

// Two-sided 95% quantile of Student's t distribution.
double t_quantile(std::size_t degrees) {
    static constexpr double table[] = {12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
                                       2.262,  2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120,
                                       2.110,  2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
                                       2.060,  2.056, 2.052, 2.048, 2.045, 2.042};
    constexpr std::size_t size = sizeof(table) / sizeof(table[0]);
    // Beyond the table the last value is slightly too large, which is the safe side.
    return table[std::min(degrees, size) - 1];
}

std::int64_t overlap(std::int64_t start, std::int64_t end, const Phase & phase) {
    return std::max<std::int64_t>(
        0, std::min(end, phase.end_ns) - std::max(start, phase.start_ns));
}

}  // namespace

double median(std::vector<double> values) {
    if (values.empty()) {
        throw std::invalid_argument("median of no values");
    }
    std::sort(values.begin(), values.end());
    const auto middle = values.size() / 2;
    return values.size() % 2 == 1 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
}

void accumulate(Breakdown & breakdown, const Trace & trace, const std::vector<Phase> & phases) {
    double recorded = 0;
    double wall = 0;
    for (const auto & phase : phases) {
        wall += phase.seconds();
        for (const auto & span : trace.spans) {
            const auto ns = overlap(span.start_ns, span.end_ns, phase);
            if (ns > 0) {
                const double seconds = static_cast<double>(ns) / 1e9;
                breakdown.activity_seconds[static_cast<std::size_t>(span.activity)] += seconds;
                recorded += seconds;
                breakdown.transfer_bytes += span.bytes;
            }
        }
        for (const auto & window : trace.gpu_windows) {
            breakdown.gpu_window_seconds +=
                static_cast<double>(overlap(window.start_ns, window.end_ns, phase)) / 1e9;
        }
    }
    breakdown.wall_seconds += wall;
    breakdown.other_seconds += wall - recorded;
}

Bottleneck find_bottleneck(const Breakdown & breakdown, const Config & config, int layers,
                           bool gpu_available, bool prefill) {
    const auto largest = std::max_element(breakdown.activity_seconds.begin(),
                                          breakdown.activity_seconds.end());
    Bottleneck result;
    double seconds = *largest;
    // The output layer counts as one more layer.
    const bool cpu_layers_left = gpu_available && config.gpu_layers <= layers;

    if (breakdown.other_seconds > *largest) {
        seconds = breakdown.other_seconds;
        result.name = "Runtime overhead";
        result.explanation = "Building and scheduling the graph takes longer than any computation.";
        result.next_experiment = "Process more tokens per call: raise parallel or ubatch.";
    } else {
        const auto activity = static_cast<Activity>(largest - breakdown.activity_seconds.begin());
        result.name = activity_name(activity);
        switch (activity) {
            case Activity::CpuCompute:
                result.explanation = "Most of the time goes to graph splits that run on the CPU.";
                result.next_experiment =
                    cpu_layers_left ? "Move more layers to the GPU: raise gpu-layers, if memory allows."
                                    : "Try other values of threads; physical cores are often best.";
                break;
            case Activity::GpuSubmit:
                result.explanation =
                    "Recording and submitting GPU commands takes longer than waiting for the result.";
                result.next_experiment =
                    "Give each submission more work: raise " +
                    std::string(prefill ? "ubatch." : "parallel.");
                break;
            case Activity::GpuWait:
                result.explanation = "The CPU is idle until the GPU finishes: the GPU sets the pace.";
                result.next_experiment =
                    prefill ? "Try a different ubatch, or a model with fewer or smaller weights."
                            : "Raise parallel to share each pass over the weights, or use a "
                              "smaller quantization.";
                break;
            case Activity::Transfer:
                result.explanation = "Copies between main memory and GPU memory dominate.";
                result.next_experiment =
                    config.kv_offload ? "Reduce the splits: place all layers on one device."
                                      : "Keep the KV cache on the GPU: kv-offload=1.";
                break;
            case Activity::Sampling:
                result.explanation = "Choosing the next token takes longer than computing it.";
                result.next_experiment = "Reduce the work done on the logits for each token.";
                break;
        }
    }

    result.share = breakdown.wall_seconds > 0 ? seconds / breakdown.wall_seconds : 0;
    result.speedup_limit = 1 / std::max(1 - result.share, 1e-9);
    return result;
}

Speedup paired_speedup(const std::vector<double> & baseline, const std::vector<double> & candidate) {
    const auto count = baseline.size();
    if (count != candidate.size() || count < 2) {
        throw std::invalid_argument("a paired comparison needs two equal lists of at least 2 rounds");
    }
    // Ratios are averaged as logarithms, so that 2x and 0.5x cancel out.
    std::vector<double> logs(count);
    for (std::size_t i = 0; i < count; ++i) {
        logs[i] = std::log(candidate[i] / baseline[i]);
    }
    const double n = static_cast<double>(count);
    const double mean = std::accumulate(logs.begin(), logs.end(), 0.0) / n;
    double squares = 0;
    for (const double value : logs) {
        squares += (value - mean) * (value - mean);
    }
    const double margin = t_quantile(count - 1) * std::sqrt(squares / (n - 1) / n);
    return {std::exp(mean), std::exp(mean - margin), std::exp(mean + margin)};
}

Gate check_gate(const Speedup & speedup, double max_slowdown_percent) {
    const double limit = 1 - max_slowdown_percent / 100;
    if (speedup.low >= limit) return Gate::Pass;
    if (speedup.high < limit) return Gate::Fail;
    return Gate::Inconclusive;
}

std::string Speedup::verdict() const {
    if (low > 1) return "faster";
    if (high < 1) return "slower";
    return "inconclusive";
}

}  // namespace arcspot
