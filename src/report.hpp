#pragma once

#include <string>
#include <vector>

#include "analysis.hpp"
#include "config.hpp"
#include "engine.hpp"
#include "gpu_monitor.hpp"

namespace arcspot {

struct ProfileResult {
    EngineInfo info;
    std::vector<Repetition> recorded;
    std::vector<Repetition> unrecorded;  // same work without recording, to measure its cost
    Breakdown prefill;
    Breakdown decode;
    Bottleneck prefill_bottleneck;
    Bottleneck decode_bottleneck;
    double recording_cost = 0;  // relative slowdown caused by the recording
    GpuClock gpu_clock;
    std::vector<GpuSample> gpu_samples;
};

struct ComparedSide {
    EngineInfo info;
    std::vector<Speeds> rounds;  // median of the repetitions in each round
    std::vector<GpuClock> gpu_clocks;  // one per round
};

struct CompareResult {
    ComparedSide baseline;
    ComparedSide candidate;
};

struct GateReport {
    Gate gate = Gate::Pass;
    std::string reason;
};
GateReport gate_report(const Options & options, const CompareResult & result);

std::string version_text();
std::string profile_summary(const Options & options, const ProfileResult & result);
std::string profile_json(const Options & options, const ProfileResult & result);
std::string compare_summary(const Options & options, const CompareResult & result);
std::string compare_json(const Options & options, const CompareResult & result);

// Chrome trace event format, for https://ui.perfetto.dev or chrome://tracing.
std::string trace_json(const Repetition & repetition, const std::vector<GpuSample> & gpu_samples);
// The prefill and the first decode steps, one lane per activity.
std::string timeline_svg(const Repetition & repetition, const std::string & subtitle);

}  // namespace arcspot
