#include "report.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <ctime>

#include "json.hpp"
#include "memory.hpp"

namespace arcspot {
namespace {

#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
std::string format(const char * pattern, ...) {
    char buffer[512];
    va_list args;
    va_start(args, pattern);
    std::vsnprintf(buffer, sizeof(buffer), pattern, args);
    va_end(args);
    return buffer;
}

double mib(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

std::string utc_timestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm parts{};
#if defined(_WIN32)
    gmtime_s(&parts, &now);
#else
    gmtime_r(&now, &parts);
#endif
    char text[32];
    std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &parts);
    return text;
}

double median_speed(const std::vector<Speeds> & rounds, Metric metric) {
    std::vector<double> values;
    for (const auto & round : rounds) {
        values.push_back(round.get(metric));
    }
    return median(values);
}

std::vector<double> speed_list(const std::vector<Speeds> & rounds, Metric metric) {
    std::vector<double> values;
    for (const auto & round : rounds) {
        values.push_back(round.get(metric));
    }
    return values;
}

void write_config(JsonWriter & json, const Config & config, const EngineInfo & info) {
    json.begin_object();
    json.field("gpu_layers", config.gpu_layers);
    json.field("threads", info.threads);
    json.field("ubatch", config.ubatch);
    json.field("parallel", config.parallel);
    json.field("kv_type", config.kv_type);
    json.key("kv_offload");
    json.value(config.kv_offload ? 1 : 0);
    json.field("kv_cache_host_bytes", info.kv_host_bytes);
    json.field("kv_cache_gpu_bytes", info.kv_gpu_bytes);
    json.field("model_gpu_bytes", info.model_gpu_bytes);
    json.end_object();
}

void write_model(JsonWriter & json, const EngineInfo & info) {
    json.begin_object();
    json.field("file", info.model_file);
    json.field("description", info.model_description);
    json.field("size_bytes", info.model_bytes);
    json.field("layers", info.layers);
    json.end_object();
}

void write_environment(JsonWriter & json, const Options & options, const EngineInfo & info) {
    json.field("created_at", utc_timestamp());
    json.field("profiler_version", ARCSPOT_VERSION);
    json.field("llama_cpp_commit", ARCSPOT_LLAMA_COMMIT);
    json.field("build_type", ARCSPOT_BUILD_TYPE);
    json.field("hardware", options.hardware);
    json.key("devices");
    json.begin_array();
    for (const auto & device : info.devices) {
        json.begin_object();
        json.field("name", device.name);
        json.field("description", device.description);
        json.field("type", device.type);
        json.end_object();
    }
    json.end_array();
    json.key("model");
    write_model(json, info);
    json.key("workload");
    json.begin_object();
    json.field("prompt_tokens", options.workload.prompt_tokens);
    json.field("gen_tokens", options.workload.gen_tokens);
    json.field("warmup", options.warmup);
    json.field("repetitions", options.repetitions);
    json.end_object();
}

void write_clock(JsonWriter & json, const GpuClock & clock) {
    if (clock.samples == 0) {
        json.null();
        return;
    }
    json.begin_object();
    json.field("samples", clock.samples);
    json.field("core_median_mhz", clock.core_median_mhz);
    json.field("core_min_mhz", clock.core_min_mhz);
    json.field("core_max_mhz", clock.core_max_mhz);
    json.field("memory_median_mhz", clock.memory_median_mhz);
    json.field("memory_min_mhz", clock.memory_min_mhz);
    json.field("memory_max_mhz", clock.memory_max_mhz);
    json.field("temperature_max_c", clock.temperature_max_c);
    json.key("limits");
    json.begin_array();
    for (const auto & limit : clock.limits) {
        json.value(limit);
    }
    json.end_array();
    json.key("warning");
    if (clock.warning.empty()) {
        json.null();
    } else {
        json.value(clock.warning);
    }
    json.end_object();
}

std::string limit_list(const GpuClock & clock) {
    std::string text;
    for (const auto & limit : clock.limits) {
        text += (text.empty() ? "" : ", ") + limit;
    }
    return text.empty() ? "none" : text;
}

std::string warning_text(const std::string & where, const GpuClock & clock) {
    std::string text = "WARNING" + where + ": " + clock.warning + ".\n";
    // On battery the driver can report a thermal limit on a cool GPU, so the
    // temperature is printed next to it.
    text += format("  Limits reported by the driver: %s. Highest temperature: %.0f C.\n",
                   limit_list(clock).c_str(), clock.temperature_max_c);
    text += "  Check that a laptop is plugged in, and the driver's power management mode.\n";
    return text;
}

int slow_clock_rounds(const ComparedSide & side) {
    int count = 0;
    for (const auto & clock : side.gpu_clocks) {
        count += clock.warning.empty() ? 0 : 1;
    }
    return count;
}

const char * gate_name(Gate gate) {
    switch (gate) {
        case Gate::Pass: return "pass";
        case Gate::Fail: return "fail";
        case Gate::Inconclusive: return "inconclusive";
    }
    return "unknown";
}

// Warns once per side instead of once per round: the text of the first slow
// round, with the limits and the highest temperature of all of them.
std::string side_warning(const char * name, const ComparedSide & side) {
    GpuClock merged;
    for (const auto & clock : side.gpu_clocks) {
        if (clock.warning.empty()) {
            continue;
        }
        if (merged.warning.empty()) {
            merged.warning = clock.warning;
        }
        merged.temperature_max_c = std::max(merged.temperature_max_c, clock.temperature_max_c);
        for (const auto & limit : clock.limits) {
            if (std::find(merged.limits.begin(), merged.limits.end(), limit) == merged.limits.end()) {
                merged.limits.push_back(limit);
            }
        }
    }
    if (merged.warning.empty()) {
        return "";
    }
    return warning_text(format(" (%s, %d of %zu rounds)", name, slow_clock_rounds(side),
                               side.gpu_clocks.size()),
                        merged);
}

void write_clocks(JsonWriter & json, const std::vector<GpuClock> & clocks) {
    json.begin_array();
    for (const auto & clock : clocks) {
        write_clock(json, clock);
    }
    json.end_array();
}

void write_phase(JsonWriter & json, const Breakdown & breakdown, const Bottleneck & bottleneck) {
    json.begin_object();
    json.field("wall_seconds", breakdown.wall_seconds);
    json.key("activity_seconds");
    json.begin_object();
    for (int i = 0; i < kActivityCount; ++i) {
        const auto activity = static_cast<Activity>(i);
        json.field(activity_name(activity), breakdown.seconds(activity));
    }
    json.field("Runtime overhead", breakdown.other_seconds);
    json.end_object();
    json.field("gpu_window_seconds", breakdown.gpu_window_seconds);
    json.field("transfer_bytes", breakdown.transfer_bytes);
    json.key("bottleneck");
    json.begin_object();
    json.field("name", bottleneck.name);
    json.field("share", bottleneck.share);
    json.field("speedup_limit", bottleneck.speedup_limit);
    json.field("explanation", bottleneck.explanation);
    json.field("next_experiment", bottleneck.next_experiment);
    json.end_object();
    json.end_object();
}

std::string phase_summary(const char * title, const Breakdown & breakdown,
                          const Bottleneck & bottleneck) {
    std::string text = format("\n%s\n", title);
    const auto line = [&](const char * name, double seconds) {
        const double share = seconds / breakdown.wall_seconds;
        text += format("  %-17s %5.1f%%  %s\n", name, share * 100,
                       std::string(static_cast<std::size_t>(std::max(0.0, share) * 40 + 0.5), '#').c_str());
    };
    for (int i = 0; i < kActivityCount; ++i) {
        const auto activity = static_cast<Activity>(i);
        line(activity_name(activity), breakdown.seconds(activity));
    }
    line("Runtime overhead", breakdown.other_seconds);
    text += format("  Bottleneck: %s (%.0f%% of the time)\n", bottleneck.name.c_str(),
                   bottleneck.share * 100);
    text += "    " + bottleneck.explanation + "\n";
    text += format("    If this part took no time at all, the phase would be %.1fx faster.\n",
                   bottleneck.speedup_limit);
    text += "    Next experiment: " + bottleneck.next_experiment + "\n";
    return text;
}

void write_repetitions(JsonWriter & json, const std::vector<Repetition> & repetitions) {
    json.begin_array();
    for (const auto & repetition : repetitions) {
        std::vector<double> steps;
        for (const auto & step : repetition.steps) {
            steps.push_back(step.seconds());
        }
        json.begin_object();
        json.field("ttft_seconds", repetition.ttft_seconds);
        json.field("prefill_seconds", repetition.prefill.seconds());
        json.field("step_seconds", steps);
        json.end_object();
    }
    json.end_array();
}

}  // namespace

std::string version_text() {
    return "arcspot-llm-profiler " ARCSPOT_VERSION " (llama.cpp " ARCSPOT_LLAMA_COMMIT ")\n";
}

std::string profile_summary(const Options & options, const ProfileResult & result) {
    std::vector<Speeds> all;
    std::vector<double> ttft;
    for (const auto & repetition : result.unrecorded) {
        all.push_back(speeds(repetition, options.config, options.workload));
        ttft.push_back(repetition.ttft_seconds);
    }
    std::string text = result.info.model_description + ", " + to_string(options.config) + "\n";
    text += format("  Time to first token  %.1f ms\n", median(ttft) * 1000);
    text += format("  Prefill              %.1f tokens/s\n", median_speed(all, Metric::Prefill));
    text += format("  Decode               %.1f tokens/s\n", median_speed(all, Metric::Decode));
    text += format("  KV cache             %.1f MiB in main memory, %.1f MiB on the GPU\n",
                   mib(result.info.kv_host_bytes), mib(result.info.kv_gpu_bytes));
    text += format("  Cost of recording    %+.1f%%\n", result.recording_cost * 100);
    const auto & clock = result.gpu_clock;
    if (clock.samples > 0) {
        text += format("  GPU clock            core %.0f MHz, memory %.0f of %.0f MHz, at most %.0f C\n",
                       clock.core_median_mhz, clock.memory_median_mhz, clock.memory_max_mhz,
                       clock.temperature_max_c);
        text += "  GPU limits           " + limit_list(clock) + "\n";
    }
    if (!clock.warning.empty()) {
        text += "\n" + warning_text("", clock);
    }
    text += phase_summary("Prefill: where the time goes", result.prefill, result.prefill_bottleneck);
    text += phase_summary("Decode: where the time goes", result.decode, result.decode_bottleneck);
    return text;
}

std::string profile_json(const Options & options, const ProfileResult & result) {
    JsonWriter json;
    json.begin_object();
    json.field("schema", "arcspot-profile/1");
    write_environment(json, options, result.info);
    json.key("config");
    write_config(json, options.config, result.info);
    json.field("peak_resident_bytes", process_memory().peak_resident_bytes);
    json.field("recording_cost", result.recording_cost);
    json.key("gpu_clock");
    write_clock(json, result.gpu_clock);
    json.key("prefill");
    write_phase(json, result.prefill, result.prefill_bottleneck);
    json.key("decode");
    write_phase(json, result.decode, result.decode_bottleneck);
    json.key("unrecorded_repetitions");
    write_repetitions(json, result.unrecorded);
    json.key("recorded_repetitions");
    write_repetitions(json, result.recorded);
    json.end_object();
    return json.str() + "\n";
}

GateReport gate_report(const Options & options, const CompareResult & result) {
    const auto speedup = paired_speedup(speed_list(result.baseline.rounds, options.metric),
                                        speed_list(result.candidate.rounds, options.metric));
    if (slow_clock_rounds(result.baseline) != slow_clock_rounds(result.candidate)) {
        return {Gate::Inconclusive, "the GPU clock was low in more rounds of one side than of the other"};
    }
    const auto gate = check_gate(speedup, options.max_slowdown_percent);
    const auto limit = format("%g%% slower", options.max_slowdown_percent);
    switch (gate) {
        case Gate::Pass: return {gate, "the candidate is at most " + limit};
        case Gate::Fail: return {gate, "the candidate is more than " + limit};
        case Gate::Inconclusive: break;
    }
    return {gate, "the interval includes " + limit + "; use more rounds or a quieter machine"};
}

std::string compare_summary(const Options & options, const CompareResult & result) {
    std::string text = "Baseline   " + to_string(options.baseline) + "\n";
    text += "Candidate  " + to_string(options.candidate) + "\n";
    if (!options.candidate_model_path.empty()) {
        text += "Models     " + result.baseline.info.model_file + " and " +
                result.candidate.info.model_file + "\n";
    }
    text += "\n";
    text += format("%-9s %12s %12s   %s\n", "tokens/s", "baseline", "candidate",
                   "speedup (95% interval)");
    for (const auto metric : {Metric::Prefill, Metric::Decode, Metric::Total}) {
        const auto speedup = paired_speedup(speed_list(result.baseline.rounds, metric),
                                            speed_list(result.candidate.rounds, metric));
        text += format("%-9s %12.1f %12.1f   %.2fx (%.2fx to %.2fx)%s\n", to_string(metric).c_str(),
                       median_speed(result.baseline.rounds, metric),
                       median_speed(result.candidate.rounds, metric), speedup.mean, speedup.low,
                       speedup.high, metric == options.metric ? "  <- verdict" : "");
    }
    const auto speedup = paired_speedup(speed_list(result.baseline.rounds, options.metric),
                                        speed_list(result.candidate.rounds, options.metric));
    const auto verdict = speedup.verdict();
    text += "\nVerdict on " + to_string(options.metric) + ": ";
    text += verdict == "inconclusive"
                ? "inconclusive, the interval includes 1x. Use more rounds or a quieter machine.\n"
                : "the candidate is " + verdict + ".\n";
    if (options.max_slowdown_percent > 0) {
        const auto report = gate_report(options, result);
        text += std::string("Gate: ") + gate_name(report.gate) + ", " + report.reason + ".\n";
    }
    text += side_warning("baseline", result.baseline) + side_warning("candidate", result.candidate);
    return text;
}

std::string compare_json(const Options & options, const CompareResult & result) {
    JsonWriter json;
    json.begin_object();
    json.field("schema", "arcspot-compare/1");
    write_environment(json, options, result.baseline.info);
    json.field("rounds", options.rounds);
    json.key("baseline");
    write_config(json, options.baseline, result.baseline.info);
    json.key("candidate");
    write_config(json, options.candidate, result.candidate.info);
    json.key("candidate_model");
    write_model(json, result.candidate.info);
    json.key("baseline_gpu_clocks");
    write_clocks(json, result.baseline.gpu_clocks);
    json.key("candidate_gpu_clocks");
    write_clocks(json, result.candidate.gpu_clocks);
    json.field("verdict_metric", to_string(options.metric));
    json.key("gate");
    if (options.max_slowdown_percent > 0) {
        const auto report = gate_report(options, result);
        json.begin_object();
        json.field("max_slowdown_percent", options.max_slowdown_percent);
        json.field("result", gate_name(report.gate));
        json.field("reason", report.reason);
        json.end_object();
    } else {
        json.null();
    }
    json.key("metrics");
    json.begin_object();
    for (const auto metric : {Metric::Prefill, Metric::Decode, Metric::Total}) {
        const auto baseline = speed_list(result.baseline.rounds, metric);
        const auto candidate = speed_list(result.candidate.rounds, metric);
        const auto speedup = paired_speedup(baseline, candidate);
        json.key(to_string(metric));
        json.begin_object();
        json.field("baseline_tokens_per_second", baseline);
        json.field("candidate_tokens_per_second", candidate);
        json.field("speedup", speedup.mean);
        json.field("speedup_low", speedup.low);
        json.field("speedup_high", speedup.high);
        json.field("verdict", speedup.verdict());
        json.end_object();
    }
    json.end_object();
    json.end_object();
    return json.str() + "\n";
}

std::string trace_json(const Repetition & repetition, const std::vector<GpuSample> & gpu_samples) {
    constexpr int host_lane = 1;
    constexpr int first_gpu_lane = 10;
    const auto origin = repetition.prefill.start_ns;
    std::vector<std::string> gpus;
    for (const auto & window : repetition.trace.gpu_windows) {
        if (std::find(gpus.begin(), gpus.end(), window.device) == gpus.end()) {
            gpus.push_back(window.device);
        }
    }

    JsonWriter json;
    json.begin_object();
    json.field("displayTimeUnit", "ms");
    json.key("traceEvents");
    json.begin_array();

    const auto name_lane = [&](int lane, const std::string & name) {
        json.begin_object();
        json.field("name", "thread_name");
        json.field("ph", "M");
        json.field("pid", 1);
        json.field("tid", lane);
        json.key("args");
        json.begin_object();
        json.field("name", name);
        json.end_object();
        json.end_object();
    };
    const auto event = [&](const std::string & name, int lane, std::int64_t start, std::int64_t end,
                           const Span * span) {
        json.begin_object();
        json.field("name", name);
        json.field("ph", "X");
        json.field("pid", 1);
        json.field("tid", lane);
        json.field("ts", static_cast<double>(start - origin) / 1000);
        json.field("dur", static_cast<double>(end - start) / 1000);
        if (span != nullptr) {
            json.key("args");
            json.begin_object();
            json.field("device", span->device);
            if (span->nodes > 0) json.field("nodes", span->nodes);
            if (span->bytes > 0) json.field("bytes", span->bytes);
            json.end_object();
        }
        json.end_object();
    };

    name_lane(host_lane, "Inference thread");
    for (std::size_t i = 0; i < gpus.size(); ++i) {
        name_lane(first_gpu_lane + static_cast<int>(i), gpus[i] + " busy (upper bound)");
    }
    event("Prefill", host_lane, repetition.prefill.start_ns, repetition.prefill.end_ns, nullptr);
    for (std::size_t i = 0; i < repetition.steps.size(); ++i) {
        event("Decode step " + std::to_string(i + 1), host_lane, repetition.steps[i].start_ns,
              repetition.steps[i].end_ns, nullptr);
    }
    for (const auto & span : repetition.trace.spans) {
        event(activity_name(span.activity), host_lane, span.start_ns, span.end_ns, &span);
    }
    for (const auto & window : repetition.trace.gpu_windows) {
        const auto lane = std::find(gpus.begin(), gpus.end(), window.device) - gpus.begin();
        event("GPU busy", first_gpu_lane + static_cast<int>(lane), window.start_ns, window.end_ns,
              nullptr);
    }
    for (const auto & sample : gpu_samples) {
        if (sample.time_ns < origin || sample.time_ns > repetition.end_ns()) {
            continue;
        }
        json.begin_object();
        json.field("name", "GPU clock (MHz)");
        json.field("ph", "C");
        json.field("pid", 1);
        json.field("ts", static_cast<double>(sample.time_ns - origin) / 1000);
        json.key("args");
        json.begin_object();
        json.field("core", sample.core_mhz);
        json.field("memory", sample.memory_mhz);
        json.end_object();
        json.end_object();
    }
    json.end_array();
    json.end_object();
    return json.str() + "\n";
}

}  // namespace arcspot
