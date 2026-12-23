#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "analysis.hpp"
#include "check.hpp"
#include "config.hpp"
#include "gpu_monitor.hpp"
#include "report.hpp"

using namespace arcspot;

namespace {

bool near(double a, double b) { return std::fabs(a - b) < 1e-6; }

template <typename Function>
bool rejects(Function function) {
    try {
        function();
    } catch (const UsageError &) {
        return true;
    }
    return false;
}

// 100 ms of prefill and one 10 ms decode step.
Repetition example() {
    constexpr std::int64_t ms = 1'000'000;
    Repetition r;
    r.prefill = {0, 100 * ms};
    r.steps = {{100 * ms, 110 * ms}};
    r.trace.spans = {
        {Activity::CpuCompute, 10 * ms, 30 * ms, "CPU", 5, 0},
        {Activity::Transfer, 30 * ms, 35 * ms, "GPU0", 0, 4096},
        {Activity::GpuSubmit, 35 * ms, 40 * ms, "GPU0", 9, 0},
        {Activity::GpuWait, 40 * ms, 90 * ms, "GPU0", 0, 0},
        {Activity::Sampling, 95 * ms, 100 * ms, "CPU", 0, 0},
        {Activity::CpuCompute, 101 * ms, 109 * ms, "CPU", 5, 0},
    };
    r.trace.gpu_windows = {{35 * ms, 90 * ms, "GPU0"}};
    return r;
}

void test_config() {
    const auto config = parse_config("gpu-layers=12,kv-type=q8_0,kv-offload=0");
    CHECK(config.gpu_layers == 12);
    CHECK(config.kv_type == "q8_0");
    CHECK(!config.kv_offload);
    CHECK(config.ubatch == 512);
    CHECK(rejects([] { parse_config("gpu-layers"); }));
    CHECK(rejects([] { parse_config("gpu-layers=x"); }));
    CHECK(rejects([] { parse_config("speed=1"); }));
    CHECK(rejects([] { parse_config("ubatch=2,parallel=4"); }));

    CHECK(parse_options({}).command == Command::Help);
    CHECK(parse_options({"--version"}).command == Command::Version);
    CHECK(rejects([] { parse_options({"profile"}); }));
    CHECK(rejects([] { parse_options({"compare", "--model", "m", "--baseline", "threads=1"}); }));
    CHECK(rejects([] { parse_options({"profile", "--model", "m", "--rounds", "5"}); }));
    const auto options = parse_options({"compare", "--model", "m", "--baseline", "threads=1",
                                        "--candidate", "threads=2", "--metric", "prefill"});
    CHECK(options.candidate.threads == 2);
    CHECK(options.metric == Metric::Prefill);
}

void test_breakdown() {
    const auto repetition = example();
    Breakdown prefill;
    accumulate(prefill, repetition.trace, {repetition.prefill});
    CHECK(near(prefill.wall_seconds, 0.100));
    CHECK(near(prefill.seconds(Activity::CpuCompute), 0.020));
    CHECK(near(prefill.seconds(Activity::GpuWait), 0.050));
    CHECK(near(prefill.other_seconds, 0.015));
    CHECK(near(prefill.gpu_window_seconds, 0.055));
    CHECK(prefill.transfer_bytes == 4096);

    const auto gpu = find_bottleneck(prefill, parse_config("gpu-layers=99"), 24, true, true);
    CHECK(gpu.name == "GPU wait");
    CHECK(near(gpu.share, 0.5));
    CHECK(near(gpu.speedup_limit, 2.0));

    Breakdown decode;
    accumulate(decode, repetition.trace, repetition.steps);
    CHECK(near(decode.wall_seconds, 0.010));
    const auto partial = find_bottleneck(decode, parse_config("gpu-layers=8"), 24, true, false);
    CHECK(partial.name == "CPU compute");
    CHECK(partial.next_experiment.find("gpu-layers") != std::string::npos);
    const auto cpu_only = find_bottleneck(decode, {}, 24, false, false);
    CHECK(cpu_only.next_experiment.find("threads") != std::string::npos);
}

void test_speedup() {
    CHECK(near(median({3, 1, 2}), 2));
    CHECK(near(median({4, 1, 2, 3}), 2.5));

    const auto same = paired_speedup({10, 20, 40}, {20, 40, 80});
    CHECK(near(same.mean, 2) && near(same.low, 2) && near(same.high, 2));
    CHECK(same.verdict() == "faster");

    // Log ratios ln 2, ln 1 and ln 4: mean ln 2, standard error ln 2 / sqrt 3.
    const auto noisy = paired_speedup({1, 1, 1}, {2, 1, 4});
    CHECK(near(noisy.mean, 2));
    CHECK(near(noisy.low, std::exp(std::log(2.0) * (1 - 4.303 / std::sqrt(3.0)))));
    CHECK(noisy.verdict() == "inconclusive");
    CHECK(paired_speedup({4, 4, 4}, {2, 2.1, 2}).verdict() == "slower");
}

void test_gate() {
    CHECK(check_gate({1.00, 0.97, 1.03}, 5) == Gate::Pass);
    CHECK(check_gate({0.97, 0.96, 0.98}, 5) == Gate::Pass);  // slower, but within the limit
    CHECK(check_gate({0.90, 0.88, 0.92}, 5) == Gate::Fail);
    CHECK(check_gate({0.96, 0.90, 1.02}, 5) == Gate::Inconclusive);

    const std::vector<std::string> base = {"compare", "--model", "m", "--baseline", "threads=2"};
    const auto parse = [&](std::vector<std::string> extra) {
        extra.insert(extra.begin(), base.begin(), base.end());
        return parse_options(extra);
    };
    auto options = parse({"--candidate-model", "other", "--max-slowdown", "2.5"});
    CHECK(options.candidate.threads == 2);
    CHECK(near(options.max_slowdown_percent, 2.5));
    for (const char * wrong : {"0", "-1", "100", "nan", "5%", ""}) {
        CHECK(rejects([&] { parse({"--candidate", "threads=1", "--max-slowdown", wrong}); }));
    }

    CompareResult result;
    result.baseline.rounds = {{0, 100, 0}, {0, 101, 0}, {0, 99, 0}};
    result.candidate.rounds = {{0, 80, 0}, {0, 81, 0}, {0, 79, 0}};
    CHECK(gate_report(options, result).gate == Gate::Fail);
    // A low clock on one side only makes the comparison unfair.
    GpuClock low;
    low.warning = "low";
    result.candidate.gpu_clocks = {low};
    CHECK(gate_report(options, result).gate == Gate::Inconclusive);
    result.baseline.gpu_clocks = {low};
    CHECK(gate_report(options, result).gate == Gate::Fail);

    // One warning per side, with the highest temperature of its rounds.
    result.baseline.gpu_clocks[0].temperature_max_c = 61;
    low.temperature_max_c = 67;
    low.limits = {"software power limit"};
    result.baseline.gpu_clocks.push_back(low);
    for (auto * side : {&result.baseline, &result.candidate}) {
        for (auto & round : side->rounds) {
            round.prefill_tokens_per_second = round.total_tokens_per_second = 1;
        }
    }
    const auto text = compare_summary(options, result);
    CHECK(text.find("(baseline, 2 of 2 rounds)") != std::string::npos);
    CHECK(text.find("software power limit. Highest temperature: 67 C") != std::string::npos);
}

void test_speeds() {
    const auto speed = speeds(example(), parse_config("parallel=2"), {50, 2});
    CHECK(near(speed.prefill_tokens_per_second, 1000));
    CHECK(near(speed.decode_tokens_per_second, 200));
    CHECK(near(speed.total_tokens_per_second, 4 / 0.110));
}

void test_outputs() {
    const auto repetition = example();
    const auto trace = trace_json(repetition, {{50 * 1'000'000, 1354, 3504, 60, 0}});
    CHECK(trace.find("\"core\": 1354") != std::string::npos);
    CHECK(trace.find("\"Decode step 1\"") != std::string::npos);
    CHECK(trace.find("\"GPU0 busy (upper bound)\"") != std::string::npos);
    CHECK(trace.find("\"bytes\": 4096") != std::string::npos);

    const auto svg = timeline_svg(repetition, "a < b");
    CHECK(svg.find("a &lt; b") != std::string::npos);
    CHECK(svg.find("GPU wait (GPU0): 50.00 ms") != std::string::npos);
    CHECK(svg.find(">80 ms</text>") != std::string::npos);
    CHECK(svg.find("nan") == std::string::npos);
}

void test_clock() {
    const std::vector<TimeRange> work = {{100, 200}};
    const GpuLimits limits{1911, 3504};

    // Low values outside the measured work do not count.
    const auto normal =
        summarize_clock({{50, 139, 405, 40, 1}, {120, 1354, 3504, 63, 0}, {150, 1354, 3504, 64, 0}},
                        work, limits);
    CHECK(normal.samples == 2);
    CHECK(near(normal.core_min_mhz, 1354));
    CHECK(near(normal.temperature_max_c, 64));
    CHECK(normal.warning.empty() && normal.limits.empty());

    const auto low_memory = summarize_clock({{120, 1354, 810, 56, 1}}, work, limits);
    CHECK(low_memory.warning.find("810 of 3504") != std::string::npos);
    CHECK(low_memory.limits.empty());

    const auto dropped =
        summarize_clock({{50, 1354, 3504, 56, 0}, {120, 900, 3504, 90, 0x20}}, work, limits);
    CHECK(dropped.warning.find("900 MHz after reaching 1354") != std::string::npos);
    CHECK(dropped.limits.size() == 1);

    // Measured on the laptop: 83% of the peak, with the power limit active.
    const auto limited =
        summarize_clock({{50, 1354, 3504, 60, 0}, {120, 1126, 3504, 61, 0x4}}, work, limits);
    CHECK(limited.warning.find("held the GPU core at 1126") != std::string::npos);
    const auto unlimited =
        summarize_clock({{50, 1354, 3504, 60, 0}, {120, 1126, 3504, 61, 0x1}}, work, limits);
    CHECK(unlimited.warning.empty());

    CHECK(summarize_clock({}, work, limits).samples == 0);

    ProfileResult result;
    result.unrecorded = {example()};
    result.prefill.wall_seconds = result.decode.wall_seconds = 1;
    result.gpu_clock = low_memory;
    const auto warned = profile_summary({}, result);
    CHECK(warned.find("driver: none. Highest temperature: 56 C") != std::string::npos);
    result.gpu_clock = normal;
    CHECK(profile_summary({}, result).find("WARNING") == std::string::npos);
}

void test_monitor(const std::string & library) {
    CHECK(!GpuMonitor("", library).available());
    CHECK(!GpuMonitor("0000:02:00.0", library).available());
    CHECK(!GpuMonitor("0000:01:00.0", "missing-library").available());

    GpuMonitor monitor("0000:01:00.0", library);
    CHECK(monitor.available());
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    const auto samples = monitor.stop();
    CHECK(samples.size() >= 5);
    const auto clock = summarize_clock(samples, {{0, now_ns()}}, monitor.limits());
    CHECK(near(clock.core_max_mhz, 1911));
    CHECK(near(clock.core_peak_mhz, 1354));
    CHECK(near(clock.memory_median_mhz, 810));
    CHECK(clock.limits.size() == 1);
    CHECK(!clock.warning.empty());
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: unit-tests FAKE_NVML_LIBRARY\n");
        return 2;
    }
    test_clock();
    test_monitor(argv[1]);
    test_config();
    test_breakdown();
    test_speedup();
    test_gate();
    test_speeds();
    test_outputs();
    return failures == 0 ? 0 : 1;
}
