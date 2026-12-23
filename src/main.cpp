#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "analysis.hpp"
#include "config.hpp"
#include "engine.hpp"
#include "gpu_monitor.hpp"
#include "report.hpp"

namespace {

using namespace arcspot;

void write_file(const std::filesystem::path & path, const std::string & content) {
    std::ofstream file(path, std::ios::binary);
    file << content;
    file.close();
    if (!file) {
        throw std::runtime_error("could not write " + path.string());
    }
    std::printf("Wrote %s\n", path.string().c_str());
}

// With every layer on the CPU the GPU is idle for most of the run, and a low
// clock is normal.
std::string monitored_gpu(const EngineInfo & info, const Config & config) {
    return config.gpu_layers > 0 ? info.first_gpu_pci_id : "";
}

void profile(const Options & options) {
    Engine engine(options.model_path, options.config, options.workload);
    GpuMonitor monitor(monitored_gpu(engine.info(), options.config));
    for (int i = 0; i < options.warmup; ++i) {
        engine.run(false);
    }

    ProfileResult result;
    result.info = engine.info();
    // Recorded and unrecorded repetitions alternate, so that drift in the
    // machine's speed affects both the same way.
    std::vector<double> costs;
    for (int i = 0; i < options.repetitions; ++i) {
        const auto seconds = [](const Repetition & r) { return r.prefill.seconds() + r.decode_seconds(); };
        if (i % 2 == 0) {
            result.unrecorded.push_back(engine.run(false));
            result.recorded.push_back(engine.run(true));
        } else {
            result.recorded.push_back(engine.run(true));
            result.unrecorded.push_back(engine.run(false));
        }
        costs.push_back(seconds(result.recorded.back()) / seconds(result.unrecorded.back()) - 1);
        accumulate(result.prefill, result.recorded.back().trace, {result.recorded.back().prefill});
        accumulate(result.decode, result.recorded.back().trace, result.recorded.back().steps);
    }
    result.recording_cost = median(costs);
    result.gpu_samples = monitor.stop();
    std::vector<TimeRange> work;
    for (const auto * repetitions : {&result.recorded, &result.unrecorded}) {
        for (const auto & repetition : *repetitions) {
            work.push_back({repetition.prefill.start_ns, repetition.end_ns()});
        }
    }
    result.gpu_clock = summarize_clock(result.gpu_samples, work, monitor.limits());

    const bool gpu = std::any_of(result.info.devices.begin(), result.info.devices.end(),
                                 [](const DeviceInfo & device) {
                                     return device.type.find("gpu") != std::string::npos;
                                 });
    result.prefill_bottleneck =
        find_bottleneck(result.prefill, options.config, result.info.layers, gpu, true);
    result.decode_bottleneck =
        find_bottleneck(result.decode, options.config, result.info.layers, gpu, false);

    std::printf("%s\n", profile_summary(options, result).c_str());
    const std::filesystem::path directory(options.output_dir);
    std::filesystem::create_directories(directory);
    write_file(directory / "profile.json", profile_json(options, result));
    write_file(directory / "trace.json", trace_json(result.recorded.back(), result.gpu_samples));
    write_file(directory / "timeline.svg",
               timeline_svg(result.recorded.back(),
                            result.info.model_description + ", " + to_string(options.config)));
}

void run_side(const Options & options, const std::string & model_path, const Config & config,
              ComparedSide & side) {
    // Loading again each round also covers differences between loads.
    Engine engine(model_path, config, options.workload);
    GpuMonitor monitor(monitored_gpu(engine.info(), config));
    std::vector<TimeRange> work;
    for (int i = 0; i < options.warmup; ++i) {
        engine.run(false);
    }
    std::vector<double> prefill, decode, total;
    for (int i = 0; i < options.repetitions; ++i) {
        const auto repetition = engine.run(false);
        work.push_back({repetition.prefill.start_ns, repetition.end_ns()});
        const auto speed = speeds(repetition, config, options.workload);
        prefill.push_back(speed.prefill_tokens_per_second);
        decode.push_back(speed.decode_tokens_per_second);
        total.push_back(speed.total_tokens_per_second);
    }
    side.rounds.push_back({median(prefill), median(decode), median(total)});
    side.gpu_clocks.push_back(summarize_clock(monitor.stop(), work, monitor.limits()));
    side.info = engine.info();
}

// Returns the exit code.
int compare(const Options & options) {
    CompareResult result;
    const auto baseline = [&] {
        run_side(options, options.model_path, options.baseline, result.baseline);
    };
    const auto candidate = [&] {
        const auto & model = options.candidate_model_path;
        run_side(options, model.empty() ? options.model_path : model, options.candidate,
                 result.candidate);
    };
    for (int round = 0; round < options.rounds; ++round) {
        // The order flips every round, so that neither side always runs first.
        if (round % 2 == 0) {
            baseline();
            candidate();
        } else {
            candidate();
            baseline();
        }
        std::fprintf(stderr, "round %d of %d done\n", round + 1, options.rounds);
    }
    std::printf("%s\n", compare_summary(options, result).c_str());
    const std::filesystem::path directory(options.output_dir);
    std::filesystem::create_directories(directory);
    write_file(directory / "compare.json", compare_json(options, result));

    if (options.max_slowdown_percent > 0) {
        switch (gate_report(options, result).gate) {
            case Gate::Pass: return 0;
            case Gate::Fail: return 3;
            case Gate::Inconclusive: return 4;
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const auto options = parse_options({argv + 1, argv + argc});
        if (options.command == Command::Help) {
            std::printf("%s", usage().c_str());
            return 0;
        }
        if (options.command == Command::Version) {
            std::printf("%s", version_text().c_str());
            return 0;
        }
        initialize_runtime();
        if (options.command == Command::Profile) {
            profile(options);
            return 0;
        }
        return compare(options);
    } catch (const UsageError & error) {
        std::fprintf(stderr, "error: %s\nRun with --help to see the options.\n", error.what());
        return 2;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
