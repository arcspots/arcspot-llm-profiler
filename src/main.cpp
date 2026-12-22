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

void profile(const Options & options) {
    Engine engine(options.model_path, options.config, options.workload);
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
    write_file(directory / "trace.json", trace_json(result.recorded.back()));
    write_file(directory / "timeline.svg",
               timeline_svg(result.recorded.back(),
                            result.info.model_description + ", " + to_string(options.config)));
}

void run_side(const Options & options, const Config & config, ComparedSide & side) {
    // Loading again each round also covers differences between loads.
    Engine engine(options.model_path, config, options.workload);
    for (int i = 0; i < options.warmup; ++i) {
        engine.run(false);
    }
    std::vector<double> prefill, decode, total;
    for (int i = 0; i < options.repetitions; ++i) {
        const auto speed = speeds(engine.run(false), config, options.workload);
        prefill.push_back(speed.prefill_tokens_per_second);
        decode.push_back(speed.decode_tokens_per_second);
        total.push_back(speed.total_tokens_per_second);
    }
    side.rounds.push_back({median(prefill), median(decode), median(total)});
    side.info = engine.info();
}

void compare(const Options & options) {
    CompareResult result;
    for (int round = 0; round < options.rounds; ++round) {
        // The order flips every round, so that neither side always runs first.
        if (round % 2 == 0) {
            run_side(options, options.baseline, result.baseline);
            run_side(options, options.candidate, result.candidate);
        } else {
            run_side(options, options.candidate, result.candidate);
            run_side(options, options.baseline, result.baseline);
        }
        std::fprintf(stderr, "round %d of %d done\n", round + 1, options.rounds);
    }
    std::printf("%s\n", compare_summary(options, result).c_str());
    const std::filesystem::path directory(options.output_dir);
    std::filesystem::create_directories(directory);
    write_file(directory / "compare.json", compare_json(options, result));
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const auto options = parse_options({argv + 1, argv + argc});
        if (options.command == Command::Help) {
            std::printf("%s", usage().c_str());
            return 0;
        }
        initialize_runtime();
        if (options.command == Command::Profile) {
            profile(options);
        } else {
            compare(options);
        }
        return 0;
    } catch (const UsageError & error) {
        std::fprintf(stderr, "error: %s\nRun with --help to see the options.\n", error.what());
        return 2;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
