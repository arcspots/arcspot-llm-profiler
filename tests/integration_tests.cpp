// Runs a real model through the hooks and checks that the recording is
// consistent. With --expect-gpu the first run must also have used a GPU.

#include <cstdio>
#include <exception>
#include <string>

#include "analysis.hpp"
#include "check.hpp"
#include "engine.hpp"

using namespace arcspot;

namespace {

int count(const Trace & trace, Activity activity) {
    int total = 0;
    for (const auto & span : trace.spans) {
        total += span.activity == activity ? 1 : 0;
    }
    return total;
}

void check_consistent(const Repetition & repetition) {
    const auto & spans = repetition.trace.spans;
    CHECK(!spans.empty());
    for (std::size_t i = 0; i < spans.size(); ++i) {
        CHECK(spans[i].end_ns >= spans[i].start_ns);
        CHECK(i == 0 || spans[i].start_ns >= spans[i - 1].end_ns);
    }
    Breakdown total;
    accumulate(total, repetition.trace, {repetition.prefill});
    accumulate(total, repetition.trace, repetition.steps);
    CHECK(total.other_seconds >= 0);
    CHECK(total.gpu_window_seconds <= total.wall_seconds);
}

void test_run(const std::string & model, const Config & config, bool expect_gpu) {
    const Workload workload{40, 5};
    Engine engine(model, config, workload);

    const auto plain = engine.run(false);
    CHECK(plain.trace.spans.empty());

    const auto recorded = engine.run(true);
    CHECK(recorded.steps.size() == 4);
    CHECK(recorded.ttft_seconds > 0);
    CHECK(recorded.ttft_seconds <= recorded.prefill.seconds());
    CHECK(count(recorded.trace, Activity::Sampling) >= 5);
    check_consistent(recorded);

    if (expect_gpu) {
        CHECK(count(recorded.trace, Activity::GpuSubmit) >= 5);
        CHECK(count(recorded.trace, Activity::GpuWait) >= 5);
        CHECK(count(recorded.trace, Activity::Transfer) > 0);
        CHECK(recorded.trace.gpu_windows.size() >= 5);
        CHECK(engine.info().kv_gpu_bytes > 0);
    } else {
        CHECK(count(recorded.trace, Activity::CpuCompute) >= 5);
        CHECK(engine.info().kv_host_bytes > 0);
    }
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: integration-tests MODEL.gguf [--expect-gpu]\n");
        return 2;
    }
    try {
        initialize_runtime();
        const std::string model = argv[1];
        if (argc > 2 && std::string(argv[2]) == "--expect-gpu") {
            test_run(model, parse_config("gpu-layers=99,threads=2"), true);
            // One layer on each side forces copies between the devices.
            test_run(model, parse_config("gpu-layers=2,threads=2,parallel=2,ubatch=16"), true);
        } else {
            test_run(model, parse_config("threads=2"), false);
            test_run(model, parse_config("threads=2,parallel=3,ubatch=16,kv-type=q8_0"), false);
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
