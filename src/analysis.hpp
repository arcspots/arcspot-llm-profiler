#pragma once

#include <array>
#include <string>
#include <vector>

#include "config.hpp"
#include "engine.hpp"
#include "tracer.hpp"

namespace arcspot {

double median(std::vector<double> values);

// Where the wall time of a set of phases went. The activities never overlap,
// so they add up to the wall time together with `other`.
struct Breakdown {
    double wall_seconds = 0;
    std::array<double, kActivityCount> activity_seconds{};
    double other_seconds = 0;  // graph building, scheduling and everything unrecorded
    double gpu_window_seconds = 0;
    std::uint64_t transfer_bytes = 0;

    double seconds(Activity activity) const {
        return activity_seconds[static_cast<std::size_t>(activity)];
    }
};
void accumulate(Breakdown & breakdown, const Trace & trace, const std::vector<Phase> & phases);

struct Bottleneck {
    std::string name;
    double share = 0;          // of the wall time
    double speedup_limit = 0;  // if this part took no time at all (Amdahl's law)
    std::string explanation;
    std::string next_experiment;
};
Bottleneck find_bottleneck(const Breakdown & breakdown, const Config & config, int layers,
                           bool gpu_available, bool prefill);

// Mean speedup of paired rounds with a 95% confidence interval.
struct Speedup {
    double mean = 1;
    double low = 1;
    double high = 1;
    std::string verdict() const;  // "faster", "slower" or "inconclusive"
};
Speedup paired_speedup(const std::vector<double> & baseline, const std::vector<double> & candidate);

// Whether a candidate may be this much slower. Passing needs evidence as much
// as failing does: a noisy measurement is inconclusive, not a pass.
enum class Gate { Pass, Fail, Inconclusive };
Gate check_gate(const Speedup & speedup, double max_slowdown_percent);

}  // namespace arcspot
