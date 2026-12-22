#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace arcspot {

struct GpuSample {
    std::int64_t time_ns = 0;
    unsigned core_mhz = 0;
    unsigned memory_mhz = 0;
    unsigned temperature_c = 0;
    unsigned long long limits = 0;  // NVML clock event reasons
};

// What the GPU did during the measured work.
struct GpuClock {
    std::size_t samples = 0;
    double core_median_mhz = 0;
    double core_min_mhz = 0;
    double core_peak_mhz = 0;  // highest value seen since monitoring started
    double core_max_mhz = 0;   // highest value the driver reports for the device
    double memory_median_mhz = 0;
    double memory_min_mhz = 0;
    double memory_max_mhz = 0;
    double temperature_max_c = 0;
    std::vector<std::string> limits;  // reasons the driver gave for lowering the clock
    std::string warning;              // empty if the clock looks normal
};

struct TimeRange {
    std::int64_t start_ns = 0;
    std::int64_t end_ns = 0;
};

struct GpuLimits {
    unsigned core_max_mhz = 0;
    unsigned memory_max_mhz = 0;
};
GpuClock summarize_clock(const std::vector<GpuSample> & samples, const std::vector<TimeRange> & work,
                         const GpuLimits & limits);

// Samples an NVIDIA GPU on its own thread through NVML, which ships with the
// driver. NVML is loaded at run time: without it, or without a matching GPU,
// the monitor is simply not available.
class GpuMonitor {
public:
    // `library` replaces the driver's NVML in the tests.
    explicit GpuMonitor(const std::string & pci_id, const std::string & library = "");
    ~GpuMonitor();
    GpuMonitor(const GpuMonitor &) = delete;
    GpuMonitor & operator=(const GpuMonitor &) = delete;

    bool available() const { return nvml_ != nullptr; }
    const GpuLimits & limits() const { return limits_; }

    // Stops sampling and returns everything seen so far.
    std::vector<GpuSample> stop();

private:
    struct Nvml;
    GpuSample sample() const;

    std::unique_ptr<Nvml> nvml_;
    GpuLimits limits_;
    std::vector<GpuSample> samples_;
    std::atomic<bool> stopping_{false};
    std::thread thread_;
};

}  // namespace arcspot
