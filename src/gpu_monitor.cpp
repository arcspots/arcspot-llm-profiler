#include "gpu_monitor.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "analysis.hpp"
#include "tracer.hpp"

namespace arcspot {
namespace {

constexpr auto kInterval = std::chrono::milliseconds(100);

struct LimitName {
    unsigned long long bit;
    const char * name;
};
// Idle (1), application clocks (2), sync boost (16) and display clocks (256)
// are settings, not limits that the hardware ran into.
constexpr LimitName kLimitNames[] = {
    {0x04, "software power limit"},   {0x08, "hardware slowdown"},
    {0x20, "software thermal limit"}, {0x40, "hardware thermal limit"},
    {0x80, "external power brake"},
};

class Library {
public:
    explicit Library(const std::string & path) {
#if defined(_WIN32)
        // The driver installs NVML in System32; searching only there avoids
        // loading a file of the same name from the current directory.
        handle_ = path.empty() ? LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)
                               : LoadLibraryA(path.c_str());
#else
        handle_ = dlopen(path.empty() ? "libnvidia-ml.so.1" : path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    }
    ~Library() {
        if (handle_ != nullptr) {
#if defined(_WIN32)
            FreeLibrary(handle_);
#else
            dlclose(handle_);
#endif
        }
    }
    Library(const Library &) = delete;
    Library & operator=(const Library &) = delete;

    template <typename Function>
    void find(Function *& function, const char * name) const {
#if defined(_WIN32)
        function = handle_ == nullptr
                       ? nullptr
                       : reinterpret_cast<Function *>(
                             reinterpret_cast<void *>(GetProcAddress(handle_, name)));
#else
        function = handle_ == nullptr ? nullptr : reinterpret_cast<Function *>(dlsym(handle_, name));
#endif
    }

private:
#if defined(_WIN32)
    HMODULE handle_ = nullptr;
#else
    void * handle_ = nullptr;
#endif
};

}  // namespace

// The few NVML functions the monitor needs, declared here so that the build
// does not depend on the CUDA toolkit. Every function returns 0 on success.
struct GpuMonitor::Nvml {
    using Device = void *;
    static constexpr int kClockCore = 0;
    static constexpr int kClockMemory = 2;

    explicit Nvml(const std::string & path) : library(path) {
        library.find(init, "nvmlInit_v2");
        library.find(shutdown, "nvmlShutdown");
        library.find(device_by_pci, "nvmlDeviceGetHandleByPciBusId_v2");
        library.find(clock, "nvmlDeviceGetClockInfo");
        library.find(max_clock, "nvmlDeviceGetMaxClockInfo");
        library.find(temperature, "nvmlDeviceGetTemperature");
        library.find(limits, "nvmlDeviceGetCurrentClocksEventReasons");
        if (limits == nullptr) {
            // The name before driver 535.
            library.find(limits, "nvmlDeviceGetCurrentClocksThrottleReasons");
        }
    }
    ~Nvml() {
        if (initialized) {
            shutdown();
        }
    }
    Nvml(const Nvml &) = delete;
    Nvml & operator=(const Nvml &) = delete;

    bool open(const std::string & pci_id) {
        if (init == nullptr || shutdown == nullptr || device_by_pci == nullptr || clock == nullptr ||
            max_clock == nullptr) {
            return false;
        }
        initialized = init() == 0;
        return initialized && device_by_pci(pci_id.c_str(), &device) == 0;
    }

    Library library;
    bool initialized = false;
    Device device = nullptr;
    int (*init)() = nullptr;
    int (*shutdown)() = nullptr;
    int (*device_by_pci)(const char *, Device *) = nullptr;
    int (*clock)(Device, int, unsigned *) = nullptr;
    int (*max_clock)(Device, int, unsigned *) = nullptr;
    int (*temperature)(Device, int, unsigned *) = nullptr;
    int (*limits)(Device, unsigned long long *) = nullptr;
};

GpuMonitor::GpuMonitor(const std::string & pci_id, const std::string & library) {
    if (pci_id.empty()) {
        return;
    }
    auto nvml = std::make_unique<Nvml>(library);
    if (!nvml->open(pci_id) ||
        nvml->max_clock(nvml->device, Nvml::kClockCore, &limits_.core_max_mhz) != 0 ||
        nvml->max_clock(nvml->device, Nvml::kClockMemory, &limits_.memory_max_mhz) != 0) {
        return;
    }
    nvml_ = std::move(nvml);
    thread_ = std::thread([this] {
        while (!stopping_) {
            const auto taken = sample();
            if (taken.core_mhz > 0) {
                samples_.push_back(taken);
            }
            std::this_thread::sleep_for(kInterval);
        }
    });
}

GpuMonitor::~GpuMonitor() { stop(); }

std::vector<GpuSample> GpuMonitor::stop() {
    stopping_ = true;
    if (thread_.joinable()) {
        thread_.join();
    }
    return samples_;
}

GpuSample GpuMonitor::sample() const {
    GpuSample result;
    result.time_ns = now_ns();
    if (nvml_->clock(nvml_->device, Nvml::kClockCore, &result.core_mhz) != 0 ||
        nvml_->clock(nvml_->device, Nvml::kClockMemory, &result.memory_mhz) != 0) {
        return {};
    }
    // Optional: not every device reports them.
    if (nvml_->temperature != nullptr) {
        nvml_->temperature(nvml_->device, 0, &result.temperature_c);
    }
    if (nvml_->limits != nullptr) {
        nvml_->limits(nvml_->device, &result.limits);
    }
    return result;
}

GpuClock summarize_clock(const std::vector<GpuSample> & samples, const std::vector<TimeRange> & work,
                         const GpuLimits & limits) {
    GpuClock clock;
    clock.core_max_mhz = limits.core_max_mhz;
    clock.memory_max_mhz = limits.memory_max_mhz;

    std::vector<double> core;
    std::vector<double> memory;
    unsigned long long reasons = 0;
    unsigned long long known_limits = 0;
    for (const auto & limit : kLimitNames) {
        known_limits |= limit.bit;
    }
    std::size_t limited = 0;
    for (const auto & sample : samples) {
        clock.core_peak_mhz = std::max(clock.core_peak_mhz, static_cast<double>(sample.core_mhz));
        const bool measured = std::any_of(work.begin(), work.end(), [&](const TimeRange & range) {
            return sample.time_ns >= range.start_ns && sample.time_ns <= range.end_ns;
        });
        if (measured) {
            core.push_back(sample.core_mhz);
            memory.push_back(sample.memory_mhz);
            clock.temperature_max_c =
                std::max(clock.temperature_max_c, static_cast<double>(sample.temperature_c));
            reasons |= sample.limits;
            limited += (sample.limits & known_limits) != 0 ? 1 : 0;
        }
    }
    clock.samples = core.size();
    if (core.empty()) {
        return clock;
    }
    clock.core_median_mhz = median(core);
    clock.core_min_mhz = *std::min_element(core.begin(), core.end());
    clock.memory_median_mhz = median(memory);
    clock.memory_min_mhz = *std::min_element(memory.begin(), memory.end());
    for (const auto & limit : kLimitNames) {
        if ((reasons & limit.bit) != 0) {
            clock.limits.push_back(limit.name);
        }
    }

    // Under load the memory normally runs near its maximum. The core often
    // stays below its own, so it is compared with the best value it reached.
    // A limit that is active most of the time explains even a small drop.
    constexpr double kNormal = 0.8;
    constexpr double kNormalWithLimit = 0.95;
    const bool mostly_limited = 2 * limited > clock.samples;
    char text[256] = {};
    if (clock.memory_median_mhz < kNormal * clock.memory_max_mhz) {
        std::snprintf(text, sizeof(text),
                      "the GPU memory ran at %.0f of %.0f MHz, so these speeds are not what the GPU can do "
                      "(see \"Low GPU clock\" in README.md)",
                      clock.memory_median_mhz, clock.memory_max_mhz);
    } else if (clock.core_median_mhz < kNormal * clock.core_peak_mhz) {
        std::snprintf(text, sizeof(text),
                      "the GPU core ran at %.0f MHz after reaching %.0f MHz, so its speed was not stable",
                      clock.core_median_mhz, clock.core_peak_mhz);
    } else if (mostly_limited && clock.core_median_mhz < kNormalWithLimit * clock.core_peak_mhz) {
        std::snprintf(text, sizeof(text),
                      "the driver held the GPU core at %.0f MHz, below the %.0f MHz it reached",
                      clock.core_median_mhz, clock.core_peak_mhz);
    }
    clock.warning = text;
    return clock;
}

}  // namespace arcspot
