#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace arcspot {

// What the thread that drives inference was doing.
enum class Activity {
    CpuCompute,  // running a graph split on the CPU backend
    GpuSubmit,   // recording and submitting a graph split to a GPU backend
    GpuWait,     // blocked until a GPU backend finishes
    Transfer,    // moving tensors to or from GPU memory
    Sampling,    // choosing the next token
};
constexpr int kActivityCount = 5;
const char * activity_name(Activity activity);

struct Span {
    Activity activity{};
    std::int64_t start_ns = 0;
    std::int64_t end_ns = 0;
    std::string device;
    int nodes = 0;            // graph nodes, for compute and submit
    std::uint64_t bytes = 0;  // for transfers
};

// From the first submission until the wait that drained the device. The GPU is
// busy for at most this long, because submission itself is included.
struct GpuWindow {
    std::int64_t start_ns = 0;
    std::int64_t end_ns = 0;
    std::string device;
};

struct Trace {
    std::vector<Span> spans;  // never overlap: all come from one thread
    std::vector<GpuWindow> gpu_windows;
};

std::int64_t now_ns();

// Wraps the function tables of every registered ggml device, so that the
// backends llama.cpp creates report what they do. Call it once, before a model
// is loaded. Outside a recording the wrappers only forward the call.
void install_backend_hooks();

// Only calls made by the thread that starts the recording are recorded.
void start_recording();
Trace stop_recording();
void record_span(Activity activity, std::int64_t start_ns, std::int64_t end_ns);

}  // namespace arcspot
