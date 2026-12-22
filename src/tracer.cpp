#include "tracer.hpp"

#include <chrono>
#include <deque>
#include <stdexcept>
#include <utility>

#include "ggml-backend.h"
// Internal llama.cpp headers. They give access to the backend function tables,
// which is why the build pins an exact llama.cpp commit.
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

namespace arcspot {
namespace {

// The original function tables of one device.
struct Hooked {
    ggml_backend_dev_t device = nullptr;
    std::string name;
    bool gpu = false;
    ggml_backend_device_i device_calls{};
    ggml_backend_i backend_calls{};
    ggml_backend_buffer_type_t buffer_type = nullptr;
    ggml_backend_buffer_type_i buffer_type_calls{};
    ggml_backend_buffer_i buffer_calls{};
};

// A deque keeps references valid while devices are added.
std::deque<Hooked> hooked_devices;

struct Recorder {
    bool nested = false;
    Trace trace;
    // Start of the submitted work that nobody waited for yet, per device.
    std::vector<std::pair<const Hooked *, std::int64_t>> pending;
};
// Null on every thread except the one that is recording.
thread_local Recorder * recorder = nullptr;

Hooked & hooked(ggml_backend_dev_t device) {
    for (auto & entry : hooked_devices) {
        if (entry.device == device) {
            return entry;
        }
    }
    throw std::logic_error("call from a device without hooks");
}

Hooked & hooked(ggml_backend_t backend) { return hooked(backend->device); }
Hooked & hooked(ggml_backend_buffer_t buffer) { return hooked(buffer->buft->device); }

bool active() { return recorder != nullptr && !recorder->nested; }

// Times one backend call. A backend may call another wrapped function inside;
// only the outer call is recorded, so spans never overlap.
class Timed {
public:
    Timed(Activity activity, const Hooked & device, int nodes, std::uint64_t bytes)
        : recording_(active()) {
        if (recording_) {
            recorder->nested = true;
            span_ = {activity, now_ns(), 0, device.name, nodes, bytes};
        }
    }
    ~Timed() {
        if (recording_) {
            recorder->nested = false;
            if (keep_) {
                span_.end_ns = now_ns();
                recorder->trace.spans.push_back(std::move(span_));
            }
        }
    }
    Timed(const Timed &) = delete;
    Timed & operator=(const Timed &) = delete;

    void discard() { keep_ = false; }
    bool recording() const { return recording_; }
    std::int64_t start_ns() const { return span_.start_ns; }

private:
    bool recording_;
    bool keep_ = true;
    Span span_;
};

void open_window(const Hooked & device, std::int64_t start_ns) {
    for (const auto & entry : recorder->pending) {
        if (entry.first == &device) {
            return;
        }
    }
    recorder->pending.emplace_back(&device, start_ns);
}

void close_window(const Hooked & device) {
    auto & pending = recorder->pending;
    for (auto it = pending.begin(); it != pending.end(); ++it) {
        if (it->first == &device) {
            recorder->trace.gpu_windows.push_back({it->second, now_ns(), device.name});
            pending.erase(it);
            return;
        }
    }
}

// Backend calls

ggml_status graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    const auto & device = hooked(backend);
    const auto activity = device.gpu ? Activity::GpuSubmit : Activity::CpuCompute;
    const Timed timed(activity, device, graph->n_nodes, 0);
    if (timed.recording() && device.gpu) {
        open_window(device, timed.start_ns());
    }
    return device.backend_calls.graph_compute(backend, graph);
}

void synchronize(ggml_backend_t backend) {
    const auto & device = hooked(backend);
    const Timed timed(Activity::GpuWait, device, 0, 0);
    device.backend_calls.synchronize(backend);
    if (timed.recording()) {
        close_window(device);
    }
}

void set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data,
                      std::size_t offset, std::size_t size) {
    const auto & device = hooked(backend);
    const Timed timed(Activity::Transfer, device, 0, size);
    device.backend_calls.set_tensor_async(backend, tensor, data, offset, size);
}

void get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data,
                      std::size_t offset, std::size_t size) {
    const auto & device = hooked(backend);
    const Timed timed(Activity::Transfer, device, 0, size);
    device.backend_calls.get_tensor_async(backend, tensor, data, offset, size);
}

bool cpy_tensor_async(ggml_backend_t source, ggml_backend_t target, const ggml_tensor * from,
                      ggml_tensor * to) {
    const auto & device = hooked(target);
    Timed timed(Activity::Transfer, device, 0, ggml_nbytes(from));
    const bool copied = device.backend_calls.cpy_tensor_async(source, target, from, to);
    if (!copied) {
        timed.discard();  // the scheduler falls back to a copy that is recorded on its own
    }
    return copied;
}

// Buffer calls

void buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data,
                       std::size_t offset, std::size_t size) {
    const auto & device = hooked(buffer);
    const Timed timed(Activity::Transfer, device, 0, size);
    device.buffer_calls.set_tensor(buffer, tensor, data, offset, size);
}

void buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data,
                       std::size_t offset, std::size_t size) {
    const auto & device = hooked(buffer);
    const Timed timed(Activity::Transfer, device, 0, size);
    device.buffer_calls.get_tensor(buffer, tensor, data, offset, size);
}

bool buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * from, ggml_tensor * to) {
    const auto & device = hooked(buffer);
    Timed timed(Activity::Transfer, device, 0, ggml_nbytes(from));
    const bool copied = device.buffer_calls.cpy_tensor(buffer, from, to);
    if (!copied) {
        timed.discard();
    }
    return copied;
}

// Device calls

void event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    const auto & device = hooked(dev);
    const Timed timed(Activity::GpuWait, device, 0, 0);
    device.device_calls.event_synchronize(dev, event);
}

ggml_backend_t init_backend(ggml_backend_dev_t dev, const char * params) {
    auto & device = hooked(dev);
    auto * backend = device.device_calls.init_backend(dev, params);
    if (backend == nullptr) {
        return nullptr;
    }
    device.backend_calls = backend->iface;
    // Optional functions stay null: llama.cpp takes another path without them.
    const auto wrap = [](auto & call, auto wrapper) {
        if (call != nullptr) {
            call = wrapper;
        }
    };
    wrap(backend->iface.graph_compute, graph_compute);
    if (device.gpu) {
        wrap(backend->iface.synchronize, synchronize);
        wrap(backend->iface.set_tensor_async, set_tensor_async);
        wrap(backend->iface.get_tensor_async, get_tensor_async);
        wrap(backend->iface.cpy_tensor_async, cpy_tensor_async);
    }
    return backend;
}

ggml_backend_buffer_t alloc_buffer(ggml_backend_buffer_type_t type, std::size_t size) {
    auto & device = hooked(type->device);
    auto * buffer = device.buffer_type_calls.alloc_buffer(type, size);
    if (buffer == nullptr) {
        return nullptr;
    }
    device.buffer_calls = buffer->iface;
    if (buffer->iface.set_tensor != nullptr) buffer->iface.set_tensor = buffer_set_tensor;
    if (buffer->iface.get_tensor != nullptr) buffer->iface.get_tensor = buffer_get_tensor;
    if (buffer->iface.cpy_tensor != nullptr) buffer->iface.cpy_tensor = buffer_cpy_tensor;
    return buffer;
}

}  // namespace

const char * activity_name(Activity activity) {
    switch (activity) {
        case Activity::CpuCompute: return "CPU compute";
        case Activity::GpuSubmit: return "GPU submit";
        case Activity::GpuWait: return "GPU wait";
        case Activity::Transfer: return "Transfer";
        case Activity::Sampling: return "Sampling";
    }
    return "unknown";
}

std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void install_backend_hooks() {
    if (!hooked_devices.empty()) {
        return;
    }
    for (std::size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);

        auto & device = hooked_devices.emplace_back();
        device.device = dev;
        device.name = ggml_backend_dev_name(dev);
        device.gpu = type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
        device.device_calls = dev->iface;
        dev->iface.init_backend = init_backend;

        if (device.gpu) {
            if (dev->iface.event_synchronize != nullptr) {
                dev->iface.event_synchronize = event_synchronize;
            }
            device.buffer_type = ggml_backend_dev_buffer_type(dev);
            device.buffer_type_calls = device.buffer_type->iface;
            device.buffer_type->iface.alloc_buffer = alloc_buffer;
        }
    }
}

void start_recording() {
    if (recorder != nullptr) {
        throw std::logic_error("a recording is already running on this thread");
    }
    recorder = new Recorder;
    recorder->trace.spans.reserve(4096);
}

Trace stop_recording() {
    if (recorder == nullptr) {
        throw std::logic_error("no recording is running on this thread");
    }
    auto trace = std::move(recorder->trace);
    delete recorder;
    recorder = nullptr;
    return trace;
}

void record_span(Activity activity, std::int64_t start_ns, std::int64_t end_ns) {
    if (active()) {
        recorder->trace.spans.push_back({activity, start_ns, end_ns, "CPU", 0, 0});
    }
}

}  // namespace arcspot
