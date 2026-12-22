// Stands in for the NVIDIA driver library. It reports a GPU at PCI address
// 0000:01:00.0 whose clock drops after a few samples, as measured on a laptop.

#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

#include <cstring>

static int samples = 0;
static int device = 0;

EXPORT int nvmlInit_v2() { return 0; }
EXPORT int nvmlShutdown() { return 0; }

EXPORT int nvmlDeviceGetHandleByPciBusId_v2(const char * id, void ** handle) {
    *handle = &device;
    return std::strcmp(id, "0000:01:00.0") == 0 ? 0 : 6;  // NVML_ERROR_NOT_FOUND
}

EXPORT int nvmlDeviceGetClockInfo(void *, int type, unsigned * mhz) {
    if (type == 0) {
        ++samples;
    }
    const bool full = samples <= 2;
    *mhz = type == 0 ? (full ? 1354 : 670) : (full ? 3504 : 810);
    return 0;
}

EXPORT int nvmlDeviceGetMaxClockInfo(void *, int type, unsigned * mhz) {
    *mhz = type == 0 ? 1911 : 3504;
    return 0;
}

EXPORT int nvmlDeviceGetTemperature(void *, int, unsigned * celsius) {
    *celsius = 56;
    return 0;
}

// The name used by older drivers, to cover the fallback.
EXPORT int nvmlDeviceGetCurrentClocksThrottleReasons(void *, unsigned long long * reasons) {
    *reasons = 0x1 | 0x4;
    return 0;
}
