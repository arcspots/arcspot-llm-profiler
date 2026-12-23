# ARCSPOT LLM Profiler

A C++17 command-line tool that shows **what limits llama.cpp inference** on a machine and **proves whether a
change made it faster**.

- `profile` records what the inference thread does, draws a CPU/GPU timeline and names the bottleneck.
- `compare` runs two configurations in alternating rounds and reports the speedup with a confidence interval.

![Timeline of a model split between CPU and GPU](docs/timeline-split.svg)

*Qwen2.5-0.5B on a GTX 1050 with 12 of 24 layers on the GPU. In decode, the GPU waits while the CPU computes its
layers, and then the CPU waits for the GPU.*

**[Download the latest version](https://github.com/arcspots/arcspot-llm-profiler/releases/latest)** for Windows
or Linux, or [build it](#build).

Companion project: [ARCSPOT AI Infrastructure](https://github.com/arcspots/arcspot-ai-infrastructure), a gateway that
decides where and how safely each request runs across several model servers. This tool looks inside one of them.

## Results on a GTX 1050

Measured on 2026-12-22 on a laptop with an Intel i5-8300H and an NVIDIA GTX 1050 4 GB (Windows 10, Vulkan), with
Qwen2.5-0.5B-Instruct Q4_K_M, a 256-token prompt and 64 generated tokens. Each comparison has eight rounds.
Raw data and conditions: [`results/2026-12-22-gtx-1050`](results/2026-12-22-gtx-1050).

**1. The first run said the GPU was slower than the CPU.** Decode with every layer on the GPU reached 0.71x the
speed of the CPU, and the profile showed 94.5% of the time in *GPU wait*. The GPU was the limit, so the next
question was why it was slow.

**2. The GPU was running at a reduced clock.** A few seconds into the load, the core fell from 1354 to about
670 MHz and the memory from 3504 to 810 MHz, with no thermal or power limit active.

**3. At a stable clock, the result reversed.** The driver was set to prefer maximum performance for this program:

| Layers on the GPU | Decode, low clock | Decode, stable clock | Bottleneck, stable clock |
|---:|---:|---:|---|
| 0 | 40.2 tokens/s | 39.9 tokens/s | CPU compute, 98.6% |
| 12 | 31.0 tokens/s | 51.1 tokens/s | CPU compute, 47.6% |
| 24 (all) | 28.2 tokens/s | 64.3 tokens/s | GPU wait, 88.0% |

The CPU-only decode did not change, as expected.

**4. Comparisons at the stable clock:**

| Baseline | Candidate | Baseline decode | Candidate decode | Speedup | 95% interval |
|---|---|---:|---:|---:|---:|
| All layers on the GPU | The same (control) | 64.5 tokens/s | 64.4 tokens/s | 1.00x | 1.00x to 1.00x |
| CPU, 8 threads | CPU, 4 threads | 39.7 tokens/s | 40.3 tokens/s | 1.02x | 1.01x to 1.04x |
| CPU, 4 threads | GPU, 4 threads | 40.3 tokens/s | 64.4 tokens/s | **1.60x** | 1.59x to 1.61x |
| GPU, 1 sequence | GPU, 4 sequences | 64.5 tokens/s | 128.7 tokens/s | **1.99x** | 1.99x to 2.00x |

With four sequences the total doubles, so each sequence gets about half the speed it would have alone.

What these numbers do not show:

- MSI Afterburner was open in the low-clock runs and closed in the others, so the higher clock cannot be credited
  to the driver setting alone. The two sets were also not alternated, so the table in step 3 has no interval.
  Two later runs, not part of the published data, both had Afterburner open: the clock was normal for the program
  with the driver setting and low for a copy of it without the setting.
- The core stayed at 1354 MHz, below the 1911 MHz the driver reports as its maximum. The cause is unknown.
- With `gpu-layers=0`, a Vulkan build still sends large prompt batches to the GPU. Only decode compares CPU and
  GPU, which is why the verdicts are about decode.

## Download

[Releases](https://github.com/arcspots/arcspot-llm-profiler/releases) have one archive for each combination below.
Unpack it and run the program; nothing has to be installed.

| Package | Needs |
|---|---|
| `windows-x64-vulkan` | Windows 10 or newer, a GPU driver with Vulkan |
| `windows-x64-cpu` | Windows 10 or newer |
| `linux-x64-vulkan` | glibc 2.39 or newer (Ubuntu 24.04), `libvulkan1`, a GPU driver with Vulkan |
| `linux-x64-cpu` | glibc 2.39 or newer (Ubuntu 24.04) |

All of them need a CPU with AVX2. A build made on your own machine uses all of its CPU features and OpenMP, so CPU
speeds can differ from the packages. Compare results from the same build only.

The programs are not signed, so Windows may show "Windows protected your PC" the first time. Check the archive
against `SHA256SUMS` from the same release (`Get-FileHash <archive>` in PowerShell), then choose *More info* and
*Run anyway*.

With an NVIDIA GPU on Windows, read [Low GPU clock](#low-gpu-clock) before the first measurement.

## Build

Requirements: CMake 3.20 or newer, Git and a C++17 compiler. The first configure downloads llama.cpp `v1.2.0`,
and the build stops if that tag no longer points to the expected commit.

**Windows** (Visual Studio 2022 or newer with "Desktop development with C++"):

```powershell
cmake -S . -B build
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
```

The program is `build\bin\Release\arcspot-llm-profiler.exe`.

**Linux:**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

The program is `build/bin/arcspot-llm-profiler`.

For a GPU through Vulkan, install the Vulkan SDK and add `-DGGML_VULKAN=ON` to the first command.
On a laptop with two GPUs, set `GGML_VK_VISIBLE_DEVICES` to the index of the one to measure.

## Use

```bash
# Where does the time go?
arcspot-llm-profiler profile --model model.gguf --config gpu-layers=99

# Is it really faster with every layer on the GPU?
arcspot-llm-profiler compare --model model.gguf \
  --baseline gpu-layers=0 --candidate gpu-layers=99 --metric decode
```

`--help` lists every option. Close other programs first and keep a laptop on mains power.

| File | Content |
|---|---|
| `profile.json` | Time per activity, bottleneck, KV cache memory and every raw repetition |
| `trace.json` | One repetition in Chrome trace format; open it in [Perfetto](https://ui.perfetto.dev) |
| `timeline.svg` | The prefill and the first decode steps of the same repetition |
| `compare.json` | Speeds of every round, speedups and verdicts |

## How it works

llama.cpp divides each graph into splits and hands them to a backend (CPU, Vulkan, CUDA) through a table of
function pointers. The profiler replaces entries of those tables with functions that read the clock, call the
original and record a span. llama.cpp itself is not modified.

| Activity | Meaning |
|---|---|
| CPU compute | Running a split on the CPU backend |
| GPU submit | Recording and submitting a split to the GPU |
| GPU wait | Blocked until the GPU finishes |
| Transfer | Moving tensors to or from GPU memory |
| Sampling | Choosing the next token (greedy) |
| Runtime overhead | The rest: building and scheduling the graph |

The activities never overlap, so they add up to the wall time. The bottleneck is the largest one, reported with
the speedup that removing it entirely would give (Amdahl's law) and a suggested next experiment.

**Limits**

- *GPU busy* is an upper bound: it starts at the first submission and ends when the CPU has finished waiting.
  It does not use GPU timestamps, and it does not show individual operations.
- An asynchronous copy counts as *Transfer* only while it is being queued. The rest appears as *GPU wait*.
- The GPU clock is read on NVIDIA GPUs only, and only for the first GPU.
- Recording has a cost. `profile` measures it by alternating recorded and unrecorded repetitions, and takes the
  speeds it prints from the unrecorded ones.
- The hooks use internal llama.cpp structures, so each llama.cpp update has to be checked.

### GPU clock

A GPU at a reduced clock looks like a slow GPU, and no timeline shows the difference. On NVIDIA GPUs, both
commands therefore read the clock, temperature and active limits every 100 ms through NVML, the library behind
`nvidia-smi`, whenever at least one layer is on the GPU. Only samples taken during measured repetitions count.
The program warns when:

- the median memory clock is below 80% of the device's maximum, or
- the median core clock is below 80% of the highest value seen since the model was loaded, or
- it is below 95% of that value while the driver reports a power or thermal limit for most of the run.

NVML is part of the driver and is loaded at run time, so the same binary also works without it. The reports then
contain `null` in place of the clock. `trace.json` includes the clock as a counter track.

### Low GPU clock

On the GTX 1050 above, the driver lowered the clock during the run, and the program ran at less than half its
speed. If the program warns about the GPU memory clock, change the driver setting for it:

1. Open *NVIDIA Control Panel* > *Manage 3D settings* > *Program Settings*.
2. Choose *Add* and select `arcspot-llm-profiler.exe`.
3. Set *Power management mode* to *Prefer maximum performance* and choose *Apply*.

The setting belongs to that copy of the program, so another folder needs it again. It uses more energy only while
the program runs. If the warning is about the core clock or a power limit, connect the original charger, close
other programs, restart the computer and measure again.

## How a gain is proved

1. Each round runs both configurations, loading the model again each time. The order flips every round, so
   slow drift does not favour one side.
2. Each side of a round is the median of its repetitions.
3. The speedup is the geometric mean of the per-round ratios, with a 95% interval from Student's t distribution.
4. The verdict is *faster* or *slower* only if the whole interval is on that side of 1x.

Choose `--metric` before running: the verdict is about that metric only. About 1 in 20 comparisons of identical
configurations will still show a false difference.

### Regression gate

With `--max-slowdown`, `compare` becomes a check for CI: does this change make inference slower than we accept?

```bash
# May the new model file cost up to 5% of the decode speed?
arcspot-llm-profiler compare --model current.gguf --candidate-model new.gguf \
  --baseline gpu-layers=99 --metric decode --max-slowdown 5
```

| Exit code | Gate | When |
|---:|---|---|
| 0 | pass | The whole interval is above the limit |
| 3 | fail | The whole interval is below the limit |
| 4 | inconclusive | The interval includes the limit, or the GPU clock was low more often on one side |

Passing needs evidence, just like failing. A noisy machine therefore gives *inconclusive*, never a silent pass.
Codes 1 and 2 mean that the run failed or that an option is wrong.

All three results on the noisy cloud VM described below, for decode with six rounds
([raw data](results/2026-12-23-cloud-cpu-gate)):

| Baseline | Candidate | Limit | Speedup | 95% interval | Gate |
|---|---|---:|---:|---:|---|
| 4 threads | 2 threads | 10% | 0.60x | 0.53x to 0.69x | fail |
| 4 threads | 4 threads | 5% | 0.97x | 0.89x to 1.07x | inconclusive |
| 4 threads | 4 threads | 25% | 1.01x | 0.98x to 1.05x | pass |

A strict limit needs a quiet, dedicated machine. The shared runners of CI services are usually too noisy for one.
Both sides run in the same program, so the gate covers settings and model files, but not two versions of
llama.cpp.

### Check on a noisy machine

Measured on 2026-12-22 on a shared 4-vCPU cloud VM without a GPU, with Qwen2.5-0.5B-Instruct Q4_K_M, a 128-token
prompt, 24 generated tokens and six rounds. Raw data: [`results/2026-12-22-cloud-cpu`](results/2026-12-22-cloud-cpu).

| Comparison | Decode speedup | 95% interval | Verdict |
|---|---:|---:|---|
| 4 threads against 4 threads (control) | 0.98x | 0.85x to 1.13x | inconclusive |
| 2 threads against 4 threads | 1.65x | 1.49x to 1.82x | faster |

The control compares a configuration with itself, so *inconclusive* is the right answer. The width of its interval
also shows how noisy this VM is: a gain below about 15% could not be proved here with six rounds.

Against llama.cpp's own `llama-bench`, built from the same commit and run in alternation (4 threads, median of
four rounds):

| Test | This profiler | `llama-bench` |
|---|---:|---:|
| Prefill, 128 tokens | 295.5 tokens/s | 327.8 tokens/s |
| Decode, 24 tokens after a 128-token prompt | 37.9 tokens/s | 36.6 tokens/s |

Both differences are smaller than the variation between rounds.

## Tests

`ctest` generates a small random-weight model, so it needs no download. It covers the statistics and the reports,
and runs the hooks on a real llama.cpp graph. CI does this on Linux and Windows, and also with Vulkan on Mesa's
software driver, which exercises the GPU path without a GPU:

```bash
sudo apt-get install mesa-vulkan-drivers libvulkan-dev glslc spirv-headers
cmake -S . -B build-vulkan -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DARCSPOT_TEST_GPU=ON
cmake --build build-vulkan --parallel 4
GGML_VK_VISIBLE_DEVICES=0 ctest --test-dir build-vulkan --output-on-failure
```

## Release

1. Raise the version in `CMakeLists.txt` and merge it.
2. Push a tag with the same number, for example `v0.1.0`.

The *Packages* workflow builds the archives, runs them on fresh machines and attaches them, with SHA-256 checksums,
to a draft release. The release is public only after someone publishes the draft.

## Code layout

| File | Responsibility |
|---|---|
| `src/tracer.*` | Hooks on the llama.cpp backends |
| `src/engine.*` | Model, context, prefill and decode |
| `src/gpu_monitor.*` | GPU clock, temperature and limits |
| `src/analysis.*` | Time per activity, bottleneck and paired statistics |
| `src/report.*`, `src/timeline.cpp` | Console, JSON, trace and SVG output |
| `src/config.*` | Command line |

## Roadmap

- [x] Validate on a physical GPU and publish the first real bottleneck and gain
- [x] Record the GPU clock and warn when it is low during a run
- [ ] GPU timestamps and time per operation
- [x] Exit code for CI when a change makes inference slower
- [ ] Compare two builds, for example before and after a llama.cpp update
- [x] Prebuilt binaries for Windows and Linux

## License

[MIT](LICENSE)
