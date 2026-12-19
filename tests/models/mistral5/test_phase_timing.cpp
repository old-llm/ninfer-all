// Per-call phase timing: the environment switch, the delivery's per-kind copy timing counters, and
// timing events recorded inside a captured CUDA Graph (what the graph-captured decode, verify and
// draft profiles depend on).
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_delivery.h"
#include "models/mistral5/kernels.h"
#include "models/mistral5/phase_timing.h"
#include "cuda_availability.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
using namespace ninfer;
using B = models::mistral5::kernels::B;

void expect(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

void environment_switch() {
    using models::mistral5::phase_timing_requested;
    expect(!phase_timing_requested(""), "empty must disable");
    expect(!phase_timing_requested("0"), "0 must disable");
    expect(!phase_timing_requested("off"), "off must disable");
    expect(!phase_timing_requested("false"), "false must disable");
    expect(!phase_timing_requested("no"), "no must disable");
    expect(phase_timing_requested("1"), "1 must enable");
    expect(phase_timing_requested("on"), "on must enable");
    expect(phase_timing_requested("yes"), "yes must enable");
}

void copy_timing_counters() {
    ExpertDeliveryStats a, b;
    a.copy_event_ns[1] = 1000;
    a.copy_event_ns[2] = 2000;
    b.copy_event_ns[1] = 250;
    b.copy_event_ns[3] = 75;
    const auto sum = a + b;
    expect(sum.copy_event_ns[1] == 1250 && sum.copy_event_ns[2] == 2000 &&
               sum.copy_event_ns[3] == 75,
           "copy timing sum");
    const auto difference = sum - a;
    expect(difference.copy_event_ns[1] == 250 && difference.copy_event_ns[2] == 0 &&
               difference.copy_event_ns[3] == 75,
           "copy timing difference");
}

void graph_event_timing() {
    DeviceBuffer x(sizeof(B) * 256);
    x.fill(0);
    cudaStream_t stream = nullptr;
    expect(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
           "stream create");
    cudaEvent_t begin = nullptr, end = nullptr;
    expect(cudaEventCreate(&begin) == cudaSuccess, "event create begin");
    expect(cudaEventCreate(&end) == cudaSuccess, "event create end");
    expect(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
           "stream capture begin");
    expect(cudaEventRecord(begin, stream) == cudaSuccess, "record begin in capture");
    models::mistral5::kernels::activate(static_cast<B*>(x.p), 256, stream);
    expect(cudaEventRecord(end, stream) == cudaSuccess, "record end in capture");
    cudaGraph_t graph = nullptr;
    expect(cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr,
           "stream capture end");
    cudaGraphExec_t executable = nullptr;
    expect(cudaGraphInstantiate(&executable, graph, 0) == cudaSuccess, "graph instantiate");
    expect(cudaGraphLaunch(executable, stream) == cudaSuccess, "graph launch");
    expect(ninfer::wait_for_stream(stream) == cudaSuccess, "graph wait");
    float milliseconds = -1.0F;
    const cudaError_t query = cudaEventElapsedTime(&milliseconds, begin, end);
    if (query != cudaSuccess || !(milliseconds >= 0.0F) || !std::isfinite(milliseconds)) {
        cudaGraphExecDestroy(executable);
        cudaGraphDestroy(graph);
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
        cudaStreamDestroy(stream);
        throw std::runtime_error("timing events inside a captured graph did not report a time");
    }
    cudaGraphExecDestroy(executable);
    cudaGraphDestroy(graph);
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    cudaStreamDestroy(stream);
}

} // namespace

int main() {
    try {
        environment_switch();
        copy_timing_counters();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "mistral5 phase timing host check failed: %s\n", error.what());
        return 1;
    }
    int devices = 0;
    const auto err = cudaGetDeviceCount(&devices);
    if (test::cuda_unavailable(err) || (err == cudaSuccess && !devices)) { return 77; }
    try {
        graph_event_timing();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "mistral5 phase timing failed: %s\n", error.what());
        return 1;
    }
    std::printf("Mistral 5 phase timing passed\n");
    return 0;
}
