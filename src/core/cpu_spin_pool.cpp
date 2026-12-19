#include "core/cpu_spin_pool.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif
#ifdef __linux__
#    include <fstream>
#    include <pthread.h>
#    include <sched.h>
#endif

namespace ninfer {
namespace {

#ifdef __linux__
std::vector<int> allowed_cpus() {
    std::vector<int> cpus;
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &set)) { cpus.push_back(cpu); }
        }
    }
    if (cpus.empty()) {
        for (unsigned cpu = 0; cpu < std::max(1U, std::thread::hardware_concurrency()); ++cpu) {
            cpus.push_back(int(cpu));
        }
    }
    return cpus;
}

// The efficiency cores' CPUs of a hybrid Intel processor, whose performance monitoring unit the
// kernel lists apart; empty on any other.
std::set<int> efficiency_cpus() {
    std::ifstream in("/sys/devices/cpu_atom/cpus");
    std::string list;
    if (!(in >> list)) { return {}; }
    const std::vector<int> cpus = parse_cpu_list(list);
    return {cpus.begin(), cpus.end()};
}

long topology(int cpu, const char* field) {
    std::ifstream in("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/" + field);
    long value = -1;
    if (!(in >> value)) { return -1; }
    return value;
}

// The container's CPU quota in CPUs, or 0 without one.
double cpu_quota() {
    double quota = -1, period = 0;
    if (std::ifstream v2("/sys/fs/cgroup/cpu.max"); v2) {
        std::string limit;
        if (v2 >> limit >> period && limit != "max") { quota = std::strtod(limit.c_str(), nullptr); }
    } else if (std::ifstream q("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
               p("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
               q && p) {
        if (!(q >> quota && p >> period)) { quota = -1; }
    }
    return quota > 0 && period > 0 ? quota / period : 0;
}

bool pin_current(int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) { return false; }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}
#elif defined(_WIN32)
// A process mask names CPUs in one group only. When Windows returns zero masks
// for a multi-group process, stay within the calling thread's allowed group.
GROUP_AFFINITY allowed_group() {
    GROUP_AFFINITY group{};
    if (!GetThreadGroupAffinity(GetCurrentThread(), &group)) { return {}; }
    DWORD_PTR process = 0, system = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process != 0) {
        group.Mask &= process;
    }
    return group;
}

bool pin_current(int cpu) {
    if (cpu < 0) { return false; }
    GROUP_AFFINITY group{};
    group.Group = WORD(cpu / 64);
    group.Mask  = KAFFINITY{1} << (cpu % 64);
    return SetThreadGroupAffinity(GetCurrentThread(), &group, nullptr) != 0;
}
#else
bool pin_current(int) { return false; }
#endif

} // namespace

unsigned usable_cpus() {
    unsigned count = std::max(1U, std::thread::hardware_concurrency());
#ifdef __linux__
    count = std::min(count, unsigned(allowed_cpus().size()));
    if (const double quota = cpu_quota(); quota > 0) {
        count = std::min(count, std::max(1U, unsigned(quota)));
    }
#elif defined(_WIN32)
    count = std::max(1U, unsigned(std::popcount(allowed_group().Mask)));
#endif
    return count;
}

std::vector<int> parse_cpu_list(const std::string& list) {
    std::vector<int> cpus;
    const char* at = list.c_str();
    while (*at >= '0' && *at <= '9') {
        char* end        = nullptr;
        const long first = std::strtol(at, &end, 10);
        long last        = first;
        if (*end == '-') { last = std::strtol(end + 1, &end, 10); }
        for (long cpu = first; cpu <= last; ++cpu) { cpus.push_back(int(cpu)); }
        at = *end == ',' ? end + 1 : end;
    }
    return cpus;
}

std::vector<int> select_core_cpus(std::span<const CpuCore> cores, unsigned group,
                                  std::uint64_t allowed) {
    std::vector<std::pair<unsigned, int>> ranked;
    for (const auto& core : cores) {
        const auto mask = core.mask & allowed;
        if (core.group == group && mask != 0) {
            ranked.emplace_back(core.efficiency, int(group) * 64 + std::countr_zero(mask));
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<int> cpus;
    for (const auto& core : ranked) { cpus.push_back(core.second); }
    if (cpus.empty()) {
        for (; allowed; allowed &= allowed - 1) {
            cpus.push_back(int(group) * 64 + std::countr_zero(allowed));
        }
    }
    return cpus;
}

std::vector<int> physical_core_cpus() {
    std::vector<int> out;
#ifdef __linux__
    std::set<std::pair<long, long>> seen;
    for (const int cpu : allowed_cpus()) {
        const long package = topology(cpu, "physical_package_id");
        const long core    = topology(cpu, "core_id");
        if (core < 0) {
            out.push_back(cpu); // no topology: every allowed CPU counts
            continue;
        }
        if (seen.emplace(package, core).second) { out.push_back(cpu); }
    }
    const std::set<int> efficiency = efficiency_cpus();
    std::stable_partition(out.begin(), out.end(),
                          [&](int cpu) { return !efficiency.contains(cpu); });
#elif defined(_WIN32)
    // The class of each core: the higher, the faster; all alike on a processor of one kind.
    std::vector<CpuCore> cores;
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
    std::vector<char> buffer(length);
    if (length != 0 &&
        GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &length)) {
        for (DWORD at = 0; at < length;) {
            const auto* entry =
                reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + at);
            const GROUP_AFFINITY& group = entry->Processor.GroupMask[0];
            cores.push_back({group.Group, group.Mask, entry->Processor.EfficiencyClass});
            at += entry->Size;
        }
    }
    const auto allowed = allowed_group();
    return select_core_cpus(cores, allowed.Group, allowed.Mask);
#endif
    if (out.empty()) {
        for (unsigned cpu = 0; cpu < std::max(1U, std::thread::hardware_concurrency()); ++cpu) {
            out.push_back(int(cpu));
        }
    }
    return out;
}

std::vector<int> core_cpus_for(std::span<const int> requested) {
    std::vector<int> out;
#ifdef __linux__
    if (requested.empty()) { return out; }
    const std::vector<int> allowed = allowed_cpus();
    if (allowed.empty()) { return out; }
    using Key = std::pair<long, long>;
    const auto key_of = [](int cpu) -> Key {
        const long core = topology(cpu, "core_id");
        if (core < 0) { return {0x7fffffffL, cpu}; }
        return {topology(cpu, "physical_package_id"), core};
    };
    std::map<Key, std::vector<int>> allowed_by_core;
    for (const int cpu : allowed) { allowed_by_core[key_of(cpu)].push_back(cpu); }
    std::set<Key> seen;
    for (const int cpu : requested) {
        if (cpu < 0 || cpu >= CPU_SETSIZE) { continue; }
        const Key key = key_of(cpu);
        if (!seen.insert(key).second) { continue; }
        const auto it = allowed_by_core.find(key);
        if (it == allowed_by_core.end()) { continue; }
        const auto same = std::find(it->second.begin(), it->second.end(), cpu);
        out.push_back(same != it->second.end() ? cpu : it->second.front());
    }
#else
    const std::vector<int> available = physical_core_cpus();
    for (const int cpu : requested) {
        if (std::find(available.begin(), available.end(), cpu) != available.end() &&
            std::find(out.begin(), out.end(), cpu) == out.end()) {
            out.push_back(cpu);
        }
    }
#endif
    return out;
}

// NINFER_EXPERT_CPU_SMT=1 lets the CPU expert pool use both hardware threads of each physical
// core (opt-in; off by default): allowed logical CPUs become candidates instead of one
// representative per core, and an explicit --expert-cpu-cores list expands each named core to
// its allowed siblings. The expert rows are instruction-bound rather than DRAM-bound at one
// worker per core, so a sibling can add throughput; leave it unset to keep one worker per
// physical core.
bool smt_workers_enabled() {
    const char* const env = std::getenv("NINFER_EXPERT_CPU_SMT");
    if (env == nullptr || *env == '\0') { return false; }
    std::string value(env);
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
        value.erase(value.begin());
    }
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) { value.pop_back(); }
    for (char& c : value) {
        if (c >= 'A' && c <= 'Z') { c = char(c - 'A' + 'a'); }
    }
    if (value == "0" || value == "off" || value == "false" || value == "no") { return false; }
    if (value == "1" || value == "on" || value == "true" || value == "yes") { return true; }
    char* end = nullptr;
    const long number = std::strtol(env, &end, 10);
    return end != env && *end == '\0' && number != 0;
}

std::vector<int> configured_core_cpus() {
#ifdef __linux__
    if (const char* env = std::getenv("NINFER_EXPERT_CPU_CORES"); env != nullptr && *env != '\0') {
        const std::vector<int> requested = parse_cpu_list(env);
        if (!requested.empty()) {
            std::vector<int> cpus = core_cpus_for(requested);
            if (!cpus.empty()) { return cpus; }
        }
    }
#endif
    return physical_core_cpus();
}

std::vector<int> configured_worker_cpus() {
#ifdef __linux__
    if (smt_workers_enabled()) {
        const std::vector<int> reps = configured_core_cpus();
        const std::vector<int> allowed = allowed_cpus();
        const auto key_of = [](int cpu) -> std::pair<long, long> {
            const long core = topology(cpu, "core_id");
            if (core < 0) { return {0x7fffffffL, cpu}; }
            return {topology(cpu, "physical_package_id"), core};
        };
        std::map<std::pair<long, long>, std::vector<int>> by_core;
        for (const int cpu : allowed) { by_core[key_of(cpu)].push_back(cpu); }
        std::vector<int> out;
        for (const int rep : reps) {
            const auto it = by_core.find(key_of(rep));
            if (it == by_core.end()) { continue; }
            for (const int cpu : it->second) {
                if (std::find(out.begin(), out.end(), cpu) == out.end()) { out.push_back(cpu); }
            }
        }
        if (!out.empty()) {
            std::sort(out.begin(), out.end());
            return out;
        }
    }
#endif
    return configured_core_cpus();
}

namespace {

std::string_view trimmed(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) { text.remove_prefix(1); }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) { text.remove_suffix(1); }
    return text;
}

std::string lower_ascii(std::string_view text) {
    std::string out(text);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') { c = char(c - 'A' + 'a'); }
    }
    return out;
}

// Automatic aux layout shared-core mode: when one physical core's two allowed logical CPUs can
// take the service and handshake threads, reserve that one core for both and leave the other
// cores to the workers (19 workers instead of 18 on the test host cpuset). NINFER_EXPERT_AUX_SHARED_CORE=0
// (or off/false/no/legacy) restores the old two-core reservation.
bool aux_shared_core_enabled() {
    static const bool selected = [] {
        const char* const env = std::getenv("NINFER_EXPERT_AUX_SHARED_CORE");
        if (env == nullptr || *env == '\0') { return true; }
        const std::string word = lower_ascii(trimmed(env));
        if (word == "0" || word == "off" || word == "false" || word == "no" ||
            word == "legacy") {
            return false;
        }
        return true;
    }();
    return selected;
}

} // namespace

ServiceCpuSelection parse_service_cpus(std::string_view text) {
    const std::string_view clean = trimmed(text);
    ServiceCpuSelection out;
    if (clean.empty()) { return out; }
    const std::string word = lower_ascii(clean);
    if (word == "auto") { return out; }
    if (word == "off" || word == "none") {
        out.pin = false;
        return out;
    }
    out.automatic = false;
    out.cpus      = parse_cpu_list(std::string(clean));
    if (out.cpus.empty()) {
        throw std::invalid_argument(
            "service CPUs take auto, off or a CPU list such as 21,22");
    }
    return out;
}

bool pin_thread_to_cpu(int cpu) noexcept {
    if (cpu < 0) { return false; }
#ifdef __linux__
    const std::vector<int> allowed = allowed_cpus();
    if (std::find(allowed.begin(), allowed.end(), cpu) == allowed.end()) { return false; }
#endif
    return pin_current(cpu);
}

CpuLayout plan_cpu_layout(std::span<const int> cores, std::span<const int> pool_cores,
                          std::span<const int> aux_cores, std::uint32_t requested_workers,
                          bool pin_aux) {
    std::vector<int> allowed(cores.begin(), cores.end());
    std::sort(allowed.begin(), allowed.end());
    allowed.erase(std::unique(allowed.begin(), allowed.end()), allowed.end());
    CpuLayout out;
    out.pin_aux = pin_aux;
    if (allowed.empty()) { return out; }
    const auto has = [](const std::vector<int>& list, int cpu) {
        return std::find(list.begin(), list.end(), cpu) != list.end();
    };
    std::vector<int> pool;
    for (const int cpu : pool_cores) {
        if (has(allowed, cpu) && !has(pool, cpu)) { pool.push_back(cpu); }
    }
    const bool pool_auto = pool.empty();
    if (pool_auto) {
        pool = allowed;
    } else {
        std::sort(pool.begin(), pool.end());
    }
    std::vector<int> aux;
    for (const int cpu : aux_cores) {
        if (has(allowed, cpu) && !has(aux, cpu)) { aux.push_back(cpu); }
    }
    if (aux.empty()) {
        if (!pool_auto) {
            std::vector<int> unused;
            for (const int cpu : allowed) {
                if (!has(pool, cpu)) { unused.push_back(cpu); }
            }
            const std::size_t count = std::min<std::size_t>(2, unused.size());
            aux.assign(unused.end() - count, unused.end());
        } else {
            const std::size_t count =
                allowed.size() > 1 ? std::min<std::size_t>(2, allowed.size() - 1) : 0;
            aux.assign(allowed.end() - count, allowed.end());
        }
    }
    std::vector<int> candidates;
    if (pool_auto) {
        for (const int cpu : allowed) {
            if (!has(aux, cpu)) { candidates.push_back(cpu); }
        }
    } else {
        candidates = pool;
    }
    if (candidates.empty()) { candidates = allowed; }
    std::uint32_t want = requested_workers == 0 ? std::uint32_t(candidates.size())
                                                : requested_workers;
    want = std::clamp(want, 1U, std::max(1U, std::uint32_t(candidates.size())));
    out.worker_threads = want;
    out.worker_cores.assign(candidates.end() - want, candidates.end());
    out.aux_cpus     = std::move(aux);
    out.pin_workers  = true;
    return out;
}

CpuLayout configured_cpu_layout(const CpuLayoutRequest& request) {
    const char* const env_pool    = std::getenv("NINFER_EXPERT_CPU_CORES");
    const char* const env_service = std::getenv("NINFER_EXPERT_SERVICE_CPUS");
    const std::string pool_text =
        !request.pool_cores.empty() ? request.pool_cores : (env_pool ? env_pool : "");
    const std::string service_text =
        !request.service_cpus.empty() ? request.service_cpus : (env_service ? env_service : "");
    const bool smt                 = smt_workers_enabled();
    std::vector<int> cores         = physical_core_cpus();
    std::sort(cores.begin(), cores.end());
    cores.erase(std::unique(cores.begin(), cores.end()), cores.end());
    std::vector<int> allowed;
    bool use_smt = false;
#ifdef __linux__
    allowed = allowed_cpus();
    using Key = std::pair<long, long>;
    const auto key_of = [](int cpu) -> Key {
        const long core = topology(cpu, "core_id");
        if (core < 0) { return {0x7fffffffL, cpu}; }
        return {topology(cpu, "physical_package_id"), core};
    };
    std::map<Key, std::vector<int>> allowed_by_core;
    for (const int cpu : allowed) { allowed_by_core[key_of(cpu)].push_back(cpu); }
    std::map<Key, int> rep_by_key;
    for (const int cpu : cores) { rep_by_key.emplace(key_of(cpu), cpu); }
    std::vector<int> shared_aux_actual;
    if (!smt && aux_shared_core_enabled()) {
        for (auto it = allowed_by_core.rbegin(); it != allowed_by_core.rend(); ++it) {
            if (it->second.size() >= 2) {
                shared_aux_actual.assign(it->second.begin(), it->second.begin() + 2);
                std::sort(shared_aux_actual.begin(), shared_aux_actual.end());
                break;
            }
        }
    }
    const auto rep_of = [&](int cpu) {
        if (use_smt) { return cpu; }
        const auto it = rep_by_key.find(key_of(cpu));
        return it != rep_by_key.end() ? it->second : cpu;
    };
    if (smt) {
        use_smt = true;
        cores.clear();
        for (const auto& entry : allowed_by_core) {
            for (const int cpu : entry.second) { cores.push_back(cpu); }
        }
    }
#else
    allowed = cores;
    const auto rep_of = [](int cpu) { return cpu; };
#endif
    std::vector<int> pool_reps;
    std::map<int, int> preferred;
    const std::string_view pool_clean = trimmed(pool_text);
    if (!pool_clean.empty()) {
        const std::vector<int> requested = parse_cpu_list(std::string(pool_clean));
        if (requested.empty()) {
            throw std::invalid_argument("CPU pool cores take a CPU list such as 1,2,6-20");
        }
        std::vector<int> mapped;
#if defined(__linux__)
        if (use_smt) {
            for (const int cpu : requested) {
                if (cpu < 0 || cpu >= CPU_SETSIZE) { continue; }
                const auto it = allowed_by_core.find(key_of(cpu));
                if (it == allowed_by_core.end()) { continue; }
                for (const int actual : it->second) {
                    if (std::find(mapped.begin(), mapped.end(), actual) == mapped.end()) {
                        mapped.push_back(actual);
                    }
                }
            }
        } else
#endif
        {
            mapped = core_cpus_for(requested);
        }
        if (mapped.empty()) {
            throw std::invalid_argument(
                "CPU pool cores: no requested CPU lies in the process affinity mask");
        }
        for (const int actual : mapped) {
            const int rep = rep_of(actual);
            if (std::find(pool_reps.begin(), pool_reps.end(), rep) == pool_reps.end()) {
                pool_reps.push_back(rep);
                preferred.emplace(rep, actual);
            }
        }
    }
    const ServiceCpuSelection service = parse_service_cpus(service_text);
    std::vector<int> aux_actual, aux_reps;
    bool used_shared_aux = false;
    if (!service.automatic) {
        for (const int cpu : service.cpus) {
            if (std::find(allowed.begin(), allowed.end(), cpu) == allowed.end()) {
                throw std::invalid_argument("service CPUs: CPU " + std::to_string(cpu) +
                                            " is not in the process affinity mask");
            }
            aux_actual.push_back(cpu);
            const int rep = rep_of(cpu);
            if (std::find(aux_reps.begin(), aux_reps.end(), rep) == aux_reps.end()) {
                aux_reps.push_back(rep);
            }
        }
    } else if (request.workers == 0 && !shared_aux_actual.empty()) {
        aux_actual = shared_aux_actual;
        for (const int cpu : aux_actual) {
            const int rep = rep_of(cpu);
            if (std::find(aux_reps.begin(), aux_reps.end(), rep) == aux_reps.end()) {
                aux_reps.push_back(rep);
            }
        }
        used_shared_aux = true;
    }
    CpuLayout plan =
        plan_cpu_layout(cores, pool_reps, aux_reps, request.workers, service.pin);
    // With SMT workers, auto means every allowed logical CPU not reserved for aux threads;
    // the one-worker-per-physical-core cap would undo the extra hardware threads.
    if (request.workers == 0 && !use_smt) {
        const std::uint32_t cap = pool_cpu_count();
        if (cap > 0 && cap < plan.worker_threads) {
            plan = plan_cpu_layout(cores, pool_reps, aux_reps, cap, service.pin);
        }
    }
    CpuLayout out;
    out.worker_threads = plan.worker_threads;
    out.pin_workers    = plan.pin_workers;
    out.pin_aux        = plan.pin_aux;
    out.worker_cores.reserve(plan.worker_cores.size());
    for (const int rep : plan.worker_cores) {
        const auto it = preferred.find(rep);
        out.worker_cores.push_back(it != preferred.end() ? it->second : rep);
    }
    out.aux_cpus = service.automatic ? (used_shared_aux ? aux_actual : plan.aux_cpus)
                                     : aux_actual;
    return out;
}

std::uint32_t pool_cpu_count() {
#ifdef __linux__
    const auto logical = std::uint32_t(allowed_cpus().size());
#else
    const auto logical = std::uint32_t(usable_cpus());
#endif
    return pool_cpu_count(std::uint32_t(physical_core_cpus().size()), logical, usable_cpus());
}

std::uint32_t pool_cpu_count(std::uint32_t cores, std::uint32_t logical, std::uint32_t usable) {
    const auto share =
        std::uint32_t(std::uint64_t{usable} * cores / std::max({1U, cores, logical}));
    const auto spare = (usable + 7) / 8;
    return std::max(1U, std::min(share, usable - spare));
}

std::vector<RowTask> row_tasks(std::span<const RowPart> parts, std::uint32_t threads, int quantum,
                               double tasks_per_thread) {
    const double per_thread = tasks_per_thread > 0.0 && std::isfinite(tasks_per_thread)
                                  ? tasks_per_thread
                                  : 3.0;
    quantum                 = std::max(1, quantum);
    double total                = 0;
    for (const auto& part : parts) { total += double(std::max(part.rows, 0)) * part.cost; }
    std::vector<RowTask> tasks;
    if (!(total > 0)) { return tasks; }
    const double target = total / (per_thread * double(std::max(1U, threads)));
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const int rows = parts[i].rows;
        if (rows <= 0) { continue; }
        const long units = (rows + quantum - 1) / quantum;
        const long count =
            std::clamp(std::lround(double(rows) * parts[i].cost / target), 1L, units);
        for (long k = 0; k < count; ++k) {
            const int begin = int(units * k / count) * quantum;
            const int end   = std::min(rows, int(units * (k + 1) / count) * quantum);
            tasks.push_back({std::uint32_t(i), begin, end});
        }
    }
    return tasks;
}

void spin_hint() noexcept {
#if defined(_WIN32)
    YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

CpuSpinPool::CpuSpinPool(std::uint32_t worker_threads, bool pin,
                         std::span<const int> worker_cores, int caller_cpu) {
    std::vector<int> cpus;
    if (pin) {
#ifdef __linux__
        const std::vector<int> allowed = allowed_cpus();
        for (const int cpu : worker_cores) {
            if (cpu < 0 || cpu >= CPU_SETSIZE ||
                std::find(allowed.begin(), allowed.end(), cpu) == allowed.end()) {
                throw std::invalid_argument(
                    "CPU pool: a worker CPU is outside the process affinity mask");
            }
        }
        if (caller_cpu >= 0 &&
            (caller_cpu >= CPU_SETSIZE ||
             std::find(allowed.begin(), allowed.end(), caller_cpu) == allowed.end())) {
            throw std::invalid_argument(
                "CPU pool: the service CPU is outside the process affinity mask");
        }
#endif
        cpus.assign(worker_cores.begin(), worker_cores.end());
        if (cpus.empty()) {
            throw std::invalid_argument("CPU pool: no worker CPU was selected");
        }
        worker_threads = std::clamp(worker_threads, 1U, std::uint32_t(cpus.size()));
        caller_cpu_    = caller_cpu;
    } else {
        caller_cpu_    = -1;
        worker_threads = std::max(1U, worker_threads);
    }
    for (std::uint32_t i = 0; i < worker_threads; ++i) {
        const int cpu = pin && i < cpus.size() ? cpus[std::size_t(i)] : -1;
        workers_.emplace_back([this, cpu] { work(cpu); });
    }
}

CpuSpinPool::CpuSpinPool(std::uint32_t threads, bool pin, std::span<const int> cores) {
    std::vector<int> cpus;
    if (pin) {
        if (!cores.empty()) {
            cpus = core_cpus_for(cores);
            if (cpus.empty()) {
                throw std::invalid_argument(
                    "CPU pool: the selected CPU cores are outside the process affinity mask");
            }
        } else {
            cpus = configured_core_cpus();
        }
        threads = std::clamp(threads, 1U, std::max(1U, std::uint32_t(cpus.size())));
    }
    const auto cpu_of = [&](std::size_t i) { return i < cpus.size() ? cpus[i] : -1; };
    caller_cpu_ = cpu_of(0);
    for (std::uint32_t i = 1; i < std::max(1U, threads); ++i) {
        const int cpu = cpu_of(i);
        workers_.emplace_back([this, cpu] { work(cpu); });
    }
}

CpuSpinPool::~CpuSpinPool() {
    {
        std::lock_guard lock(mutex_);
        wake_line_.stop.store(true);
    }
    wake_.notify_all();
    for (auto& worker : workers_) { worker.join(); }
}

void CpuSpinPool::spin(bool on) {
    {
        std::lock_guard lock(mutex_);
        wake_line_.spinning.store(on);
    }
    wake_.notify_all();
}

void CpuSpinPool::pin_caller() {
    if (caller_cpu_ < 0 || caller_ == std::this_thread::get_id()) { return; }
    caller_ = std::this_thread::get_id();
    caller_pinned_ = pin_current(caller_cpu_);
}

void CpuSpinPool::drain() {
    std::uint64_t size = 0;
    std::size_t ran    = 0;
    for (;;) {
        const std::uint64_t ticket = ticket_.fetch_add(1, std::memory_order_acq_rel);
        const std::uint64_t now    = job_.size.load(std::memory_order_acquire);
        const std::size_t i        = std::size_t(ticket & 0xffffffffULL);
        if ((now >> 32) != (ticket >> 32) || i >= (now & 0xffffffffULL)) { break; }
        // A later run starts only once this part's jobs are counted, so every job of a part
        // belongs to one run.
        size = now;
        try {
            job_.call(job_.context, i);
        } catch (...) {
            std::lock_guard lock(failure_mutex_);
            if (!failure_) { failure_ = std::current_exception(); }
        }
        ++ran;
    }
    if (ran != 0) { finish(size, ran); }
}

void CpuSpinPool::finish(std::uint64_t size, std::size_t ran) {
    if (done_.fetch_add(ran, std::memory_order_acq_rel) + ran == (size & 0xffffffffULL)) {
        complete_.finished.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                 std::memory_order_relaxed);
        complete_.generation.store(size >> 32, std::memory_order_release);
    }
}

void CpuSpinPool::work(int cpu) {
    if (pin_current(cpu)) { ++pinned_workers_; }
    std::uint64_t seen = 0;
    for (;;) {
        if (wake_line_.stop.load()) { return; }
        const std::uint64_t generation = wake_line_.posted.load(std::memory_order_acquire);
        if (generation != seen) {
            seen = generation;
            drain();
            continue;
        }
        if (wake_line_.spinning.load(std::memory_order_relaxed)) {
            spin_hint();
            continue;
        }
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [&] {
            return wake_line_.stop.load() || wake_line_.spinning.load() ||
                   wake_line_.posted.load() != seen;
        });
    }
}

} // namespace ninfer
