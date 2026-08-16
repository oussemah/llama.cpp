#include "llama-expert-swap.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-model-loader.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <cstring>
#include <stdexcept>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <sys/mman.h>
#    include <unistd.h>
#    if defined(__linux__)
#        include <sys/syscall.h>
#    endif
#endif

// tensors whose name matches one of these patterns carry the routed per-expert
// weights and can be swapped with the prompt-processing model variants
// note: shared-expert tensors (_shexp) are shared layers and stay with the
// decode model, matching the MoE expert cache eligibility
static bool llama_expert_swap_is_expert_name(const std::string & name) {
    return name.find("_exps")    != std::string::npos ||
           name.find("_chexps")  != std::string::npos;
}

static bool llama_expert_swap_env_bool(const char * name, bool default_value) {
    const char * value = getenv(name);
    return value ? atoi(value) != 0 : default_value;
}

static size_t llama_expert_swap_page_size() {
#if defined(_WIN32)
    SYSTEM_INFO info = {};
    GetSystemInfo(&info);
    return info.dwPageSize > 0 ? (size_t) info.dwPageSize : 4096;
#else
    const long page = sysconf(_SC_PAGESIZE);
    return page > 0 ? (size_t) page : 4096;
#endif
}

static void llama_expert_swap_add_range(
        std::vector<llama_expert_swap::page_range> & ranges,
        const void * addr, size_t bytes) {
    if (!addr || bytes == 0) {
        return;
    }
    const size_t page = llama_expert_swap_page_size();
    const uintptr_t begin = (uintptr_t) addr & ~((uintptr_t) page - 1);
    const uintptr_t end   = (uintptr_t) addr + bytes;
    const size_t size = ((end - begin + page - 1) / page) * page;
    ranges.push_back({(const void *) begin, size});
}

static void llama_expert_swap_merge_ranges(
        std::vector<llama_expert_swap::page_range> & ranges) {
    if (ranges.empty()) {
        return;
    }
    std::sort(ranges.begin(), ranges.end(),
            [](const llama_expert_swap::page_range & a,
               const llama_expert_swap::page_range & b) {
                return (uintptr_t) a.addr < (uintptr_t) b.addr;
            });
    std::vector<llama_expert_swap::page_range> merged;
    merged.reserve(ranges.size());
    for (const auto & range : ranges) {
        if (merged.empty()) {
            merged.push_back(range);
            continue;
        }
        auto & last = merged.back();
        const uintptr_t last_end = (uintptr_t) last.addr + last.size;
        const uintptr_t next_beg = (uintptr_t) range.addr;
        if (next_beg <= last_end) {
            const uintptr_t next_end = next_beg + range.size;
            last.size = (size_t) (std::max(last_end, next_end) - (uintptr_t) last.addr);
        } else {
            merged.push_back(range);
        }
    }
    ranges.swap(merged);
}

static bool llama_expert_swap_lock_range(const void * addr, size_t size) {
#if defined(_WIN32)
    return VirtualLock((void *) addr, size) != 0;
#elif defined(_POSIX_MEMLOCK_RANGE)
    // MLOCK_ONFAULT avoids faulting 90+ GiB of mapped experts synchronously:
    // pages are locked as they are faulted in by the background prefetch or by
    // the CPU MUL_MAT_ID workers, so the swap itself does not block on NVMe
#if defined(__linux__) && defined(SYS_mlock2)
    if (syscall(SYS_mlock2, addr, size, 1) == 0) {
        return true;
    }
#endif
    return mlock(addr, size) == 0;
#else
    GGML_UNUSED(addr);
    GGML_UNUSED(size);
    return false;
#endif
}

static void llama_expert_swap_unlock_range(const void * addr, size_t size) {
#if defined(_WIN32)
    (void) VirtualUnlock((void *) addr, size);
#elif defined(_POSIX_MEMLOCK_RANGE)
    (void) munlock(addr, size);
#else
    GGML_UNUSED(addr);
    GGML_UNUSED(size);
#endif
}

static int llama_expert_swap_layer_number(const char * name) {
    if (!name || strncmp(name, "blk.", 4) != 0) {
        return -1;
    }
    return atoi(name + 4);
}

static bool llama_expert_swap_prefault_range(const void * addr, size_t size) {
#if defined(_WIN32)
    GGML_UNUSED(addr);
    GGML_UNUSED(size);
    return false;
#else
    // MADV_POPULATE_READ synchronously faults the range in the background
    // prefetch thread; POSIX_MADV_WILLNEED alone is only advisory and does
    // not reliably make 90+ GiB of mapped experts resident before the swap
#if defined(MADV_POPULATE_READ)
    if (madvise(const_cast<void *>(addr), size, MADV_POPULATE_READ) == 0) {
        return true;
    }
#endif
#if defined(POSIX_MADV_WILLNEED)
    return posix_madvise(const_cast<void *>(addr), size, POSIX_MADV_WILLNEED) == 0;
#else
    GGML_UNUSED(addr);
    GGML_UNUSED(size);
    return false;
#endif
#endif
}

llama_expert_swap_ptr llama_expert_swap_load(
        const llama_model & model,
        const char * path_pp) {
    llama_expert_swap_ptr res(new llama_expert_swap());

    // open the prompt-processing file and map it so the expert data can be read
    std::vector<std::string> splits;
    llama_model_loader ml(
            /*.metadata =*/ nullptr,
            /*.set_tensor_data =*/ nullptr,
            /*.set_tensor_data_ud =*/ nullptr,
            path_pp, splits, /*.file =*/ nullptr,
            LLAMA_LOAD_MODE_MMAP,
            /*.check_tensors =*/ false,
            /*.no_alloc =*/ false,
            /*.load_mtp =*/ false,
            /*.kv_overrides =*/ nullptr,
            /*.tensor_buft_overrides =*/ nullptr);
    ml.init_mappings(false, nullptr);

    // collect the prompt-processing tensor metadata for every swappable
    // decode-model expert tensor
    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> found; // (decode, pp meta)

    size_t total_bytes = 0;
    for (const auto & [name, tensor] : model.tensors_by_name) {
        if (tensor == nullptr || !llama_expert_swap_is_expert_name(name)) {
            continue;
        }

        if (tensor->view_src != nullptr) {
            throw std::runtime_error(format(
                    "expert tensor '%s' is a view, expert swapping is not supported for this model", name.c_str()));
        }

        // the decode-model experts must be host-resident so that the swap can
        // evict them from VRAM (e.g. when the MoE expert cache is enabled)
        if (tensor->buffer == nullptr || !ggml_backend_buffer_is_host(tensor->buffer)) {
            throw std::runtime_error(format(
                    "expert tensor '%s' is not host-resident; enable the MoE expert cache (or keep the experts on CPU) to use --prompt-processing-model", name.c_str()));
        }

        const ggml_tensor * meta = ml.require_tensor_meta(name);

        if (ggml_n_dims(meta) != ggml_n_dims(tensor)) {
            throw std::runtime_error(format(
                    "prompt-processing model tensor '%s' has %d dims, expected %d", name.c_str(), ggml_n_dims(meta), ggml_n_dims(tensor)));
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (meta->ne[d] != tensor->ne[d]) {
                throw std::runtime_error(format(
                        "prompt-processing model tensor '%s' has incompatible shape", name.c_str()));
            }
        }
        if (meta->type != tensor->type) {
            LLAMA_LOG_INFO("%s: swapping tensor '%s' between quantizations %s (decode) and %s (prompt-processing)\n",
                    __func__, name.c_str(), ggml_type_name(tensor->type), ggml_type_name(meta->type));
        }

        found.emplace_back(tensor, meta);
        total_bytes += ggml_nbytes(meta);
    }

    if (found.empty()) {
        throw std::runtime_error("no swappable expert tensors found in the prompt-processing model");
    }

    // allocate a host context for the prompt-processing expert tensors
    const size_t ctx_size = found.size() * (ggml_tensor_overhead() + 128) + 1024;
    ggml_init_params params;
    params.mem_size   = ctx_size;
    params.mem_buffer = nullptr;
    params.no_alloc   = true;
    ggml_context_ptr ctx(ggml_init(params));
    if (ctx == nullptr) {
        throw std::runtime_error("failed to allocate prompt-processing tensor context");
    }

    std::vector<ggml_tensor *> pp_tensors;
    pp_tensors.reserve(found.size());
    for (const auto & [tensor, meta] : found) {
        ggml_tensor * pp = ggml_dup_tensor(ctx.get(), meta);
        if (pp == nullptr) {
            throw std::runtime_error(format("failed to allocate prompt-processing tensor '%s'", ggml_get_name(meta)));
        }
        ggml_set_name(pp, ggml_get_name(meta));
        pp_tensors.push_back(pp);
    }

    // wrap the mapped expert regions in host buffers, one per file, so that
    // the prompt-processing experts are served from the page cache instead of
    // being copied into RAM (their total size is comparable to the main model)
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        throw std::runtime_error("no CPU backend device available for prompt-processing tensors");
    }

    res->bufs.resize(ml.files.size());
    const size_t max_tensor_size = ggml_get_max_tensor_size(ctx.get());
    for (size_t idx = 0; idx < ml.files.size(); ++idx) {
        size_t first, last;
        void * addr;
        ml.get_mapping_range(&first, &last, &addr, (int) idx, ctx.get());
        if (first >= last) {
            continue;
        }

        ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(
                cpu_dev, (char *) addr + first, last - first, max_tensor_size);
        if (buf == nullptr) {
            throw std::runtime_error(format("failed to map prompt-processing expert region of file %zu", idx));
        }
        res->bufs[idx].reset(buf);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    // point each prompt-processing tensor into the mapped data
    for (ggml_tensor * pp : pp_tensors) {
        const auto & w = ml.require_weight(ggml_get_name(pp));
        const auto & mapping = ml.mappings.at(w.idx);
        const ggml_status status = ggml_backend_tensor_alloc(
                res->bufs[w.idx].get(), pp,
                (uint8_t *) mapping->addr() + w.offs);
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error(format("failed to map prompt-processing tensor '%s'", ggml_get_name(pp)));
        }
    }

    // page-aligned ranges used by the background prefault and by mlock while
    // the prompt-processing tensors are active
    res->pp_ranges.reserve(pp_tensors.size());
    for (ggml_tensor * pp : pp_tensors) {
        llama_expert_swap_add_range(res->pp_ranges, pp->data, ggml_nbytes(pp));
    }
    llama_expert_swap_merge_ranges(res->pp_ranges);

    // keep the model files and mappings alive for the lifetime of the swap
    res->files    = std::move(ml.files);
    res->mappings = std::move(ml.mappings);
    res->ctx      = std::move(ctx);

    // record the swap entries
    for (size_t i = 0; i < found.size(); ++i) {
        ggml_tensor * tensor = found[i].first;
        ggml_tensor * pp     = pp_tensors[i];

        llama_expert_swap::tensor_swap entry;
        entry.tensor       = tensor;
        entry.pp           = pp;
        entry.type_orig    = tensor->type;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            entry.nb_orig[d] = tensor->nb[d];
        }
        entry.data_orig       = tensor->data;
        entry.buffer_orig     = tensor->buffer;
        entry.view_src_orig   = tensor->view_src;
        entry.view_offs_orig  = tensor->view_offs;

        res->swaps.push_back(entry);
    }

    res->total_bytes = total_bytes;

    size_t range_bytes = 0;
    for (const auto & range : res->pp_ranges) {
        range_bytes += range.size;
    }
    LLAMA_LOG_INFO("%s: mapped %zu prompt-processing expert tensors (%.2f MiB), prefault ranges %.2f MiB\n",
            __func__, res->swaps.size(), res->total_bytes / 1024.0 / 1024.0,
            range_bytes / 1024.0 / 1024.0);

    res->start_prefetch();

    return res;
}

llama_expert_swap::~llama_expert_swap() {
    prefetch_stop.store(true);
    if (prefetch_thread.joinable()) {
        prefetch_thread.join();
    }
    release_gpu();
    if (pp_locked) {
        unlock_pp();
    }
}

void llama_expert_swap::start_prefetch() {
    if (!llama_expert_swap_env_bool("LLAMA_EXPERT_SWAP_PREFETCH", true) ||
        pp_ranges.empty()) {
        return;
    }

    prefetch_stop.store(false);
    prefetch_thread = std::thread([this]() {
        const int64_t t_start_us = ggml_time_us();

        size_t total_bytes = 0;
        for (const auto & range : pp_ranges) {
            total_bytes += range.size;
        }

        int prefetch_pct = 80;
        if (const char * env = getenv("LLAMA_EXPERT_SWAP_PREFETCH_PCT")) {
            const int v = atoi(env);
            if (v >= 0 && v <= 100) {
                prefetch_pct = v;
            }
        }
        std::atomic<size_t> bytes_remaining{(total_bytes * (size_t) prefetch_pct) / 100};

        unsigned n_threads = std::min<unsigned>(4, (unsigned) pp_ranges.size());
        if (n_threads == 0) {
            n_threads = 1;
        }

        std::atomic<size_t> next_range{0};
        std::atomic<size_t> bytes_ok{0};
        std::atomic<size_t> bytes_bad{0};
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (unsigned i = 0; i < n_threads; ++i) {
            workers.emplace_back([&]() {
                for (;;) {
                    if (prefetch_stop.load()) {
                        return;
                    }
                    const size_t index = next_range.fetch_add(1);
                    if (index >= pp_ranges.size()) {
                        return;
                    }
                    const auto & range = pp_ranges[index];
                    size_t to_fault = range.size;
                    size_t before = bytes_remaining.fetch_sub(to_fault);
                    if (before == 0) {
                        bytes_remaining.fetch_add(to_fault);
                        return;
                    }
                    if (before < to_fault) {
                        bytes_remaining.fetch_add(to_fault - before);
                        to_fault = before;
                    }
                    if (llama_expert_swap_prefault_range(range.addr, to_fault)) {
                        bytes_ok.fetch_add(to_fault);
                    } else {
                        bytes_bad.fetch_add(to_fault);
                    }
                }
            });
        }
        for (auto & worker : workers) {
            worker.join();
        }

        LLAMA_LOG_INFO("%s: prompt-processing expert prefault finished: %.2f MiB advised (target %d%%), %.2f MiB failed, %.2f ms (%u threads)\n",
                __func__, (bytes_ok.load() + bytes_bad.load()) / 1024.0 / 1024.0,
                prefetch_pct,
                bytes_bad.load() / 1024.0 / 1024.0,
                (ggml_time_us() - t_start_us) / 1000.0,
                n_threads);
    });
}

void llama_expert_swap::lock_pp() {
    if (pp_locked) {
        return;
    }
    if (!llama_expert_swap_env_bool("LLAMA_EXPERT_SWAP_MLOCK", true)) {
        LLAMA_LOG_INFO("%s: prompt-processing expert mlock disabled\n", __func__);
        return;
    }
    if (pp_ranges.empty()) {
        return;
    }

    const int64_t t_start_us = ggml_time_us();
    size_t bytes_locked = 0;
    size_t bytes_failed = 0;
    for (const auto & range : pp_ranges) {
        if (llama_expert_swap_lock_range(range.addr, range.size)) {
            bytes_locked += range.size;
        } else {
            bytes_failed += range.size;
        }
    }
    pp_locked = true;
    pp_locked_bytes = bytes_locked;
    LLAMA_LOG_INFO("%s: locked %.2f MiB of prompt-processing expert pages (%.2f MiB failed) in %.2f ms\n",
            __func__, bytes_locked / 1024.0 / 1024.0,
            bytes_failed / 1024.0 / 1024.0,
            (ggml_time_us() - t_start_us) / 1000.0);
}

void llama_expert_swap::unlock_pp() {
    if (!pp_locked) {
        return;
    }

    const int64_t t_start_us = ggml_time_us();
    size_t bytes_unlocked = 0;
    for (const auto & range : pp_ranges) {
        llama_expert_swap_unlock_range(range.addr, range.size);
        bytes_unlocked += range.size;
    }
    LLAMA_LOG_INFO("%s: unlocked %.2f MiB of mapped prompt-processing expert pages in %.2f ms\n",
            __func__, bytes_unlocked / 1024.0 / 1024.0,
            (ggml_time_us() - t_start_us) / 1000.0);
    pp_locked = false;
    pp_locked_bytes = 0;
}

bool llama_expert_swap::prepare_gpu(
        const std::vector<ggml_backend_t> & backends, int64_t n_layer, int n_gpu_layers) {
    release_gpu();

    if (n_gpu_layers <= 0 || n_layer <= 0 || backends.empty()) {
        return true;
    }

    const int first_gpu_layer = std::max<int64_t>(0, n_layer - n_gpu_layers);

    // group the selected tensor entries by layer so a layer's gate/up/down
    // tensors are placed together on one device
    std::map<int, std::vector<tensor_swap *>> by_layer;
    for (auto & entry : swaps) {
        const int layer = llama_expert_swap_layer_number(ggml_get_name(entry.pp));
        if (layer >= first_gpu_layer) {
            by_layer[layer].push_back(&entry);
        }
    }
    if (by_layer.empty()) {
        return true;
    }

    // use a dedicated context for the GPU tensor metadata. ggml contexts do not
    // support freeing individual tensor objects, and this method can retry
    // multiple backends per layer, so allocating the retries in the main
    // `ctx` (which is sized for the host PP tensors) can exhaust it. size this
    // context for the worst case (every swapped tensor duplicated on every
    // backend) and reset it on each call to avoid accumulating stale metadata.
    const size_t max_gpu_tensors = swaps.size() * std::max<size_t>(1, backends.size());
    ggml_init_params gpu_params;
    gpu_params.mem_size   = max_gpu_tensors * (ggml_tensor_overhead() + 64) + 1024;
    gpu_params.mem_buffer = nullptr;
    gpu_params.no_alloc   = true;
    gpu_ctx.reset(ggml_init(gpu_params));
    if (!gpu_ctx) {
        LLAMA_LOG_WARN("%s: failed to allocate GPU tensor context\n", __func__);
        return false;
    }

    size_t bytes_placed = 0;
    int layers_placed = 0;
    for (auto & [layer, entries] : by_layer) {
        bool placed = false;
        for (ggml_backend_t backend : backends) {
            if (backend == nullptr) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
            if (buft == nullptr) {
                continue;
            }

            // avoid noisy cudaMalloc failures: estimate how much this layer
            // needs and skip a backend that clearly does not have it
            size_t need_bytes = 0;
            for (tensor_swap * entry : entries) {
                need_bytes += ggml_backend_buft_get_alloc_size(buft, entry->pp);
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
            if (free_bytes < need_bytes + (1u << 20)) {
                continue;
            }

            // create the GPU tensors first so all-or-nothing per layer is easy
            std::vector<ggml_tensor *> gpu_tensors;
            std::vector<ggml_backend_buffer_t> gpu_bufs;
            gpu_tensors.reserve(entries.size());
            gpu_bufs.reserve(entries.size());
            bool layer_ok = true;
            for (tensor_swap * entry : entries) {
                ggml_tensor * gpu = ggml_dup_tensor(gpu_ctx.get(), entry->pp);
                if (gpu == nullptr) {
                    layer_ok = false;
                    break;
                }
                ggml_set_name(gpu, ggml_get_name(entry->pp));

                const size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, gpu);
                ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, alloc_size);
                if (buf == nullptr) {
                    layer_ok = false;
                    break;
                }
                ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                // ggml_backend_tensor_alloc requires an address inside the
                // buffer; each tensor owns its own buffer, so use its base
                void * buf_base = ggml_backend_buffer_get_base(buf);
                if (buf_base == nullptr ||
                    ggml_backend_tensor_alloc(buf, gpu, buf_base) != GGML_STATUS_SUCCESS) {
                    ggml_backend_buffer_free(buf);
                    layer_ok = false;
                    break;
                }
                gpu_tensors.push_back(gpu);
                gpu_bufs.push_back(buf);
            }

            if (!layer_ok) {
                for (ggml_backend_buffer_t buf : gpu_bufs) {
                    ggml_backend_buffer_free(buf);
                }
                continue;
            }

            for (size_t i = 0; i < entries.size(); ++i) {
                ggml_backend_tensor_copy(entries[i]->pp, gpu_tensors[i]);
                entries[i]->pp_gpu = gpu_tensors[i];
                entries[i]->pp_gpu_buf = gpu_bufs[i];
                bytes_placed += ggml_nbytes(gpu_tensors[i]);
            }
            placed = true;
            layers_placed++;
            break;
        }
        if (!placed) {
            LLAMA_LOG_WARN("%s: no GPU backend could fit prompt-processing expert layer %d; keeping it on CPU\n",
                    __func__, layer);
        }
    }

    if (layers_placed > 0) {
        LLAMA_LOG_INFO("%s: placed %d of %d requested prompt-processing expert layer(s) in VRAM (%.2f MiB)\n",
                __func__, layers_placed, n_gpu_layers, bytes_placed / 1024.0 / 1024.0);
        return true;
    }

    LLAMA_LOG_WARN("%s: failed to place any of the last %d prompt-processing expert layer(s) in VRAM; using CPU for all of them\n",
            __func__, n_gpu_layers);
    return false;
}

void llama_expert_swap::release_gpu() {
    size_t bytes = 0;
    for (auto & entry : swaps) {
        if (entry.pp_gpu) {
            bytes += ggml_nbytes(entry.pp_gpu);
        }
        if (entry.pp_gpu_buf) {
            ggml_backend_buffer_free(entry.pp_gpu_buf);
        }
        entry.pp_gpu = nullptr;
        entry.pp_gpu_buf = nullptr;
    }
    if (bytes > 0) {
        LLAMA_LOG_INFO("%s: released %.2f MiB of prompt-processing VRAM experts\n",
                __func__, bytes / 1024.0 / 1024.0);
    }
    gpu_ctx.reset();
}

static void llama_expert_swap_set_tensor(
        llama_expert_swap::tensor_swap & entry, bool use_pp) {
    ggml_tensor * t = entry.tensor;

    if (use_pp) {
        ggml_tensor * pp = entry.pp_gpu ? entry.pp_gpu : entry.pp;
        t->type       = pp->type;
        t->data       = pp->data;
        t->buffer     = pp->buffer;
        t->view_src   = nullptr;
        t->view_offs  = 0;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            t->nb[d] = pp->nb[d];
        }
    } else {
        t->type       = entry.type_orig;
        t->data       = entry.data_orig;
        t->buffer     = entry.buffer_orig;
        t->view_src   = entry.view_src_orig;
        t->view_offs  = entry.view_offs_orig;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            t->nb[d] = entry.nb_orig[d];
        }
    }
}

void llama_expert_swap_enter(llama_expert_swap * es, bool lock) {
    if (es == nullptr || es->active) {
        return;
    }
    for (auto & entry : es->swaps) {
        llama_expert_swap_set_tensor(entry, true);
    }
    // guarantee that the prompt-processing expert pages are resident before
    // the first prefill batch runs; with a generous RLIMIT_MEMLOCK this also
    // protects them from page-cache eviction while they are active
    if (lock) {
        es->lock_pp();
    }
    es->active = true;
}

void llama_expert_swap_exit(llama_expert_swap * es, bool unlock) {
    if (es == nullptr || !es->active) {
        return;
    }
    for (auto & entry : es->swaps) {
        llama_expert_swap_set_tensor(entry, false);
    }
    if (unlock) {
        es->unlock_pp();
    }
    es->active = false;
}

bool llama_expert_swap_active(const llama_expert_swap * es) {
    return es != nullptr && es->active;
}
