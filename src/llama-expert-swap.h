#pragma once

#include "llama.h"
#include "llama-mmap.h"

#include "ggml-cpp.h"

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

struct llama_model;

// runtime swapping of the per-expert weight tensors between the decode model
// and a lower-quant prompt-processing variant of the same architecture
//
// the prompt-processing model is expected to be quantized differently only in
// its expert tensors; the shared layers of the decode model are always used.
// the expert tensors of the decode model must be host-resident (for example
// when the MoE expert cache is enabled), otherwise the swap cannot evict them
// from VRAM
struct llama_expert_swap {
    // page-aligned, merged byte ranges covering the prompt-processing expert
    // tensors in the mapped files. used for background prefault and for
    // mlock/munlock while the prompt-processing experts are active.
    struct page_range {
        const void * addr = nullptr;
        size_t      size = 0;
    };

    struct tensor_swap {
        ggml_tensor * tensor; // decode-model tensor (metadata swapped at runtime)
        ggml_tensor * pp;     // prompt-processing variant (host-resident)
        ggml_tensor * pp_gpu = nullptr; // optional VRAM-resident PP variant
        ggml_backend_buffer_t pp_gpu_buf = nullptr;

        // original state of `tensor`, restored when deactivating the swap
        ggml_type           type_orig;
        size_t              nb_orig[GGML_MAX_DIMS];
        void *              data_orig;
        ggml_backend_buffer_t buffer_orig;
        ggml_tensor *       view_src_orig;
        size_t              view_offs_orig;
    };

    std::vector<tensor_swap> swaps;

    // keep the prompt-processing model files and their mappings alive for as
    // long as the swap tensors reference them
    llama_files files;
    llama_mmaps mappings;

    // host buffers wrapping the mapped expert regions
    std::vector<ggml_backend_buffer_ptr> bufs;

    // context holding the prompt-processing tensor metadata
    ggml_context_ptr ctx;

    // context holding the optional VRAM-resident prompt-processing tensor
    // metadata. kept separate from `ctx` because `prepare_gpu` may retry
    // multiple backends/allocations and ggml contexts cannot free individual
    // tensor objects; resetting this dedicated context on each prepare avoids
    // exhausting the main tensor context over repeated swaps.
    ggml_context_ptr gpu_ctx;

    bool   active       = false;
    size_t total_bytes  = 0;

    std::vector<page_range> pp_ranges;

    std::atomic<bool> prefetch_stop{false};
    std::thread       prefetch_thread;

    bool   pp_locked    = false;
    size_t pp_locked_bytes = 0;

    ~llama_expert_swap();

    // fault the mapped prompt-processing expert ranges into the page cache in
    // the background so the first swap does not pay a full cold-page read
    void start_prefetch();

    // lock / unlock the prompt-processing expert ranges. locking guarantees
    // residency while the prompt-processing experts are active and is a no-op
    // on systems where mlock fails or is unavailable
    void lock_pp();
    void unlock_pp();

    // allocate VRAM buffers for the last `n_gpu_layers` prompt-processing
    // expert layers and copy their weights from the mapped host tensors.
    // layers are attempted on the supplied backends in order and a layer that
    // does not fit anywhere remains on the CPU path
    bool prepare_gpu(const std::vector<ggml_backend_t> & backends, int64_t n_layer, int n_gpu_layers);

    // free every VRAM prompt-processing buffer prepared above
    void release_gpu();
};

using llama_expert_swap_ptr = std::unique_ptr<llama_expert_swap>;

// load the expert tensors of the prompt-processing model
// returns nullptr on failure (incompatible architecture, shapes, or types)
llama_expert_swap_ptr llama_expert_swap_load(
        const llama_model & model,
        const char * path_pp);

// retarget the decode-model expert tensors to the prompt-processing variants
// `lock` also mlocks the prompt-processing expert pages (default for callers
// that swap without a surrounding scheduler rebuild)
void llama_expert_swap_enter(llama_expert_swap * es, bool lock = true);

// restore the original decode-model expert tensors
// `unlock` also munlocks the prompt-processing expert pages
void llama_expert_swap_exit(llama_expert_swap * es, bool unlock = true);

// returns true if the prompt-processing variants are currently active
bool llama_expert_swap_active(const llama_expert_swap * es);
