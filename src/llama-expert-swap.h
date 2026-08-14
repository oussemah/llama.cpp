#pragma once

#include "llama.h"
#include "llama-mmap.h"

#include "ggml-cpp.h"

#include <memory>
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
    struct tensor_swap {
        ggml_tensor * tensor; // decode-model tensor (metadata swapped at runtime)
        ggml_tensor * pp;     // prompt-processing variant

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

    bool   active       = false;
    size_t total_bytes  = 0;
};

using llama_expert_swap_ptr = std::unique_ptr<llama_expert_swap>;

// load the expert tensors of the prompt-processing model
// returns nullptr on failure (incompatible architecture, shapes, or types)
llama_expert_swap_ptr llama_expert_swap_load(
        const llama_model & model,
        const char * path_pp);

// retarget the decode-model expert tensors to the prompt-processing variants
void llama_expert_swap_enter(llama_expert_swap * es);

// restore the original decode-model expert tensors
void llama_expert_swap_exit(llama_expert_swap * es);

// returns true if the prompt-processing variants are currently active
bool llama_expert_swap_active(const llama_expert_swap * es);
