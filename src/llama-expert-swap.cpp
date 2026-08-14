#include "llama-expert-swap.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-model-loader.h"

#include "ggml-backend.h"

#include <cstring>
#include <stdexcept>

// tensors whose name matches one of these patterns carry the routed per-expert
// weights and can be swapped with the prompt-processing model variants
// note: shared-expert tensors (_shexp) are shared layers and stay with the
// decode model, matching the MoE expert cache eligibility
static bool llama_expert_swap_is_expert_name(const std::string & name) {
    return name.find("_exps")    != std::string::npos ||
           name.find("_chexps")  != std::string::npos;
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

    return res;
}

static void llama_expert_swap_set_tensor(
        llama_expert_swap::tensor_swap & entry, bool use_pp) {
    ggml_tensor * t = entry.tensor;

    if (use_pp) {
        t->type       = entry.pp->type;
        t->data       = entry.pp->data;
        t->buffer     = entry.pp->buffer;
        t->view_src   = nullptr;
        t->view_offs  = 0;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            t->nb[d] = entry.pp->nb[d];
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

void llama_expert_swap_enter(llama_expert_swap * es) {
    if (es == nullptr || es->active) {
        return;
    }
    for (auto & entry : es->swaps) {
        llama_expert_swap_set_tensor(entry, true);
    }
    es->active = true;
}

void llama_expert_swap_exit(llama_expert_swap * es) {
    if (es == nullptr || !es->active) {
        return;
    }
    for (auto & entry : es->swaps) {
        llama_expert_swap_set_tensor(entry, false);
    }
    es->active = false;
}

bool llama_expert_swap_active(const llama_expert_swap * es) {
    return es != nullptr && es->active;
}
