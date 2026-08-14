#include "llama.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (line %d)\n", #cond, __LINE__); std::abort(); } } while (0)
#include <string>
#include <vector>

// tiny llama-MoE model dimensions
static constexpr int32_t N_EMBD   = 32;
static constexpr int32_t N_FF     = 32;
static constexpr int32_t N_HEAD   = 4;
static constexpr int32_t N_LAYER  = 2;
static constexpr int32_t N_EXPERT = 4;
static constexpr int32_t N_VOCAB  = 32;

// deterministic pseudo-random fill
static uint32_t g_rng = 42;
static float next_rand() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((g_rng >> 8) & 0xFFFF) / 65535.0f - 0.5f;
}

struct tinfo {
    std::string name;
    ggml_type   type;
    int         n_dims;
    int64_t     ne[3];
    bool        quantize_q8; // instead of f32 data, store q8_0
};

static void build_model(
        const char * path, bool quantize_experts_q8, int32_t expert_ff) {
    std::vector<tinfo> infos;

    const int64_t ne_qkv[3]   = { N_EMBD, N_EMBD, 0 };
    const int64_t ne_out[3]   = { N_EMBD, N_VOCAB, 0 };
    const int64_t ne_norm[3]  = { N_EMBD, 0, 0 };
    const int64_t ne_gate[3]  = { N_EMBD, N_EXPERT, 0 };
    const int64_t ne_exps[3]  = { N_EMBD, expert_ff, N_EXPERT };
    const int64_t ne_down[3]  = { expert_ff, N_EMBD, N_EXPERT };

    auto add = [&](const std::string & name, ggml_type type, int n_dims, const int64_t * ne, bool q4k) {
        tinfo t;
        t.name = name;
        t.type = q4k ? GGML_TYPE_Q8_0 : type;
        t.n_dims = n_dims;
        for (int i = 0; i < 3; ++i) {
            t.ne[i] = ne[i];
        }
        t.quantize_q8 = q4k;
        infos.push_back(t);
    };

    add("token_embd.weight",      GGML_TYPE_F32, 2, ne_out,  false);
    add("output_norm.weight",     GGML_TYPE_F32, 1, ne_norm, false);
    add("output.weight",          GGML_TYPE_F32, 2, ne_out,  false);
    for (int i = 0; i < N_LAYER; ++i) {
        const std::string l = "blk." + std::to_string(i) + ".";
        add(l + "attn_norm.weight",     GGML_TYPE_F32, 1, ne_norm, false);
        add(l + "attn_q.weight",        GGML_TYPE_F32, 2, ne_qkv, false);
        add(l + "attn_k.weight",        GGML_TYPE_F32, 2, ne_qkv, false);
        add(l + "attn_v.weight",        GGML_TYPE_F32, 2, ne_qkv, false);
        add(l + "attn_output.weight",   GGML_TYPE_F32, 2, ne_qkv, false);
        add(l + "ffn_norm.weight",      GGML_TYPE_F32, 1, ne_norm, false);
        add(l + "ffn_gate_inp.weight",  GGML_TYPE_F32, 2, ne_gate, false);
        add(l + "ffn_gate_exps.weight", GGML_TYPE_F32, 3, ne_exps, quantize_experts_q8);
        add(l + "ffn_up_exps.weight",   GGML_TYPE_F32, 3, ne_exps, quantize_experts_q8);
        add(l + "ffn_down_exps.weight", GGML_TYPE_F32, 3, ne_down, quantize_experts_q8);
    }

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "llama");
    gguf_set_val_str(gguf, "general.name", "tiny-moe");
    gguf_set_val_u32(gguf, "llama.context_length", 64);
    gguf_set_val_u32(gguf, "llama.embedding_length", N_EMBD);
    gguf_set_val_u32(gguf, "llama.feed_forward_length", N_FF);
    gguf_set_val_u32(gguf, "llama.block_count", N_LAYER);
    gguf_set_val_u32(gguf, "llama.attention.head_count", N_HEAD);
    gguf_set_val_u32(gguf, "llama.attention.head_count_kv", N_HEAD);
    gguf_set_val_f32(gguf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gguf, "llama.expert_count", N_EXPERT);
    gguf_set_val_u32(gguf, "llama.expert_used_count", 2);
    gguf_set_val_u32(gguf, "llama.vocab_size", N_VOCAB);
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "no_vocab");

    ggml_init_params params = {
        /*.mem_size   =*/ 512 * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    // create all tensors, then allocate one host buffer for their data
    for (auto & t : infos) {
        ggml_tensor * tensor = ggml_new_tensor(ctx, t.type, t.n_dims, t.ne);
        CHECK(tensor != nullptr);
        ggml_set_name(tensor, t.name.c_str());
    }

    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(backend != nullptr);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf != nullptr);

    // fill the tensor data and add them to the gguf
    for (auto & t : infos) {
        ggml_tensor * tensor = ggml_get_tensor(ctx, t.name.c_str());
        CHECK(tensor != nullptr);

        const size_t n_elems = ggml_nelements(tensor);
        std::vector<float> f32(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            f32[i] = next_rand();
        }

        if (t.quantize_q8) {
            ggml_quantize_chunk(GGML_TYPE_Q8_0, f32.data(), tensor->data, 0,
                    t.ne[1] * t.ne[2], t.ne[0], nullptr);
        } else {
            memcpy(tensor->data, f32.data(), n_elems * sizeof(float));
        }

        gguf_add_tensor(gguf, tensor);
    }

    FILE * f = fopen(path, "wb");
    CHECK(f != nullptr);
    gguf_write_to_file_ptr(gguf, f, false);
    fclose(f);

    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    gguf_free(gguf);
}

static bool logits_are_valid(const float * logits, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (logits[i] != logits[i]) {
            return false; // NaN
        }
    }
    return true;
}

int main() {
    llama_backend_init();

    const std::string dir = "./test-expert-swap.tmp/";
    const std::string main_path    = dir + "main.gguf";
    const std::string pp_path      = dir + "pp.gguf";
    const std::string pp_bad_quant = dir + "pp-bad-quant.gguf";
    const std::string pp_bad_shape = dir + "pp-bad-shape.gguf";

    // create the working directory
    std::filesystem::create_directories(dir);

    // build the models
    {
        g_rng = 42;
        build_model(main_path.c_str(), false, N_FF);
        g_rng = 4242;
        build_model(pp_path.c_str(), false, N_FF);
        g_rng = 4242;
        build_model(pp_bad_quant.c_str(), true, N_FF);   // experts stored as Q4_K
        g_rng = 4242;
        build_model(pp_bad_shape.c_str(), false, 64);    // experts have a different shape
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(main_path.c_str(), mparams);
    CHECK(model != nullptr);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx    = 64;
    cparams.n_batch  = 8;
    cparams.n_ubatch = 8;

    llama_context * ctx = llama_init_from_model(model, cparams);
    CHECK(ctx != nullptr);

    // load the prompt-processing experts
    CHECK(llama_context_set_prompt_processing_model(ctx, pp_path.c_str()));
    CHECK(!llama_context_prompt_processing_active(ctx));

    // swap in the prompt-processing experts and decode a batch
    llama_context_set_prompt_processing(ctx, true);
    CHECK(llama_context_prompt_processing_active(ctx));

    llama_token tokens[] = { 0, 1, 2, 3 };
    llama_batch batch = llama_batch_get_one(tokens, 4);
    CHECK(llama_decode(ctx, batch) == 0);
    llama_synchronize(ctx);
    const float * logits_pp = llama_get_logits_ith(ctx, -1);
    CHECK(logits_pp != nullptr);
    CHECK(logits_are_valid(logits_pp, llama_vocab_n_tokens(llama_model_get_vocab(model))));

    // save the prompt-processing result before it is overwritten
    std::vector<float> logits_pp_copy(logits_pp, logits_pp + llama_vocab_n_tokens(llama_model_get_vocab(model)));

    // swap back to the decode model and decode again
    llama_context_set_prompt_processing(ctx, false);
    CHECK(!llama_context_prompt_processing_active(ctx));

    CHECK(llama_decode(ctx, batch) == 0);
    llama_synchronize(ctx);
    const float * logits_dec = llama_get_logits_ith(ctx, -1);
    CHECK(logits_dec != nullptr);
    CHECK(logits_are_valid(logits_dec, llama_vocab_n_tokens(llama_model_get_vocab(model))));
    // the decode experts produce a different result than the prompt-processing ones
    CHECK(memcmp(logits_pp_copy.data(), logits_dec, sizeof(float) * llama_vocab_n_tokens(llama_model_get_vocab(model))) != 0);

    // switching to the same mode is a no-op
    llama_context_set_prompt_processing(ctx, false);
    CHECK(!llama_context_prompt_processing_active(ctx));

    // a different quantization with the same expert shape is accepted
    CHECK(llama_context_set_prompt_processing_model(ctx, pp_bad_quant.c_str()));
    llama_context_set_prompt_processing(ctx, true);
    CHECK(llama_context_prompt_processing_active(ctx));
    CHECK(llama_decode(ctx, batch) == 0);
    llama_synchronize(ctx);
    llama_context_set_prompt_processing(ctx, false);
    CHECK(!llama_context_prompt_processing_active(ctx));

    // incompatible expert shape must be rejected
    CHECK(!llama_context_set_prompt_processing_model(ctx, pp_bad_shape.c_str()));
    CHECK(!llama_context_prompt_processing_active(ctx));

    // restore a valid prompt-processing model and swap once more
    CHECK(llama_context_set_prompt_processing_model(ctx, pp_path.c_str()));
    llama_context_set_prompt_processing(ctx, true);
    CHECK(llama_decode(ctx, batch) == 0);
    llama_synchronize(ctx);
    llama_context_set_prompt_processing(ctx, false);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    printf("test-expert-swap: PASSED\n");
    return 0;
}
