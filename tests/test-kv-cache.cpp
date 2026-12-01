#include "llama-kv-cache.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-model.h"

#include <cmath>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    llama_backend_init();

    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_INKLING2_LOOP, llama_model_default_params()));
        init_model(*model, 2);
        auto & hparams = model->hparams;
        hparams.n_embd_head_k_full = hparams.n_embd_head_v_full = 128;
        hparams.n_embd_head_k_swa  = hparams.n_embd_head_v_swa  = 128;
        hparams.n_head_arr.fill(3);
        hparams.n_head_kv_arr.fill(1);
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        hparams.n_swa = 128;
        hparams.set_swa_pattern(2, true);
        hparams.n_sconv_channels = 16;
        hparams.n_shortconv_l_cache = 4;
        hparams.ssm_d_state = hparams.ssm_d_inner = 1;

        const size_t budget = 2048*(ggml_row_size(GGML_TYPE_Q8_0, 128) + ggml_row_size(GGML_TYPE_Q4_0, 128));
        llama_memory_hybrid_iswa mem(*model, false, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, false, false, 2048, 64,
                GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, 0, false, true,
                [](int32_t) { return true; }, [](int32_t) { return true; });

        GGML_ASSERT(!mem.get_kv_stream());
        GGML_ASSERT(!mem.get_mem_attn()->get_swa()->get_kv_stream());
        GGML_ASSERT(mem.get_mem_recr());

        bool rejected = false;
        try {
            llama_kv_cache_iswa invalid(*model, false, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, false, true,
                    2048, 1, 64, nullptr, nullptr, nullptr, nullptr, budget, 0);
        } catch (const std::runtime_error & e) {
            rejected = std::string(e.what()).find("q8_0 K cache and a q4_0 V cache") != std::string::npos;
        }
        GGML_ASSERT(rejected);

        hparams.n_head_arr.fill(2);
        rejected = false;
        try {
            llama_kv_cache_iswa invalid(*model, false, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, false, false, false, true,
                    2048, 1, 64, nullptr, nullptr, nullptr, nullptr, budget, 0);
        } catch (const std::runtime_error & e) {
            rejected = std::string(e.what()).find("head size 128 and GQA ratio 3") != std::string::npos;
        }
        GGML_ASSERT(rejected);

        hparams.n_head_arr.fill(3);
        rejected = false;
        try {
            llama_kv_cache_iswa invalid(*model, false, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, false, false, false, true,
                    2048, 1, 64, nullptr, nullptr, nullptr, nullptr, budget, 0);
        } catch (const std::runtime_error & e) {
            rejected = std::string(e.what()).find("attention cache on an offloaded device") != std::string::npos;
        }
        GGML_ASSERT(rejected);
    }

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 2048, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        constexpr uint32_t n_past = 1024;
        constexpr uint32_t n_query = 3;
        constexpr uint32_t n_tokens = n_past + n_query;
        llama_seq_id seq_id = 0;
        std::vector<llama_token> token(n_tokens, 1);
        std::vector<llama_pos> pos(n_tokens);
        std::vector<int32_t> n_seq_id(n_tokens, 1);
        std::vector<llama_seq_id *> seq_ids(n_tokens, &seq_id);
        std::iota(pos.begin(), pos.end(), 0);

        llama_ubatch ubatch = {};
        ubatch.n_tokens = n_tokens;
        ubatch.n_seq_tokens = n_tokens;
        ubatch.n_seqs = ubatch.n_seqs_unq = 1;
        ubatch.n_pos = 1;
        ubatch.token = token.data();
        ubatch.pos = pos.data();
        ubatch.n_seq_id = n_seq_id.data();
        ubatch.seq_id = seq_ids.data();
        ubatch.seq_id_unq = &seq_id;

        const auto sinfo = kv.find_slot(ubatch, false);
        GGML_ASSERT(!sinfo.empty());
        kv.apply_ubatch(sinfo, ubatch);
        ubatch.n_tokens = ubatch.n_seq_tokens = n_query;
        ubatch.token += n_past;
        ubatch.pos += n_past;
        ubatch.n_seq_id += n_past;
        ubatch.seq_id += n_past;

        const uint32_t n_kv = kv.get_n_kv(sinfo);
        const uint32_t n_cols = kv.get_n_kv_mask(n_kv, &sinfo, ubatch, true, true);
        const char * compact_env = std::getenv("LLAMA_KQ_MASK_COMPACT");
        const bool compact_enabled = compact_env == nullptr || std::atoi(compact_env) != 0;
        bool compact_available = true;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            compact_available &= ggml_backend_dev_type(ggml_backend_dev_get(i)) != GGML_BACKEND_DEVICE_TYPE_ACCEL;
        }
        GGML_ASSERT(n_kv == 1280 && n_cols == (compact_enabled && compact_available ? 512 : n_kv));
        GGML_ASSERT(kv.get_n_kv_mask(n_kv, &sinfo, ubatch, false, true) == n_kv);
        GGML_ASSERT(kv.get_n_kv_mask(n_kv, &sinfo, ubatch, true, false) == n_kv);

        {
            ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            GGML_ASSERT(cpu);
            model->devices.push_back({ true, ggml_backend_meta_device(&cpu, 1, nullptr, nullptr) });
            llama_kv_cache meta_kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, 2048, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            GGML_ASSERT(meta_kv.get_n_kv_mask(n_kv, nullptr, ubatch, true, true) == n_kv);
            model->devices.clear();
        }

        ggml_context_ptr ctx(ggml_init({ ggml_graph_overhead() + 16*ggml_tensor_overhead(), nullptr, true }));
        llm_attn_mask full;
        full.n_kv = n_kv;
        full.raw = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, n_kv, n_query, 1, 1);
        llm_attn_mask compact;
        compact.n_kv = n_kv;
        compact.raw = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, n_cols, n_query, 1, 1);

        constexpr int64_t head_size = 32;
        ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, head_size, n_query, 1, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, head_size, n_kv, 1, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, head_size, n_kv, 1, 1);
        ggml_tensor * out_full = ggml_flash_attn_ext(ctx.get(), q, k, v, full.raw, 1.0f, 0.0f, 0.0f);
        ggml_tensor * out_compact = ggml_flash_attn_ext(ctx.get(), q, k, v, compact.raw, 1.0f, 0.0f, 0.0f);
        ggml_cgraph * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, out_full);
        ggml_build_forward_expand(graph, out_compact);

        ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        GGML_ASSERT(backend);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        GGML_ASSERT(buffer);
        kv.set_input_attn_mask(full, &ubatch, true);
        kv.set_input_attn_mask(compact, &ubatch, true);

        const auto * full_data = static_cast<const ggml_fp16_t *>(full.raw->data);
        const auto * compact_data = static_cast<const ggml_fp16_t *>(compact.raw->data);
        for (uint32_t i = 0; i < n_query; ++i) {
            for (uint32_t j = 0; j < n_kv - n_cols; ++j) {
                GGML_ASSERT(full_data[i*n_kv + j] == ggml_fp32_to_fp16(0.0f));
            }
            for (uint32_t j = 0; j < n_cols; ++j) {
                GGML_ASSERT(full_data[i*n_kv + n_kv - n_cols + j] == compact_data[i*n_cols + j]);
            }
        }

        std::vector<float> q_data(head_size*n_query);
        std::vector<ggml_fp16_t> kv_data(head_size*n_kv);
        for (size_t i = 0; i < q_data.size(); ++i) {
            q_data[i] = std::sin(float(i));
        }
        for (size_t i = 0; i < kv_data.size(); ++i) {
            kv_data[i] = ggml_fp32_to_fp16(std::cos(float(i)));
        }
        ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(k, kv_data.data(), 0, ggml_nbytes(k));
        ggml_backend_tensor_set(v, kv_data.data(), 0, ggml_nbytes(v));
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS);
        std::vector<float> a(head_size*n_query), b(head_size*n_query);
        ggml_backend_tensor_get(out_full, a.data(), 0, ggml_nbytes(out_full));
        ggml_backend_tensor_get(out_compact, b.data(), 0, ggml_nbytes(out_compact));
        for (size_t i = 0; i < a.size(); ++i) {
            GGML_ASSERT(std::isfinite(a[i]) && std::abs(a[i] - b[i]) < 1e-6f);
        }

        GGML_ASSERT(kv.seq_rm(seq_id, 0, 1));
        GGML_ASSERT(kv.get_n_kv_mask(n_kv, &sinfo, ubatch, true, true) == n_kv);

        llama_seq_id other_seq = 1;
        std::vector<llama_token> other_token(384, 1);
        std::vector<llama_pos> other_pos(384);
        std::vector<int32_t> other_n_seq_id(384, 1);
        std::vector<llama_seq_id *> other_seq_ids(384, &other_seq);
        std::iota(other_pos.begin(), other_pos.end(), 0);
        llama_ubatch other = {};
        other.n_tokens = other.n_seq_tokens = other_token.size();
        other.n_seqs = other.n_seqs_unq = 1;
        other.n_pos = 1;
        other.token = other_token.data();
        other.pos = other_pos.data();
        other.n_seq_id = other_n_seq_id.data();
        other.seq_id = other_seq_ids.data();
        other.seq_id_unq = &other_seq;
        const auto other_sinfo = kv.find_slot(other, false);
        GGML_ASSERT(!other_sinfo.empty());
        kv.apply_ubatch(other_sinfo, other);

        const uint32_t n_all = kv.get_n_kv(other_sinfo);
        const uint32_t n_rows = kv.get_n_kv_rows(ubatch);
        GGML_ASSERT(n_rows < n_all);
        ggml_context_ptr rows_ctx(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
        llm_attn_mask full_rows;
        full_rows.n_kv = n_all;
        full_rows.block_uniform = true;
        full_rows.raw = ggml_new_tensor_4d(rows_ctx.get(), GGML_TYPE_F16, n_all, n_query, 1, 1);
        llm_attn_mask listed;
        listed.n_kv = n_all;
        listed.block_uniform = true;
        listed.raw = ggml_new_tensor_4d(rows_ctx.get(), GGML_TYPE_F16, n_rows, n_query, 1, 1);
        listed.rows = ggml_new_tensor_2d(rows_ctx.get(), GGML_TYPE_I32, n_rows, 1);
        ggml_backend_buffer_ptr rows_buffer(ggml_backend_alloc_ctx_tensors(rows_ctx.get(), backend.get()));
        GGML_ASSERT(rows_buffer);
        kv.set_input_attn_mask(full_rows, &ubatch, true);
        kv.set_input_attn_mask(listed, &ubatch, true);
        const auto * indexes = static_cast<const int32_t *>(listed.rows->data);
        const auto * full_rows_data = static_cast<const ggml_fp16_t *>(full_rows.raw->data);
        const auto * listed_data = static_cast<const ggml_fp16_t *>(listed.raw->data);
        for (uint32_t i = 0; i < n_query; ++i) {
            for (uint32_t j = 0; j < n_rows; ++j) {
                const ggml_fp16_t expected = indexes[j] < 0
                    ? ggml_fp32_to_fp16(-INFINITY)
                    : full_rows_data[i*n_all + indexes[j]];
                GGML_ASSERT(listed_data[i*n_rows + j] == expected);
            }
        }
    }

    llama_backend_free();
    return 0;
}
