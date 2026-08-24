// Minimal speculative decoding benchmark - simplified
#include "common.h"
#include "arg.h"
#include "speculative.h"
#include "sampling.h"
#include <chrono>
#include <cstdio>

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) return 1;
    common_init();

    auto init = common_init_from_params(params);
    if (!init) { fprintf(stderr, "Failed to load model\n"); return 1; }

    llama_context * ctx = init->context();
    auto & sp = params.speculative;
    sp.draft.ctx_tgt = ctx;

    common_speculative * spec = nullptr;
    llama_context * ctx_dft = nullptr;
    if (sp.has_dft()) {
        common_params p_dft;
        p_dft.model = sp.draft.mparams;
        p_dft.n_gpu_layers = sp.draft.n_gpu_layers;
        p_dft.n_parallel = 1;
        p_dft.n_ctx = 4096;
        p_dft.cpuparams = sp.draft.cpuparams;
        p_dft.cpuparams_batch = sp.draft.cpuparams_batch;
        auto init_dft = common_init_from_params(p_dft);
        if (init_dft && init_dft->model()) {
            ctx_dft = init_dft->context();
            sp.draft.ctx_dft = ctx_dft;
            init_dft.release();
            spec = common_speculative_init(sp, 1);
        }
    }
    fprintf(stderr, "%s\n", spec ? "Spec mode" : "Baseline mode");

    std::string prompt_str = "Write a short essay about artificial intelligence and its impact on society.";
    llama_tokens prompt_tokens = common_tokenize(ctx, prompt_str, false, true);
    fprintf(stderr, "Prompt: %d tokens\n", (int)prompt_tokens.size());

    if (spec) common_speculative_begin(spec, 0, prompt_tokens);

    // Prefill both
    llama_batch batch = llama_batch_init(prompt_tokens.size(), 0, 1);
    for (size_t i = 0; i < prompt_tokens.size(); i++)
        common_batch_add(batch, prompt_tokens[i], i, {0}, true);
    llama_decode(ctx, batch);
    if (spec) common_speculative_process(spec, batch);
    llama_batch_free(batch);

    int n_gen = 256, n_done = 0, n_runs = 0;
    common_sampler * smpl = init->sampler(0);
    llama_token last = prompt_tokens.back();
    llama_tokens draft_result;
    int32_t n_past = prompt_tokens.size();
    auto tg0 = std::chrono::high_resolution_clock::now();

    while (n_done < n_gen) {
        int n_draft = 0;
        llama_pos dft_pos = 0;

        // Draft
        if (spec) {
            dft_pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0);
            draft_result.clear();
            auto & dp = common_speculative_get_draft_params(spec, 0);
            dp.drafting = true;
            dp.n_max = sp.draft.n_max;
            dp.n_past = n_past;
            dp.id_last = last;
            dp.prompt = &prompt_tokens;
            dp.result = &draft_result;
            common_speculative_draft(spec);
            n_draft = (int)draft_result.size();
            if (n_draft > 0)
                llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, dft_pos + 1, -1);
        }

        // Build verify batch: [last, draft0, draft1, ...]
        int n_batch = 1 + n_draft;
        llama_batch db = llama_batch_init(n_batch, 0, 1);
        common_batch_add(db, last, n_past, {0}, true);
        for (int i = 0; i < n_draft; i++)
            common_batch_add(db, draft_result[i], n_past + 1 + i, {0}, true);
        n_runs++;

        if (llama_decode(ctx, db) != 0) {
            llama_pos tgt_pos = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
            fprintf(stderr, "tgt fail: n_done=%d n_past=%d nb=%d tgt_kv=%d\n", n_done, n_past, n_batch, (int)tgt_pos);
            llama_batch_free(db);
            break;
        }
        if (spec && n_draft > 0)
            common_speculative_process(spec, db);

        // Debug: print state
        if (n_done < 5) {
            llama_pos tgt_pos = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
            fprintf(stderr, "run %d: n_past=%d nb=%d ndraft=%d tgt_kv=%d\n", n_runs, n_past, n_batch, n_draft, (int)tgt_pos);
        }

        // Sample from each position using simple argmax (no sampler state issues)
        auto vocab = llama_get_model(ctx);
        auto n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(vocab));

        // Position 0: first output token
        {
            float * logits = llama_get_logits_ith(ctx, 0);
            last = 0;
            for (int t = 1; t < n_vocab; t++) if (logits[t] > logits[last]) last = t;
            n_done++; n_past++;
        }

        // Check accepted drafts
        int n_acc = 0;
        for (int i = 0; i < n_draft && n_done < n_gen; i++) {
            float * logits = llama_get_logits_ith(ctx, i + 1);
            llama_token tgt = 0;
            for (int t = 1; t < n_vocab; t++) if (logits[t] > logits[tgt]) tgt = t;
            if (tgt == draft_result[i]) {
                last = tgt; n_acc++; n_done++; n_past++;
            } else {
                last = tgt; n_done++; n_past++; break;
            }
        }
        if (spec) common_speculative_accept(spec, 0, n_acc);

        // Clean up target KV cache: remove positions beyond n_past-1
        if (spec && n_draft > 0) {
            llama_memory_seq_rm(llama_get_memory(ctx), 0, n_past, -1);
            // Also sync draft KV to match target
            llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, n_past, -1);
        }

        llama_batch_free(db);
    }

    auto tg1 = std::chrono::high_resolution_clock::now();
    double gen_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

    fprintf(stderr, "\n=== Results ===\n");
    fprintf(stderr, "Tokens: %d / Decode runs: %d (%.2f tok/run)\n", n_done, n_runs, (double)n_done/n_runs);
    fprintf(stderr, "TPOT: %.1f ms\n", gen_ms/n_done);
    fprintf(stderr, "Throughput: %.1f tok/s\n", n_done/gen_ms*1000);

    if (spec) common_speculative_free(spec);
    return 0;
}
