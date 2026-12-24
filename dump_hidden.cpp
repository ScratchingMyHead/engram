// dump_hidden — run prompts through frozen Glimmer and dump the final
// normed hidden state (before lm_head) for the last token of each prompt.
// Reads lines "outfile|id id id ..." from stdin. Output: float32[6656]
// per prompt in OUTDIR/outfile.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf OUTDIR\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * outdir = argv[2];
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const int n_embd = llama_model_n_embd(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = 8;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context init failed\n"); return 1; }

    std::string line;
    int done = 0;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        auto bar = line.find('|');
        if (bar == std::string::npos) { fprintf(stderr, "bad line\n"); return 1; }
        std::string outname = line.substr(0, bar);
        std::istringstream iss(line.substr(bar + 1));
        std::vector<llama_token> toks;
        int t;
        while (iss >> t) toks.push_back(t);
        if (toks.empty()) continue;

        llama_memory_clear(llama_get_memory(ctx), true);
        const int n = (int) toks.size();
        std::vector<llama_pos> pos(n);
        std::vector<int32_t> nseq(n, 1);
        std::vector<llama_seq_id> seq(n, 0);
        std::vector<llama_seq_id *> seqp(n);
        std::vector<int8_t> logits(n, 0);
        for (int i = 0; i < n; ++i) { pos[i] = i; seqp[i] = &seq[i]; }
        logits[n - 1] = 1;
        llama_batch b;
        b.n_tokens = n;
        b.token = toks.data();
        b.embd = nullptr;
        b.pos = pos.data();
        b.n_seq_id = nseq.data();
        b.seq_id = seqp.data();
        b.logits = logits.data();

        const int rc = llama_decode(ctx, b);
        if (rc != 0) { fprintf(stderr, "decode failed rc=%d\n", rc); return 1; }
        // i is the batch token index; we want the hidden state of the last token.
        const float * e = llama_get_embeddings_ith(ctx, n - 1);
        if (!e) { fprintf(stderr, "no embeddings returned\n"); return 1; }
        std::string path = std::string(outdir) + "/" + outname;
        std::ofstream fh(path, std::ios::binary);
        fh.write(reinterpret_cast<const char *>(e), sizeof(float) * n_embd);
        if (!fh) { fprintf(stderr, "write failed %s\n", path.c_str()); return 1; }
        done++;
        fprintf(stderr, "\rdumped %d (%d tokens, n_embd=%d)", done, n, n_embd);
    }
    fprintf(stderr, "\ndone: %d hidden states\n", done);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
