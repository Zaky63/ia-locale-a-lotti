// logit MODELLO ids.txt out.bin [ngl] : una riga di ids per testo; scrive tutti i logit in F32
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
int main(int c, char ** v) {
    ggml_backend_load_all(); llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = c > 4 ? atoi(v[4]) : 0;
    auto * m = llama_model_load_from_file(v[1], mp); if (!m) return 1;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    std::ifstream f(v[2]); FILE * o = std::string(v[3]) == "-" ? stdout : fopen(v[3], "wb"); std::string s;
    while (std::getline(f, s)) {
        std::istringstream is(s); std::vector<llama_token> t; int x; while (is >> x) t.push_back(x);
        auto cp = llama_context_default_params(); cp.n_ctx = t.size() + 8; cp.n_batch = cp.n_ubatch = t.size() + 8; cp.n_threads = cp.n_threads_batch = 4; if (getenv("FA")) { cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; } if (getenv("NOFA")) { cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; } if (getenv("KV32")) { cp.type_k = cp.type_v = GGML_TYPE_F32; }
        auto * ctx = llama_init_from_model(m, cp); if (!ctx) return 2;
        auto b = llama_batch_init(t.size(), 0, 1); b.n_tokens = t.size();
        for (size_t i = 0; i < t.size(); i++) { b.token[i] = t[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        if (llama_decode(ctx, b)) return 3;
        for (size_t i = 0; i < t.size(); i++) fwrite(llama_get_logits_ith(ctx, i), 4, nv, o);
        llama_batch_free(b); llama_free(ctx);
    }
    fclose(o); return 0;
}
