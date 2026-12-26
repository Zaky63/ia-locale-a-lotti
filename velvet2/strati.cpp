// strati MODELLO ids.txt PREFISSO ngl : per la prima riga di ids scrive in F32 ffn_inp-N, l_out-N, ffn_moe_topk-N (I32), ffn_shexp_gate-N. KV F32, senza flash attention.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
static std::string P;
static bool cb(ggml_tensor * t, bool ask, void *) {
    const char * n = t->name; bool si = !strncmp(n, "ffn_inp-", 8) || !strncmp(n, "l_out-", 6) || !strncmp(n, "ffn_moe_topk-", 13) || !strncmp(n, "ffn_shexp_gate-", 15);
    if (ask) return si; if (!si) return true;
    std::vector<char> row(ggml_row_size(t->type, t->ne[0])); FILE * f = fopen((P + n + ".bin").c_str(), "wb");
    for (int64_t j = 0; j < t->ne[1]; j++) { ggml_backend_tensor_get(t, row.data(), j * t->nb[1], row.size()); fwrite(row.data(), 1, row.size(), f); }
    fclose(f); return true;
}
int main(int, char ** v) {
    ggml_backend_load_all(); llama_backend_init(); P = v[3]; auto mp = llama_model_default_params(); mp.n_gpu_layers = atoi(v[4]);
    auto * m = llama_model_load_from_file(v[1], mp); if (!m) return 1;
    std::ifstream f(v[2]); std::string s; std::getline(f, s); std::istringstream is(s); std::vector<llama_token> t; int x; while (is >> x) t.push_back(x);
    auto cp = llama_context_default_params(); cp.n_ctx = cp.n_batch = cp.n_ubatch = t.size() + 8; cp.n_threads = cp.n_threads_batch = 4; cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; cp.cb_eval = cb;
    auto * c = llama_init_from_model(m, cp); auto b = llama_batch_init(t.size(), 0, 1); b.n_tokens = t.size();
    for (size_t i = 0; i < t.size(); i++) { b.token[i] = t[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
    return llama_decode(c, b);
}
