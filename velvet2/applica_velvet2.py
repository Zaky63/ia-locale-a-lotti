#!/usr/bin/env python3
"""Aggiunge Velvet2 MoE (velvet_moe) a una copia di llama.cpp b12977.  Uso: applica_velvet2.py CARTELLA_LLAMA_CPP"""
import shutil, sys
from pathlib import Path
R, HERE = Path(sys.argv[1]), Path(__file__).resolve().parent

def after(path, anchor, add):
    p = R/path; t = p.read_text(encoding="utf-8")
    assert t.count(anchor) == 1, (path, anchor, t.count(anchor))
    p.write_text(t.replace(anchor, anchor+add), encoding="utf-8")
def before(path, anchor, add):
    p = R/path; t = p.read_text(encoding="utf-8")
    assert t.count(anchor) == 1, (path, anchor, t.count(anchor))
    p.write_text(t.replace(anchor, add+anchor), encoding="utf-8")

C = "gguf-py/gguf/constants.py"
after(C, '    DOTS1            = auto()\n', '    VELVET_MOE       = auto()\n')
after(C, '    MODEL_ARCH.DOTS1:            "dots1",\n', '    MODEL_ARCH.VELVET_MOE:       "velvet-moe",\n')
after(C, '    FFN_GATE_INP_SHEXP   = auto()\n', '    FFN_SHEXP_GATE1      = auto()\n    FFN_SHEXP_GATE2      = auto()\n')
after(C, '    MODEL_TENSOR.FFN_GATE_INP_SHEXP:        "blk.{bid}.ffn_gate_inp_shexp",\n',
  '    MODEL_TENSOR.FFN_SHEXP_GATE1:           "blk.{bid}.ffn_shexp_gate1",\n    MODEL_TENSOR.FFN_SHEXP_GATE2:           "blk.{bid}.ffn_shexp_gate2",\n')
after(C, '        EXPERT_GATING_FUNC                = "{arch}.expert_gating_func"\n',
  '        EXPERT_SHARED_GATE_OFFSET         = "{arch}.expert_shared_gate_offset"\n        EXPERT_SHARED_GATE_RANK           = "{arch}.expert_shared_gate_rank"\n')
T = "TOKEN_EMBD OUTPUT_NORM OUTPUT ATTN_NORM ATTN_QKV ATTN_Q ATTN_K ATTN_V ATTN_OUT FFN_NORM FFN_GATE FFN_DOWN FFN_UP FFN_GATE_INP FFN_EXP_PROBS_B FFN_GATE_EXP FFN_DOWN_EXP FFN_UP_EXP FFN_GATE_SHEXP FFN_DOWN_SHEXP FFN_UP_SHEXP FFN_SHEXP_GATE1 FFN_SHEXP_GATE2".split()
before(C, '    MODEL_ARCH.DOTS3NOTE: [\n', '    MODEL_ARCH.VELVET_MOE: [\n' + ''.join(f'        MODEL_TENSOR.{x},\n' for x in T) + '    ],\n')

after("conversion/__init__.py", '    "Dots1ForCausalLM": "dots1",\n', '    "VelvetMoeForCausalLM": "velvet",\n')
after("conversion/base.py", '            # ref: https://huggingface.co/KRAFTON/Raon-1-mini-preview\n            res = "raon"\n',
  '        if chkhsh == "ca73ef9bec506c4096d73c3334aa8d10f632bc43d68e705bcaa18034e1e097e8":\n            # ref: https://huggingface.co/AlmawaveLabs/Velvet2-12B-A2.7B\n            res = "velvet2"\n')

H, A = "src/llama-arch.h", "src/llama-arch.cpp"
after(H, '    LLM_ARCH_DOTS1,\n', '    LLM_ARCH_VELVET_MOE,\n')
after(H, '    LLM_KV_EXPERT_GATING_FUNC,\n', '    LLM_KV_EXPERT_SHARED_GATE_OFFSET,\n    LLM_KV_EXPERT_SHARED_GATE_RANK,\n')
after(H, '    LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,\n', '    LLM_KV_ROPE_SCALING_YARN_TRUNCATE,\n')
after(H, '    LLM_TENSOR_FFN_GATE_INP_SHEXP,\n', '    LLM_TENSOR_FFN_SHEXP_GATE1,\n    LLM_TENSOR_FFN_SHEXP_GATE2,\n')
after(A, '    { LLM_ARCH_DOTS1,            "dots1"            },\n', '    { LLM_ARCH_VELVET_MOE,       "velvet-moe"       },\n')
after(A, '    { LLM_KV_EXPERT_GATING_FUNC,                "%s.expert_gating_func"                },\n',
  '    { LLM_KV_EXPERT_SHARED_GATE_OFFSET,         "%s.expert_shared_gate_offset"         },\n    { LLM_KV_EXPERT_SHARED_GATE_RANK,           "%s.expert_shared_gate_rank"           },\n')
after(A, '    { LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,    "%s.rope.scaling.yarn_beta_slow"          },\n',
  '    { LLM_KV_ROPE_SCALING_YARN_TRUNCATE,     "%s.rope.scaling.yarn_truncate"           },\n')
after(A, '    { LLM_TENSOR_FFN_GATE_INP_SHEXP,                     "blk.%d.ffn_gate_inp_shexp" },\n',
  '    { LLM_TENSOR_FFN_SHEXP_GATE1,                        "blk.%d.ffn_shexp_gate1" },\n    { LLM_TENSOR_FFN_SHEXP_GATE2,                        "blk.%d.ffn_shexp_gate2" },\n')
after(A, '    {LLM_TENSOR_FFN_GATE_INP_SHEXP,         {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},\n',
  '    {LLM_TENSOR_FFN_SHEXP_GATE1,            {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},\n    {LLM_TENSOR_FFN_SHEXP_GATE2,            {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},\n')

after("src/llama-hparams.h", '    uint32_t expert_gating_func   = LLAMA_EXPERT_GATING_FUNC_TYPE_NONE;\n',
  '\n    // velvet-moe\n    float    expert_shared_gate_offset = 0.0f;\n    uint32_t expert_shared_gate_rank   = 0;\n    bool     rope_yarn_truncate        = true; // false: no floor/ceil of the YaRN correction dims\n\n')
after("src/llama-model.h", '    struct ggml_tensor * ffn_gate_inp_shexp = nullptr;\n',
  '    struct ggml_tensor * ffn_shexp_gate1    = nullptr; // velvet-moe\n    struct ggml_tensor * ffn_shexp_gate2    = nullptr;\n    struct ggml_tensor * ffn_shexp_gate2_b  = nullptr;\n')
before("src/models/models.h", 'struct llama_model_arcee : public llama_model_base {\n', '''struct llama_model_velvet_moe : public llama_model_base {
    llama_model_velvet_moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

''')
M = "src/llama-model.cpp"
after(M, '        case LLM_ARCH_DOTS1:\n            return new llama_model_dots1(params);\n', '        case LLM_ARCH_VELVET_MOE:\n            return new llama_model_velvet_moe(params);\n')
before(M, '        case LLM_ARCH_DOTS1:\n        case LLM_ARCH_HUNYUAN_MOE:\n', '        case LLM_ARCH_VELVET_MOE:\n')

V = "src/llama-vocab.cpp"
after("src/llama-vocab.h", '    LLAMA_VOCAB_PRE_TYPE_RAON              = 68,\n', '    LLAMA_VOCAB_PRE_TYPE_VELVET2           = 69,\n')
rx = (HERE/"velvet2_regex.txt").read_text(encoding="utf-8").replace("\\", "\\\\").replace('"', '\\"')
before(V, '            case LLAMA_VOCAB_PRE_TYPE_TINY_AYA:\n', f'''            case LLAMA_VOCAB_PRE_TYPE_VELVET2:
                regex_exprs = {{
                    // original regex from tokenizer.json of AlmawaveLabs/Velvet2-12B-A2.7B
                    "{rx}",
                }};
                break;
''')
before(V, '''            } else {
                throw std::runtime_error(format("unknown pre-tokenizer type: '%s'", tokenizer_pre.c_str()));
''', '''            } else if (
                tokenizer_pre == "velvet2") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_VELVET2;
                clean_spaces = false;
                ignore_merges = true;
''')
shutil.copy(HERE/"new/velvet-moe.cpp", R/"src/models/velvet-moe.cpp")
shutil.copy(HERE/"new/velvet.py", R/"conversion/velvet.py")
print("modifica applicata")
