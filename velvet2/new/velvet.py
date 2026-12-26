from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, gguf, logger


@ModelBase.register("VelvetMoeForCausalLM")
@ModelBase.example("AlmawaveLabs/Velvet2-12B-A2.7B")
class VelvetMoeModel(TextModel):
    """AlmawaveLabs Velvet2 MoE: Llama-style GQA attention, first_k_dense_replace dense layers,
    64 routed experts (sigmoid router + e_score_correction_bias, normalized top-k), one gated shared expert.
    The MTP module is not used for inference and is dropped."""
    model_arch = gguf.MODEL_ARCH.VELVET_MOE

    def set_vocab(self):
        # AutoTokenizer also parses config.json, which needs the remote code: load the tokenizer from a directory without it
        dir_model = self.dir_model
        with tempfile.TemporaryDirectory() as tmp:
            for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
                if (dir_model / f).is_file():
                    shutil.copy(dir_model / f, tmp)
            self.dir_model = Path(tmp)
            try:
                self._set_vocab_gpt2()
            finally:
                self.dir_model = dir_model

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hp = self.hparams

        # features of the reference implementation that this conversion does not support
        for key, expected in (("embedding_multiplier", 1.0), ("residual_multiplier", 1.0), ("logits_scaling", 1.0),
                              ("attention_multiplier", 1.0), ("latent_moe_alpha", 1), ("attention_bias", False),
                              ("norm_qk", False), ("shared_expert", True), ("shared_gate", "mlp_small"),
                              ("router_activation", "sigmoid"), ("tie_word_embeddings", False)):
            if hp.get(key, expected) != expected:
                raise ValueError(f"Velvet: unsupported {key}={hp.get(key)!r} (expected {expected!r})")

        self.gguf_writer.add_leading_dense_block_count(hp["first_k_dense_replace"])
        self.gguf_writer.add_expert_feed_forward_length(hp["moe_intermediate_size"])
        self.gguf_writer.add_expert_shared_feed_forward_length(hp["shared_intermediate_size"])
        self.gguf_writer.add_expert_shared_count(1)
        self.gguf_writer.add_expert_weights_norm(True)
        self.gguf_writer.add_expert_weights_scale(1.0)
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)

        rank = hp["hidden_size"] // hp.get("shared_gate_latent_factor", 64)
        self.gguf_writer.add_float32(gguf.Keys.LLM.EXPERT_SHARED_GATE_OFFSET.format(arch=self.gguf_writer.arch), float(hp["shared_gate_offset"]))
        self.gguf_writer.add_uint32(gguf.Keys.LLM.EXPERT_SHARED_GATE_RANK.format(arch=self.gguf_writer.arch), rank)
        logger.info(f"gguf: shared expert gate: rank = {rank}, offset = {hp['shared_gate_offset']}")

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        T = gguf.MODEL_TENSOR
        if name.startswith("mtp_modules."):
            return
        if name == "model.embed_tokens.weight":
            yield self.format_tensor_name(T.TOKEN_EMBD), data_torch
            return
        if name == "model.norm.weight":
            yield self.format_tensor_name(T.OUTPUT_NORM), data_torch
            return
        if name == "lm_head.weight":
            yield self.format_tensor_name(T.OUTPUT), data_torch
            return

        assert bid is not None, name
        sub = name.split(f"model.layers.{bid}.", 1)[1]
        simple = {
            "input_layernorm.weight":           (T.ATTN_NORM, ".weight"),
            "post_attention_layernorm.weight":  (T.FFN_NORM, ".weight"),
            "self_attn.q_proj.weight":          (T.ATTN_Q, ".weight"),
            "self_attn.k_proj.weight":          (T.ATTN_K, ".weight"),
            "self_attn.v_proj.weight":          (T.ATTN_V, ".weight"),
            "self_attn.o_proj.weight":          (T.ATTN_OUT, ".weight"),
            "block_sparse_moe.gate_proj.weight": (T.FFN_GATE, ".weight"),   # dense layers
            "block_sparse_moe.up_proj.weight":   (T.FFN_UP, ".weight"),
            "block_sparse_moe.down_proj.weight": (T.FFN_DOWN, ".weight"),
            "block_sparse_moe.router.layer.weight":            (T.FFN_GATE_INP, ".weight"),
            "block_sparse_moe.router.e_score_correction_bias": (T.FFN_EXP_PROBS_B, ".bias"),
            "block_sparse_moe.router.e_score_correction.bias": (T.FFN_EXP_PROBS_B, ".bias"),  # renamed by ModelBase
            "block_sparse_moe.output_linear.weight":           (T.FFN_DOWN_EXP, ".weight"),  # [E, n_embd, n_ff]
            "shared.gate_proj.weight":          (T.FFN_GATE_SHEXP, ".weight"),
            "shared.up_proj.weight":            (T.FFN_UP_SHEXP, ".weight"),
            "shared.down_proj.weight":          (T.FFN_DOWN_SHEXP, ".weight"),
            "shared_gate_layer.gate1.weight":   (T.FFN_SHEXP_GATE1, ".weight"),
            "shared_gate_layer.gate2.weight":   (T.FFN_SHEXP_GATE2, ".weight"),
            "shared_gate_layer.gate2.bias":     (T.FFN_SHEXP_GATE2, ".bias"),
        }
        if sub in simple:
            key, suffix = simple[sub]
            yield self.format_tensor_name(key, bid, suffix), data_torch
            return
        if sub == "block_sparse_moe.input_linear.weight":
            # [E, 2*n_ff, n_embd]: the first half goes through the activation (gate), the second is up
            n_ff = self.hparams["moe_intermediate_size"]
            assert data_torch.shape[-2] == 2 * n_ff, data_torch.shape
            gate, up = data_torch.split(n_ff, dim=-2)
            yield self.format_tensor_name(T.FFN_GATE_EXP, bid), gate.contiguous()
            yield self.format_tensor_name(T.FFN_UP_EXP, bid), up.contiguous()
            return
        raise ValueError(f"Velvet: unexpected tensor {name}")
