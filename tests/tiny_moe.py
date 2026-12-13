"""Generate random qwen35moe weights ONLY to test the llama.cpp callback layout."""
import sys

import gguf
import numpy as np

rng = np.random.default_rng(117)
source = gguf.GGUFReader(sys.argv[1])
out = gguf.GGUFWriter(sys.argv[2], "qwen35moe")
for name, field in source.fields.items():
    if name.startswith("tokenizer.ggml."):
        out.add_key_value(name, field.contents(), field.types[0],
                          field.types[1] if len(field.types) > 1 else None)
out.add_name("synthetic-2layer-moe")
out.add_context_length(512)
out.add_embedding_length(128)
out.add_block_count(2)
out.add_feed_forward_length(128)
out.add_expert_feed_forward_length(64)
out.add_expert_shared_feed_forward_length(64)
out.add_head_count(2)
out.add_head_count_kv(1)
out.add_key_length(64)
out.add_value_length(64)
out.add_expert_count(16)
out.add_expert_used_count(8)
out.add_layer_norm_rms_eps(1e-6)
out.add_full_attention_interval(2)
out.add_rope_dimension_count(64)
out.add_rope_dimension_sections([16, 8, 8, 0])
out.add_ssm_conv_kernel(4)
out.add_ssm_inner_size(128)
out.add_ssm_state_size(128)
out.add_ssm_time_step_rank(1)
out.add_ssm_group_count(1)


def tensor(name, *shape):
    x = rng.normal(0, 0.03, shape).astype(np.float32)
    if "norm" in name:
        x.fill(1)
    out.add_tensor(name, x)


tensor("token_embd.weight", 32000, 128)
tensor("output.weight", 32000, 128)
tensor("output_norm.weight", 128)
for i in range(2):
    prefix = f"blk.{i}."
    tensor(prefix + "attn_norm.weight", 128)
    tensor(prefix + "post_attention_norm.weight", 128)
    tensor(prefix + "ffn_gate_inp.weight", 16, 128)
    tensor(prefix + "ffn_gate_inp_shexp.weight", 128)
    for proj in ("gate", "up", "down"):
        dims = (128, 64) if proj == "down" else (64, 128)
        tensor(prefix + f"ffn_{proj}_exps.weight", 16, *dims)
        tensor(prefix + f"ffn_{proj}_shexp.weight", *dims)
tensor("blk.0.attn_qkv.weight", 384, 128)
tensor("blk.0.attn_gate.weight", 128, 128)
tensor("blk.0.ssm_conv1d.weight", 384, 4)
tensor("blk.0.ssm_dt.bias", 1)
tensor("blk.0.ssm_a", 1)
tensor("blk.0.ssm_beta.weight", 1, 128)
tensor("blk.0.ssm_alpha.weight", 1, 128)
tensor("blk.0.ssm_norm.weight", 128)
tensor("blk.0.ssm_out.weight", 128, 128)
for key, rows in (("q", 256), ("k", 64), ("v", 64), ("output", 128)):
    tensor(f"blk.1.attn_{key}.weight", rows, 128)
tensor("blk.1.attn_q_norm.weight", 64)
tensor("blk.1.attn_k_norm.weight", 64)
out.write_header_to_file()
out.write_kv_data_to_file()
out.write_tensors_to_file()
out.close()
