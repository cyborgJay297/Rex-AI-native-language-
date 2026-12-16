-- REX v4.0.0 — Transformer Attention & Tensor Ops Example
const SEQ_LEN: i64 = 4
const D_MODEL: i64 = 8

let pe = positional_encoding(SEQ_LEN, D_MODEL)
let x = tensor_ones([SEQ_LEN, D_MODEL])
let qkv = x + pe
let attn = multi_head_attention(qkv, qkv, qkv, 2)
let norm = layer_norm(attn)

set_grad_enabled(false)
print("pe shape:", shape(pe))
print("attn shape:", shape(attn))
print("norm finite:", tensor_is_finite(norm), "grad_enabled:", is_grad_enabled())
set_grad_enabled(true)
