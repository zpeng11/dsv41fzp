"""P0054: private composition seams shared by Full publish and Reuse consumption.

Both entries project the same-way Q/KV, rotate with the compressed layer's YaRN
profile and quantize the current local KV.  They differ only in how the selected
compressed slots are obtained; the candidate assembly, sparse attention, inverse
rotation and output projection are the same ordered calls to existing components.
"""

from ref import attention_output_projection as output_projection
from ref import rope, sparse_attention as sparse
from ref import swa_attention as swa
from ref._rope_math import _MODEL
from ref.act_quant import act_quant
from ref.dequant import Tensor, dequantize_main_kv, dequantize_swa
from ref.fp8_linear import fp8_linear
from ref.mhc import rms_norm


_WINDOW = 128
_TOPK = 512
_ROPE_DIM = _MODEL["rope_dim"]
_CONTEXT = _MODEL["context_limit"]


def _project(inputs, wq_a, q_weight, wq_b, wkv, kv_weight, position, *,
             heads, head_dim, max_precision):
    """Run the normal projection and YaRN stages once, returning shared qr."""
    qr = rms_norm(fp8_linear(inputs, wq_a), q_weight)
    projected_q = fp8_linear(qr, wq_b)
    projected_kv = rms_norm(fp8_linear(inputs, wkv), kv_weight)
    rotated_q, rotated_kv = rope._evaluate(
        position, "yarn", projected_q, projected_kv,
        shape=(heads, head_dim, _ROPE_DIM), max_precision=max_precision,
    )
    codes, scales = act_quant(rotated_kv)
    current_kv = dequantize_swa(
        Tensor(codes, (head_dim,)),
        Tensor(scales, (head_dim // 32,)),
        output="bf16",
    ).data
    return qr, rotated_q, current_kv


def _consume(rotated_q, local_history, current_kv, main_packed, main_scales,
             selected, position, sink, wo_a, wo_b, *, hidden, heads, head_dim,
             groups, o_rank, max_precision):
    """Build compact candidates from the caller's selection and run the tail stages."""
    source_rows = min(position, _WINDOW - 1) + 1
    candidates = tuple(local_history) + tuple(current_kv)
    packed_stride = head_dim // 2
    scale_stride = head_dim // 16
    for slot in selected:
        row = dequantize_main_kv(
            Tensor(
                main_packed[slot * packed_stride:(slot + 1) * packed_stride],
                (packed_stride,),
            ),
            Tensor(
                main_scales[slot * scale_stride:(slot + 1) * scale_stride],
                (scale_stride,),
            ),
            output="bf16",
        ).data
        candidates += tuple(row)
    indices = swa._indices(position) + tuple(
        source_rows + offset for offset in range(len(selected))
    )
    attention = sparse._evaluate(
        rotated_q, candidates, source_rows + len(selected), indices, sink,
        shape=sparse._Shape(
            heads, head_dim, _CONTEXT + _WINDOW, _WINDOW + _TOPK,
        ),
        max_precision=max_precision,
    )
    inverse = rope._evaluate(
        position, "yarn", attention, inverse=True,
        shape=(heads, head_dim, _ROPE_DIM), max_precision=max_precision,
    )
    hidden_result = output_projection._evaluate(
        inverse, wo_a, wo_b, observe=False,
        shape=(heads, head_dim, groups, o_rank, hidden),
    )
    return candidates, indices, attention, inverse, hidden_result
