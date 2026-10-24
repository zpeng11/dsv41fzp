"""P0044: single-token layer.0 SWA block composition under docs/SWA_BLOCK.md.

Both sublayer parameter groups are checked as metadata and cross-shape facts
before any payload is read. Every external sequence is then snapshotted and
validated, including the complete expert table and an optional vision bias, and
only frozen material is consumed by the accepted SWA sublayer and FFN sublayer.
The ordinary and observing interfaces share that core; observation retains only
the residual and pre actually crossing from Attention into FFN.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import ffn as ffn_sublayer
from ref import rope, sparse_attention as sparse
from ref import swa_attention as attention
from ref import swa_sublayer as sublayer
from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _matrix_metadata as _grouped_metadata,
)
from ref.expert import FP4Matrix, _dimension as _expert_dimension
from ref.fp8_linear import FP8Matrix, _matrix_metadata
from ref.mhc import HcParams, _H, _hc_params
from ref.moe import FP4Expert, _experts
from ref.router import (
    GateMatrix,
    _TOPK,
    _dimension as _router_dimension,
    _encoded_sequence,
    _matrix as _gate_matrix,
    _require_finite_bf16,
    _require_finite_fp32,
)
from ref.shared_expert import (
    _dimension as _shared_dimension,
    _sequence_metadata,
)


_MODEL_SHAPE = attention._MODEL_SHAPE
_MODEL_FFN_SHAPE = (2304, 384)
_WINDOW = attention._WINDOW


@dataclass(frozen=True)
class SwaBlockAttentionParams:
    """All external material of the pure SWA Attention half of one block."""

    hc_params: HcParams
    norm_weight_bf16: Sequence[int]
    wq_a: FP8Matrix
    q_norm_weight_bf16: Sequence[int]
    wq_b: FP8Matrix
    wkv: FP8Matrix
    kv_norm_weight_bf16: Sequence[int]
    wo_a: Bf16GroupedMatrix
    wo_b: FP8Matrix
    sink_bits: Sequence[int]


@dataclass(frozen=True)
class SwaBlockFfnParams:
    """All external material of the FFN half of one block."""

    hc_params: HcParams
    norm_weight_bf16: Sequence[int]
    gate: GateMatrix
    bias_bits: Sequence[int]
    experts: Sequence[FP4Expert]
    shared_w1: FP8Matrix
    shared_w2: FP8Matrix
    shared_w3: FP8Matrix
    image_token: bool = False
    bias_vl_bits: Sequence[int] | None = None


@dataclass(frozen=True)
class SwaBlockParams:
    """The two half-layer parameter groups; borrowed sequences stay unfrozen."""

    attention: SwaBlockAttentionParams
    ffn: SwaBlockFfnParams


@dataclass(frozen=True)
class SwaBlockOutput:
    output_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]


@dataclass(frozen=True)
class SwaBlockTrace:
    output: SwaBlockOutput
    attention_residual_bf16: tuple[int, ...]
    attention_pre_bits: tuple[int, ...]


def _ffn_shape(shape):
    """Validate the private routed intermediate size and expert count."""
    values = tuple(shape)
    if len(values) != 2:
        raise ValueError("ffn_shape must contain intermediate and expert count")
    intermediate, count = values
    intermediate = _shared_dimension(intermediate)
    count = _router_dimension(count, "expert count", _TOPK)
    return intermediate, count


def _attention_metadata(
    params,
    residual_bf16,
    incoming_pre_bits,
    position,
    history_bf16,
    *,
    shape,
):
    """Check every Attention descriptor, sequence type, and length before snapshot."""
    if not isinstance(params, SwaBlockAttentionParams):
        raise TypeError("attention params must be SwaBlockAttentionParams")
    hidden, q_rank, heads, head_dim, groups, o_rank = attention._shape(shape)
    position = sparse._integer(position, "position")
    if not 0 <= position < rope._CONTEXT_LIMIT:
        raise ValueError("position is outside the model context")
    history_rows = min(position, _WINDOW - 1)

    if sublayer._hc_metadata(params.hc_params) != hidden:
        raise ValueError("hc_params.dim must equal D")

    matrices = (
        (params.wq_a, "wq_a"),
        (params.wq_b, "wq_b"),
        (params.wkv, "wkv"),
        (params.wo_b, "wo_b"),
    )
    metadata = tuple(_matrix_metadata(matrix, name) for matrix, name in matrices)
    expected = (
        (q_rank, hidden),
        (heads * head_dim, q_rank),
        (head_dim, hidden),
        (hidden, groups * o_rank),
    )
    if tuple(item[0] for item in metadata) != expected:
        raise ValueError("FP8 matrices do not match the SWA model shape")
    grouped_shape, grouped_sequence = _grouped_metadata(params.wo_a, "wo_a")
    if grouped_shape != (groups, o_rank, heads * head_dim // groups):
        raise ValueError("wo_a does not match the SWA model groups")

    sequences = (
        (residual_bf16, "residual_bf16", _H * hidden),
        (incoming_pre_bits, "incoming_pre_bits", _H),
        (params.norm_weight_bf16, "norm_weight_bf16", hidden),
        (history_bf16, "history_bf16", history_rows * head_dim),
        (params.q_norm_weight_bf16, "q_norm_weight_bf16", q_rank),
        (params.kv_norm_weight_bf16, "kv_norm_weight_bf16", head_dim),
        (params.sink_bits, "sink_bits", heads),
    ) + tuple(entry for _, entries in metadata[:3] for entry in entries)
    sequences += (grouped_sequence,) + metadata[3][1]
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    for values, name, count in sequences:
        if len(values) != count:
            raise ValueError(f"{name} length does not match SWA metadata")


def _ffn_metadata(params, *, hidden, ffn_shape):
    """Check every FFN descriptor, sequence type, and cross shape before snapshot."""
    if not isinstance(params, SwaBlockFfnParams):
        raise TypeError("ffn params must be SwaBlockFfnParams")
    intermediate, count = ffn_shape

    if sublayer._hc_metadata(params.hc_params) != hidden:
        raise ValueError("ffn hc_params.dim must equal D")
    _sequence_metadata(params.norm_weight_bf16, "norm_weight_bf16")
    if len(params.norm_weight_bf16) != hidden:
        raise ValueError("norm_weight_bf16 length must equal D")

    gate = params.gate
    if not isinstance(gate, GateMatrix):
        raise TypeError("gate must be a GateMatrix")
    gate_n = _router_dimension(gate.n, "N", _TOPK)
    gate_k = _router_dimension(gate.k, "K", 1)
    _sequence_metadata(gate.weight_bf16, "gate.weight_bf16")
    if gate_n != count:
        raise ValueError("gate N must equal the expert count")
    if gate_k != hidden:
        raise ValueError("gate K must equal D")
    if len(gate.weight_bf16) != gate_n * gate_k:
        raise ValueError("gate weight length must be N*K")

    if not isinstance(params.image_token, bool):
        raise TypeError("image_token must be bool")
    _sequence_metadata(params.bias_bits, "bias_bits")
    if len(params.bias_bits) != gate_n:
        raise ValueError("bias length must equal gate N")
    if params.bias_vl_bits is not None:
        _sequence_metadata(params.bias_vl_bits, "bias_vl_bits")
        if len(params.bias_vl_bits) != gate_n:
            raise ValueError("vision bias length must equal gate N")

    _sequence_metadata(params.experts, "experts")
    if len(params.experts) != count:
        raise ValueError("expert count must equal gate N")
    for value in params.experts:
        if not isinstance(value, FP4Expert):
            raise TypeError("experts must be FP4Expert instances")
        matrices = (
            (value.w1, "w1"),
            (value.w2, "w2"),
            (value.w3, "w3"),
        )
        dimensions = []
        for matrix, name in matrices:
            if not isinstance(matrix, FP4Matrix):
                raise TypeError("expert weights must be FP4Matrix instances")
            matrix_n = _expert_dimension(matrix.n)
            matrix_k = _expert_dimension(matrix.k)
            _sequence_metadata(matrix.w_packed, f"{name}.w_packed")
            _sequence_metadata(matrix.scale_b, f"{name}.scale_b")
            if len(matrix.w_packed) != matrix_n * (matrix_k // 2):
                raise ValueError("packed weight length must be N*K/2")
            if len(matrix.scale_b) != matrix_n * (matrix_k // 32):
                raise ValueError("weight scale length must be N*K/32")
            dimensions.append((matrix_n, matrix_k))
        (w1_n, w1_k), (w2_n, w2_k), (w3_n, w3_k) = dimensions
        if (
            w1_k != hidden
            or (w3_n, w3_k) != (w1_n, hidden)
            or (w2_n, w2_k) != (hidden, w1_n)
        ):
            raise ValueError("expert matrices must be H-by-D and D-by-H")
        if w1_n != intermediate:
            raise ValueError("expert intermediate dimension must equal I")

    shared = (
        (params.shared_w1, "shared_w1"),
        (params.shared_w2, "shared_w2"),
        (params.shared_w3, "shared_w3"),
    )
    shared_dimensions = []
    for matrix, name in shared:
        if not isinstance(matrix, FP8Matrix):
            raise TypeError("shared weights must be FP8Matrix instances")
        matrix_n = _shared_dimension(matrix.n)
        matrix_k = _shared_dimension(matrix.k)
        _sequence_metadata(matrix.w_codes, f"{name}.w_codes")
        _sequence_metadata(matrix.scale_b, f"{name}.scale_b")
        if len(matrix.w_codes) != matrix_n * matrix_k:
            raise ValueError(f"{name}.w_codes length does not match its metadata")
        if len(matrix.scale_b) != (matrix_n // 32) * (matrix_k // 32):
            raise ValueError(f"{name}.scale_b length does not match its metadata")
        shared_dimensions.append((matrix_n, matrix_k))
    (h, d), (w2_n, w2_k), (w3_n, w3_k) = shared_dimensions
    if (h, d) != (intermediate, hidden):
        raise ValueError("shared w1 must be I-by-D")
    if (w3_n, w3_k) != (intermediate, hidden):
        raise ValueError("shared w3 must be I-by-D")
    if (w2_n, w2_k) != (hidden, intermediate):
        raise ValueError("shared w2 must be D-by-I")


def _snapshot_attention(
    params,
    residual_bf16,
    incoming_pre_bits,
    position,
    history_bf16,
    *,
    shape,
):
    """Snapshot and validate all Attention and block input material once."""
    (
        residual,
        incoming_pre,
        position,
        history,
        hc,
        norm,
        wq_a,
        q_weight,
        wq_b,
        wkv,
        kv_weight,
        wo_a,
        wo_b,
        sink,
    ) = sublayer._prepare(
        residual_bf16,
        incoming_pre_bits,
        position,
        history_bf16,
        params.hc_params,
        params.norm_weight_bf16,
        params.wq_a,
        params.q_norm_weight_bf16,
        params.wq_b,
        params.wkv,
        params.kv_norm_weight_bf16,
        params.wo_a,
        params.wo_b,
        params.sink_bits,
        shape=shape,
    )
    snapshot = SwaBlockAttentionParams(
        hc, norm, wq_a, q_weight, wq_b, wkv, kv_weight, wo_a, wo_b, sink
    )
    return snapshot, (residual, incoming_pre, position, history)


def _snapshot_ffn(params, *, hidden, ffn_shape):
    """Snapshot and validate the complete FFN parameter group once."""
    intermediate, count = ffn_shape
    dim, fn, scale, base = _hc_params(params.hc_params)
    hc = HcParams(dim, fn, scale, base)
    norm = _encoded_sequence(params.norm_weight_bf16, 16)
    gate = _gate_matrix(params.gate)
    bias = _encoded_sequence(params.bias_bits, 32)
    bias_vl = (
        None
        if params.bias_vl_bits is None
        else _encoded_sequence(params.bias_vl_bits, 32)
    )
    experts = _experts(params.experts, gate.n, gate.k)
    shared_w1, shared_w2, shared_w3 = ffn_sublayer._shared_matrices(
        params.shared_w1, params.shared_w2, params.shared_w3
    )

    if len(norm) != hidden:
        raise ValueError("norm_weight_bf16 length must equal D")
    if len(bias) != gate.n:
        raise ValueError("bias length must equal gate N")
    if bias_vl is not None and len(bias_vl) != gate.n:
        raise ValueError("vision bias length must equal gate N")
    if gate.k != hidden or gate.n != count:
        raise ValueError("gate shape does not match D and the expert count")
    if experts[0].w1.n != intermediate:
        raise ValueError("expert intermediate dimension must equal I")
    if shared_w1.k != hidden or shared_w2.n != hidden:
        raise ValueError("shared expert input and output dimensions must equal D")
    if shared_w1.n != intermediate:
        raise ValueError("shared expert intermediate dimension must equal I")

    _require_finite_bf16(norm, "norm weight")
    _require_finite_fp32(bias, "bias")
    if bias_vl is not None:
        _require_finite_fp32(bias_vl, "vision bias")
    return SwaBlockFfnParams(
        hc,
        norm,
        gate,
        bias,
        experts,
        shared_w1,
        shared_w2,
        shared_w3,
        params.image_token,
        bias_vl,
    )


def _evaluate(
    residual_bf16,
    incoming_pre_bits,
    position,
    history_bf16,
    params,
    *,
    observe=False,
    shape=_MODEL_SHAPE,
    ffn_shape=_MODEL_FFN_SHAPE,
):
    """Validate both halves first, then wire their actual outputs on one core."""
    shape = attention._shape(shape)
    ffn_shape = _ffn_shape(ffn_shape)
    if not isinstance(params, SwaBlockParams):
        raise TypeError("params must be a SwaBlockParams")
    if not isinstance(params.attention, SwaBlockAttentionParams):
        raise TypeError("params.attention must be SwaBlockAttentionParams")
    if not isinstance(params.ffn, SwaBlockFfnParams):
        raise TypeError("params.ffn must be SwaBlockFfnParams")

    hidden = shape[0]
    _attention_metadata(
        params.attention,
        residual_bf16,
        incoming_pre_bits,
        position,
        history_bf16,
        shape=shape,
    )
    _ffn_metadata(params.ffn, hidden=hidden, ffn_shape=ffn_shape)

    attention_params, attention_inputs = _snapshot_attention(
        params.attention,
        residual_bf16,
        incoming_pre_bits,
        position,
        history_bf16,
        shape=shape,
    )
    ffn_params = _snapshot_ffn(params.ffn, hidden=hidden, ffn_shape=ffn_shape)

    attention_result = sublayer._evaluate(
        *attention_inputs,
        attention_params.hc_params,
        attention_params.norm_weight_bf16,
        attention_params.wq_a,
        attention_params.q_norm_weight_bf16,
        attention_params.wq_b,
        attention_params.wkv,
        attention_params.kv_norm_weight_bf16,
        attention_params.wo_a,
        attention_params.wo_b,
        attention_params.sink_bits,
        observe=False,
        shape=shape,
    )
    ffn_result = ffn_sublayer.ffn(
        attention_result.output_bf16,
        attention_result.next_pre_bits,
        ffn_params.hc_params,
        ffn_params.norm_weight_bf16,
        ffn_params.gate,
        ffn_params.bias_bits,
        ffn_params.experts,
        ffn_params.shared_w1,
        ffn_params.shared_w2,
        ffn_params.shared_w3,
        image_token=ffn_params.image_token,
        bias_vl_bits=ffn_params.bias_vl_bits,
    )
    output = SwaBlockOutput(
        ffn_result.output_bf16,
        ffn_result.next_pre_bits,
        attention_result.current_kv_bf16,
    )
    if observe:
        return SwaBlockTrace(
            output,
            attention_result.output_bf16,
            attention_result.next_pre_bits,
        )
    return output


def swa_block(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    history_bf16: Sequence[int],
    params: SwaBlockParams,
) -> SwaBlockOutput:
    """Evaluate one complete pure SWA block and return all three formal results."""
    return _evaluate(
        residual_bf16,
        incoming_pre_bits,
        position,
        history_bf16,
        params,
        observe=False,
        shape=_MODEL_SHAPE,
        ffn_shape=_MODEL_FFN_SHAPE,
    )


def trace_swa_block(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    history_bf16: Sequence[int],
    params: SwaBlockParams,
) -> SwaBlockTrace:
    """Observe only the Attention-to-FFN residual and pre on the ordinary core."""
    return _evaluate(
        residual_bf16,
        incoming_pre_bits,
        position,
        history_bf16,
        params,
        observe=True,
        shape=_MODEL_SHAPE,
        ffn_shape=_MODEL_FFN_SHAPE,
    )
