"""P0037: single-token FFN sublayer composition under docs/FFN.md.

The oracle snapshots and validates the complete parameter union before numerical
work, then wires the ordinary mHC, RMSNorm, and full-MoE entry points together.
The ordinary and observing interfaces share one core; observation retains only
composition boundaries.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref.full_moe import moe as full_moe
from ref.mhc import (
    HcParams,
    _H,
    _hc_params,
    hc_mixes,
    hc_post,
    hc_pre,
    rms_norm,
)
from ref.moe import FP4Expert, _experts
from ref.router import (
    GateMatrix,
    _encoded_sequence,
    _matrix as _gate_matrix,
    _require_finite_bf16,
    _require_finite_fp32,
)
from ref.shared_expert import (
    FP8Matrix,
    _dimension as _shared_dimension,
    _encoded as _shared_encoded,
    _sequence_metadata as _shared_sequence_metadata,
    _snapshot as _shared_snapshot,
)


@dataclass(frozen=True)
class FfnOutput:
    output_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]


@dataclass(frozen=True)
class FfnTrace:
    output: FfnOutput
    post_bits: tuple[int, ...]
    comb_bits: tuple[int, ...]
    collapsed_bf16: tuple[int, ...]
    normalized_bf16: tuple[int, ...]
    moe_bf16: tuple[int, ...]


def _shared_matrices(w1, w2, w3):
    """Snapshot and validate shared-expert parameters without a fabricated input."""
    matrices = (w1, w2, w3)
    if not all(isinstance(matrix, FP8Matrix) for matrix in matrices):
        raise TypeError("shared weights must be FP8Matrix instances")

    dimensions = tuple(
        (_shared_dimension(matrix.n), _shared_dimension(matrix.k))
        for matrix in matrices
    )
    (h, d), (w2_n, w2_k), (w3_n, w3_k) = dimensions
    if (w3_n, w3_k) != (h, d) or (w2_n, w2_k) != (d, h):
        raise ValueError("expected shared w1/w3 H-by-D and w2 D-by-H")

    sequences = (
        (w1.w_codes, "shared_w1.w_codes", h * d, 8),
        (w1.scale_b, "shared_w1.scale_b", (h // 32) * (d // 32), 8),
        (w2.w_codes, "shared_w2.w_codes", d * h, 8),
        (w2.scale_b, "shared_w2.scale_b", (d // 32) * (h // 32), 8),
        (w3.w_codes, "shared_w3.w_codes", h * d, 8),
        (w3.scale_b, "shared_w3.scale_b", (h // 32) * (d // 32), 8),
    )
    for values, name, _, _ in sequences:
        _shared_sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _, _ in sequences)
    snapshots = tuple(
        _shared_snapshot(values, name, expected, length)
        for (values, name, expected, _), length in zip(sequences, lengths)
    )
    encoded = tuple(
        _shared_encoded(snapshot, width)
        for snapshot, (_, _, _, width) in zip(snapshots, sequences)
    )
    w1_codes, w1_scales, w2_codes, w2_scales, w3_codes, w3_scales = encoded
    if any(code in (0x7F, 0xFF) for codes in (w1_codes, w2_codes, w3_codes) for code in codes):
        raise ValueError("NaN shared weight codes are not accepted")
    if any(0xFF in scales for scales in (w1_scales, w2_scales, w3_scales)):
        raise ValueError("NaN shared weight scale codes are not accepted")

    return (
        FP8Matrix(h, d, w1_codes, w1_scales),
        FP8Matrix(d, h, w2_codes, w2_scales),
        FP8Matrix(h, d, w3_codes, w3_scales),
    )


def _prepare(
    residual_bf16,
    incoming_pre_bits,
    hc_params,
    norm_weight_bf16,
    gate,
    bias_bits,
    experts,
    shared_w1,
    shared_w2,
    shared_w3,
    image_token,
    bias_vl_bits,
):
    """Snapshot and validate the complete external parameter union."""
    if not isinstance(image_token, bool):
        raise TypeError("image_token must be bool")

    residual = _encoded_sequence(residual_bf16, 16)
    incoming_pre = _encoded_sequence(incoming_pre_bits, 32)
    norm_weight = _encoded_sequence(norm_weight_bf16, 16)
    dim, fn, scale, base = _hc_params(hc_params)
    hc = HcParams(dim, fn, scale, base)
    gate = _gate_matrix(gate)
    bias = _encoded_sequence(bias_bits, 32)
    bias_vl = None if bias_vl_bits is None else _encoded_sequence(bias_vl_bits, 32)
    experts = _experts(experts, gate.n, gate.k)
    shared_w1, shared_w2, shared_w3 = _shared_matrices(
        shared_w1, shared_w2, shared_w3
    )

    if len(residual) != _H * dim:
        raise ValueError("residual length must be H*D")
    if len(incoming_pre) != _H:
        raise ValueError("incoming_pre_bits length must be H")
    if len(norm_weight) != dim:
        raise ValueError("norm_weight_bf16 length must equal D")
    if gate.k != dim:
        raise ValueError("gate input dimension must equal D")
    if len(bias) != gate.n:
        raise ValueError("bias length must equal gate N")
    if bias_vl is not None and len(bias_vl) != gate.n:
        raise ValueError("vision bias length must equal gate N")
    if shared_w1.k != dim or shared_w2.n != dim:
        raise ValueError("shared expert input and output dimensions must equal D")
    if shared_w1.n != experts[0].w1.n:
        raise ValueError("routed and shared experts must use the same intermediate dimension")

    _require_finite_bf16(residual, "residual")
    _require_finite_fp32(incoming_pre, "incoming pre")
    _require_finite_bf16(norm_weight, "norm weight")
    _require_finite_fp32(bias, "bias")
    if bias_vl is not None:
        _require_finite_fp32(bias_vl, "vision bias")

    return (
        residual,
        incoming_pre,
        hc,
        norm_weight,
        gate,
        bias,
        experts,
        shared_w1,
        shared_w2,
        shared_w3,
        image_token,
        bias_vl,
    )


def _evaluate(
    residual_bf16,
    incoming_pre_bits,
    hc_params,
    norm_weight_bf16,
    gate,
    bias_bits,
    experts,
    shared_w1,
    shared_w2,
    shared_w3,
    image_token,
    bias_vl_bits,
    *,
    observe,
):
    """Evaluate the validated FFN wiring once for both public entry points."""
    (
        residual,
        incoming_pre,
        hc,
        norm_weight,
        gate,
        bias,
        experts,
        shared_w1,
        shared_w2,
        shared_w3,
        image_token,
        bias_vl,
    ) = _prepare(
        residual_bf16,
        incoming_pre_bits,
        hc_params,
        norm_weight_bf16,
        gate,
        bias_bits,
        experts,
        shared_w1,
        shared_w2,
        shared_w3,
        image_token,
        bias_vl_bits,
    )

    next_pre, post, comb = hc_mixes(residual, hc)
    collapsed = hc_pre(residual, incoming_pre)
    normalized = rms_norm(collapsed, norm_weight)
    moe_output = full_moe(
        normalized,
        gate,
        bias,
        experts,
        shared_w1,
        shared_w2,
        shared_w3,
        image_token=image_token,
        bias_vl_bits=bias_vl,
    )
    output = FfnOutput(hc_post(moe_output, residual, post, comb), next_pre)
    if observe:
        return FfnTrace(output, post, comb, collapsed, normalized, moe_output)
    return output


def ffn(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    hc_params: HcParams,
    norm_weight_bf16: Sequence[int],
    gate: GateMatrix,
    bias_bits: Sequence[int],
    experts: Sequence[FP4Expert],
    shared_w1: FP8Matrix,
    shared_w2: FP8Matrix,
    shared_w3: FP8Matrix,
    *,
    image_token: bool = False,
    bias_vl_bits: Sequence[int] | None = None,
) -> FfnOutput:
    """Evaluate one FFN sublayer and return the new residual and next pre bits."""
    return _evaluate(
        residual_bf16,
        incoming_pre_bits,
        hc_params,
        norm_weight_bf16,
        gate,
        bias_bits,
        experts,
        shared_w1,
        shared_w2,
        shared_w3,
        image_token,
        bias_vl_bits,
        observe=False,
    )


def trace_ffn(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    hc_params: HcParams,
    norm_weight_bf16: Sequence[int],
    gate: GateMatrix,
    bias_bits: Sequence[int],
    experts: Sequence[FP4Expert],
    shared_w1: FP8Matrix,
    shared_w2: FP8Matrix,
    shared_w3: FP8Matrix,
    *,
    image_token: bool = False,
    bias_vl_bits: Sequence[int] | None = None,
) -> FfnTrace:
    """Observe only FFN composition boundaries on the ordinary execution core."""
    return _evaluate(
        residual_bf16,
        incoming_pre_bits,
        hc_params,
        norm_weight_bf16,
        gate,
        bias_bits,
        experts,
        shared_w1,
        shared_w2,
        shared_w3,
        image_token,
        bias_vl_bits,
        observe=True,
    )
