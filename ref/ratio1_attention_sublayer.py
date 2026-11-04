"""P0064: single-sequence ratio-1 Full residual sublayer under
docs/RATIO1_ATTENTION_SUBLAYER.md.

All external metadata is checked before any payload snapshot. Every material is
then snapshotted and validated before the ordinary mHC, RMSNorm, and ratio-1
runtime cores are wired in their contracted order. The ordinary and observing
interfaces share one numerical core; observation retains only the new seams.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import compressed_attention as attention
from ref import ratio1_attention as full
from ref import ratio1_attention_runtime as runtime
from ref import ratio1_kv as kv
from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _matrix_metadata as _grouped_matrix_metadata,
    _validated_snapshot,
)
from ref.candidate_indexer import CandidateIndexerOutput
from ref.fp8_linear import _matrix_metadata, _matrix_snapshot
from ref.full_indexer import FullIndexerParams
from ref.mhc import (
    HcParams,
    _H,
    _MIX,
    hc_mixes,
    hc_post,
    hc_pre,
    rms_norm,
)
from ref.ratio1_attention_runtime import (
    Ratio1AttentionRuntimeParams,
    Ratio1AttentionRuntimeState,
)
from ref.router import _require_finite_fp32
from ref.shared_expert import (
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)
from ref.swa_sublayer import _hc_metadata


_MODEL_SHAPE = runtime._MODEL_SHAPE
_WINDOW = runtime._WINDOW
_DEFAULT_MAX_PRECISION = runtime._DEFAULT_MAX_PRECISION


@dataclass(frozen=True)
class Ratio1AttentionSublayerParams:
    hc: HcParams
    norm_weight_bf16: Sequence[int]
    attention: Ratio1AttentionRuntimeParams


@dataclass(frozen=True)
class Ratio1AttentionSublayerOutput:
    state: Ratio1AttentionRuntimeState
    residual_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]
    selection: CandidateIndexerOutput


@dataclass(frozen=True)
class Ratio1AttentionSublayerTrace:
    output: Ratio1AttentionSublayerOutput
    collapsed_bf16: tuple[int, ...]
    normalized_bf16: tuple[int, ...]
    attention_hidden_bf16: tuple[int, ...]


@dataclass(frozen=True)
class _Prepared:
    position: int
    residual: tuple[int, ...]
    incoming_pre: tuple[int, ...]
    norm_weight: tuple[int, ...]
    hc: HcParams
    state: Ratio1AttentionRuntimeState
    attention: Ratio1AttentionRuntimeParams


def _manifest(residual_bf16, incoming_pre_bits, position, state, params, shape):
    """Check the complete external metadata union before snapshotting any payload."""
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    if _hc_metadata(params.hc) != hidden:
        raise ValueError("params.hc.dim must equal D")

    config = params.attention.attention
    manifest = [
        ("residual", residual_bf16, "residual_bf16", _H * hidden, 16),
        ("incoming_pre", incoming_pre_bits, "incoming_pre_bits", _H, 32),
        ("norm", params.norm_weight_bf16, "norm_weight_bf16", hidden, 16),
        ("hc.fn", params.hc.fn_bits, "params.hc.fn_bits",
         _MIX * _H * hidden, 32),
        ("hc.scale", params.hc.scale_bits, "params.hc.scale_bits", 3, 32),
        ("hc.base", params.hc.base_bits, "params.hc.base_bits", _MIX, 32),
        ("main_packed", state.main_packed, "state.main_packed",
         position * head_dim // 2, 8),
        ("main_scales", state.main_scales, "state.main_scales",
         position * head_dim // 16, 8),
        ("index_packed", state.index_packed, "state.index_packed",
         position * index_dim // 2, 8),
        ("index_scales", state.index_scales, "state.index_scales",
         position * index_dim // 32, 8),
        ("swa", state.swa_bf16, "state.swa_bf16",
         min(position, _WINDOW - 1) * head_dim, 16),
        ("kv.wkv", params.attention.kv.wkv_weight_bf16,
         "kv.wkv_weight_bf16", head_dim * hidden, 16),
        ("kv.norm", params.attention.kv.norm_weight_bf16,
         "kv.norm_weight_bf16", head_dim, 16),
        ("kv.wk", params.attention.kv.wk_weight_bf16,
         "kv.wk_weight_bf16", index_dim * head_dim, 16),
        ("kv.k_norm", params.attention.kv.k_norm_weight_bf16,
         "kv.k_norm_weight_bf16", index_dim, 16),
        ("q_norm", config.q_norm_weight_bf16, "attention.q_norm_weight_bf16",
         q_rank, 16),
        ("kv_norm", config.kv_norm_weight_bf16,
         "attention.kv_norm_weight_bf16", head_dim, 16),
        ("sink", config.sink_bits, "attention.sink_bits", heads, 32),
        ("weights_proj", config.indexer.weights_proj_bf16,
         "indexer.weights_proj_bf16", index_heads * hidden, 16),
    ]
    matrix_shapes = {}
    matrices = (
        ("wq_a", config.wq_a, (q_rank, hidden)),
        ("wq_b", config.wq_b, (heads * head_dim, q_rank)),
        ("wkv", config.wkv, (head_dim, hidden)),
        ("wo_b", config.wo_b, (hidden, groups * o_rank)),
        ("indexer.wq_b", config.indexer.wq_b, (index_heads * index_dim, q_rank)),
    )
    for name, matrix, expected in matrices:
        dimensions, entries = _matrix_metadata(matrix, name)
        if dimensions != expected:
            raise ValueError(f"{name} shape does not match the runtime shape")
        matrix_shapes[name] = dimensions
        manifest.extend(
            (entry_name, values, entry_name, count, 8)
            for values, entry_name, count in entries
        )
    grouped_shape, grouped_entry = _grouped_matrix_metadata(config.wo_a, "wo_a")
    if grouped_shape != (groups, o_rank, heads * head_dim // groups):
        raise ValueError("wo_a does not match the attention output groups")
    values, name, count = grouped_entry
    manifest.append(("wo_a", values, name, count, 16))

    for _, values, name, _, _ in manifest:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for _, values, _, _, _ in manifest)
    for (_, _, name, count, _), length in zip(manifest, lengths):
        if length != count:
            raise ValueError(f"{name} length does not match runtime metadata")
    snapshots = {
        key: _snapshot(values, name, count, length)
        for (key, values, name, count, _), length in zip(manifest, lengths)
    }
    encoded = {
        key: _encoded(snapshots[key], width)
        for key, _, _, _, width in manifest
    }
    return encoded, matrix_shapes, grouped_shape


def _prepare(residual_bf16, incoming_pre_bits, position, state, params, *, shape):
    """Snapshot and validate the old prefix and every parameter before evaluation."""
    if not isinstance(state, Ratio1AttentionRuntimeState):
        raise TypeError("state must be Ratio1AttentionRuntimeState")
    if not isinstance(params, Ratio1AttentionSublayerParams):
        raise TypeError("params must be Ratio1AttentionSublayerParams")
    if not isinstance(params.hc, HcParams):
        raise TypeError("params.hc must be HcParams")
    if not isinstance(params.attention, Ratio1AttentionRuntimeParams):
        raise TypeError("params.attention must be Ratio1AttentionRuntimeParams")
    if not isinstance(params.attention.kv, kv.Ratio1KvParams):
        raise TypeError("params.attention.kv must be Ratio1KvParams")
    if not isinstance(params.attention.attention, full.Ratio1AttentionParams):
        raise TypeError("params.attention.attention must be Ratio1AttentionParams")
    if not isinstance(params.attention.attention.indexer, FullIndexerParams):
        raise TypeError(
            "params.attention.attention.indexer must be FullIndexerParams"
        )

    position = runtime._position(position, state)
    encoded, matrix_shapes, grouped_shape = _manifest(
        residual_bf16, incoming_pre_bits, position, state, params, shape,
    )
    for name in (
        "residual", "norm", "swa", "kv.wkv", "kv.norm", "kv.wk", "kv.k_norm",
        "q_norm", "kv_norm", "weights_proj",
    ):
        _require_finite_bf16(encoded[name], name)
    for name in ("incoming_pre", "hc.fn", "hc.scale", "hc.base", "sink"):
        _require_finite_fp32(encoded[name], name)
    attention._require_positive_main_scales(encoded["main_scales"])
    attention._check_index_history(
        encoded["index_packed"], encoded["index_scales"], position, shape[7],
    )
    matrices = {
        name: _matrix_snapshot(
            *dimensions, encoded[f"{name}.w_codes"], encoded[f"{name}.scale_b"],
        )
        for name, dimensions in matrix_shapes.items()
    }
    grouped = Bf16GroupedMatrix(
        *grouped_shape, _validated_snapshot(encoded["wo_a"], "wo_a.weight_bf16"),
    )
    snapshot_state = Ratio1AttentionRuntimeState(
        position, encoded["main_packed"], encoded["main_scales"],
        encoded["index_packed"], encoded["index_scales"], encoded["swa"],
    )
    kv_params = kv.Ratio1KvParams(
        encoded["kv.wkv"], encoded["kv.norm"],
        encoded["kv.wk"], encoded["kv.k_norm"],
    )
    attention_params = full.Ratio1AttentionParams(
        matrices["wq_a"], encoded["q_norm"], matrices["wq_b"], matrices["wkv"],
        encoded["kv_norm"],
        FullIndexerParams(matrices["indexer.wq_b"], encoded["weights_proj"]),
        grouped, matrices["wo_b"], encoded["sink"],
    )
    hc = HcParams(
        shape[0], encoded["hc.fn"], encoded["hc.scale"], encoded["hc.base"],
    )
    return _Prepared(
        position, encoded["residual"], encoded["incoming_pre"], encoded["norm"],
        hc, snapshot_state,
        Ratio1AttentionRuntimeParams(kv_params, attention_params),
    )


def _evaluate(residual_bf16, incoming_pre_bits, position, state, params, *,
              shape=_MODEL_SHAPE, observe=False,
              max_precision=_DEFAULT_MAX_PRECISION):
    """Evaluate one validated sublayer once for both public entry points."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    shape = runtime._shape(shape)
    max_precision = attention._precision(max_precision)
    prepared = _prepare(
        residual_bf16, incoming_pre_bits, position, state, params, shape=shape,
    )

    next_pre, post, comb = hc_mixes(prepared.residual, prepared.hc)
    collapsed = hc_pre(prepared.residual, prepared.incoming_pre)
    normalized = rms_norm(collapsed, prepared.norm_weight)
    step = runtime._evaluate(
        normalized, prepared.position, prepared.state, prepared.attention,
        shape=shape, observe=False, max_precision=max_precision,
    )
    hidden = step.attention.hidden_bf16
    output = Ratio1AttentionSublayerOutput(
        step.state,
        hc_post(hidden, prepared.residual, post, comb),
        next_pre,
        step.attention.current_kv_bf16,
        step.attention.selection,
    )
    if observe:
        return Ratio1AttentionSublayerTrace(
            output, collapsed, normalized, hidden,
        )
    return output


def ratio1_attention_sublayer_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: Ratio1AttentionRuntimeState,
    params: Ratio1AttentionSublayerParams,
) -> Ratio1AttentionSublayerOutput:
    """Advance one full-model sublayer step and return its committed result."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, params,
        shape=_MODEL_SHAPE, observe=False,
    )


def trace_ratio1_attention_sublayer_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: Ratio1AttentionRuntimeState,
    params: Ratio1AttentionSublayerParams,
) -> Ratio1AttentionSublayerTrace:
    """Observe only the new seams from the same sublayer core."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, params,
        shape=_MODEL_SHAPE, observe=True,
    )
