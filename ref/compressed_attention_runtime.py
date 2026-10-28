"""P0053: cross-step state for single-token Full compressed attention.

The runtime owns the step transaction only: one global metadata scan, one
immutable snapshot of every external payload, complete content validation, then
the reused component cores.  Ordinary and trace entries share that core.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import compressed_attention as attention
from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _matrix_metadata as _grouped_matrix_metadata,
    _validated_snapshot as _validated_grouped_snapshot,
)
from ref.compressed_attention import (
    CompressedAttentionHistory,
    CompressedAttentionParams,
)
from ref.compressed_kv import (
    CompressedKvParams,
    _compressed_kv,
    _shape as _compressed_kv_shape,
)
from ref.compressor import (
    CompressorParams,
    CompressorState,
    _compressor_step,
    _shape as _compressor_shape,
)
from ref.fp8_linear import FP8Matrix, _matrix_metadata, _matrix_snapshot
from ref.full_indexer import FullIndexerHistory, FullIndexerParams
from ref.router import _require_finite_fp32
from ref.shared_expert import (
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


_MODEL_SHAPE = attention._MODEL_SHAPE
_WINDOW = attention._WINDOW
_CONTEXT = attention._CONTEXT
_RATIO = 2
_DEFAULT_MAX_PRECISION = 12288


@dataclass(frozen=True)
class CompressedAttentionRuntimeState:
    """The eight committed runtime fields; every payload is an immutable tuple."""

    next_position: int
    pending_kv_bits: Sequence[int]
    pending_score_bits: Sequence[int]
    main_packed: Sequence[int]
    main_scales: Sequence[int]
    index_packed: Sequence[int]
    index_scales: Sequence[int]
    swa_bf16: Sequence[int]


@dataclass(frozen=True)
class CompressedAttentionRuntimeParams:
    compressor: CompressorParams
    compressed_kv: CompressedKvParams
    attention: CompressedAttentionParams


@dataclass(frozen=True)
class CompressedAttentionRuntimeOutput:
    state: CompressedAttentionRuntimeState
    hidden_bf16: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]


@dataclass(frozen=True)
class CompressedAttentionRuntimeTrace:
    output: CompressedAttentionRuntimeOutput
    latent_bf16: tuple[int, ...] | None
    selected: tuple[int, ...]


@dataclass(frozen=True)
class _Prepared:
    position: int
    inputs: tuple[int, ...]
    pending_kv: tuple[int, ...]
    pending_score: tuple[int, ...]
    main_packed: tuple[int, ...]
    main_scales: tuple[int, ...]
    index_packed: tuple[int, ...]
    index_scales: tuple[int, ...]
    swa: tuple[int, ...]
    compressor: CompressorParams
    compressed_kv: CompressedKvParams
    attention: CompressedAttentionParams


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _position(position, state):
    position = _integer(position, "position")
    next_position = _integer(state.next_position, "state.next_position")
    if not 0 <= next_position <= _CONTEXT:
        raise ValueError("state.next_position must be in [0, C]")
    if not 0 <= position < _CONTEXT:
        raise ValueError("position must be in [0, C)")
    if next_position != position:
        raise ValueError("state.next_position must equal position")
    return position


def _shape(shape):
    """Validate a private shape against every reused component."""
    values = attention._shape(shape)
    hidden, _, _, head_dim, _, _, _, index_head_dim = values
    _compressor_shape(hidden, head_dim)
    _compressed_kv_shape(head_dim, index_head_dim)
    return values


def _manifest(input_bf16, position, state, params, shape):
    """Scan every external sequence's type and length before taking snapshots."""
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_head_dim = (
        shape
    )
    rows = position // _RATIO
    local = min(position, _WINDOW - 1)

    if not isinstance(params.compressor, CompressorParams):
        raise TypeError("params.compressor must be a CompressorParams")
    if not isinstance(params.compressed_kv, CompressedKvParams):
        raise TypeError("params.compressed_kv must be a CompressedKvParams")
    if not isinstance(params.attention, CompressedAttentionParams):
        raise TypeError("params.attention must be a CompressedAttentionParams")
    if not isinstance(params.attention.indexer, FullIndexerParams):
        raise TypeError("params.attention.indexer must be a FullIndexerParams")

    matrices = (
        ("wq_a", params.attention.wq_a, (q_rank, hidden)),
        ("wq_b", params.attention.wq_b, (heads * head_dim, q_rank)),
        ("wkv", params.attention.wkv, (head_dim, hidden)),
        ("wo_b", params.attention.wo_b, (hidden, groups * o_rank)),
    )
    manifest = [
        ("input", input_bf16, "input_bf16", hidden, 16),
        ("pending_kv", state.pending_kv_bits, "state.pending_kv_bits", head_dim, 32),
        ("pending_score", state.pending_score_bits, "state.pending_score_bits",
         head_dim, 32),
        ("main_packed", state.main_packed, "state.main_packed",
         rows * head_dim // 2, 8),
        ("main_scales", state.main_scales, "state.main_scales",
         rows * head_dim // 16, 8),
        ("index_packed", state.index_packed, "state.index_packed",
         rows * index_head_dim // 2, 8),
        ("index_scales", state.index_scales, "state.index_scales",
         rows * index_head_dim // 32, 8),
        ("swa", state.swa_bf16, "state.swa_bf16", local * head_dim, 16),
        ("compressor.wkv", params.compressor.wkv_weight_bf16,
         "compressor.wkv_weight_bf16", head_dim * hidden, 16),
        ("compressor.wgate", params.compressor.wgate_weight_bf16,
         "compressor.wgate_weight_bf16", head_dim * hidden, 16),
        ("compressor.norm", params.compressor.norm_weight_bf16,
         "compressor.norm_weight_bf16", head_dim, 16),
        ("compressed_kv.wk", params.compressed_kv.wk_weight_bf16,
         "compressed_kv.wk_weight_bf16", index_head_dim * head_dim, 16),
        ("compressed_kv.k_norm", params.compressed_kv.k_norm_weight_bf16,
         "compressed_kv.k_norm_weight_bf16", index_head_dim, 16),
        ("q_norm", params.attention.q_norm_weight_bf16,
         "attention.q_norm_weight_bf16", q_rank, 16),
        ("kv_norm", params.attention.kv_norm_weight_bf16,
         "attention.kv_norm_weight_bf16", head_dim, 16),
        ("sink", params.attention.sink_bits, "attention.sink_bits", heads, 32),
        ("indexer.weights_proj", params.attention.indexer.weights_proj_bf16,
         "indexer.weights_proj_bf16", index_heads * hidden, 16),
    ]

    matrix_shapes = {}
    for name, matrix, expected in matrices:
        matrix_shape, entries = _matrix_metadata(matrix, name)
        if matrix_shape != expected:
            raise ValueError(f"{name} shape does not match the runtime shape")
        matrix_shapes[name] = matrix_shape
        manifest.extend(
            (entry_name, values, entry_name, count, 8)
            for values, entry_name, count in entries
        )

    index_shape, index_entries = _matrix_metadata(
        params.attention.indexer.wq_b, "indexer.wq_b"
    )
    if index_shape != (index_heads * index_head_dim, q_rank):
        raise ValueError("indexer.wq_b shape does not match the index head layout")
    manifest.extend(
        (entry_name, values, entry_name, count, 8)
        for values, entry_name, count in index_entries
    )

    grouped_shape, grouped_entry = _grouped_matrix_metadata(
        params.attention.wo_a, "wo_a"
    )
    if grouped_shape != (groups, o_rank, heads * head_dim // groups):
        raise ValueError("wo_a does not match the runtime groups")
    weight_values, weight_name, weight_count = grouped_entry
    manifest.append(("wo_a.weight_bf16", weight_values, weight_name, weight_count, 16))

    for _, values, name, _, _ in manifest:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for _, values, _, _, _ in manifest)
    for (_, _, name, expected, _), length in zip(manifest, lengths):
        if length != expected:
            raise ValueError(f"{name} length does not match runtime metadata")

    snapshots = {
        key: _snapshot(values, name, expected, length)
        for (key, values, name, expected, _), length in zip(manifest, lengths)
    }
    encoded = {
        key: _encoded(snapshots[key], width)
        for key, _, _, _, width in manifest
    }
    return encoded, snapshots, matrix_shapes, index_shape, grouped_shape


def _prepare(input_bf16, position, state, params, *, shape):
    """Complete metadata, snapshots and all external content checks before evaluating."""
    position = _position(position, state)
    encoded, snapshots, matrix_shapes, index_shape, grouped_shape = _manifest(
        input_bf16, position, state, params, shape
    )
    index_head_dim = shape[7]

    for key, name in (
        ("input", "input"),
        ("compressor.wkv", "compressor wkv weight"),
        ("compressor.wgate", "compressor wgate weight"),
        ("compressor.norm", "compressor norm weight"),
        ("compressed_kv.wk", "compressed_kv wk weight"),
        ("compressed_kv.k_norm", "compressed_kv k norm weight"),
        ("q_norm", "q norm weight"),
        ("kv_norm", "kv norm weight"),
        ("indexer.weights_proj", "indexer weights_proj"),
        ("swa", "state.swa"),
    ):
        _require_finite_bf16(encoded[key], name)
    _require_finite_fp32(encoded["pending_kv"], "pending kv")
    _require_finite_fp32(encoded["pending_score"], "pending score")
    _require_finite_fp32(encoded["sink"], "sink_bits")

    if position % _RATIO == 0 and (
        any(encoded["pending_kv"]) or any(encoded["pending_score"])
    ):
        raise ValueError("even-position pending rows must be positive zero")

    attention._require_positive_main_scales(encoded["main_scales"])
    rows = position // _RATIO
    attention._check_index_history(
        encoded["index_packed"], encoded["index_scales"], rows, index_head_dim
    )

    fp8 = {}
    for name in ("wq_a", "wq_b", "wkv", "wo_b"):
        n, k = matrix_shapes[name]
        fp8[name] = _matrix_snapshot(
            n, k, encoded[f"{name}.w_codes"], encoded[f"{name}.scale_b"]
        )
    index_n, index_k = index_shape
    index_matrix = _matrix_snapshot(
        index_n, index_k, encoded["indexer.wq_b.w_codes"],
        encoded["indexer.wq_b.scale_b"],
    )
    grouped = Bf16GroupedMatrix(
        *grouped_shape,
        _validated_grouped_snapshot(
            snapshots["wo_a.weight_bf16"], "wo_a.weight_bf16"
        ),
    )

    compressor_params = CompressorParams(
        encoded["compressor.wkv"],
        encoded["compressor.wgate"],
        encoded["compressor.norm"],
    )
    compressed_kv_params = CompressedKvParams(
        encoded["compressed_kv.wk"], encoded["compressed_kv.k_norm"]
    )
    attention_params = CompressedAttentionParams(
        fp8["wq_a"],
        encoded["q_norm"],
        fp8["wq_b"],
        fp8["wkv"],
        encoded["kv_norm"],
        FullIndexerParams(index_matrix, encoded["indexer.weights_proj"]),
        grouped,
        fp8["wo_b"],
        encoded["sink"],
    )
    return _Prepared(
        position,
        encoded["input"],
        encoded["pending_kv"],
        encoded["pending_score"],
        encoded["main_packed"],
        encoded["main_scales"],
        encoded["index_packed"],
        encoded["index_scales"],
        encoded["swa"],
        compressor_params,
        compressed_kv_params,
        attention_params,
    )


def _evaluate(input_bf16, position, state, params, *, shape=_MODEL_SHAPE,
              max_precision=_DEFAULT_MAX_PRECISION, observe=False):
    """Run one runtime step on the shared core for both entry points."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    shape = _shape(shape)
    max_precision = attention._precision(max_precision)
    if not isinstance(state, CompressedAttentionRuntimeState):
        raise TypeError("state must be a CompressedAttentionRuntimeState")
    if not isinstance(params, CompressedAttentionRuntimeParams):
        raise TypeError("params must be a CompressedAttentionRuntimeParams")

    prepared = _prepare(input_bf16, position, state, params, shape=shape)
    hidden, _, _, head_dim, _, _, _, index_head_dim = shape
    p = prepared.position

    compressor_state = CompressorState(
        p, prepared.pending_kv, prepared.pending_score
    )
    compressor_output = _compressor_step(
        prepared.inputs,
        p,
        compressor_state,
        prepared.compressor,
        dim=hidden,
        head_dim=head_dim,
        observe=False,
        max_precision=max_precision,
    )
    latent = compressor_output.latent_bf16

    main_packed = prepared.main_packed
    main_scales = prepared.main_scales
    index_packed = prepared.index_packed
    index_scales = prepared.index_scales
    if latent is not None:
        new_rows = _compressed_kv(
            latent,
            p,
            prepared.compressed_kv,
            head_dim=head_dim,
            index_head_dim=index_head_dim,
            observe=False,
            max_precision=max_precision,
        )
        main_packed = main_packed + new_rows.main_packed
        main_scales = main_scales + new_rows.main_scales
        index_packed = index_packed + new_rows.index_packed
        index_scales = index_scales + new_rows.index_scales

    history = CompressedAttentionHistory(
        prepared.swa,
        main_packed,
        main_scales,
        FullIndexerHistory(index_packed, index_scales),
    )
    core = attention._evaluate(
        prepared.inputs,
        p,
        history,
        prepared.attention,
        observe=True,
        shape=shape,
        max_precision=max_precision,
    )

    limit = (_WINDOW - 1) * head_dim
    swa = (prepared.swa + core.output.current_kv_bf16)[-limit:]
    next_state = CompressedAttentionRuntimeState(
        p + 1,
        compressor_output.state.pending_kv_bits,
        compressor_output.state.pending_score_bits,
        main_packed,
        main_scales,
        index_packed,
        index_scales,
        swa,
    )
    output = CompressedAttentionRuntimeOutput(
        next_state, core.output.hidden_bf16, core.output.current_kv_bf16
    )
    if observe:
        return CompressedAttentionRuntimeTrace(output, latent, core.selected)
    return output


def compressed_attention_step(
    input_bf16: Sequence[int],
    position: int,
    state: CompressedAttentionRuntimeState,
    params: CompressedAttentionRuntimeParams,
) -> CompressedAttentionRuntimeOutput:
    """Advance one full-model runtime step and return the committed state."""
    return _evaluate(
        input_bf16, position, state, params, shape=_MODEL_SHAPE, observe=False
    )


def trace_compressed_attention_step(
    input_bf16: Sequence[int],
    position: int,
    state: CompressedAttentionRuntimeState,
    params: CompressedAttentionRuntimeParams,
) -> CompressedAttentionRuntimeTrace:
    """Observe the same execution core at the contracted seams."""
    return _evaluate(
        input_bf16, position, state, params, shape=_MODEL_SHAPE, observe=True
    )
