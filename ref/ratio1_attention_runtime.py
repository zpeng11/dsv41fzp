"""P0061: explicit single-sequence state for ratio-1 Full attention.

Every external descriptor and payload is checked before producing the current
rows. Existing component cores consume the same input and publish one immutable
step result; ordinary and trace entries differ only in the returned observation.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import _reuse_compressed_attention_core as _shared_core
from ref import compressed_attention as attention
from ref import ratio1_attention as full
from ref import ratio1_kv as kv
from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _matrix_metadata as _grouped_matrix_metadata,
    _validated_snapshot,
)
from ref.fp8_linear import _matrix_metadata, _matrix_snapshot
from ref.full_indexer import FullIndexerHistory, FullIndexerParams
from ref.router import _require_finite_fp32
from ref.shared_expert import (
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


_MODEL_SHAPE = full._MODEL_SHAPE
_WINDOW = full._WINDOW
_CONTEXT = full._CONTEXT
_DEFAULT_MAX_PRECISION = 12288


@dataclass(frozen=True)
class Ratio1AttentionRuntimeState:
    next_position: int
    main_packed: Sequence[int]
    main_scales: Sequence[int]
    index_packed: Sequence[int]
    index_scales: Sequence[int]
    swa_bf16: Sequence[int]


@dataclass(frozen=True)
class Ratio1AttentionRuntimeParams:
    kv: kv.Ratio1KvParams
    attention: full.Ratio1AttentionParams


@dataclass(frozen=True)
class Ratio1AttentionRuntimeOutput:
    state: Ratio1AttentionRuntimeState
    attention: full.Ratio1AttentionOutput


@dataclass(frozen=True)
class Ratio1AttentionRuntimeTrace:
    output: Ratio1AttentionRuntimeOutput
    qr_bf16: tuple[int, ...]


@dataclass(frozen=True)
class _Prepared:
    position: int
    inputs: tuple[int, ...]
    state: Ratio1AttentionRuntimeState
    kv: kv.Ratio1KvParams
    attention: full.Ratio1AttentionParams


def _shape(shape):
    """Take the intersection of the row producer and attention shape domains."""
    shape = attention._shape(shape)
    kv._shape(shape[0], shape[3], shape[7])
    return shape


def _position(position, state):
    """Check the single progress scalar without inspecting history payloads."""
    position = attention._integer(position, "position")
    next_position = attention._integer(state.next_position, "state.next_position")
    if not 0 <= next_position <= _CONTEXT:
        raise ValueError("state.next_position must be in [0, C]")
    if not 0 <= position < _CONTEXT:
        raise ValueError("position must be in [0, C)")
    if next_position != position:
        raise ValueError("state.next_position must equal position")
    return position


def _manifest(input_bf16, position, state, params, shape):
    """Check the full metadata union before snapshotting any external payload."""
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    if not isinstance(params.kv, kv.Ratio1KvParams):
        raise TypeError("params.kv must be Ratio1KvParams")
    if not isinstance(params.attention, full.Ratio1AttentionParams):
        raise TypeError("params.attention must be Ratio1AttentionParams")
    if not isinstance(params.attention.indexer, FullIndexerParams):
        raise TypeError("params.attention.indexer must be FullIndexerParams")

    config = params.attention
    manifest = [
        ("input", input_bf16, "input_bf16", hidden, 16),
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
        ("kv.wkv", params.kv.wkv_weight_bf16, "kv.wkv_weight_bf16",
         head_dim * hidden, 16),
        ("kv.norm", params.kv.norm_weight_bf16, "kv.norm_weight_bf16",
         head_dim, 16),
        ("kv.wk", params.kv.wk_weight_bf16, "kv.wk_weight_bf16",
         index_dim * head_dim, 16),
        ("kv.k_norm", params.kv.k_norm_weight_bf16, "kv.k_norm_weight_bf16",
         index_dim, 16),
        ("q_norm", config.q_norm_weight_bf16, "attention.q_norm_weight_bf16",
         q_rank, 16),
        ("kv_norm", config.kv_norm_weight_bf16, "attention.kv_norm_weight_bf16",
         head_dim, 16),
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


def _prepare(input_bf16, position, state, params, *, shape):
    """Snapshot and validate the old prefix and every parameter before evaluation."""
    position = _position(position, state)
    encoded, matrix_shapes, grouped_shape = _manifest(
        input_bf16, position, state, params, shape,
    )
    for name in (
        "input", "swa", "kv.wkv", "kv.norm", "kv.wk", "kv.k_norm",
        "q_norm", "kv_norm", "weights_proj",
    ):
        _require_finite_bf16(encoded[name], name)
    _require_finite_fp32(encoded["sink"], "sink_bits")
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
    return _Prepared(position, encoded["input"], snapshot_state,
                     kv_params, attention_params)


def _run_kv(prepared, *, shape, max_precision):
    """Produce the formal current rows without observing the row producer."""
    if shape == _MODEL_SHAPE and max_precision == _DEFAULT_MAX_PRECISION:
        return kv.ratio1_kv(prepared.inputs, prepared.position, prepared.kv)
    return kv._ratio1_kv(
        prepared.inputs, prepared.position, prepared.kv,
        dim=shape[0], head_dim=shape[3], index_head_dim=shape[7],
        observe=False, max_precision=max_precision,
    )


def _run_attention(prepared, new_rows, *, shape, max_precision):
    """Consume same-execution projection and selection results on visible rows."""
    hidden, _, heads, head_dim, groups, o_rank, _, _ = shape
    config, state, p = prepared.attention, prepared.state, prepared.position
    qr, rotated_q, current_kv = _shared_core._project(
        prepared.inputs, config.wq_a, config.q_norm_weight_bf16,
        config.wq_b, config.wkv, config.kv_norm_weight_bf16, p,
        heads=heads, head_dim=head_dim, max_precision=max_precision,
    )
    history = FullIndexerHistory(
        state.index_packed + new_rows.index_packed,
        state.index_scales + new_rows.index_scales,
    )
    selection = full._select(
        prepared.inputs, qr, p, history, config.indexer,
        shape=shape, max_precision=max_precision,
    )
    _, _, _, _, hidden_result = _shared_core._consume(
        rotated_q, state.swa_bf16, current_kv,
        state.main_packed + new_rows.main_packed,
        state.main_scales + new_rows.main_scales, selection.selected,
        p, config.sink_bits, config.wo_a, config.wo_b,
        hidden=hidden, heads=heads, head_dim=head_dim, groups=groups,
        o_rank=o_rank, max_precision=max_precision,
    )
    return full.Ratio1AttentionOutput(hidden_result, current_kv, selection), qr


def _evaluate(input_bf16, position, state, params, *, shape=_MODEL_SHAPE,
              observe=False, max_precision=_DEFAULT_MAX_PRECISION):
    """Run one immutable step through the common ordinary/observation core."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    shape = _shape(shape)
    max_precision = attention._precision(max_precision)
    if not isinstance(state, Ratio1AttentionRuntimeState):
        raise TypeError("state must be Ratio1AttentionRuntimeState")
    if not isinstance(params, Ratio1AttentionRuntimeParams):
        raise TypeError("params must be Ratio1AttentionRuntimeParams")
    prepared = _prepare(input_bf16, position, state, params, shape=shape)
    new_rows = _run_kv(prepared, shape=shape, max_precision=max_precision)
    attention._check_index_history(
        new_rows.index_packed, new_rows.index_scales, 1, shape[7],
    )
    result, qr = _run_attention(
        prepared, new_rows, shape=shape, max_precision=max_precision,
    )
    old = prepared.state
    limit = (_WINDOW - 1) * shape[3]
    next_state = Ratio1AttentionRuntimeState(
        prepared.position + 1,
        old.main_packed + new_rows.main_packed,
        old.main_scales + new_rows.main_scales,
        old.index_packed + new_rows.index_packed,
        old.index_scales + new_rows.index_scales,
        (old.swa_bf16 + result.current_kv_bf16)[-limit:],
    )
    output = Ratio1AttentionRuntimeOutput(next_state, result)
    if observe:
        return Ratio1AttentionRuntimeTrace(output, qr)
    return output


def ratio1_attention_step(
    input_bf16: Sequence[int], position: int,
    state: Ratio1AttentionRuntimeState, params: Ratio1AttentionRuntimeParams,
) -> Ratio1AttentionRuntimeOutput:
    """Advance one full-model step and return its state and formal publication."""
    return _evaluate(input_bf16, position, state, params,
                     shape=_MODEL_SHAPE, observe=False)


def trace_ratio1_attention_step(
    input_bf16: Sequence[int], position: int,
    state: Ratio1AttentionRuntimeState, params: Ratio1AttentionRuntimeParams,
) -> Ratio1AttentionRuntimeTrace:
    """Observe only the contracted qr seam from the same step core."""
    return _evaluate(input_bf16, position, state, params,
                     shape=_MODEL_SHAPE, observe=True)
