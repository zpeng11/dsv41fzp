"""P0066: single-sequence ratio-1 Reuse residual sublayer under
docs/RATIO1_REUSE_ATTENTION_SUBLAYER.md.

All external metadata is checked before any payload snapshot. Every material is
then snapshotted and validated before the ordinary mHC, RMSNorm, and ratio-1
Reuse runtime cores are wired in their contracted order. Shared main rows are
served to the runtime only through selected-row snapshots. The ordinary and
observing interfaces share one numerical core; observation retains only the new
seams.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import compressed_attention as attention
from ref import ratio1_reuse_attention as reuse
from ref import ratio1_reuse_attention_runtime as runtime
from ref import sparse_attention as sparse
from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _matrix_metadata as _grouped_matrix_metadata,
    _validated_snapshot,
)
from ref.fp8_linear import _matrix_metadata, _matrix_snapshot
from ref.mhc import (
    HcParams,
    _H,
    _MIX,
    hc_mixes,
    hc_post,
    hc_pre,
    rms_norm,
)
from ref.ratio1_reuse_attention import (
    Ratio1ReuseAttentionParams,
    Ratio1ReuseSelection,
    _selected_snapshot,
    _selection,
)
from ref.ratio1_reuse_attention_runtime import (
    Ratio1ReuseAttentionRuntimeState,
    Ratio1ReuseAttentionSharedHistory,
)
from ref.router import _require_finite_fp32
from ref.shared_expert import (
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)
from ref.swa_sublayer import _hc_metadata


_MODEL_SHAPE = reuse._MODEL_SHAPE
_WINDOW = reuse._WINDOW
_DEFAULT_MAX_PRECISION = runtime._DEFAULT_MAX_PRECISION


@dataclass(frozen=True)
class Ratio1ReuseAttentionSublayerParams:
    hc: HcParams
    norm_weight_bf16: Sequence[int]
    attention: Ratio1ReuseAttentionParams


@dataclass(frozen=True)
class Ratio1ReuseAttentionSublayerOutput:
    state: Ratio1ReuseAttentionRuntimeState
    residual_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]


@dataclass(frozen=True)
class Ratio1ReuseAttentionSublayerTrace:
    output: Ratio1ReuseAttentionSublayerOutput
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
    attention: Ratio1ReuseAttentionParams
    state: Ratio1ReuseAttentionRuntimeState
    shared: Ratio1ReuseAttentionSharedHistory
    selection: Ratio1ReuseSelection


class _SelectedPrefix(Sequence):
    """Read-only full-prefix descriptor that serves only selected-row snapshots."""

    __slots__ = ("_length", "_stride", "_rows", "_name")

    def __init__(self, length, stride, rows, name):
        self._length = length
        self._stride = stride
        self._rows = rows
        self._name = name

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError(f"{self._name} is addressed by row offsets")
        if not 0 <= index < self._length:
            raise IndexError(f"{self._name} offset is outside the prefix")
        slot, offset = divmod(index, self._stride)
        row = self._rows.get(slot)
        if row is None:
            raise IndexError(f"{self._name} row was not selected")
        return row[offset]

    def __iter__(self):
        raise TypeError(f"{self._name} is not a full-history sequence")


def _manifest(residual_bf16, incoming_pre_bits, position, state, shared,
              selection, params, shape):
    """Check the complete external metadata union before snapshotting payloads."""
    hidden, q_rank, heads, head_dim, groups, o_rank = shape
    if _hc_metadata(params.hc) != hidden:
        raise ValueError("params.hc.dim must equal D")

    config = params.attention
    matrices = (
        (config.wq_a, "wq_a"),
        (config.wq_b, "wq_b"),
        (config.wkv, "wkv"),
        (config.wo_b, "wo_b"),
    )
    metadata = tuple(_matrix_metadata(matrix, name) for matrix, name in matrices)
    expected = (
        (q_rank, hidden),
        (heads * head_dim, q_rank),
        (head_dim, hidden),
        (hidden, groups * o_rank),
    )
    if tuple(item[0] for item in metadata) != expected:
        raise ValueError("FP8 matrices do not match the ratio-1 Reuse shape")
    grouped_shape, grouped_entry = _grouped_matrix_metadata(config.wo_a, "wo_a")
    if grouped_shape != (groups, o_rank, heads * head_dim // groups):
        raise ValueError("wo_a does not match the ratio-1 Reuse groups")

    rows = position + 1
    selection_length = _selection(selection, position, rows)
    for values, name, count in (
        (shared.main_packed, "shared.main_packed", rows * head_dim // 2),
        (shared.main_scales, "shared.main_scales", rows * head_dim // 16),
    ):
        _sequence_metadata(values, name)
        if len(values) != count:
            raise ValueError(
                f"{name} length does not match ratio-1 Reuse metadata"
            )

    manifest = [
        ("residual", residual_bf16, "residual_bf16", _H * hidden, 16),
        ("incoming_pre", incoming_pre_bits, "incoming_pre_bits", _H, 32),
        ("norm", params.norm_weight_bf16, "norm_weight_bf16", hidden, 16),
        ("hc.fn", params.hc.fn_bits, "params.hc.fn_bits",
         _MIX * _H * hidden, 32),
        ("hc.scale", params.hc.scale_bits, "params.hc.scale_bits", 3, 32),
        ("hc.base", params.hc.base_bits, "params.hc.base_bits", _MIX, 32),
        ("swa", state.swa_bf16, "state.swa_bf16",
         min(position, _WINDOW - 1) * head_dim, 16),
        ("q_norm", config.q_norm_weight_bf16, "q_norm_weight_bf16",
         q_rank, 16),
        ("kv_norm", config.kv_norm_weight_bf16, "kv_norm_weight_bf16",
         head_dim, 16),
        ("sink", config.sink_bits, "sink_bits", heads, 32),
    ]
    matrix_shapes = {}
    for (_, name), (dimensions, entries) in zip(matrices, metadata):
        matrix_shapes[name] = dimensions
        manifest.extend(
            (entry_name, values, entry_name, count, 8)
            for values, entry_name, count in entries
        )
    values, name, count = grouped_entry
    manifest.append(("wo_a", values, name, count, 16))

    for _, values, name, _, _ in manifest:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for _, values, _, _, _ in manifest)
    for (_, _, name, count, _), length in zip(manifest, lengths):
        if length != count:
            raise ValueError(
                f"{name} length does not match ratio-1 Reuse metadata"
            )

    snapshots = {
        key: _snapshot(values, name, count, length)
        for (key, values, name, count, _), length in zip(manifest, lengths)
    }
    encoded = {
        key: _encoded(snapshots[key], width)
        for key, _, _, _, width in manifest
    }

    for name in ("residual", "norm", "swa", "q_norm", "kv_norm"):
        _require_finite_bf16(encoded[name], name)
    for name in ("incoming_pre", "hc.fn", "hc.scale", "hc.base"):
        _require_finite_fp32(encoded[name], name)
    sparse._finite_values(encoded["sink"], 32, "sink_bits")
    matrix_snapshots = {
        name: _matrix_snapshot(
            *dimensions, encoded[f"{name}.w_codes"], encoded[f"{name}.scale_b"],
        )
        for name, dimensions in matrix_shapes.items()
    }
    grouped = Bf16GroupedMatrix(
        *grouped_shape, _validated_snapshot(encoded["wo_a"], "wo_a.weight_bf16"),
    )

    selected = _snapshot(
        selection.selected, "selection.selected", selection_length,
        selection_length,
    )
    previous = -1
    for slot in selected:
        attention._integer(slot, "selection.selected slot")
        if not 0 <= slot < rows:
            raise ValueError(
                "selection slots must name visible main-history rows"
            )
        if slot <= previous:
            raise ValueError("selection slots must be strictly ascending")
        previous = slot
    packed_rows = _selected_snapshot(
        shared.main_packed, selected, head_dim // 2,
        "shared.main_packed row",
    )
    scale_rows = _selected_snapshot(
        shared.main_scales, selected, head_dim // 16,
        "shared.main_scales row",
    )
    attention._require_positive_main_scales(
        tuple(code for slot in selected for code in scale_rows[slot])
    )

    hc = HcParams(
        hidden, encoded["hc.fn"], encoded["hc.scale"], encoded["hc.base"],
    )
    attention_params = Ratio1ReuseAttentionParams(
        matrix_snapshots["wq_a"], encoded["q_norm"],
        matrix_snapshots["wq_b"], matrix_snapshots["wkv"],
        encoded["kv_norm"], grouped, matrix_snapshots["wo_b"],
        encoded["sink"],
    )
    snapshot_state = Ratio1ReuseAttentionRuntimeState(position, encoded["swa"])
    snapshot_shared = Ratio1ReuseAttentionSharedHistory(
        _SelectedPrefix(
            rows * head_dim // 2, head_dim // 2, packed_rows,
            "shared.main_packed",
        ),
        _SelectedPrefix(
            rows * head_dim // 16, head_dim // 16, scale_rows,
            "shared.main_scales",
        ),
    )
    snapshot_selection = Ratio1ReuseSelection(position, rows, selected)
    return _Prepared(
        position, encoded["residual"], encoded["incoming_pre"],
        encoded["norm"], hc, attention_params, snapshot_state,
        snapshot_shared, snapshot_selection,
    )


def _prepare(residual_bf16, incoming_pre_bits, position, state, shared,
             selection, params, *, shape):
    """Snapshot and validate every external material before evaluation."""
    if not isinstance(state, Ratio1ReuseAttentionRuntimeState):
        raise TypeError("state must be Ratio1ReuseAttentionRuntimeState")
    if not isinstance(shared, Ratio1ReuseAttentionSharedHistory):
        raise TypeError("shared must be Ratio1ReuseAttentionSharedHistory")
    if not isinstance(selection, Ratio1ReuseSelection):
        raise TypeError("selection must be Ratio1ReuseSelection")
    if not isinstance(params, Ratio1ReuseAttentionSublayerParams):
        raise TypeError("params must be Ratio1ReuseAttentionSublayerParams")
    if not isinstance(params.hc, HcParams):
        raise TypeError("params.hc must be HcParams")
    if not isinstance(params.attention, Ratio1ReuseAttentionParams):
        raise TypeError("params.attention must be Ratio1ReuseAttentionParams")
    position = runtime._position(position, state)
    return _manifest(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params, shape,
    )


def _run(residual_bf16, incoming_pre_bits, position, state, shared, selection,
         params, *, shape=_MODEL_SHAPE,
         max_precision=_DEFAULT_MAX_PRECISION, trace=False):
    """Evaluate one validated Reuse sublayer once for both public entries."""
    if not isinstance(trace, bool):
        raise TypeError("trace must be bool")
    shape = reuse._shape(shape)
    max_precision = attention._precision(max_precision)
    prepared = _prepare(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params, shape=shape,
    )

    next_pre, post, comb = hc_mixes(prepared.residual, prepared.hc)
    collapsed = hc_pre(prepared.residual, prepared.incoming_pre)
    normalized = rms_norm(collapsed, prepared.norm_weight)
    step = runtime._ratio1_reuse_attention_step(
        normalized, prepared.position, prepared.state, prepared.shared,
        prepared.selection, prepared.attention,
        shape=shape, max_precision=max_precision,
    )
    hidden = step.attention.hidden_bf16
    output = Ratio1ReuseAttentionSublayerOutput(
        step.state,
        hc_post(hidden, prepared.residual, post, comb),
        next_pre,
        step.attention.current_kv_bf16,
    )
    if trace:
        return Ratio1ReuseAttentionSublayerTrace(
            output, collapsed, normalized, hidden,
        )
    return output


def ratio1_reuse_attention_sublayer_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: Ratio1ReuseAttentionRuntimeState,
    shared: Ratio1ReuseAttentionSharedHistory,
    selection: Ratio1ReuseSelection,
    params: Ratio1ReuseAttentionSublayerParams,
) -> Ratio1ReuseAttentionSublayerOutput:
    """Advance one full-model ratio-1 Reuse residual sublayer step."""
    return _run(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params, shape=_MODEL_SHAPE, trace=False,
    )


def trace_ratio1_reuse_attention_sublayer_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: Ratio1ReuseAttentionRuntimeState,
    shared: Ratio1ReuseAttentionSharedHistory,
    selection: Ratio1ReuseSelection,
    params: Ratio1ReuseAttentionSublayerParams,
) -> Ratio1ReuseAttentionSublayerTrace:
    """Observe only the new seams from the same sublayer core."""
    return _run(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params, shape=_MODEL_SHAPE, trace=True,
    )
