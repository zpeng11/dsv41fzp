"""P0060: ratio-1 Reuse attention over an explicit formal selection.

The layer consumes the latest selection published by either ratio-1 index
producer and the source layer's committed ratio-1 main rows.  Only selected
main rows are snapshotted, validated and decoded; local Q/SWA/output stages and
the ordered consumption call are the existing exact reference components.
Ordinary and trace entries share one execution core.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import _reuse_compressed_attention_core as _shared_core
from ref import compressed_attention as attention
from ref import sparse_attention as sparse
from ref._reuse_compressed_attention_core import _consume, _project
from ref._rope_math import _DEFAULT_MAX_PRECISION
from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _matrix_metadata as _grouped_matrix_metadata,
    _validated_snapshot,
)
from ref.fp8_linear import FP8Matrix, _matrix_metadata, _matrix_snapshot
from ref.ratio1_attention import Ratio1AttentionOutput
from ref.reindex_attention import ReindexAttentionOutput
from ref.reindex_indexer import _row_snapshot
from ref.reuse_compressed_attention import _MODEL_SHAPE, _shape
from ref.shared_expert import (
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


_WINDOW = attention._WINDOW
_TOPK = attention._TOPK
_RATIO = 1
_CONTEXT = attention._CONTEXT


@dataclass(frozen=True)
class Ratio1ReuseSelection:
    position: int
    visible_rows: int
    selected: tuple[int, ...]


@dataclass(frozen=True)
class Ratio1ReuseAttentionHistory:
    swa_bf16: Sequence[int]
    main_packed: Sequence[int]
    main_scales: Sequence[int]


@dataclass(frozen=True)
class Ratio1ReuseAttentionParams:
    wq_a: FP8Matrix
    q_norm_weight_bf16: Sequence[int]
    wq_b: FP8Matrix
    wkv: FP8Matrix
    kv_norm_weight_bf16: Sequence[int]
    wo_a: Bf16GroupedMatrix
    wo_b: FP8Matrix
    sink_bits: Sequence[int]


@dataclass(frozen=True)
class Ratio1ReuseAttentionOutput:
    hidden_bf16: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]


@dataclass(frozen=True)
class Ratio1ReuseAttentionTrace:
    output: Ratio1ReuseAttentionOutput
    rotated_q_bf16: tuple[int, ...]
    candidates_bf16: tuple[int, ...]
    indices: tuple[int, ...]
    attention_bf16: tuple[int, ...]
    inverse_bf16: tuple[int, ...]


class _SelectedRows:
    """Read-only full-row view keyed by global main-history slot.

    Only rows present in the bounded immutable snapshot are addressable.
    """

    __slots__ = ("_rows", "_stride")

    def __init__(self, rows, stride):
        self._rows = rows
        self._stride = stride

    def __getitem__(self, index):
        if not isinstance(index, slice) or index.step not in (None, 1):
            raise TypeError("selected main rows are addressed by full-row slices")
        start, stop = index.start, index.stop
        if (start is None or stop is None or start % self._stride
                or stop - start != self._stride):
            raise IndexError("slice does not name one main-history row")
        try:
            return self._rows[start // self._stride]
        except KeyError:
            raise IndexError("main-history row was not selected") from None


@dataclass(frozen=True)
class _Prepared:
    position: int
    inputs: tuple[int, ...]
    swa: tuple[int, ...]
    main_packed: _SelectedRows
    main_scales: _SelectedRows
    selected: tuple[int, ...]
    wq_a: FP8Matrix
    q_weight: tuple[int, ...]
    wq_b: FP8Matrix
    wkv: FP8Matrix
    kv_weight: tuple[int, ...]
    wo_a: Bf16GroupedMatrix
    wo_b: FP8Matrix
    sink: tuple[int, ...]


def make_ratio1_reuse_selection(
    result: Ratio1AttentionOutput | ReindexAttentionOutput,
) -> Ratio1ReuseSelection:
    """Borrow the formal selection fields from one ratio-1 producer result."""
    if isinstance(result, Ratio1AttentionOutput):
        selection = result.selection
        return Ratio1ReuseSelection(
            selection.pool.position, selection.pool.visible_rows,
            selection.selected,
        )
    if isinstance(result, ReindexAttentionOutput):
        selection = result.selection
        return Ratio1ReuseSelection(
            selection.position, selection.visible_rows, selection.selected,
        )
    raise TypeError(
        "result must be a Ratio1AttentionOutput or ReindexAttentionOutput"
    )


def _selection(selection, position, visible_rows):
    """Check the borrowed descriptor metadata before any payload snapshot."""
    if not isinstance(selection, Ratio1ReuseSelection):
        raise TypeError("selection must be Ratio1ReuseSelection")
    if attention._integer(selection.position, "selection.position") != position:
        raise ValueError("selection.position must equal position")
    if attention._integer(
        selection.visible_rows, "selection.visible_rows"
    ) != visible_rows:
        raise ValueError("selection.visible_rows must equal the visible rows")
    _sequence_metadata(selection.selected, "selection.selected")
    expected = min(_TOPK, visible_rows)
    if len(selection.selected) != expected:
        raise ValueError(
            "selection.selected must contain min(K, visible rows) slots"
        )
    return expected


def _selected_snapshot(values, slots, stride, name):
    """Snapshot only the selected global rows as immutable encoded tuples."""
    return {
        slot: _encoded(
            _row_snapshot(values, slot * stride, stride, name), 8,
        )
        for slot in slots
    }


def _prepare(input_bf16, position, history, selection, params, *, shape):
    """Validate all metadata, then snapshot only the payloads that are read."""
    if not isinstance(params, Ratio1ReuseAttentionParams):
        raise TypeError("params must be Ratio1ReuseAttentionParams")
    if not isinstance(history, Ratio1ReuseAttentionHistory):
        raise TypeError("history must be Ratio1ReuseAttentionHistory")

    hidden, q_rank, heads, head_dim, groups, o_rank = _shape(shape)
    position = attention._integer(position, "position")
    if not 0 <= position < _CONTEXT:
        raise ValueError("position is outside the model context")

    local_rows = min(position, _WINDOW - 1)
    rows = position + 1
    selection_length = _selection(selection, position, rows)

    expected = (
        (q_rank, hidden),
        (heads * head_dim, q_rank),
        (head_dim, hidden),
        (hidden, groups * o_rank),
    )
    matrices = (
        (params.wq_a, "wq_a"),
        (params.wq_b, "wq_b"),
        (params.wkv, "wkv"),
        (params.wo_b, "wo_b"),
    )
    metadata = tuple(_matrix_metadata(matrix, name) for matrix, name in matrices)
    if tuple(item[0] for item in metadata) != expected:
        raise ValueError("FP8 matrices do not match the ratio-1 reuse shape")
    grouped_shape, grouped_sequence = _grouped_matrix_metadata(params.wo_a, "wo_a")
    if grouped_shape != (groups, o_rank, heads * head_dim // groups):
        raise ValueError("wo_a does not match the ratio-1 reuse groups")

    sequences = (
        (input_bf16, "input_bf16", hidden),
        (history.swa_bf16, "history.swa_bf16", local_rows * head_dim),
        (params.q_norm_weight_bf16, "q_norm_weight_bf16", q_rank),
        (params.kv_norm_weight_bf16, "kv_norm_weight_bf16", head_dim),
        (params.sink_bits, "sink_bits", heads),
    )
    sequences += tuple(entry for _, entries in metadata for entry in entries)
    sequences += (grouped_sequence,)
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, expected_length) in zip(lengths, sequences):
        if length != expected_length:
            raise ValueError(
                f"{name} length does not match ratio-1 reuse metadata"
            )

    main_history = (
        (history.main_packed, "history.main_packed", rows * head_dim // 2),
        (history.main_scales, "history.main_scales", rows * head_dim // 16),
    )
    for values, name, expected_length in main_history:
        _sequence_metadata(values, name)
        if len(values) != expected_length:
            raise ValueError(
                f"{name} length does not match ratio-1 reuse metadata"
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

    snapshots = tuple(
        _snapshot(values, name, expected_length, length)
        for (values, name, expected_length), length in zip(sequences, lengths)
    )
    packed_stride = head_dim // 2
    scale_stride = head_dim // 16
    packed_rows = _selected_snapshot(
        history.main_packed, selected, packed_stride, "history.main_packed row",
    )
    scale_rows = _selected_snapshot(
        history.main_scales, selected, scale_stride, "history.main_scales row",
    )

    inputs = _encoded(snapshots[0], 16)
    local_history = _encoded(snapshots[1], 16)
    q_weight = _encoded(snapshots[2], 16)
    kv_weight = _encoded(snapshots[3], 16)
    sink = _encoded(snapshots[4], 32)
    for values, name in (
        (inputs, "input"),
        (local_history, "history.swa"),
        (q_weight, "q norm weight"),
        (kv_weight, "kv norm weight"),
    ):
        _require_finite_bf16(values, name)
    sparse._finite_values(sink, 32, "sink_bits")

    fp8 = tuple(
        _matrix_snapshot(n, k, snapshots[offset], snapshots[offset + 1])
        for (n, k), offset in zip(expected, (5, 7, 9, 11))
    )
    grouped = Bf16GroupedMatrix(
        *grouped_shape, _validated_snapshot(snapshots[13], "wo_a.weight_bf16")
    )
    attention._require_positive_main_scales(
        tuple(code for slot in selected for code in scale_rows[slot])
    )

    return _Prepared(
        position,
        inputs,
        local_history,
        _SelectedRows(packed_rows, packed_stride),
        _SelectedRows(scale_rows, scale_stride),
        selected,
        fp8[0],
        q_weight,
        fp8[1],
        fp8[2],
        kv_weight,
        grouped,
        fp8[3],
        sink,
    )


def _evaluate(input_bf16, position, history, selection, params, *,
              shape=_MODEL_SHAPE, observe=False,
              max_precision=_DEFAULT_MAX_PRECISION):
    """Run the shared Reuse core; private shapes support small probes."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    shape = _shape(shape)
    max_precision = attention._precision(max_precision)

    prepared = _prepare(
        input_bf16, position, history, selection, params, shape=shape,
    )
    hidden, _, heads, head_dim, groups, o_rank = shape

    _, rotated_q, current_kv = _project(
        prepared.inputs, prepared.wq_a, prepared.q_weight, prepared.wq_b,
        prepared.wkv, prepared.kv_weight, prepared.position,
        heads=heads, head_dim=head_dim, max_precision=max_precision,
    )
    candidates, indices, attention_out, inverse, hidden_result = _consume(
        rotated_q, prepared.swa, current_kv, prepared.main_packed,
        prepared.main_scales, prepared.selected, prepared.position,
        prepared.sink, prepared.wo_a, prepared.wo_b,
        hidden=hidden, heads=heads, head_dim=head_dim, groups=groups,
        o_rank=o_rank, max_precision=max_precision,
    )
    output = Ratio1ReuseAttentionOutput(hidden_result, current_kv)
    if observe:
        return Ratio1ReuseAttentionTrace(
            output, rotated_q, candidates, indices, attention_out, inverse,
        )
    return output


def ratio1_reuse_attention(
    input_bf16: Sequence[int], position: int,
    history: Ratio1ReuseAttentionHistory,
    selection: Ratio1ReuseSelection,
    params: Ratio1ReuseAttentionParams,
) -> Ratio1ReuseAttentionOutput:
    """Return the layer's output projection and consumed local KV row."""
    return _evaluate(
        input_bf16, position, history, selection, params,
        shape=_MODEL_SHAPE, observe=False,
    )


def trace_ratio1_reuse_attention(
    input_bf16: Sequence[int], position: int,
    history: Ratio1ReuseAttentionHistory,
    selection: Ratio1ReuseSelection,
    params: Ratio1ReuseAttentionParams,
) -> Ratio1ReuseAttentionTrace:
    """Observe the same execution core at the contracted seams."""
    return _evaluate(
        input_bf16, position, history, selection, params,
        shape=_MODEL_SHAPE, observe=True,
    )
