#!/usr/bin/env python3
"""P0059 independent expectations for pool-restricted Reindex main attention.

The closure is rebuilt only from already accepted test-side components:

* ``compressed_attention_expected`` for the shared qr projection, the R=1
  write-back landing and one selected compact-main row decode,
* ``reindex_indexer_expected`` for the explicit pool expansion, this layer's
  re-retrieval over pool rows and the global-slot selection,
* ``candidate_indexer_expected`` for the completed "source selection" misuse
  over the full visible prefix,
* ``swa_attention_expected`` for local slot indices and the online sparse
  evaluator,
* ``bf16_grouped_expected`` for the output-projection landing.

Only the finally selected main rows are decoded, and the pool is validated
only for its own rows.  The normal numeric path therefore assumes a fully
valid small history; the controlled overrides below are synthetic large-pool
cases, and the explicit source-selection fault deliberately evaluates the full
visible prefix.  No helper from ``ref/`` is imported, no expectation calls the
composition under test, and completed wrong variants are evaluated here so an
injected wrong seam is compared with a full wrong expectation rather than with
a rejection.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import bf16_grouped_expected as grouped_expected  # noqa: E402
import candidate_indexer_expected as candidate_expected  # noqa: E402
import compressed_attention_expected as shared_expected  # noqa: E402
import compressed_kv_expected as kv_expected  # noqa: E402
import reindex_indexer_expected as reindex_expected  # noqa: E402
import swa_attention_expected as swa_expected  # noqa: E402

WINDOW = swa_expected.WINDOW
TOPK = reindex_expected.TOPK
BLOCK_SIZE = reindex_expected.BLOCK_SIZE
TOPK_BLOCKS = reindex_expected.TOPK_BLOCKS
CONTEXT = reindex_expected.CONTEXT
ROPE_DIM = shared_expected.ROPE_DIM
expected_indices = swa_expected.expected_indices
decode_main_row = shared_expected.decode_main_row

OUTPUT_FIELDS = ("hidden_bf16", "current_kv_bf16", "selection")
SELECTION_FIELDS = ("position", "visible_rows", "selected")
TRACE_FIELDS = (
    "output", "qr_bf16", "rotated_q_bf16", "candidates_bf16", "indices",
    "attention_bf16", "inverse_bf16",
)
FAULTS = (
    "qr-uses-x", "omit-compressed", "wrong-selected", "source-selection",
    "wrong-global", "constant-main", "stale-current", "bypass-writeback",
    "unoffset-slots", "forward-base", "inverse-base",
)

_CONSTANT_MAIN = 0x3F80


def _pool_slots(position, pool):
    """Expand the contracted pool and return its ascending global slots."""
    return reindex_expected.pool_slots(position, pool)


pool_slots = _pool_slots


def _pool_main_scales(main_scales, slots, head_dim):
    """Check every pooled main scale, including rows that are never selected."""
    stride = head_dim // 16
    for slot in slots:
        shared_expected._positive_main_scales(
            main_scales[slot * stride:(slot + 1) * stride])


def _pool_index_finite(index_packed, index_scales, slots, index_dim):
    """Validate only pooled index rows, never the excluded history payload."""
    packed_stride = index_dim // 2
    scale_stride = index_dim // 32
    for slot in slots:
        reconstructed = kv_expected.expected_reconstruct(
            index_packed[slot * packed_stride:(slot + 1) * packed_stride],
            index_scales[slot * scale_stride:(slot + 1) * scale_stride],
            "index_qk",
        )
        shared_expected._require_finite_bf16(
            reconstructed, "history reconstructed index pool row")


def _selection(inputs, qr, position, history, pool, params, shape, *,
               fault, source_indexer, selection):
    """Return the pool slots and the contracted/wrong global selection."""
    hidden, q_rank, _, _, _, _, index_heads, index_dim = shape
    rows = position + 1
    slots = () if selection is not None else _pool_slots(position, pool)

    if selection is not None:
        return slots, tuple(selection)
    if fault == "source-selection":
        indexer = params.indexer if source_indexer is None else source_indexer
        result = candidate_expected.expected_candidate_indexer(
            inputs, qr, position, history.index, indexer,
            dim=hidden, q_rank=q_rank, heads=index_heads,
            index_head_dim=index_dim,
        )
        return slots, tuple(result["output"]["selected"])
    if fault == "omit-compressed":
        return slots, ()

    reindex_fault = None
    if fault == "qr-uses-x":
        reindex_fault = "qr-uses-x"
    elif fault == "wrong-global":
        reindex_fault = "local-index"
    result = reindex_expected.expected_reindex_indexer(
        inputs, qr, position, history.index, pool, params.indexer,
        dim=hidden, q_rank=q_rank, heads=index_heads,
        index_head_dim=index_dim, fault=reindex_fault,
    )
    selected = tuple(result["output"])
    if fault == "wrong-selected" and selected:
        selected = (selected[0],) + tuple(selected[:-1])
    if len(selected) > min(TOPK, rows):
        raise ValueError("selected slots exceed the visible ratio-1 prefix")
    return slots, selected


def expected_reindex_attention(
    input_bf16, position, history, pool, params, *, shape=(32, 32, 2, 64, 2,
    32, 2, 64), max_precision=12288, fault=None, forward_profile="yarn",
    inverse_profile="yarn", forward_position=None, inverse_position=None,
    selection=None, consumed_main_slots=None, source_indexer=None,
    pool_check=True,
):
    """Rebuild the ordinary/trace closure and every contracted seam.

    ``selection`` is a controlled global-slot override used only by the large
    virtual-history tests; ``consumed_main_slots`` independently names the
    global main rows actually read without changing the formal selection.
    ``pool_check=False`` then skips pool payload validation because those tests
    inject the selection instead of scoring the pool.  None of these options
    models a complete large-pool numeric run.
    """
    del max_precision
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown reindex-attention expectation fault")
    shape = shared_expected._shape(shape)
    (hidden, q_rank, heads, head_dim, groups, o_rank, index_heads,
     index_dim) = shape
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")
    forward_position = position if forward_position is None else forward_position
    inverse_position = position if inverse_position is None else inverse_position
    if fault == "forward-base":
        forward_profile = "base"
    if fault == "inverse-base":
        inverse_profile = "base"

    inputs = shared_expected._sequence(input_bf16, "input_bf16")
    if len(inputs) != hidden:
        raise ValueError("input_bf16 length must equal D")
    shared_expected._require_finite_bf16(inputs, "input_bf16")
    for attribute in ("wq_a", "q_norm_weight_bf16", "wq_b", "wkv",
                      "kv_norm_weight_bf16", "indexer", "wo_a", "wo_b",
                      "sink_bits"):
        if not hasattr(params, attribute):
            raise TypeError(f"params must describe {attribute}")
    shared_expected._matrix(params.wq_a, "wq_a")
    shared_expected._matrix(params.wq_b, "wq_b")
    shared_expected._matrix(params.wkv, "wkv")
    shared_expected._matrix(params.wo_b, "wo_b")
    shared_expected._grouped(params.wo_a, "wo_a")

    local_rows = min(position, WINDOW - 1)
    rows = position + 1
    for attribute in ("swa_bf16", "main_packed", "main_scales", "index"):
        if not hasattr(history, attribute):
            raise TypeError(f"history must describe {attribute}")
    swa = shared_expected._sequence(history.swa_bf16, "history.swa_bf16")
    if len(swa) != local_rows * head_dim:
        raise ValueError("history.swa_bf16 length does not match the position")
    shared_expected._require_finite_bf16(swa, "history.swa_bf16")
    if not hasattr(history.index, "packed") or not hasattr(
            history.index, "scales"):
        raise TypeError("history.index must describe packed and scales")

    # A controlled selection test never materializes the huge history; length
    # declarations and the selected slices are still checked exactly.
    if pool_check:
        main_packed = shared_expected._sequence(
            history.main_packed, "history.main_packed")
        main_scales = shared_expected._sequence(
            history.main_scales, "history.main_scales")
        index_packed = shared_expected._sequence(
            history.index.packed, "history.index.packed")
        index_scales = shared_expected._sequence(
            history.index.scales, "history.index.scales")
    else:
        main_packed = history.main_packed
        main_scales = history.main_scales
        index_packed = history.index.packed
        index_scales = history.index.scales
    if len(main_packed) != rows * head_dim // 2:
        raise ValueError("history.main_packed length does not match N")
    if len(main_scales) != rows * head_dim // 16:
        raise ValueError("history.main_scales length does not match N")
    if len(index_packed) != rows * index_dim // 2:
        raise ValueError("history.index.packed length does not match N")
    if len(index_scales) != rows * index_dim // 32:
        raise ValueError("history.index.scales length does not match N")

    qr, projected_q, projected_kv = shared_expected._projection(
        inputs, params, shape)
    if selection is not None:
        selected = tuple(selection)
        slots = _pool_slots(position, pool) if pool_check else ()
    else:
        slots, selected = _selection(
            inputs, qr, position, history, pool, params, shape,
            fault=fault, source_indexer=source_indexer, selection=None,
        )
    if pool_check and slots:
        _pool_main_scales(main_scales, slots, head_dim)
        _pool_index_finite(index_packed, index_scales, slots, index_dim)

    rotated_q = shared_expected._rotate(
        forward_position, forward_profile, projected_q,
        heads=heads, head_dim=head_dim)
    rotated_kv = shared_expected._rotate(
        forward_position, forward_profile, projected_kv,
        heads=1, head_dim=head_dim)
    _kv_codes, _kv_scales, current_kv = shared_expected._writeback(rotated_kv)
    if fault == "stale-current":
        if local_rows == 0:
            raise ValueError("the stale-current fault needs a local row")
        current_kv = tuple(swa[(local_rows - 1) * head_dim:local_rows * head_dim])
    elif fault == "bypass-writeback":
        current_kv = tuple(rotated_kv)

    if fault == "unoffset-slots" and selected != tuple(range(len(selected))):
        raise ValueError(
            "the unoffset expectation is defined only for selected slots "
            "that are exactly 0..M-1")

    consumed = tuple(selected) if consumed_main_slots is None else tuple(
        consumed_main_slots)
    if len(consumed) != len(selected):
        raise ValueError(
            "consumed main rows must match the formal selection length")
    for slot in selected:
        if not isinstance(slot, int) or isinstance(slot, bool):
            raise TypeError("selected slots must be integers")
        if not 0 <= slot < rows:
            raise ValueError("selected slot is outside the visible history")
    for slot in consumed:
        if not isinstance(slot, int) or isinstance(slot, bool):
            raise TypeError("consumed main slots must be integers")
        if not 0 <= slot < rows:
            raise ValueError("consumed main slot is outside the visible history")

    source_rows = local_rows + 1
    candidates = tuple(swa) + tuple(current_kv)
    for slot in consumed:
        if fault == "constant-main":
            row = (_CONSTANT_MAIN,) * head_dim
        else:
            row = decode_main_row(history, slot, head_dim)
        candidates += tuple(row)

    if fault == "unoffset-slots":
        global_indices = tuple(selected)
    else:
        global_indices = tuple(
            source_rows + offset for offset in range(len(selected)))
    indices = tuple(expected_indices(position)) + global_indices

    attention = tuple(swa_expected.expected_sparse(
        rotated_q, candidates, source_rows + len(selected), indices,
        params.sink_bits, heads, head_dim,
    )["output_bf16"])
    inverse = shared_expected._rotate(
        inverse_position, inverse_profile, attention,
        heads=heads, head_dim=head_dim, inverse=True)
    middle, _accumulators = grouped_expected.expected_grouped(
        inverse, groups, o_rank, heads * head_dim // groups,
        tuple(params.wo_a.weight_bf16),
    )
    middle_codes, middle_scales = swa_expected.expected_quant(middle)
    hidden_result = tuple(swa_expected.expected_linear_codes(
        middle_codes, middle_scales, params.wo_b))

    output = {
        "hidden_bf16": hidden_result,
        "current_kv_bf16": tuple(current_kv),
        "selection": {
            "position": position,
            "visible_rows": rows,
            "selected": tuple(selected),
        },
    }
    return {
        "output": output,
        "qr_bf16": tuple(qr),
        "rotated_q_bf16": tuple(rotated_q),
        "candidates_bf16": tuple(candidates),
        "indices": tuple(indices),
        "attention_bf16": tuple(attention),
        "inverse_bf16": tuple(inverse),
    }


def differs(left, right, fields=TRACE_FIELDS):
    """True when any contracted seam or formal output differs."""
    return any(left[name] != right[name] for name in fields)


def selection_differs(left, right):
    """True when a formal selection object differs field by field."""
    return any(left["output"]["selection"][name] !=
               right["output"]["selection"][name]
               for name in SELECTION_FIELDS)


__all__ = (
    "BLOCK_SIZE", "CONTEXT", "FAULTS", "OUTPUT_FIELDS", "ROPE_DIM",
    "SELECTION_FIELDS", "TOPK", "TOPK_BLOCKS", "TRACE_FIELDS", "WINDOW",
    "decode_main_row", "differs", "expected_indices",
    "expected_reindex_attention", "pool_slots", "selection_differs",
)
