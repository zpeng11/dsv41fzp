#!/usr/bin/env python3
"""P0058 independent expectations for the ratio-1 Full main-attention closure.

The expectation reuses only already accepted test-side components:

* ``compressed_attention_expected`` for the shared qr projection, R=1 write-back
  and selected compact-main decoding primitives,
* ``candidate_indexer_expected`` for the same-execution Full retrieval, position
  selection and block pool,
* ``swa_attention_expected`` for local slot indices and the online sparse
  evaluator,
* ``bf16_grouped_expected`` for the output projection landing.

Ratio-1 specific facts are rebuilt here: N=p+1 main/index rows, the local source
prefix ``min(p,W-1)+1``, compact global indices at ``source_rows+offset`` and the
single public selection object.  No helper from ``ref/`` is imported and no
expectation calls the composition under test.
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
import swa_attention_expected as swa_expected  # noqa: E402

WINDOW = swa_expected.WINDOW
TOPK = candidate_expected.TOPK
BLOCK_SIZE = candidate_expected.BLOCK_SIZE
TOPK_BLOCKS = candidate_expected.TOPK_BLOCKS
ROPE_DIM = shared_expected.ROPE_DIM
CONTEXT = shared_expected.CONTEXT
expected_indices = swa_expected.expected_indices
decode_main_row = shared_expected.decode_main_row

OUTPUT_FIELDS = ("hidden_bf16", "current_kv_bf16", "selection")
SELECTION_FIELDS = ("selected", "pool")
POOL_FIELDS = ("position", "visible_rows", "blocks")
TRACE_FIELDS = (
    "output", "qr_bf16", "rotated_q_bf16", "candidates_bf16", "indices",
    "attention_bf16", "inverse_bf16",
)
FAULTS = (
    "qr-uses-x", "omit-compressed", "wrong-selected", "constant-main",
    "stale-current", "bypass-writeback", "unoffset-slots", "forward-base",
    "inverse-base", "pool-from-selected",
)

_CONSTANT_MAIN = 0x3F80


def _index_history_finite(history, rows, index_dim):
    """Reconstruct every ratio-1 index row, not just the selected prefix."""
    packed_stride = index_dim // 2
    scale_stride = index_dim // 32
    for row in range(rows):
        reconstructed = kv_expected.expected_reconstruct(
            history.index.packed[row * packed_stride:(row + 1) * packed_stride],
            history.index.scales[row * scale_stride:(row + 1) * scale_stride],
            "index_qk",
        )
        shared_expected._require_finite_bf16(
            reconstructed, "history reconstructed index row")


def _faulty_selection(selection, fault):
    selected = tuple(selection["selected"])
    pool = dict(selection["pool"])
    if fault == "omit-compressed":
        selected = ()
    elif fault == "wrong-selected" and selected:
        selected = (selected[0],) + tuple(selected[:-1])
    elif fault == "pool-from-selected":
        pool["blocks"] = candidate_expected.blocks_from_selected(
            selected, pool["visible_rows"])
    return {"selected": selected, "pool": pool}


def expected_ratio1_attention(
    input_bf16, position, history, params, *, shape=(32, 32, 2, 64, 2, 32, 2,
    64), max_precision=12288, fault=None, forward_profile="yarn",
    inverse_profile="yarn", forward_position=None, inverse_position=None,
):
    """Rebuild the ordinary/trace closure and every contracted seam."""
    del max_precision
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown ratio-1 attention expectation fault")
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
    main_packed = shared_expected._sequence(
        history.main_packed, "history.main_packed")
    main_scales = shared_expected._sequence(
        history.main_scales, "history.main_scales")
    if len(main_packed) != rows * head_dim // 2:
        raise ValueError("history.main_packed length does not match N")
    if len(main_scales) != rows * head_dim // 16:
        raise ValueError("history.main_scales length does not match N")
    shared_expected._positive_main_scales(main_scales)
    if not hasattr(history.index, "packed") or not hasattr(
            history.index, "scales"):
        raise TypeError("history.index must describe packed and scales")
    index_packed = shared_expected._sequence(
        history.index.packed, "history.index.packed")
    index_scales = shared_expected._sequence(
        history.index.scales, "history.index.scales")
    if len(index_packed) != rows * index_dim // 2:
        raise ValueError("history.index.packed length does not match N")
    if len(index_scales) != rows * index_dim // 32:
        raise ValueError("history.index.scales length does not match N")
    _index_history_finite(history, rows, index_dim)

    qr, projected_q, projected_kv = shared_expected._projection(
        inputs, params, shape)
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

    index_inputs = inputs if fault == "qr-uses-x" else qr
    if len(index_inputs) != q_rank:
        raise ValueError("the qr wiring fault needs D equal to R")
    candidate_result = candidate_expected.expected_candidate_indexer(
        inputs, index_inputs, position, history.index, params.indexer,
        dim=hidden, q_rank=q_rank, heads=index_heads,
        index_head_dim=index_dim,
    )
    selection = candidate_result["output"]
    selection = _faulty_selection(selection, fault)
    selected = tuple(selection["selected"])
    if fault == "unoffset-slots" and selected != tuple(range(len(selected))):
        raise ValueError(
            "the unoffset expectation is defined only for selected slots "
            "that are exactly 0..M-1; it is not a non-contiguous large-history rule")
    if len(selected) > min(TOPK, rows):
        raise ValueError("selected slots exceed the visible ratio-1 prefix")

    source_rows = local_rows + 1
    candidates = tuple(swa) + tuple(current_kv)
    for slot in selected:
        if not isinstance(slot, int) or isinstance(slot, bool):
            raise TypeError("selected slots must be integers")
        if not 0 <= slot < rows:
            raise ValueError("selected slot is outside the visible history")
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
        "selection": selection,
    }
    return {
        "output": output,
        "qr_bf16": tuple(qr),
        "rotated_q_bf16": tuple(rotated_q),
        "candidates_bf16": tuple(candidates),
        "indices": tuple(indices),
        "attention_bf16": tuple(attention),
        "inverse_bf16": tuple(inverse),
        "_selection_score_bf16": tuple(candidate_result["score_bf16"]),
        "_selection_block_score_bf16": tuple(
            candidate_result["block_score_bf16"]),
    }


def differs(left, right, fields=TRACE_FIELDS):
    """True when any contracted seam or formal output differs."""
    return any(left[name] != right[name] for name in fields)


def selection_differs(left, right):
    """True when the formal selection object differs field by field."""
    return any(left["output"]["selection"][name] !=
               right["output"]["selection"][name]
               for name in SELECTION_FIELDS)


__all__ = (
    "BLOCK_SIZE", "CONTEXT", "FAULTS", "OUTPUT_FIELDS", "POOL_FIELDS",
    "ROPE_DIM", "SELECTION_FIELDS", "TOPK", "TOPK_BLOCKS", "TRACE_FIELDS",
    "WINDOW", "decode_main_row", "differs", "expected_indices",
    "expected_ratio1_attention", "selection_differs",
)
