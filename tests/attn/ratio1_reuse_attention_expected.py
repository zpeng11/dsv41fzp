#!/usr/bin/env python3
"""P0060 independent expectations for ratio-1 Reuse main attention.

Only already accepted test-side expectations are composed:

* ``reuse_compressed_attention_expected`` for the shared projection, YaRN
  rotation, local KV write-back, selected main-row decoding and the private
  six-dimensional shape validator;
* ``swa_attention_expected`` for local slot indices and the online sparse
  evaluator;
* ``bf16_grouped_expected`` for the output-projection landing.

The ratio-1 facts are rebuilt here: ``N = p + 1`` main rows, a formal selection
whose ``visible_rows`` is that prefix and whose length is ``min(TOPK, N)``,
strictly ascending global slots in ``[0, N)``, local source prefix
``min(p, W-1) + 1`` and compact main indices at ``source_rows + offset``.
Only selected main rows are validated and decoded; an unselected row's illegal
payload is never read.  No helper from ``ref/`` is imported and no expectation
calls the composition under test.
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
import reuse_compressed_attention_expected as reuse_expected  # noqa: E402
import swa_attention_expected as swa_expected  # noqa: E402

WINDOW = reuse_expected.WINDOW
TOPK = reuse_expected.TOPK
CONTEXT = reuse_expected.CONTEXT
ROPE_DIM = reuse_expected.ROPE_DIM
MODEL_SHAPE = reuse_expected.MODEL_SHAPE
expected_indices = swa_expected.expected_indices
decode_main_row = reuse_expected.decode_main_row

OUTPUT_FIELDS = ("hidden_bf16", "current_kv_bf16")
TRACE_FIELDS = (
    "output", "rotated_q_bf16", "candidates_bf16", "indices",
    "attention_bf16", "inverse_bf16",
)
FAULTS = (
    "omit-compressed", "wrong-slot", "unoffset-slots", "constant-main",
    "stale-current", "bypass-writeback", "source-local-kv", "forward-base",
    "inverse-base",
)

_CONSTANT_MAIN = 0x3F80


def _declared_length(values, name):
    """Return a payload's declared length without iterating its content."""
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an encoded sequence")
    try:
        return len(values)
    except TypeError as error:
        raise TypeError(f"{name} must be an encoded sequence") from error


def _selection(selection, position):
    """Check the passive formal selection and return its slots."""
    for attribute in ("position", "visible_rows", "selected"):
        if not hasattr(selection, attribute):
            raise TypeError(f"selection must describe {attribute}")
    selected_position = reuse_expected._integer(
        selection.position, "selection.position")
    if selected_position != position:
        raise ValueError("selection.position must equal position")
    rows = position + 1
    visible_rows = reuse_expected._integer(
        selection.visible_rows, "selection.visible_rows")
    if visible_rows != rows:
        raise ValueError("selection.visible_rows must equal the ratio-1 prefix")
    raw = reuse_expected._sequence(selection.selected, "selection.selected")
    expected = min(TOPK, rows)
    if len(raw) != expected:
        raise ValueError("selection.selected length must equal min(TOPK, N)")
    previous = -1
    for slot in raw:
        slot = reuse_expected._integer(slot, "selection.selected entry")
        if not 0 <= slot < rows:
            raise ValueError("selection.selected slot is outside [0, N)")
        if slot <= previous:
            raise ValueError("selection.selected must be strictly ascending")
        previous = slot
    return tuple(raw), rows


def _decoded_row(history, slot, head_dim):
    """Validate and decode exactly one selected compact main row."""
    packed_stride = head_dim // 2
    scale_stride = head_dim // 16
    packed = history.main_packed[
        slot * packed_stride:(slot + 1) * packed_stride]
    scales = history.main_scales[
        slot * scale_stride:(slot + 1) * scale_stride]
    reuse_expected._byte_codes(packed, "selected main packed")
    scales = reuse_expected._byte_codes(scales, "selected main scales")
    reuse_expected._positive_main_scales(scales)
    return decode_main_row(history, slot, head_dim)


def expected_ratio1_reuse_attention(
    input_bf16, position, history, selection, params, *, shape=MODEL_SHAPE,
    max_precision=12288, fault=None, consumed_slots=None, source_swa=None,
    forward_profile="yarn", inverse_profile="yarn", forward_position=None,
    inverse_position=None,
):
    """Rebuild the ordinary/trace closure and every contracted seam.

    ``consumed_slots`` names main rows actually read without changing the formal
    selection; it is how a wrong-slot or mapping seam is compared with a full
    wrong expectation.  ``source_swa`` supplies a source-layer local window for
    the mixed-local-KV seam.  Neither option models a natural failure.
    """
    del max_precision
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown ratio-1 reuse expectation fault")
    shape = reuse_expected._shape(shape)
    hidden, q_rank, heads, head_dim, groups, o_rank = shape
    position = reuse_expected._integer(position, "position")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")
    forward_position = position if forward_position is None else forward_position
    inverse_position = position if inverse_position is None else inverse_position
    if fault == "forward-base":
        forward_profile = "base"
    if fault == "inverse-base":
        inverse_profile = "base"

    inputs = reuse_expected._sequence(input_bf16, "input_bf16")
    if len(inputs) != hidden:
        raise ValueError("input_bf16 length must equal D")
    reuse_expected._require_finite_bf16(inputs, "input_bf16")

    for attribute in ("wq_a", "q_norm_weight_bf16", "wq_b", "wkv",
                      "kv_norm_weight_bf16", "wo_a", "wo_b", "sink_bits"):
        if not hasattr(params, attribute):
            raise TypeError(f"params must describe {attribute}")
    reuse_expected._matrix(params.wq_a, "wq_a", (q_rank, hidden))
    reuse_expected._matrix(params.wq_b, "wq_b", (heads * head_dim, q_rank))
    reuse_expected._matrix(params.wkv, "wkv", (head_dim, hidden))
    reuse_expected._matrix(params.wo_b, "wo_b", (hidden, groups * o_rank))
    reuse_expected._grouped(
        params.wo_a, "wo_a",
        (groups, o_rank, heads * head_dim // groups))
    q_weight = reuse_expected._require_finite_bf16(
        params.q_norm_weight_bf16, "q_norm_weight_bf16")
    kv_weight = reuse_expected._require_finite_bf16(
        params.kv_norm_weight_bf16, "kv_norm_weight_bf16")
    sink = reuse_expected._require_finite_fp32(params.sink_bits, "sink_bits")
    if len(q_weight) != q_rank:
        raise ValueError("q_norm_weight_bf16 length must equal R")
    if len(kv_weight) != head_dim:
        raise ValueError("kv_norm_weight_bf16 length must equal L")
    if len(sink) != heads:
        raise ValueError("sink_bits length must equal A")

    selected, rows = _selection(selection, position)
    local_rows = min(position, WINDOW - 1)
    source_rows = local_rows + 1

    for attribute in ("swa_bf16", "main_packed", "main_scales"):
        if not hasattr(history, attribute):
            raise TypeError(f"history must describe {attribute}")
    swa = reuse_expected._sequence(history.swa_bf16, "history.swa_bf16")
    if len(swa) != local_rows * head_dim:
        raise ValueError("history.swa_bf16 length does not match the position")
    reuse_expected._require_finite_bf16(swa, "history.swa_bf16")
    if _declared_length(history.main_packed, "history.main_packed") != \
            rows * head_dim // 2:
        raise ValueError("history.main_packed length does not match N")
    if _declared_length(history.main_scales, "history.main_scales") != \
            rows * head_dim // 16:
        raise ValueError("history.main_scales length does not match N")

    _qr, projected_q, projected_kv = reuse_expected._projection(
        inputs, params, shape)
    rotated_q = reuse_expected._rotate(
        forward_position, forward_profile, projected_q,
        heads=heads, head_dim=head_dim)
    rotated_kv = reuse_expected._rotate(
        forward_position, forward_profile, projected_kv,
        heads=1, head_dim=head_dim)
    _kv_codes, _kv_scales, current_kv = reuse_expected._writeback(rotated_kv)
    if fault == "stale-current":
        if local_rows == 0:
            raise ValueError("the stale-current fault needs a local row")
        current_kv = tuple(
            swa[(local_rows - 1) * head_dim:local_rows * head_dim])
    elif fault == "bypass-writeback":
        current_kv = tuple(rotated_kv)

    if fault == "omit-compressed":
        consumed = ()
    elif consumed_slots is None:
        consumed = selected
    else:
        consumed = tuple(consumed_slots)
    if fault == "wrong-slot" and consumed_slots is None:
        raise ValueError("the wrong-slot fault needs consumed_slots")
    if fault != "omit-compressed" and len(consumed) != len(selected):
        raise ValueError("consumed main rows must match the formal selection")
    for slot in consumed:
        slot = reuse_expected._integer(slot, "consumed main slot")
        if not 0 <= slot < rows:
            raise ValueError("consumed main slot is outside [0, N)")

    local = swa
    if fault == "source-local-kv":
        if source_swa is None:
            raise ValueError("the source-local-kv fault needs source_swa")
        local = reuse_expected._sequence(source_swa, "source_swa")
        if len(local) != local_rows * head_dim:
            raise ValueError("source_swa length does not match the position")
        reuse_expected._require_finite_bf16(local, "source_swa")

    candidates = tuple(local) + tuple(current_kv)
    for slot in consumed:
        if fault == "constant-main":
            candidates += (_CONSTANT_MAIN,) * head_dim
        else:
            candidates += tuple(_decoded_row(history, slot, head_dim))

    local_indices = tuple(expected_indices(position))
    trace_indices = local_indices + tuple(
        source_rows + offset for offset in range(len(consumed)))
    if fault == "unoffset-slots":
        sparse_indices = local_indices + tuple(consumed)
    else:
        sparse_indices = trace_indices

    attention = tuple(swa_expected.expected_sparse(
        rotated_q, candidates, source_rows + len(consumed), sparse_indices,
        sink, heads, head_dim,
    )["output_bf16"])
    inverse = reuse_expected._rotate(
        inverse_position, inverse_profile, attention,
        heads=heads, head_dim=head_dim, inverse=True)
    middle, _accumulators = grouped_expected.expected_grouped(
        inverse, groups, o_rank, heads * head_dim // groups,
        tuple(params.wo_a.weight_bf16),
    )
    middle_codes, middle_scales = swa_expected.expected_quant(middle)
    hidden_result = tuple(swa_expected.expected_linear_codes(
        middle_codes, middle_scales, params.wo_b))

    return {
        "output": {
            "hidden_bf16": hidden_result,
            "current_kv_bf16": tuple(current_kv),
        },
        "rotated_q_bf16": tuple(rotated_q),
        "candidates_bf16": tuple(candidates),
        "indices": tuple(trace_indices),
        "attention_bf16": tuple(attention),
        "inverse_bf16": tuple(inverse),
        "selected": tuple(selected),
        "consumed_slots": tuple(consumed),
        "source_rows": source_rows,
        "visible_rows": rows,
    }


def differs(left, right, fields=TRACE_FIELDS):
    """True when any contracted seam or formal output differs."""
    return any(left[name] != right[name] for name in fields)


__all__ = (
    "CONTEXT", "FAULTS", "MODEL_SHAPE", "OUTPUT_FIELDS", "ROPE_DIM", "TOPK",
    "TRACE_FIELDS", "WINDOW", "decode_main_row", "differs",
    "expected_indices", "expected_ratio1_reuse_attention",
)
