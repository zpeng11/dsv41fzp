"""P0054 descriptor, response and comparison protocol.

The field inventory is the frozen bridge between the Python reference and the
test-only executor.  Parsing rejects any missing, duplicated or unexpected
field; comparison keeps finite values and Inf bit-exact and applies the existing
NaN-class rule only to final hidden outputs.
"""

import hashlib

from tools import _reuse_ckpt_binding as binding
from tools import ckpt_compressed_attention as previous

base = previous.base
ConsumptionError = previous.ConsumptionError

MODEL_SHAPE = binding.MODEL_SHAPE
LAYER = binding.SOURCE_LAYER
REUSE_LAYER = binding.REUSE_LAYER

_WIDE_TRACE = (
    "reuse_rotated_q_bf16", "reuse_candidates_bf16", "reuse_indices",
    "reuse_attention_bf16", "reuse_inverse_bf16",
)
_WIDE_FIELDS = (
    "pending_kv", "pending_score", "main_packed", "main_scales",
    "index_packed", "index_scales", "swa_bf16", "hidden_bf16",
    "current_kv_bf16", "selected", "reuse_swa_bf16",
    "reuse_next_swa_bf16", "reuse_hidden_bf16", "reuse_current_kv_bf16",
)

_WIDTH = {
    "pending_kv": 4, "pending_score": 4, "main_packed": 1, "main_scales": 1,
    "index_packed": 1, "index_scales": 1, "swa_bf16": 2, "hidden_bf16": 2,
    "current_kv_bf16": 2, "selected": 4, "reuse_swa_bf16": 2,
    "reuse_next_swa_bf16": 2, "reuse_hidden_bf16": 2,
    "reuse_current_kv_bf16": 2, "full_latent": 2,
    "reuse_rotated_q_bf16": 2, "reuse_candidates_bf16": 2,
    "reuse_indices": 4, "reuse_attention_bf16": 2, "reuse_inverse_bf16": 2,
}


def field_counts(model_shape, position):
    """Exact element counts for one step's emitted fields."""
    dim = model_shape[0]
    heads, head_dim = model_shape[2], model_shape[3]
    index_dim = model_shape[7]
    rows = (position + 1) // binding.RATIO
    local_in = min(position, binding.WINDOW - 1)
    local_out = min(position + 1, binding.WINDOW - 1)
    source_rows = local_in + 1
    selected_rows = min(binding.TOPK, rows)
    return {
        "pending_kv": head_dim, "pending_score": head_dim,
        "main_packed": rows * head_dim // 2,
        "main_scales": rows * head_dim // 16,
        "index_packed": rows * index_dim // 2,
        "index_scales": rows * index_dim // 32,
        "swa_bf16": local_out * head_dim,
        "hidden_bf16": dim, "current_kv_bf16": head_dim,
        "selected": selected_rows,
        "reuse_swa_bf16": local_in * head_dim,
        "reuse_next_swa_bf16": local_out * head_dim,
        "reuse_hidden_bf16": dim, "reuse_current_kv_bf16": head_dim,
        "full_latent": head_dim,
        "reuse_rotated_q_bf16": heads * head_dim,
        "reuse_candidates_bf16": (source_rows + selected_rows) * head_dim,
        "reuse_indices": (1 if position == 0 else binding.WINDOW) + selected_rows,
        "reuse_attention_bf16": heads * head_dim,
        "reuse_inverse_bf16": heads * head_dim,
    }


def names(position, trace):
    result = list(_WIDE_FIELDS)
    if trace:
        if position % binding.RATIO:
            result.append("full_latent")
        result.extend(_WIDE_TRACE)
    return result


def descriptor_text(binding_object, steps, trace, converted_source,
                    converted_reuse, model_shape, source_sequence,
                    reuse_sequence):
    """Compose one run descriptor: layer.2 rows then layer.3 consumer rows."""
    model_shape = binding.shape(model_shape)
    dim, rank, heads, head_dim, groups, o_rank, _, _ = model_shape
    q_rows = heads * head_dim
    o_rows = groups * o_rank
    group_width = q_rows // groups
    accepted = previous.descriptor_text(
        binding_object, steps, trace, converted_source, model_shape,
        source_sequence)
    accepted_lines = accepted.splitlines()
    rows = accepted_lines[2:]
    tensors = binding_object.tensors
    reuse_rows = (
        binding.row_line("reuse_wqa_weight", "f8e4m3", (rank, dim),
                         tensors[binding.L3_WQA].path,
                         tensors[binding.L3_WQA].offset,
                         tensors[binding.L3_WQA].length),
        binding.row_line("reuse_wqa_scale", "f8e8m0",
                         tensors[binding.L3_WQA_SCALE].shape,
                         tensors[binding.L3_WQA_SCALE].path,
                         tensors[binding.L3_WQA_SCALE].offset,
                         tensors[binding.L3_WQA_SCALE].length),
        binding.row_line("reuse_wqb_weight", "f8e4m3", (q_rows, rank),
                         tensors[binding.L3_WQB].path,
                         tensors[binding.L3_WQB].offset,
                         tensors[binding.L3_WQB].length),
        binding.row_line("reuse_wqb_scale", "f8e8m0",
                         tensors[binding.L3_WQB_SCALE].shape,
                         tensors[binding.L3_WQB_SCALE].path,
                         tensors[binding.L3_WQB_SCALE].offset,
                         tensors[binding.L3_WQB_SCALE].length),
        binding.row_line("reuse_wkv_weight", "f8e4m3", (head_dim, dim),
                         tensors[binding.L3_WKV].path,
                         tensors[binding.L3_WKV].offset,
                         tensors[binding.L3_WKV].length),
        binding.row_line("reuse_wkv_scale", "f8e8m0",
                         tensors[binding.L3_WKV_SCALE].shape,
                         tensors[binding.L3_WKV_SCALE].path,
                         tensors[binding.L3_WKV_SCALE].offset,
                         tensors[binding.L3_WKV_SCALE].length),
        binding.row_line("reuse_woa_weight", "bf16", (o_rows, group_width),
                         converted_reuse.path, 0, converted_reuse.size),
        binding.row_line("reuse_wob_weight", "f8e4m3", (dim, o_rows),
                         tensors[binding.L3_WOB].path,
                         tensors[binding.L3_WOB].offset,
                         tensors[binding.L3_WOB].length),
        binding.row_line("reuse_wob_scale", "f8e8m0",
                         tensors[binding.L3_WOB_SCALE].shape,
                         tensors[binding.L3_WOB_SCALE].path,
                         tensors[binding.L3_WOB_SCALE].offset,
                         tensors[binding.L3_WOB_SCALE].length),
        binding.row_line("reuse_qnorm_weight", "bf16", (rank,),
                         tensors[binding.L3_QNORM].path,
                         tensors[binding.L3_QNORM].offset,
                         tensors[binding.L3_QNORM].length),
        binding.row_line("reuse_kvnorm_weight", "bf16", (head_dim,),
                         tensors[binding.L3_KVNORM].path,
                         tensors[binding.L3_KVNORM].offset,
                         tensors[binding.L3_KVNORM].length),
        binding.row_line("reuse_sink", "f32", (heads,),
                         tensors[binding.L3_SINK].path,
                         tensors[binding.L3_SINK].offset,
                         tensors[binding.L3_SINK].length),
    )
    lines = [
        binding.head_line("run", model_shape, steps, trace, LAYER),
        f"sequence source {binding.path_hex(source_sequence['path'])} "
        f"{source_sequence['bytes']} {source_sequence['sha256']}",
        f"sequence reuse {binding.path_hex(reuse_sequence['path'])} "
        f"{reuse_sequence['bytes']} {reuse_sequence['sha256']}",
        *rows,
        *reuse_rows,
    ]
    return "\n".join(lines) + "\n"


def _decimal(text, name):
    return previous._decimal(text, name)


def _decode(value, name, count, width):
    return previous._decode_field(value, name, count, width)


def parse_response(text, steps, trace, test_shape=False, model_shape=MODEL_SHAPE):
    """Validate the strict executor response and decode one raw-bit record per step."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    model_shape = binding.shape(model_shape)
    if test_shape and model_shape not in binding.SMALL_SHAPES:
        raise ConsumptionError("argument", "synthetic shape is outside the executor set")
    if not test_shape and model_shape != MODEL_SHAPE:
        raise ConsumptionError("argument", "non-test response fixes the model shape")
    lines = text.splitlines()
    if len(lines) != steps + 1:
        raise ConsumptionError(
            "protocol", f"expected {steps + 1} response lines, got {len(lines)}")
    header = lines[0].split(" ")
    if len(header) != 14 or header[:2] != [binding.PROTOCOL, "response"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = base._pairs(header[2:], {
        "op", "layer", "d", "r", "a", "l", "g", "o", "h", "i",
        "steps", "trace"})
    if fields["op"] != "run":
        raise ConsumptionError("protocol", "response op mismatch")
    wanted = (("layer", LAYER),
              ("d", model_shape[0]), ("r", model_shape[1]),
              ("a", model_shape[2]), ("l", model_shape[3]),
              ("g", model_shape[4]), ("o", model_shape[5]),
              ("h", model_shape[6]), ("i", model_shape[7]),
              ("steps", steps), ("trace", int(trace)))
    for name, value in wanted:
        if _decimal(fields[name], name) != value:
            raise ConsumptionError("protocol", f"response {name} mismatch")
    results = []
    for position in range(steps):
        parts = lines[position + 1].split(" ; ")
        words = parts[0].split(" ")
        if (len(words) != 3 or words[:2] != [binding.PROTOCOL, "step"]
                or _decimal(words[2], "position") != position):
            raise ConsumptionError("protocol", f"step {position}: malformed position")
        expected_meta = {
            "next", "completed", "rows", "sel_position", "sel_visible", "tail",
            *_WIDE_FIELDS, *names(position, trace),
        }
        meta = base._pairs(parts[1:], expected_meta)
        record = {"position": position}
        if _decimal(meta["tail"], "tail") != 1:
            raise ConsumptionError("protocol", f"step {position}.tail: must be 1")
        for name, value in (("next", position + 1),
                            ("completed", position % binding.RATIO),
                            ("rows", (position + 1) // binding.RATIO),
                            ("sel_position", position),
                            ("sel_visible", (position + 1) // binding.RATIO)):
            record[name] = _decimal(meta[name], name)
            if record[name] != value:
                raise ConsumptionError(
                    "protocol", f"step {position}.{name}: progression mismatch")
        counts = field_counts(model_shape, position)
        for name in names(position, trace):
            record[name] = _decode(
                meta[name], f"step {position}.{name}", counts[name], _WIDTH[name])
        results.append(record)
    return results


def compare_steps(parsed, expected, trace, model_shape=MODEL_SHAPE):
    """Bit-exact comparison with the existing NaN-class rule for final hidden."""
    if len(parsed) != len(expected):
        raise ConsumptionError("protocol", "comparison step count mismatch")
    total, reports = 0, {}
    for got, want in zip(parsed, expected):
        for name in ("position", "next", "completed", "rows",
                     "sel_position", "sel_visible"):
            if got[name] != want[name]:
                raise ConsumptionError(
                    "mismatch", f"step {want['position']}.{name}: differs")
        fields = {}
        for name in names(want["position"], trace):
            if name in ("hidden_bf16", "reuse_hidden_bf16"):
                compare = previous._compare_nan_class
            else:
                compare = base._compare_values
            fields[name] = compare(
                name, want[name], got[name], _WIDTH[name])
        total += sum(value["elements"] for value in fields.values())
        reports[str(want["position"])] = fields
    return total, reports


def step_report(record):
    report = {name: record[name] for name in (
        "position", "next", "completed", "rows", "sel_position", "sel_visible")}
    for name in names(record["position"], True):
        report[name] = previous._hex_values(record[name], _WIDTH[name])
    return report


def cost_estimate(model_shape=MODEL_SHAPE, steps=binding.DEFAULT_STEPS):
    """Static operation count for the new two-layer composition."""
    model_shape = binding.shape(model_shape)
    dim, rank, heads, head_dim, groups, o_rank, _, _ = model_shape
    q_rows = heads * head_dim
    reuse = {
        "wq_a": rank * dim,
        "wq_b": q_rows * rank,
        "wkv": head_dim * dim,
        "wo_a_grouped": q_rows * o_rank,
        "wo_b": dim * groups * o_rank,
    }
    return {
        "layer2_full": previous.cost_estimate(model_shape, steps),
        "layer3_reuse": {"per_step_macs": reuse,
                         "total_macs": sum(reuse.values()) * steps,
                         "steps": steps},
        "note": "static operation estimate only; not a timing or performance claim",
    }


def sequence_sha256(tokens):
    digest = hashlib.sha256()
    for token in tokens:
        for code in token:
            digest.update(int(code).to_bytes(2, "little"))
    return digest.hexdigest()
