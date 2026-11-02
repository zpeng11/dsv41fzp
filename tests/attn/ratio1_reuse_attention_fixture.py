#!/usr/bin/env python3
"""P0060 deterministic small-shape material for ratio-1 Reuse attention.

The fixture only builds encoded material: it reuses the audited ratio-1
attention fixture for projection/grouped weights and row payload construction,
then repackages the eight Reuse fields and the three history fields under the
new frozen types.  No selection, projection, write-back or attention is
computed here.

Shapes stay inside the private same-core intersection: D=R=32, A=G=1 or 2,
L=64 (the certified rotary width) and O=32.  The public full-model entry is
only routed by the test, never evaluated with dense weights.  Cached baselines
are used only for unchanged deterministic fixture material; poisoned or
otherwise edited payloads call the expectation directly.
"""

import dataclasses
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_attention_fixture as ratio1_fixture  # noqa: E402
import ratio1_reuse_attention_expected as expected  # noqa: E402
from ref import ratio1_reuse_attention as impl  # noqa: E402

MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024)
SHAPE = (32, 32, 2, 64, 2, 32)
SHAPE_SINGLE = (32, 32, 1, 64, 1, 32)
PUBLIC_DIM, PUBLIC_Q_RANK = 5120, 1280
PUBLIC_HEAD, PUBLIC_HEAD_DIM = 64, 512
PUBLIC_GROUPS, PUBLIC_O_RANK = 8, 1024

WINDOW = expected.WINDOW
TOPK = expected.TOPK
CONTEXT = expected.CONTEXT
ROPE_DIM = expected.ROPE_DIM

PARAMS_TYPE = impl.Ratio1ReuseAttentionParams
HISTORY_TYPE = impl.Ratio1ReuseAttentionHistory
OUTPUT_TYPE = impl.Ratio1ReuseAttentionOutput
TRACE_TYPE = impl.Ratio1ReuseAttentionTrace
SELECTION_TYPE = impl.Ratio1ReuseSelection

INF16, NAN16 = 0x7F80, 0x7FC1
INF32, NAN32 = 0x7F800000, 0x7FC00001


def _upstream_shape(shape=SHAPE):
    return tuple(shape) + (shape[2], 64)


def params(shape=SHAPE):
    """Return the eight Reuse fields from the audited ratio-1 weights."""
    base = ratio1_fixture.params(_upstream_shape(shape))
    return PARAMS_TYPE(
        wq_a=base.wq_a,
        q_norm_weight_bf16=base.q_norm_weight_bf16,
        wq_b=base.wq_b,
        wkv=base.wkv,
        kv_norm_weight_bf16=base.kv_norm_weight_bf16,
        wo_a=base.wo_a,
        wo_b=base.wo_b,
        sink_bits=base.sink_bits,
    )


def mutation_params(shape=SHAPE):
    """Balanced material: zero main Q and a strong asymmetric output map."""
    base = ratio1_fixture.mutation_params(_upstream_shape(shape))
    return PARAMS_TYPE(
        wq_a=base.wq_a,
        q_norm_weight_bf16=base.q_norm_weight_bf16,
        wq_b=base.wq_b,
        wkv=base.wkv,
        kv_norm_weight_bf16=base.kv_norm_weight_bf16,
        wo_a=base.wo_a,
        wo_b=base.wo_b,
        sink_bits=base.sink_bits,
    )


def input_token(position, shape=SHAPE, variant=0):
    return ratio1_fixture.sequence(
        shape[0], ratio1_fixture.INPUT_ANCHORS, position + variant * 3)


def local_rows(count, head_dim, variant=0):
    return ratio1_fixture.local_history(count, head_dim, variant)


def history(position, *, shape=SHAPE, zero=False, offset=0):
    """Encode exactly N=p+1 ratio-1 main rows and the local SWA window."""
    base = ratio1_fixture.history(
        position, shape=_upstream_shape(shape), zero=zero, offset=offset)
    return HISTORY_TYPE(base.swa_bf16, base.main_packed, base.main_scales)


def _spread(rows, count):
    if rows <= count:
        return tuple(range(rows))
    return tuple((index * (rows - 1)) // (count - 1) for index in range(count))


def selection(position, *, shape=SHAPE, variant=0, selected=None):
    """Build a structurally valid formal selection; variant changes the set."""
    del shape
    rows = position + 1
    if selected is not None:
        chosen = tuple(selected)
    elif rows <= TOPK:
        chosen = tuple(range(rows))
    elif variant == 1:
        chosen = tuple(range(rows - TOPK, rows))
    elif variant == 2:
        chosen = _spread(rows, TOPK)
    else:
        chosen = tuple(range(TOPK))
    return SELECTION_TYPE(position, rows, chosen)


def selection_from_slots(position, slots, *, visible_rows=None):
    return SELECTION_TYPE(
        position,
        position + 1 if visible_rows is None else visible_rows,
        tuple(slots),
    )


def poison_rows(history_value, rows, *, shape=SHAPE, packed=-1, scale=0xFF):
    """Replace the named rows with illegal payload; unselected rows stay unread."""
    head_dim = shape[3]
    packed_stride, scale_stride = head_dim // 2, head_dim // 16
    main_packed = list(history_value.main_packed)
    main_scales = list(history_value.main_scales)
    for row in rows:
        main_packed[row * packed_stride:(row + 1) * packed_stride] = (
            [packed] * packed_stride)
        main_scales[row * scale_stride:(row + 1) * scale_stride] = (
            [scale] * scale_stride)
    return HISTORY_TYPE(
        history_value.swa_bf16, tuple(main_packed), tuple(main_scales))


def fixture(position, *, shape=SHAPE, variant=0, zero=False, mutation=False,
            selection_variant=0, selection_value=None, offset=0):
    """Return ``(x, position, history, selection, params)`` for one run."""
    x = input_token(position, shape, variant)
    history_value = history(position, shape=shape, zero=zero, offset=offset)
    selection_value = (
        selection(position, shape=shape, variant=selection_variant)
        if selection_value is None else selection_value)
    config = mutation_params(shape) if mutation else params(shape)
    return x, position, history_value, selection_value, config


_BASELINES = {}


def baseline(position, *, shape=SHAPE, variant=0, zero=False, mutation=False,
             selection_variant=0, selection_value=None, offset=0):
    """Return fixture material and its cached expectation when unchanged."""
    args = fixture(
        position, shape=shape, variant=variant, zero=zero, mutation=mutation,
        selection_variant=selection_variant, selection_value=selection_value,
        offset=offset)
    key = (position, shape, variant, zero, mutation, offset,
           tuple(args[3].selected))
    if key not in _BASELINES:
        _BASELINES[key] = (
            args, expected.expected_ratio1_reuse_attention(
                *args, shape=shape))
    return _BASELINES[key]


def run(input_bf16, position, history_value, selection_value, params_value, *,
        shape=SHAPE, observe=False, max_precision=12288):
    return impl._evaluate(
        input_bf16, position, history_value, selection_value, params_value,
        shape=shape, observe=observe, max_precision=max_precision,
    )


def wanted(input_bf16, position, history_value, selection_value, params_value,
           *, shape=SHAPE, max_precision=12288, fault=None, **options):
    return expected.expected_ratio1_reuse_attention(
        input_bf16, position, history_value, selection_value, params_value,
        shape=shape, max_precision=max_precision, fault=fault, **options,
    )


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def _assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


_EXPECTED_NAN = -1


def is_bf16_nan(bits):
    """Classify one BF16 encoding as NaN without promising payload or sign."""
    return (isinstance(bits, int) and not isinstance(bits, bool) and
            0 <= bits <= 0xFFFF and
            (bits & 0x7F80) == 0x7F80 and (bits & 0x007F) != 0)


def assert_hidden_equal(test, actual, wanted, label="hidden_bf16"):
    """Compare hidden bitwise except for the accepted NaN classification."""
    test.assertIs(type(actual), tuple, label)
    test.assertEqual(len(actual), len(wanted), label)
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if want == _EXPECTED_NAN or is_bf16_nan(want):
            test.assertTrue(
                is_bf16_nan(got),
                f"{label}[{index}] expected NaN, got {got:#x}")
        else:
            test.assertEqual(got, want, f"{label}[{index}]")


def assert_output(test, actual, wanted_result):
    test.assertIsInstance(actual, OUTPUT_TYPE)
    test.assertEqual(_fields(actual), expected.OUTPUT_FIELDS)
    _assert_frozen(test, actual)
    wanted_output = wanted_result["output"]
    test.assertIs(type(actual.hidden_bf16), tuple)
    test.assertIs(type(actual.current_kv_bf16), tuple)
    assert_hidden_equal(test, actual.hidden_bf16, wanted_output["hidden_bf16"])
    test.assertEqual(actual.current_kv_bf16, wanted_output["current_kv_bf16"])


def assert_trace(test, actual, wanted_result):
    test.assertIsInstance(actual, TRACE_TYPE)
    test.assertEqual(_fields(actual), expected.TRACE_FIELDS)
    _assert_frozen(test, actual)
    assert_output(test, actual.output, wanted_result)
    for name in expected.TRACE_FIELDS[1:]:
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(value, wanted_result[name], name)


def assert_both(test, *args, wanted_result=None, shape=SHAPE,
                max_precision=12288):
    result = (expected.expected_ratio1_reuse_attention(*args, shape=shape)
              if wanted_result is None else wanted_result)
    ordinary = run(*args, shape=shape, observe=False,
                   max_precision=max_precision)
    traced = run(*args, shape=shape, observe=True,
                 max_precision=max_precision)
    assert_output(test, ordinary, result)
    assert_trace(test, traced, result)
    test.assertEqual(traced.output, ordinary)
    return result


def frozen_fields(value):
    return _fields(value)


def payload_roles(args):
    """Return every externally supplied payload with a stable role."""
    _, _, history_value, selection_value, config = args
    return (
        ("input", args[0]),
        ("swa", history_value.swa_bf16),
        ("main_packed", history_value.main_packed),
        ("main_scales", history_value.main_scales),
        ("q_norm", config.q_norm_weight_bf16),
        ("kv_norm", config.kv_norm_weight_bf16),
        ("sink", config.sink_bits),
        ("wq_a_codes", config.wq_a.w_codes),
        ("wq_a_scales", config.wq_a.scale_b),
        ("wq_b_codes", config.wq_b.w_codes),
        ("wq_b_scales", config.wq_b.scale_b),
        ("wkv_codes", config.wkv.w_codes),
        ("wkv_scales", config.wkv.scale_b),
        ("wo_b_codes", config.wo_b.w_codes),
        ("wo_b_scales", config.wo_b.scale_b),
        ("wo_a", config.wo_a.weight_bf16),
        ("selection", selection_value.selected),
    )


def replace_role(args, role, values):
    """Return a variant with one externally supplied payload replaced."""
    x, position, history_value, selection_value, config = args
    if role == "input":
        x = values
    elif role == "swa":
        history_value = dataclasses.replace(history_value, swa_bf16=values)
    elif role == "main_packed":
        history_value = dataclasses.replace(
            history_value, main_packed=values)
    elif role == "main_scales":
        history_value = dataclasses.replace(
            history_value, main_scales=values)
    elif role == "q_norm":
        config = dataclasses.replace(config, q_norm_weight_bf16=values)
    elif role == "kv_norm":
        config = dataclasses.replace(config, kv_norm_weight_bf16=values)
    elif role == "sink":
        config = dataclasses.replace(config, sink_bits=values)
    elif role == "selection":
        selection_value = dataclasses.replace(
            selection_value, selected=values)
    elif role.endswith("_codes") or role.endswith("_scales"):
        owner, kind = role.rsplit("_", 1)
        attribute = "w_codes" if kind == "codes" else "scale_b"
        config = dataclasses.replace(
            config, **{owner: dataclasses.replace(
                getattr(config, owner), **{attribute: values})})
    elif role == "wo_a":
        config = dataclasses.replace(
            config, wo_a=dataclasses.replace(
                config.wo_a, weight_bf16=values))
    else:
        raise AssertionError(f"unknown payload role {role!r}")
    return x, position, history_value, selection_value, config


__all__ = (
    "CONTEXT", "HISTORY_TYPE", "INF16", "INF32", "MODEL_SHAPE", "NAN16",
    "NAN32", "OUTPUT_TYPE", "PARAMS_TYPE", "PUBLIC_DIM", "PUBLIC_GROUPS",
    "PUBLIC_HEAD", "PUBLIC_HEAD_DIM", "PUBLIC_O_RANK", "PUBLIC_Q_RANK",
    "ROPE_DIM", "SELECTION_TYPE", "SHAPE", "SHAPE_SINGLE", "TOPK",
    "TRACE_TYPE", "WINDOW", "assert_both", "assert_hidden_equal",
    "assert_output", "assert_trace", "baseline", "fixture", "frozen_fields",
    "history", "input_token", "is_bf16_nan", "local_rows", "mutation_params",
    "params", "payload_roles", "poison_rows", "replace_role", "run",
    "selection", "selection_from_slots", "wanted",
)
