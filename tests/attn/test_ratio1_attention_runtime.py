#!/usr/bin/env python3
"""P0061 single-sequence ratio-1 Full attention runtime acceptance.

This entry owns only the new runtime contract: the six-field committed state,
the one-step progress/terminal rules, the external precheck and snapshot union,
the two formal exits (``ratio1_attention_step`` / ``trace_ratio1_attention_step``)
and their publication/protection rules.  Numeric truth stays in
``ratio1_attention_runtime_numeric.NumericTests``; this file never re-runs an
accepted old suite, never edits an old oracle and never treats a repeated old
execution as evidence for an unchanged boundary.

Runtime-failure tests inject their material at the documented new module seams
(``_run_kv`` / ``_run_attention``).  They prove the transaction and protection
rules with legal external encodings; they do not claim that the real numeric
domain produces those values.

Entry points:
    python3 tests/attn/test_ratio1_attention_runtime.py
    python3 tests/attn/test_ratio1_attention_runtime.py --suite combination
    python3 tests/attn/test_ratio1_attention_runtime.py --suite contract
    python3 tests/attn/test_ratio1_attention_runtime.py --suite environment
    python3 tests/attn/test_ratio1_attention_runtime.py --case <name substring>
"""

import ast
import ctypes
import dataclasses
import decimal
import inspect
import platform
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_attention_runtime_fixture as fx  # noqa: E402
from ratio1_attention_runtime_numeric import NumericTests  # noqa: E402
from ref import ratio1_attention as attention_impl  # noqa: E402
from ref import ratio1_attention_runtime as impl  # noqa: E402

MARKER = "P0061_RATIO1_ATTENTION_RUNTIME_CASES"
MODEL_SHAPE = fx.MODEL_SHAPE
SHAPE = fx.SHAPE
WINDOW = attention_impl._WINDOW
CONTEXT = attention_impl._CONTEXT
INF16, INF32 = 0x7F80, 0x7F800000
NAN16, NAN32 = 0x7FC1, 0x7FC00001

STATE_FIELDS = ("next_position", "main_packed", "main_scales",
                "index_packed", "index_scales", "swa_bf16")
STATE_PAYLOAD_FIELDS = STATE_FIELDS[1:]
OUTPUT_FIELDS = ("state", "attention")
TRACE_FIELDS = ("output", "qr_bf16")
OLD_TRACE_FIELDS = ("latent_bf16", "rotated_q_bf16", "candidates_bf16",
                    "indices", "attention_bf16", "inverse_bf16",
                    "selected")

ROLE_PATHS = (
    "input",
    "state.main_packed",
    "state.main_scales",
    "state.index_packed",
    "state.index_scales",
    "state.swa_bf16",
    "params.kv.wkv_weight_bf16",
    "params.kv.norm_weight_bf16",
    "params.kv.wk_weight_bf16",
    "params.kv.k_norm_weight_bf16",
    "params.attention.q_norm_weight_bf16",
    "params.attention.kv_norm_weight_bf16",
    "params.attention.sink_bits",
    "params.attention.indexer.weights_proj_bf16",
    "params.attention.indexer.wq_b.w_codes",
    "params.attention.indexer.wq_b.scale_b",
    "params.attention.wq_a.w_codes",
    "params.attention.wq_a.scale_b",
    "params.attention.wq_b.w_codes",
    "params.attention.wq_b.scale_b",
    "params.attention.wkv.w_codes",
    "params.attention.wkv.scale_b",
    "params.attention.wo_b.w_codes",
    "params.attention.wo_b.scale_b",
    "params.attention.wo_a.weight_bf16",
)


class PrematureEvaluation(AssertionError):
    pass


class PartialResultPublished(AssertionError):
    pass


class PayloadReadBeforeMetadata(AssertionError):
    pass


class ExplodingPayload(Sequence):
    """Metadata is readable; any payload access fails loudly."""

    def __init__(self, length):
        self._length = length

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        raise PayloadReadBeforeMetadata("payload read before metadata")

    def __iter__(self):
        raise PayloadReadBeforeMetadata("payload iterated before metadata")


class OnePassPayload(Sequence):
    """Only one complete snapshot is allowed; a second read yields bool."""

    def __init__(self, values):
        self.values = tuple(values)
        self.reads = 0

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        value = self.values[index]
        self.reads += 1
        return value if self.reads <= len(self.values) else True


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def _assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


def _path_value(owner, path):
    value = owner
    for name in path:
        value = getattr(value, name)
    return value


def _with_path(owner, path, replacement):
    if not path:
        return replacement
    head, *rest = path
    return dataclasses.replace(
        owner, **{head: _with_path(getattr(owner, head), rest, replacement)})


def get_role(args, role):
    input_bf16, _, state, params = args
    if role == "input":
        return input_bf16
    root, *path = role.split(".")
    return _path_value(state if root == "state" else params, path)


def replace_role(args, role, values):
    input_bf16, position, state, params = args
    if role == "input":
        return (values, position, state, params)
    root, *path = role.split(".")
    if root == "state":
        state = _with_path(state, path, values)
    else:
        params = _with_path(params, path, values)
    return (input_bf16, position, state, params)


def as_lists(args):
    variant = args
    for role in ROLE_PATHS:
        variant = replace_role(variant, role, list(get_role(variant, role)))
    return variant


def payload_values(args):
    return {role: tuple(get_role(args, role)) for role in ROLE_PATHS}


_BASELINES = {}


def baseline(position=3):
    if position not in _BASELINES:
        args = (fx.input_token(position), position,
                fx.synthetic_state(position), fx.params())
        _BASELINES[position] = (args, fx.wanted(*args))
    return _BASELINES[position]


def run(args, *, observe=False, shape=None, max_precision=12288):
    options = {"observe": observe, "max_precision": max_precision}
    if shape is not None:
        options["shape"] = shape
    return fx.run(*args, **options)


def assert_both(test, args, wanted, *, shape=None):
    ordinary = run(args, observe=False, shape=shape)
    traced = run(args, observe=True, shape=shape)
    fx.assert_output(test, ordinary, wanted)
    fx.assert_trace(test, traced, wanted)
    test.assertEqual(traced.output, ordinary)


def assert_rejected_before_run_kv(test, args, error, **options):
    guard = PrematureEvaluation("numeric stage reached before rejection")
    for observe in (False, True):
        with test.subTest(observe=observe):
            with patch.object(impl, "_run_kv", side_effect=guard):
                with test.assertRaises(error):
                    fx.run(*args, observe=observe, **options)


class ContractTests(unittest.TestCase):
    def test_state_fields_lengths_and_empty_state_are_exact(self):
        self.assertTrue(dataclasses.is_dataclass(impl.Ratio1AttentionRuntimeState))
        self.assertEqual(_fields(impl.Ratio1AttentionRuntimeState), STATE_FIELDS)
        self.assertTrue(
            getattr(impl.Ratio1AttentionRuntimeState,
                    "__dataclass_params__").frozen)
        empty = fx.empty_state()
        self.assertIsInstance(empty, impl.Ratio1AttentionRuntimeState)
        self.assertEqual(_fields(empty), STATE_FIELDS)
        self.assertIs(type(empty.next_position), int)
        self.assertEqual(empty.next_position, 0)
        for name in STATE_PAYLOAD_FIELDS:
            self.assertIs(type(getattr(empty, name)), tuple, name)
            self.assertEqual(getattr(empty, name), (), name)
        head_dim, index_dim = SHAPE[3], SHAPE[7]
        for position in (0, 1, 3, 127, 128, 129):
            with self.subTest(position=position):
                state = fx.synthetic_state(position)
                rows = position
                local = min(position, WINDOW - 1)
                self.assertEqual(_fields(state), STATE_FIELDS)
                self.assertIs(type(state.next_position), int)
                self.assertEqual(state.next_position, position)
                self.assertIs(type(state.main_packed), tuple)
                self.assertIs(type(state.main_scales), tuple)
                self.assertIs(type(state.index_packed), tuple)
                self.assertIs(type(state.index_scales), tuple)
                self.assertIs(type(state.swa_bf16), tuple)
                self.assertEqual(len(state.main_packed), rows * head_dim // 2)
                self.assertEqual(len(state.main_scales), rows * head_dim // 16)
                self.assertEqual(len(state.index_packed), rows * index_dim // 2)
                self.assertEqual(len(state.index_scales), rows * index_dim // 32)
                self.assertEqual(len(state.swa_bf16), local * head_dim)
        _assert_frozen(self, fx.synthetic_state(1))
        _assert_frozen(self, fx.params())

    def test_types_nonbool_and_progress_precede_run_kv(self):
        args, _ = baseline(3)
        state, params = args[2], args[3]
        input_bf16 = args[0]
        two_d = memoryview(bytearray(2 * SHAPE[0])).cast(
            "H", shape=(SHAPE[0], 1))
        cases = (
            ("input-object", (object(), 3, state, params), TypeError, {}),
            ("input-2d", (two_d, 3, state, params), TypeError, {}),
            ("input-length", (input_bf16[:-1], 3, state, params),
             ValueError, {}),
            ("input-bool", (input_bf16[:-1] + (True,), 3, state, params),
             TypeError, {}),
            ("input-nonfinite", (input_bf16[:-1] + (INF16,), 3, state,
                                 params), ValueError, {}),
            ("position-bool", (input_bf16, True, state, params), TypeError, {}),
            ("position-float", (input_bf16, 3.0, state, params), TypeError, {}),
            ("position-negative", (input_bf16, -1, state, params),
             ValueError, {}),
            ("position-context", (input_bf16, CONTEXT, state, params),
             ValueError, {}),
            ("position-mismatch", (input_bf16, 2, state, params),
             ValueError, {}),
            ("state-type", (input_bf16, 3, object(), params), TypeError, {}),
            ("params-type", (input_bf16, 3, state, object()), TypeError, {}),
            ("params-kv", (input_bf16, 3, state,
                           dataclasses.replace(params, kv=object())),
             TypeError, {}),
            ("params-attention", (input_bf16, 3, state,
                                  dataclasses.replace(params, attention=object())),
             TypeError, {}),
            ("next-bool", (input_bf16, 3,
                           dataclasses.replace(state, next_position=True),
                           params), TypeError, {}),
            ("next-negative", (input_bf16, 3,
                               dataclasses.replace(state, next_position=-1),
                               params), ValueError, {}),
            ("next-over", (input_bf16, 3,
                           dataclasses.replace(state, next_position=CONTEXT + 1),
                           params), ValueError, {}),
            ("max-precision-bool", (input_bf16, 3, state, params),
             TypeError, {"max_precision": True}),
            ("max-precision-zero", (input_bf16, 3, state, params),
             ValueError, {"max_precision": 0}),
            ("max-precision-high", (input_bf16, 3, state, params),
             ValueError, {"max_precision": 12289}),
            ("shape-length", (input_bf16, 3, state, params), ValueError,
             {"shape": SHAPE[:-1]}),
            ("shape-bool", (input_bf16, 3, state, params), TypeError,
             {"shape": (True,) + SHAPE[1:]}),
            ("shape-zero-heads", (input_bf16, 3, state, params), ValueError,
             {"shape": (SHAPE[0], SHAPE[1], 0) + SHAPE[3:]}),
            ("shape-head-dim", (input_bf16, 3, state, params), ValueError,
             {"shape": (SHAPE[0], SHAPE[1], SHAPE[2], 32) + SHAPE[4:]}),
            ("shape-index-dim", (input_bf16, 3, state, params), ValueError,
             {"shape": SHAPE[:-1] + (32,)}),
        )
        for label, variant, error, options in cases:
            with self.subTest(case=label):
                assert_rejected_before_run_kv(self, variant, error, **options)
        for observe in (None, 1, "yes"):
            with self.subTest(observe=observe):
                with self.assertRaises(TypeError):
                    fx.run(*args, observe=observe)

    def test_terminal_progress_is_a_result_but_not_another_call(self):
        args, _ = baseline(3)
        endpoint = dataclasses.replace(fx.empty_state(), next_position=CONTEXT)
        self.assertEqual(endpoint.next_position, CONTEXT)
        self.assertEqual(_fields(endpoint), STATE_FIELDS)
        for name in STATE_PAYLOAD_FIELDS:
            self.assertEqual(getattr(endpoint, name), ())
        assert_rejected_before_run_kv(
            self, (fx.input_token(CONTEXT), CONTEXT, endpoint, args[3]),
            ValueError)
        assert_rejected_before_run_kv(
            self, (args[0], CONTEXT - 1, endpoint, args[3]), ValueError)

    def test_old_prefix_and_late_weights_reject_before_run_kv(self):
        args, _ = baseline(3)
        state, params = args[2], args[3]
        variants = []

        def add(role, values, error=ValueError):
            variants.append((role, replace_role(args, role, values), error))

        add("input", args[0][:-1] + (INF16,))
        add("state.main_packed", state.main_packed[:-1])
        add("state.main_scales", (0x7F,) + state.main_scales[1:])
        add("state.index_packed", state.index_packed[:-1])
        add("state.index_scales", (0xFF,) + state.index_scales[1:])
        add("state.swa_bf16", state.swa_bf16[:-1])
        add("state.swa_bf16", (INF16,) + state.swa_bf16[1:])
        add("params.kv.wkv_weight_bf16",
            (INF16,) + params.kv.wkv_weight_bf16[1:])
        add("params.kv.wkv_weight_bf16", params.kv.wkv_weight_bf16[:-1])
        add("params.kv.norm_weight_bf16",
            (INF16,) + params.kv.norm_weight_bf16[1:])
        add("params.kv.wk_weight_bf16",
            (INF16,) + params.kv.wk_weight_bf16[1:])
        add("params.kv.k_norm_weight_bf16",
            (INF16,) + params.kv.k_norm_weight_bf16[1:])
        add("params.attention.q_norm_weight_bf16",
            (INF16,) + params.attention.q_norm_weight_bf16[1:])
        add("params.attention.kv_norm_weight_bf16",
            (INF16,) + params.attention.kv_norm_weight_bf16[1:])
        add("params.attention.sink_bits",
            (NAN32,) + params.attention.sink_bits[1:])
        add("params.attention.indexer.weights_proj_bf16",
            (INF16,) + params.attention.indexer.weights_proj_bf16[1:])
        add("params.attention.indexer.wq_b.w_codes",
            (0x7F,) + params.attention.indexer.wq_b.w_codes[1:])
        add("params.attention.wq_a.w_codes",
            (0x7F,) + params.attention.wq_a.w_codes[1:])
        add("params.attention.wq_b.w_codes",
            (0x7F,) + params.attention.wq_b.w_codes[1:])
        add("params.attention.wkv.w_codes",
            (0x7F,) + params.attention.wkv.w_codes[1:])
        add("params.attention.wo_b.w_codes",
            (0x7F,) + params.attention.wo_b.w_codes[1:])
        add("params.attention.wo_a.weight_bf16",
            (INF16,) + params.attention.wo_a.weight_bf16[1:])
        add("input", args[0][:-1] + (True,), TypeError)
        for label, variant, error in variants:
            with self.subTest(role=label, error=error.__name__):
                assert_rejected_before_run_kv(self, variant, error)

    def test_metadata_union_precedes_any_payload_read(self):
        args, _ = baseline(3)
        for role in ROLE_PATHS:
            values = get_role(args, role)
            variant = replace_role(args, role, ExplodingPayload(len(values)))
            other = ("state.index_scales" if role == "state.main_packed"
                     else "state.main_packed")
            other_values = get_role(variant, other)
            variant = replace_role(variant, other, other_values[:-1])
            with self.subTest(role=role):
                with self.assertRaises((ValueError, TypeError)):
                    fx.run(*variant)
        bomb_input = replace_role(
            args, "input", ExplodingPayload(len(args[0])))
        with self.assertRaises(ValueError):
            fx.run(bomb_input[0], -1, bomb_input[2], bomb_input[3])

    def test_each_payload_is_snapshotted_once(self):
        args, wanted = baseline(3)
        for observe in (False, True):
            with self.subTest(observe=observe):
                sources = {role: OnePassPayload(get_role(args, role))
                           for role in ROLE_PATHS}
                variant = args
                for role, source in sources.items():
                    variant = replace_role(variant, role, source)
                actual = run(variant, observe=observe)
                (fx.assert_trace if observe else fx.assert_output)(
                    self, actual, wanted)
                for role, source in sources.items():
                    self.assertEqual(source.reads, len(source), role)

    def test_complete_snapshots_survive_runtime_source_mutation(self):
        args, wanted = baseline(3)
        for observe in (False, True):
            with self.subTest(observe=observe):
                sources = {role: list(get_role(args, role))
                           for role in ROLE_PATHS}
                variant = args
                for role, source in sources.items():
                    variant = replace_role(variant, role, source)
                real = impl._run_kv
                fired = [False]

                def mutate_then_run(*values, **options):
                    if not fired[0]:
                        fired[0] = True
                        for source in sources.values():
                            source[:] = [0] * len(source)
                    return real(*values, **options)

                with patch.object(impl, "_run_kv",
                                  side_effect=mutate_then_run):
                    actual = run(variant, observe=observe)
                self.assertTrue(fired[0])
                (fx.assert_trace if observe else fx.assert_output)(
                    self, actual, wanted)

    def test_materials_unchanged_on_success_rejection_and_runtime(self):
        base, _ = baseline(3)

        def fail_once(*values, **options):
            raise ValueError("P0061 injected attention failure")

        for kind in ("success", "rejection", "runtime"):
            with self.subTest(kind=kind):
                variant = as_lists(base)
                if kind == "rejection":
                    scales = get_role(variant, "state.main_scales")
                    variant = replace_role(
                        variant, "state.main_scales",
                        [0x7F] + scales[1:])
                before = payload_values(variant)
                if kind == "success":
                    run(variant)
                elif kind == "rejection":
                    with self.assertRaises(ValueError):
                        run(variant)
                else:
                    with patch.object(impl, "_run_attention",
                                      side_effect=fail_once):
                        with self.assertRaises(ValueError):
                            run(variant)
                self.assertEqual(payload_values(variant), before)

    def test_output_and_trace_contain_only_the_new_contract(self):
        args, wanted = baseline(3)
        ordinary = run(args)
        traced = run(args, observe=True)
        fx.assert_output(self, ordinary, wanted)
        fx.assert_trace(self, traced, wanted)
        self.assertEqual(_fields(impl.Ratio1AttentionRuntimeOutput),
                         OUTPUT_FIELDS)
        self.assertEqual(_fields(impl.Ratio1AttentionRuntimeTrace),
                         TRACE_FIELDS)
        self.assertEqual(_fields(ordinary), OUTPUT_FIELDS)
        self.assertEqual(_fields(traced), TRACE_FIELDS)
        self.assertIsInstance(ordinary.state,
                              impl.Ratio1AttentionRuntimeState)
        self.assertIsInstance(ordinary.attention,
                              attention_impl.Ratio1AttentionOutput)
        self.assertEqual(traced.output, ordinary)
        self.assertIs(type(traced.qr_bf16), tuple)
        self.assertEqual(len(traced.qr_bf16), SHAPE[1])
        head_dim, index_dim = SHAPE[3], SHAPE[7]
        committed = ordinary.state
        self.assertEqual(committed.next_position, 4)
        self.assertEqual(len(committed.main_packed), 4 * head_dim // 2)
        self.assertEqual(len(committed.main_scales), 4 * head_dim // 16)
        self.assertEqual(len(committed.index_packed), 4 * index_dim // 2)
        self.assertEqual(len(committed.index_scales), 4 * index_dim // 32)
        self.assertEqual(len(committed.swa_bf16),
                         min(4, WINDOW - 1) * head_dim)
        self.assertEqual(traced.output.state, committed)
        pool = ordinary.attention.selection.pool
        self.assertEqual(pool.position, 3)
        self.assertEqual(pool.visible_rows, 4)
        for value in (ordinary, traced):
            _assert_frozen(self, value)
        _assert_frozen(self, ordinary.state)
        for name in STATE_FIELDS:
            self.assertNotIn("pending", name)
            self.assertNotIn(name, OLD_TRACE_FIELDS)
        for name in TRACE_FIELDS:
            self.assertNotIn(name, OLD_TRACE_FIELDS)
        for name in OLD_TRACE_FIELDS:
            self.assertFalse(hasattr(traced, name), name)

    def test_public_entries_route_to_the_model_shape_with_controlled_mocks(self):
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual(
            inspect.signature(impl._evaluate).parameters["shape"].default,
            MODEL_SHAPE)
        sentinel = object()
        arguments = tuple(object() for _ in range(4))
        for entry, observe in (
                (impl.ratio1_attention_step, False),
                (impl.trace_ratio1_attention_step, True)):
            with patch.object(impl, "_evaluate",
                              return_value=sentinel) as core:
                self.assertIs(entry(*arguments), sentinel)
                core.assert_called_once()
                self.assertEqual(core.call_args.args, arguments)
                options = core.call_args.kwargs
                self.assertEqual(options.get("shape"), MODEL_SHAPE)
                self.assertIs(options.get("observe"), observe)
                self.assertNotIn("trace", options)

    def test_reference_source_delegates_without_old_trace_or_numeric_copy(self):
        tree = ast.parse(Path(impl.__file__).read_text(encoding="utf-8"))
        imports, calls, definitions = [], [], []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
            elif isinstance(node, ast.Call):
                target = node.func
                name = (target.id if isinstance(target, ast.Name)
                        else target.attr
                        if isinstance(target, ast.Attribute) else "")
                if name:
                    calls.append(name)
                for keyword in node.keywords:
                    self.assertNotEqual(keyword.arg, "trace")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                   ast.ClassDef)):
                definitions.append(node.name)
        for module in imports:
            for forbidden in ("torch", "tilelang", "triton", "cupy", "numpy"):
                self.assertFalse(
                    module == forbidden or module.startswith(forbidden + "."),
                    module)
            self.assertNotIn("expected", module)
            self.assertNotIn("test_", module)
        for name in ("trace_ratio1_attention", "_ratio1_attention",
                     "trace_ratio1_kv", "trace_compressed_attention"):
            self.assertNotIn(name, calls)
        self.assertFalse(any(name.startswith("trace_") for name in calls))
        for name in ("dequantize_main_kv", "dequantize_swa", "fp8_linear",
                     "act_quant", "rms_norm", "bf16_grouped_linear"):
            self.assertNotIn(name, calls)
        for name in definitions:
            self.assertFalse(name.startswith(
                ("_decode", "_dequantize", "_quantize", "_dot", "_matmul",
                 "_bf16", "_fp8")), name)


def _nonfinite_index_rows(new_rows):
    """Replace one legal index row with legal 8-bit material that rebuilds Inf."""
    return dataclasses.replace(
        new_rows,
        index_packed=(0x07,) * len(new_rows.index_packed),
        index_scales=(0xFE,) * len(new_rows.index_scales),
    )


class RuntimeTests(unittest.TestCase):
    def test_injected_legal_index_row_that_rebuilds_nonfinite_fails(self):
        """Seam injection with legal codes; not evidence about the real domain."""
        args, _ = baseline(3)
        before = tuple(getattr(args[2], name) for name in STATE_FIELDS)
        real = impl._run_kv

        def inject(*values, **options):
            return _nonfinite_index_rows(real(*values, **options))

        for observe in (False, True):
            with self.subTest(observe=observe):
                with patch.object(impl, "_run_kv", side_effect=inject), \
                        patch.object(
                            impl, "_run_attention",
                            side_effect=PrematureEvaluation("attention ran")), \
                        patch.object(
                            impl, "Ratio1AttentionRuntimeOutput",
                            side_effect=PartialResultPublished("output")), \
                        patch.object(
                            impl, "Ratio1AttentionRuntimeTrace",
                            side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ValueError):
                        run(args, observe=observe)
                self.assertEqual(
                    tuple(getattr(args[2], name) for name in STATE_FIELDS),
                    before)

    def test_late_attention_failure_publishes_nothing_and_retry_matches(self):
        base, wanted = baseline(3)
        args = as_lists(base)
        before = payload_values(args)
        real = impl._run_attention
        fired = [False]

        def fail_once(*values, **options):
            if not fired[0]:
                fired[0] = True
                raise ValueError("P0061 late attention failure")
            return real(*values, **options)

        for observe in (False, True):
            with self.subTest(observe=observe):
                fired[0] = False
                with patch.object(impl, "_run_attention",
                                  side_effect=fail_once), \
                        patch.object(
                            impl, "Ratio1AttentionRuntimeOutput",
                            side_effect=PartialResultPublished("output")), \
                        patch.object(
                            impl, "Ratio1AttentionRuntimeTrace",
                            side_effect=PartialResultPublished("trace")):
                    with self.assertRaisesRegex(
                            ValueError, "late attention failure"):
                        run(args, observe=observe)
                self.assertTrue(fired[0])
                self.assertEqual(payload_values(args), before)
        assert_both(self, args, wanted)
        self.assertEqual(payload_values(args), before)

    def test_certification_exhaustion_propagates_without_publication(self):
        args, _ = baseline(3)
        before = payload_values(args)
        for observe in (False, True):
            with self.subTest(observe=observe):
                with patch.object(
                        impl, "_run_attention",
                        side_effect=ArithmeticError("P0061 exhausted")), \
                        patch.object(
                            impl, "Ratio1AttentionRuntimeOutput",
                            side_effect=PartialResultPublished("output")), \
                        patch.object(
                            impl, "Ratio1AttentionRuntimeTrace",
                            side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ArithmeticError):
                        run(args, observe=observe)
                self.assertEqual(payload_values(args), before)


class EnvironmentTests(unittest.TestCase):
    class Fenv(ctypes.Structure):
        _fields_ = [("control", ctypes.c_ushort),
                    ("reserved1", ctypes.c_ushort),
                    ("status", ctypes.c_ushort),
                    ("reserved2", ctypes.c_ushort),
                    ("tags", ctypes.c_ushort),
                    ("reserved3", ctypes.c_ushort),
                    ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                    ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                    ("selector", ctypes.c_ushort),
                    ("reserved5", ctypes.c_ushort),
                    ("mxcsr", ctypes.c_uint)]

    @staticmethod
    def decimal_state(context):
        return (context.prec, context.Emin, context.Emax, context.rounding,
                context.capitals, context.clamp, dict(context.traps),
                dict(context.flags))

    def fenv_library(self):
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int
        return library

    def test_no_accelerator_initialization_and_env_a(self):
        for name in ("torch", "tilelang", "triton", "cupy", "numpy"):
            self.assertNotIn(name, sys.modules)
        self.assertEqual((sys.platform, platform.machine(),
                          platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset),
                         (32, 28))

    def test_control_and_decimal_survive_all_outcomes(self):
        """Component intersection only; the complete MXCSR need not stay fixed."""
        library = self.fenv_library()
        args, wanted = baseline(3)
        rejected = replace_role(
            args, "state.main_scales",
            (0x7F,) + args[2].main_scales[1:])
        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        sticky = 0x3F
        try:
            with decimal.localcontext() as context:
                context.prec, context.Emin, context.Emax = 3, -3, 3
                context.rounding = decimal.ROUND_FLOOR
                for signal in context.traps:
                    context.traps[signal] = True
                context.clear_flags()
                context.flags[decimal.Inexact] = True
                for controls in (0x0000, 0x8040):
                    setting = self.Fenv.from_buffer_copy(bytes(saved))
                    setting.mxcsr = 0x1F80 | controls | sticky
                    setting.control = ((setting.control & ~0xC00) |
                                       ((controls >> 3) & 0xC00) | 0x3F)
                    setting.status = (setting.status & ~0x3F) | sticky
                    if library.fesetenv(ctypes.byref(setting)):
                        failures.append((controls, "set failed"))
                        continue
                    before = self.Fenv()
                    library.fegetenv(ctypes.byref(before))
                    decimal_before = self.decimal_state(context)
                    try:
                        ordinary = run(args)
                        traced = run(args, observe=True)
                        with self.assertRaises(ValueError):
                            run(rejected)
                        with patch.object(
                                impl, "_run_attention",
                                side_effect=ValueError("injected")):
                            with self.assertRaises(ValueError):
                                run(args)
                        with patch.object(
                                impl, "_run_attention",
                                side_effect=ArithmeticError("exhausted")):
                            with self.assertRaises(ArithmeticError):
                                run(args)
                    except Exception as error:  # noqa: BLE001
                        failures.append((controls, type(error).__name__))
                        continue
                    after = self.Fenv()
                    library.fegetenv(ctypes.byref(after))
                    if (after.mxcsr & ~0x3F, after.control) != \
                            (before.mxcsr & ~0x3F, before.control):
                        failures.append((controls, "control changed"))
                    if after.mxcsr & sticky != sticky or \
                            after.status & sticky != sticky:
                        failures.append((controls, "sticky cleared"))
                    if self.decimal_state(context) != decimal_before:
                        failures.append((controls, "Decimal changed"))
                    try:
                        fx.assert_output(self, ordinary, wanted)
                        fx.assert_trace(self, traced, wanted)
                    except AssertionError as assertion:
                        failures.append((controls, str(assertion)))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        self.assertEqual(failures, [], repr(failures))

    def test_daz_and_ftz_do_not_change_the_result(self):
        library = self.fenv_library()
        args, wanted = baseline(3)
        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        try:
            for mode in (0x0000, 0x0040, 0x8000, 0x8040):
                setting = self.Fenv.from_buffer_copy(bytes(saved))
                setting.mxcsr = 0x1F80 | mode
                setting.control = (setting.control & ~0xC00) | 0x3F
                self.assertEqual(library.fesetenv(ctypes.byref(setting)), 0)
                traced = run(args, observe=True)
                with self.subTest(daz=bool(mode & 0x0040),
                                  ftz=bool(mode & 0x8000)):
                    fx.assert_trace(self, traced, wanted)
        finally:
            self.assertEqual(library.fesetenv(ctypes.byref(saved)), 0)


SUITES = {
    "all": (NumericTests, ContractTests, RuntimeTests, EnvironmentTests),
    "combination": (NumericTests,),
    "contract": (ContractTests, RuntimeTests),
    "environment": (EnvironmentTests,),
}


if __name__ == "__main__":
    sys.exit(fx.make_main(
        MARKER, SUITES,
        "P0061 ratio-1 attention runtime acceptance")())
