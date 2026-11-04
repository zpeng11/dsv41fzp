#!/usr/bin/env python3
"""P0062 fixtures, independent expectations and assertions for the Reindex step.

The fixture only encodes material.  The expectation rebuilds one runtime step
from the accepted test-side Reindex closure and then applies the runtime's own
progress/window rule; it never imports or calls the reference runtime.  Only
the passive public runtime descriptors and the audited parameter/pool types are
taken from the implementation side, so a wrong result is still compared with a
complete independent result rather than with a repeated implementation call.
"""

import dataclasses
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import compressed_attention_expected as shared_expected  # noqa: E402
import ratio1_attention_fixture as attention_fixture  # noqa: E402
import reindex_attention_expected as attention_expected  # noqa: E402
import reindex_attention_fixture as old_fixture  # noqa: E402
import reindex_indexer_fixture as pool_fixture  # noqa: E402
from ref import _reuse_compressed_attention_core as shared_core  # noqa: E402
from ref import reindex_attention as old_impl  # noqa: E402
from ref import reindex_attention_runtime as impl  # noqa: E402
from ref.full_indexer import FullIndexerHistory  # noqa: E402

MODEL_SHAPE = attention_fixture.MODEL_SHAPE
SHAPE = attention_fixture.SHAPE
WINDOW = attention_expected.WINDOW
TOPK = attention_expected.TOPK
BLOCK_SIZE = attention_expected.BLOCK_SIZE
CONTEXT = attention_expected.CONTEXT

STATE_FIELDS = ("next_position", "swa_bf16")
SHARED_FIELDS = ("main_packed", "main_scales", "index")
OUTPUT_FIELDS = ("state", "attention")
TRACE_FIELDS = ("output", "qr_bf16")
FAULTS = (
    "wrong-selected", "wrong-global", "constant-main", "stale-current",
    "unrolled-window",
)
_ATTENTION_FAULTS = {
    "wrong-selected": "wrong-selected",
    "wrong-global": "wrong-global",
    "constant-main": "constant-main",
    "stale-current": "stale-current",
}

SHARED_TYPE = impl.ReindexAttentionSharedHistory
STATE_TYPE = impl.ReindexAttentionRuntimeState
OUTPUT_TYPE = impl.ReindexAttentionRuntimeOutput
TRACE_TYPE = impl.ReindexAttentionRuntimeTrace
PARAMS_TYPE = old_impl.ReindexAttentionParams

ROLE_PATHS = (
    "input",
    "state.swa_bf16",
    "shared.main_packed",
    "shared.main_scales",
    "shared.index.packed",
    "shared.index.scales",
    "params.q_norm_weight_bf16",
    "params.kv_norm_weight_bf16",
    "params.sink_bits",
    "params.indexer.weights_proj_bf16",
    "params.indexer.wq_b.w_codes",
    "params.indexer.wq_b.scale_b",
    "params.wq_a.w_codes",
    "params.wq_a.scale_b",
    "params.wq_b.w_codes",
    "params.wq_b.scale_b",
    "params.wkv.w_codes",
    "params.wkv.scale_b",
    "params.wo_b.w_codes",
    "params.wo_b.scale_b",
    "params.wo_a.weight_bf16",
    "pool.blocks",
)


@dataclass(frozen=True)
class ExpectedState:
    """The runtime's two-field state; only the valid window is material."""

    next_position: int
    swa_bf16: tuple


class VirtualHistory(Sequence):
    """Pool payload proxy that counts reads and fails on full-history access."""

    def __init__(self, length, stride, slots, value_fn, *, label,
                 outside_value=0, strict=True):
        self.length = length
        self.stride = stride
        self.allowed = frozenset(slots)
        self.value_fn = value_fn
        self.outside_value = outside_value
        self.strict = strict
        self.label = label
        self.reads = {}
        self.outside_reads = []

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self.length)
            return tuple(self[item] for item in range(start, stop, step))
        if not isinstance(index, int) or isinstance(index, bool) or \
                not 0 <= index < self.length:
            raise AssertionError(f"{self.label} received an invalid index")
        slot = index // self.stride
        if slot not in self.allowed:
            if self.strict:
                raise AssertionError(
                    f"{self.label} read a pool-external payload")
            self.outside_reads.append(index)
            return self.outside_value
        self.reads[index] = self.reads.get(index, 0) + 1
        return self.value_fn(index)

    def __iter__(self):
        raise AssertionError(f"{self.label} was iterated as a full history")


class ExplodingPayload(Sequence):
    """Metadata readable, payload access rejected before content validation."""

    def __init__(self, length):
        self._length = length

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        raise AssertionError("payload read before metadata validation")

    def __iter__(self):
        raise AssertionError("payload iterated before metadata validation")


def empty_state():
    """Return the canonical p=0 expected state."""
    return ExpectedState(0, ())


def runtime_state(state):
    """Convert an expected state to the runtime's passive descriptor."""
    if isinstance(state, ExpectedState):
        return STATE_TYPE(state.next_position, tuple(state.swa_bf16))
    return state


def as_expected_state(state):
    """Read either state form through the two contracted fields."""
    if isinstance(state, ExpectedState):
        return state
    return ExpectedState(state.next_position, tuple(state.swa_bf16))


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _finite_bf16(values, name, length):
    values = tuple(values)
    if len(values) != length:
        raise ValueError(f"{name} length does not match its prefix")
    for bits in values:
        if not isinstance(bits, int) or isinstance(bits, bool):
            raise TypeError(f"{name} must contain integer bit patterns")
        if not 0 <= bits <= 0xFFFF or (bits & 0x7F80) == 0x7F80:
            raise ValueError(f"{name} must contain finite BF16 encodings")
    return values


def _state_payload(state, position, shape):
    for name in STATE_FIELDS:
        if not hasattr(state, name):
            raise TypeError(f"state must describe {name}")
    next_position = _integer(state.next_position, "state.next_position")
    if next_position != position:
        raise ValueError("state.next_position must equal position")
    head_dim = shape[3]
    local_rows = min(position, WINDOW - 1)
    return ExpectedState(next_position, _finite_bf16(
        state.swa_bf16, "state.swa_bf16", local_rows * head_dim))


def _shared_payload(shared, position, shape):
    for name in SHARED_FIELDS:
        if not hasattr(shared, name):
            raise TypeError(f"shared must describe {name}")
    if not hasattr(shared.index, "packed") or not hasattr(
            shared.index, "scales"):
        raise TypeError("shared.index must describe packed and scales")
    _, _, _, head_dim, _, _, _, index_dim = shape
    rows = position + 1
    values = (
        (shared.main_packed, rows * head_dim // 2, "shared.main_packed"),
        (shared.main_scales, rows * head_dim // 16, "shared.main_scales"),
        (shared.index.packed, rows * index_dim // 2,
         "shared.index.packed"),
        (shared.index.scales, rows * index_dim // 32,
         "shared.index.scales"),
    )
    for value, length, name in values:
        if len(value) != length:
            raise ValueError(f"{name} length does not match N")
    return SimpleNamespace(
        main_packed=shared.main_packed,
        main_scales=shared.main_scales, index=shared.index,
    )


def _roll(swa, current_kv, position, head_dim):
    combined = tuple(swa) + tuple(current_kv)
    keep = min(position + 1, WINDOW - 1)
    return combined[len(combined) - keep * head_dim:] if keep else ()


def expected_step(input_bf16, position, state, shared, pool, params, *,
                  shape=SHAPE, max_precision=12288, fault=None,
                  selection=None, pool_check=True, consumed_main_slots=None):
    """Rebuild one step and its committed state from accepted expectations."""
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown reindex-runtime expectation fault")
    shape = shared_expected._shape(shape)
    position = _integer(position, "position")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")
    expected_state = _state_payload(state, position, shape)
    history = _shared_payload(shared, position, shape)
    history = SimpleNamespace(
        swa_bf16=expected_state.swa_bf16,
        main_packed=history.main_packed,
        main_scales=history.main_scales,
        index=history.index,
    )
    result = attention_expected.expected_reindex_attention(
        input_bf16, position, history, pool, params, shape=shape,
        max_precision=max_precision, fault=_ATTENTION_FAULTS.get(fault),
        selection=selection, pool_check=pool_check,
        consumed_main_slots=consumed_main_slots,
    )
    current_kv = result["output"]["current_kv_bf16"]
    swa = _roll(
        expected_state.swa_bf16, current_kv, position, shape[3])
    if fault == "unrolled-window":
        swa = expected_state.swa_bf16
    return {
        "state": ExpectedState(position + 1, swa),
        "attention": result,
        "qr_bf16": tuple(result["qr_bf16"]),
    }


def fixture(position, *, shape=SHAPE, state=None, zero=False,
            early_index=False, offset=0, blocks=None):
    """Return ``(x, position, state, shared, pool, params)`` for one step."""
    x, _, history, params = attention_fixture.fixture(
        position, shape=shape, zero=zero, early_index=early_index,
        offset=offset)
    shared = SHARED_TYPE(
        history.main_packed, history.main_scales, history.index)
    if state is None:
        state = ExpectedState(position, tuple(history.swa_bf16))
    pool = pool_fixture.make_pool(position, blocks=blocks)
    return (x, position, runtime_state(state), shared, pool,
            old_fixture.reindex_params(params))


_BASELINES = {}


def baseline(position, *, shape=SHAPE, state=None, zero=False,
             early_index=False, offset=0, blocks=None):
    """Return one fixture and its complete independent expectation."""
    options = {
        "shape": shape, "zero": zero, "early_index": early_index,
        "offset": offset, "blocks": blocks,
    }
    if state is not None:
        args = fixture(position, state=state, **options)
        return args, expected_step(*args, shape=shape)
    key = (position, shape, zero, early_index, offset,
           None if blocks is None else tuple(blocks))
    if key not in _BASELINES:
        args = fixture(position, **options)
        _BASELINES[key] = (args, expected_step(*args, shape=shape))
    return _BASELINES[key]


def chained_state(position, *, shape=SHAPE, max_precision=12288):
    """Return the independent state ready to execute ``position``."""
    state = empty_state()
    for current in range(position):
        args = fixture(current, shape=shape, state=state)
        state = expected_step(
            *args, shape=shape, max_precision=max_precision)["state"]
    return state


def run(input_bf16, position, state, shared, pool, params, *, shape=SHAPE,
        max_precision=12288):
    """Call the private shared core; the private entry returns a trace."""
    return impl._reindex_attention_step(
        input_bf16, position, runtime_state(state), shared, pool, params,
        shape=shape, max_precision=max_precision,
    )


def wanted(input_bf16, position, state, shared, pool, params, *,
           shape=SHAPE, max_precision=12288, **options):
    return expected_step(
        input_bf16, position, as_expected_state(state), shared, pool, params,
        shape=shape, max_precision=max_precision, **options)


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def _assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


def assert_state(test, actual, wanted_state):
    test.assertIsInstance(actual, STATE_TYPE)
    test.assertEqual(_fields(actual), STATE_FIELDS)
    _assert_frozen(test, actual)
    test.assertIs(type(actual.next_position), int)
    test.assertEqual(actual.next_position, wanted_state.next_position)
    test.assertIs(type(actual.swa_bf16), tuple)
    test.assertEqual(actual.swa_bf16, wanted_state.swa_bf16)


def assert_output(test, actual, wanted_result):
    test.assertIsInstance(actual, OUTPUT_TYPE)
    test.assertEqual(_fields(actual), OUTPUT_FIELDS)
    _assert_frozen(test, actual)
    assert_state(test, actual.state, wanted_result["state"])
    old_fixture.assert_output(test, actual.attention, wanted_result["attention"])


def assert_trace(test, actual, wanted_result):
    test.assertIsInstance(actual, TRACE_TYPE)
    test.assertEqual(_fields(actual), TRACE_FIELDS)
    _assert_frozen(test, actual)
    assert_output(test, actual.output, wanted_result)
    test.assertIs(type(actual.qr_bf16), tuple)
    test.assertEqual(actual.qr_bf16, wanted_result["qr_bf16"])


def output_differs(left, right,
                   fields=("hidden_bf16", "current_kv_bf16", "selection")):
    """True when a completed expectation differs in a formal attention field."""
    left_output = left["output"]
    right_output = right["output"]
    return any(left_output[name] != right_output[name] for name in fields)


def frozen_fields(value):
    return _fields(value)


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
    input_bf16, _, state, shared, pool, params = args
    if role == "input":
        return input_bf16
    if role == "pool.blocks":
        return pool.blocks
    root, *path = role.split(".")
    if root == "state":
        return _path_value(state, path)
    if root == "shared":
        if path[0] == "index":
            return _path_value(shared.index, path[1:])
        return _path_value(shared, path)
    return _path_value(params, path)


def replace_role(args, role, values):
    input_bf16, position, state, shared, pool, params = args
    if role == "input":
        input_bf16 = values
    elif role == "pool.blocks":
        pool = dataclasses.replace(pool, blocks=values)
    else:
        root, *path = role.split(".")
        if root == "state":
            state = _with_path(state, path, values)
        elif root == "shared":
            if path[0] == "index":
                shared = dataclasses.replace(
                    shared,
                    index=_with_path(shared.index, path[1:], values))
            else:
                shared = _with_path(shared, path, values)
        else:
            params = _with_path(params, path, values)
    return (input_bf16, position, state, shared, pool, params)


def as_lists(args):
    variant = args
    for role in ROLE_PATHS:
        variant = replace_role(variant, role, list(get_role(variant, role)))
    return variant


def payload_values(args):
    return {role: tuple(get_role(args, role)) for role in ROLE_PATHS}


def virtual_fixture(position, blocks, *, shape=SHAPE, outside_illegal=False):
    """Build a sparse virtual pool case; only pooled slices are materialized."""
    hidden, _, _, head_dim, _, _, _, index_dim = shape
    rows = position + 1
    pool = pool_fixture.make_pool(position, blocks=blocks)
    slots = attention_expected.pool_slots(position, pool)
    main_packed_stride = head_dim // 2
    main_scale_stride = head_dim // 16
    index_packed_stride = index_dim // 2
    index_scale_stride = index_dim // 32
    main_scales_outside = 0x7F if outside_illegal else 0
    index_scales_outside = 0xFF if outside_illegal else 0
    payloads = {
        "main_packed": VirtualHistory(
            rows * main_packed_stride, main_packed_stride, slots,
            lambda index: (((index // main_packed_stride) * 53) +
                           ((index % main_packed_stride) * 29) + 7) & 0xFF,
            label="shared.main_packed", strict=not outside_illegal),
        "main_scales": VirtualHistory(
            rows * main_scale_stride, main_scale_stride, slots,
            lambda index: 0x38 + ((index // main_scale_stride) % 5),
            outside_value=main_scales_outside,
            label="shared.main_scales", strict=not outside_illegal),
        "index_packed": VirtualHistory(
            rows * index_packed_stride, index_packed_stride, slots,
            lambda index: (((index // index_packed_stride) * 53) +
                           ((index % index_packed_stride) * 29) + 11) & 0xFF,
            label="shared.index.packed", strict=not outside_illegal),
        "index_scales": VirtualHistory(
            rows * index_scale_stride, index_scale_stride, slots,
            lambda index: 0x7F, outside_value=index_scales_outside,
            label="shared.index.scales", strict=not outside_illegal),
    }
    shared = SHARED_TYPE(
        payloads["main_packed"], payloads["main_scales"],
        FullIndexerHistory(
            payloads["index_packed"], payloads["index_scales"]))
    x = attention_fixture.sequence(hidden, attention_fixture.INPUT_ANCHORS)
    local_rows = min(position, WINDOW - 1)
    state = runtime_state(ExpectedState(
        position,
        attention_fixture.local_history(local_rows, head_dim)))
    params = old_fixture.reindex_params(attention_fixture.params(shape))
    args = (x, position, state, shared, pool, params)
    return args, payloads, slots


def targets(*names):
    """Return callable implementation/shared-core seams with these names."""
    owners = (impl, old_impl, shared_core)
    found = []
    seen = set()
    for owner in owners:
        for name in names:
            value = getattr(owner, name, None)
            if not callable(value):
                continue
            key = (id(owner), name)
            if key not in seen:
                seen.add(key)
                found.append((owner, name))
    return found


make_main = attention_fixture.make_main


__all__ = (
    "BLOCK_SIZE", "CONTEXT", "ExpectedState", "ExplodingPayload", "FAULTS",
    "MODEL_SHAPE", "OUTPUT_FIELDS", "PARAMS_TYPE", "ROLE_PATHS", "SHAPE",
    "SHARED_FIELDS", "SHARED_TYPE", "STATE_FIELDS", "STATE_TYPE", "TOPK",
    "TRACE_FIELDS", "TRACE_TYPE", "VirtualHistory", "WINDOW", "as_expected_state",
    "as_lists", "assert_output", "assert_state", "assert_trace", "baseline",
    "chained_state", "empty_state", "expected_step", "fixture", "frozen_fields",
    "get_role", "make_main", "output_differs", "payload_values", "replace_role",
    "run", "runtime_state", "targets", "virtual_fixture", "wanted",
)
