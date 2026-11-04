#!/usr/bin/env python3
"""P0063 fixtures, independent expectations and assertions for the Reuse step.

The fixture only encodes material.  ``expected_step`` composes the accepted
test-side ratio-1 Reuse expectation with this runtime's progress/window rule and
never imports or calls the reference runtime or its expectation.  Descriptor
types and the private numeric seam are borrowed from the implementation side so
a wrong result is compared with a complete independent result.  The virtual
payload instruments read domain only; it is not a promise about arbitrary
sequences.
"""

import dataclasses
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_attention_fixture as attention_fixture  # noqa: E402
import ratio1_reuse_attention_expected as expected  # noqa: E402
import ratio1_reuse_attention_fixture as fx  # noqa: E402
import reindex_attention_fixture as reindex_fixture  # noqa: E402
from ref import ratio1_attention as ratio1_impl  # noqa: E402
from ref import ratio1_reuse_attention as old_impl  # noqa: E402
from ref import ratio1_reuse_attention_runtime as impl  # noqa: E402
from ref import reindex_attention as reindex_impl  # noqa: E402

MODEL_SHAPE = fx.MODEL_SHAPE
SHAPE, SHAPE_SINGLE = fx.SHAPE, fx.SHAPE_SINGLE
WINDOW, TOPK, CONTEXT = expected.WINDOW, expected.TOPK, expected.CONTEXT
HEAD_DIM = SHAPE[3]

STATE_FIELDS = ("next_position", "swa_bf16")
SHARED_FIELDS = ("main_packed", "main_scales")
OUTPUT_FIELDS = ("state", "attention")
FAULTS = ("unrolled-window",) + tuple(expected.FAULTS)

STATE_TYPE = impl.Ratio1ReuseAttentionRuntimeState
SHARED_TYPE = impl.Ratio1ReuseAttentionSharedHistory
OUTPUT_TYPE = impl.Ratio1ReuseAttentionRuntimeOutput

ROLE_PATHS = (
    "input",
    "state.swa_bf16",
    "shared.main_packed",
    "shared.main_scales",
    "params.q_norm_weight_bf16",
    "params.kv_norm_weight_bf16",
    "params.sink_bits",
    "params.wq_a.w_codes",
    "params.wq_a.scale_b",
    "params.wq_b.w_codes",
    "params.wq_b.scale_b",
    "params.wkv.w_codes",
    "params.wkv.scale_b",
    "params.wo_b.w_codes",
    "params.wo_b.scale_b",
    "params.wo_a.weight_bf16",
    "selection.selected",
)


@dataclass(frozen=True)
class ExpectedState:
    """The runtime's two-field state, materialized as an independent tuple."""

    next_position: int
    swa_bf16: tuple


class ExplodingPayload(Sequence):
    """Metadata is readable; any payload access fails loudly."""

    def __init__(self, length):
        self._length = length

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        raise AssertionError("payload read before metadata validation")

    def __iter__(self):
        raise AssertionError("payload iterated before metadata validation")


class VirtualPayload(Sequence):
    """Lazy main-history payload that admits only selected slot reads."""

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
                    f"{self.label} read a non-selected history payload")
            self.outside_reads.append(index)
            return self.outside_value
        self.reads[index] = self.reads.get(index, 0) + 1
        return self.value_fn(index)

    def __iter__(self):
        raise AssertionError(f"{self.label} was iterated as a full history")


def empty_state():
    """Return the canonical p=0 expected state."""
    return ExpectedState(0, ())


def runtime_state(state):
    """Convert an expected state to the runtime's passive descriptor."""
    if isinstance(state, ExpectedState):
        return STATE_TYPE(state.next_position, tuple(state.swa_bf16))
    return state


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
    position = _integer(position, "position")
    if not 0 <= next_position <= CONTEXT:
        raise ValueError("state.next_position must be in [0, C]")
    if not 0 <= position < CONTEXT:
        raise ValueError("position must be in [0, C)")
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
    rows = position + 1
    head_dim = shape[3]
    if len(shared.main_packed) != rows * head_dim // 2:
        raise ValueError("shared.main_packed length does not match N")
    if len(shared.main_scales) != rows * head_dim // 16:
        raise ValueError("shared.main_scales length does not match N")
    return SimpleNamespace(
        main_packed=shared.main_packed, main_scales=shared.main_scales)


def _roll(swa, current_kv, position, head_dim):
    combined = tuple(swa) + tuple(current_kv)
    keep = min(position + 1, WINDOW - 1)
    return combined[len(combined) - keep * head_dim:] if keep else ()


def expected_step(input_bf16, position, state, shared, selection, params, *,
                  shape=SHAPE, max_precision=12288, fault=None,
                  consumed_slots=None, source_swa=None):
    """Rebuild one step and its committed state from accepted expectations."""
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown ratio-1 Reuse runtime expectation fault")
    shape = tuple(shape)
    state = _state_payload(state, position, shape)
    parts = _shared_payload(shared, position, shape)
    history = SimpleNamespace(
        swa_bf16=state.swa_bf16,
        main_packed=parts.main_packed,
        main_scales=parts.main_scales,
    )
    result = expected.expected_ratio1_reuse_attention(
        input_bf16, position, history, selection, params, shape=shape,
        max_precision=max_precision,
        fault=None if fault == "unrolled-window" else fault,
        consumed_slots=consumed_slots, source_swa=source_swa,
    )
    current_kv = result["output"]["current_kv_bf16"]
    if fault == "unrolled-window":
        swa = state.swa_bf16
    else:
        swa = _roll(state.swa_bf16, current_kv, position, shape[3])
    return {"state": ExpectedState(position + 1, swa), "attention": result}


def fixture(position, *, shape=SHAPE, state=None, zero=False, mutation=False,
            offset=0, selection_variant=0, selection_value=None,
            history_value=None, params_value=None):
    """Return ``(x, position, state, shared, selection, params)``."""
    x, _, history, selection, params = fx.fixture(
        position, shape=shape, zero=zero, mutation=mutation, offset=offset,
        selection_variant=selection_variant, selection_value=selection_value,
    )
    if history_value is not None:
        history = history_value
    if params_value is not None:
        params = params_value
    if state is None:
        state = ExpectedState(position, tuple(history.swa_bf16))
    shared = SHARED_TYPE(history.main_packed, history.main_scales)
    return (x, position, runtime_state(state), shared, selection, params)


_BASELINES = {}


def baseline(position, *, shape=SHAPE, state=None, zero=False, mutation=False,
             offset=0, selection_variant=0, selection_value=None,
             history_value=None, params_value=None):
    """Return one fixture and its complete independent expectation."""
    options = {
        "shape": shape, "zero": zero, "mutation": mutation, "offset": offset,
        "selection_variant": selection_variant,
        "selection_value": selection_value, "history_value": history_value,
        "params_value": params_value,
    }
    if state is not None or selection_value is not None or \
            history_value is not None or params_value is not None:
        args = fixture(position, state=state, **options)
        return args, expected_step(*args, shape=shape)
    key = (position, shape, zero, mutation, offset, selection_variant)
    if key not in _BASELINES:
        args = fixture(position, **options)
        _BASELINES[key] = (args, expected_step(*args, shape=shape))
    return _BASELINES[key]


_VIRTUAL = {}


def virtual_case(position, *, shape=SHAPE, slots=None):
    """Build a lazy large-N fixture; only selected main rows are materialized."""
    rows = position + 1
    if slots is None:
        slots = (tuple(range(rows - TOPK, rows)) if rows > TOPK
                 else tuple(range(rows)))
    slots = tuple(slots)
    key = (position, shape, slots)
    if key in _VIRTUAL:
        return _VIRTUAL[key]
    head_dim = shape[3]
    local_rows = min(position, WINDOW - 1)
    packed_stride, scale_stride = head_dim // 2, head_dim // 16
    payloads = {
        "main_packed": VirtualPayload(
            rows * packed_stride, packed_stride, slots,
            lambda index: (((index // packed_stride) * 53) +
                           ((index % packed_stride) * 29) + 7) & 0xFF,
            label="shared.main_packed"),
        "main_scales": VirtualPayload(
            rows * scale_stride, scale_stride, slots,
            lambda index: 0x38 + ((index // scale_stride) % 5),
            label="shared.main_scales"),
    }
    state = ExpectedState(position, fx.local_rows(local_rows, head_dim))
    shared = SHARED_TYPE(payloads["main_packed"], payloads["main_scales"])
    selection = fx.selection_from_slots(position, slots)
    args = (fx.input_token(position, shape), position, runtime_state(state),
            shared, selection, fx.mutation_params(shape))
    wanted = expected_step(*args, shape=shape)
    _VIRTUAL[key] = (args, payloads, slots, wanted)
    return _VIRTUAL[key]


_FORMAL = {}


def formal_case(position=1, *, shape=SHAPE):
    """Run real Full/Reindex producers and adapt their formal selections."""
    key = (position, shape)
    if key not in _FORMAL:
        upstream = tuple(shape) + (shape[2], 64)
        x, _, ratio1_history, ratio1_params = attention_fixture.fixture(
            position, shape=upstream)
        full = ratio1_impl._ratio1_attention(
            x, position, ratio1_history, ratio1_params, shape=upstream,
            trace=False)
        reindex_history = reindex_fixture.reindex_history(ratio1_history)
        reindex_params = reindex_fixture.reindex_params(ratio1_params)
        reindex = reindex_impl._reindex_attention(
            x, position, reindex_history, full.selection.pool,
            reindex_params, shape=upstream, trace=False)
        _FORMAL[key] = SimpleNamespace(
            x=x, position=position,
            state=runtime_state(ExpectedState(
                position, tuple(ratio1_history.swa_bf16))),
            shared=SHARED_TYPE(ratio1_history.main_packed,
                               ratio1_history.main_scales),
            params=fx.params(shape), full=full, reindex=reindex,
            full_selection=old_impl.make_ratio1_reuse_selection(full),
            reindex_selection=old_impl.make_ratio1_reuse_selection(reindex),
        )
    return _FORMAL[key]


def run(input_bf16, position, state, shared, selection, params, *,
        shape=SHAPE, max_precision=12288):
    """Call the private step core so small private shapes stay available."""
    return impl._ratio1_reuse_attention_step(
        input_bf16, position, runtime_state(state), shared, selection, params,
        shape=shape, max_precision=max_precision,
    )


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


def assert_step(test, actual, wanted_result):
    test.assertIsInstance(actual, OUTPUT_TYPE)
    test.assertEqual(_fields(actual), OUTPUT_FIELDS)
    _assert_frozen(test, actual)
    assert_state(test, actual.state, wanted_result["state"])
    fx.assert_output(test, actual.attention, wanted_result["attention"])


def output_differs(left, right,
                   fields=("hidden_bf16", "current_kv_bf16")):
    return any(left["attention"]["output"][name] !=
               right["attention"]["output"][name] for name in fields)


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
    input_bf16, _, state, shared, selection, params = args
    if role == "input":
        return input_bf16
    root, *path = role.split(".")
    if root == "state":
        return _path_value(state, path)
    if root == "shared":
        return _path_value(shared, path)
    if root == "selection":
        return _path_value(selection, path)
    return _path_value(params, path)


def replace_role(args, role, values):
    input_bf16, position, state, shared, selection, params = args
    if role == "input":
        input_bf16 = values
    else:
        root, *path = role.split(".")
        if root == "state":
            state = _with_path(state, path, values)
        elif root == "shared":
            shared = _with_path(shared, path, values)
        elif root == "selection":
            selection = _with_path(selection, path, values)
        else:
            params = _with_path(params, path, values)
    return (input_bf16, position, state, shared, selection, params)


def as_lists(args):
    variant = args
    for role in ROLE_PATHS:
        variant = replace_role(variant, role, list(get_role(variant, role)))
    return variant


def payload_values(args):
    return {role: tuple(get_role(args, role)) for role in ROLE_PATHS}


def targets(*names):
    """Return callable implementation/shared-core seams with these names."""
    owners = (impl, getattr(impl, "_shared_core", None))
    found, seen = [], set()
    for owner in owners:
        if owner is None:
            continue
        for name in names:
            value = getattr(owner, name, None)
            if callable(value) and (id(owner), name) not in seen:
                seen.add((id(owner), name))
                found.append((owner, name))
    return found


make_main = attention_fixture.make_main

__all__ = (
    "CONTEXT", "ExpectedState", "ExplodingPayload", "FAULTS", "HEAD_DIM",
    "MODEL_SHAPE", "OUTPUT_FIELDS", "OUTPUT_TYPE", "ROLE_PATHS", "SHAPE",
    "SHAPE_SINGLE", "SHARED_FIELDS", "SHARED_TYPE", "STATE_FIELDS",
    "STATE_TYPE", "TOPK", "VirtualPayload", "WINDOW", "as_lists",
    "assert_state", "assert_step", "baseline", "empty_state", "expected_step",
    "fixture", "formal_case", "frozen_fields", "get_role", "make_main",
    "old_impl", "output_differs", "payload_values", "replace_role", "run",
    "runtime_state", "targets", "virtual_case", "impl",
)
