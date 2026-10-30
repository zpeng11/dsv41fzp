"""P0056 Reindex input, snapshot, routing and Python environment acceptance."""

import contextlib
import ctypes
import dataclasses
import decimal
import io
import sys
import unittest
from collections.abc import Sequence
from unittest.mock import patch

import candidate_indexer_fixture as cli
import reindex_indexer_fixture as fixture
from ref import candidate_indexer as source
from ref import full_indexer as full
from ref import reindex_indexer as impl


class PrematureEvaluation(AssertionError):
    pass


class ExplodingPayload(Sequence):
    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        raise AssertionError("payload read before metadata validation")

    def __iter__(self):
        raise AssertionError("payload iterated before metadata validation")


class GuardedHistory(Sequence):
    """Virtual history that records only permitted indexed payload accesses."""

    def __init__(self, rows, stride, blocks, value):
        self.rows, self.stride = rows, stride
        self.blocks, self.value = frozenset(blocks), value
        self.reads = {}

    def __len__(self):
        return self.rows * self.stride

    def __getitem__(self, index):
        if not isinstance(index, int) or not 0 <= index < len(self):
            raise AssertionError("invalid history index or slice")
        if (index // self.stride) // 8 not in self.blocks:
            raise AssertionError("pool-external payload was read")
        self.reads[index] = self.reads.get(index, 0) + 1
        return self.value

    def __iter__(self):
        raise AssertionError("full history iteration is forbidden")


class OnePassPayload(Sequence):
    def __init__(self, values):
        self.values = tuple(values)
        self.reads = 0

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        value = self.values[index]
        self.reads += 1
        if self.reads > len(self.values):
            raise AssertionError("payload read after snapshot")
        return value


def _payloads(args):
    x, qr, _, history, pool, params = args
    return (x, qr, params.weights_proj_bf16, params.wq_b.w_codes,
            params.wq_b.scale_b, history.packed, history.scales, pool.blocks)


def _replaced(args, role, values):
    x, qr, position, history, pool, params = args
    if role == 0:
        x = values
    elif role == 1:
        qr = values
    elif role == 2:
        params = dataclasses.replace(params, weights_proj_bf16=values)
    elif role in (3, 4):
        matrix = dataclasses.replace(
            params.wq_b, **{("w_codes" if role == 3 else "scale_b"): values})
        params = dataclasses.replace(params, wq_b=matrix)
    elif role in (5, 6):
        history = dataclasses.replace(
            history, **{("packed" if role == 5 else "scales"): values})
    elif role == 7:
        pool = dataclasses.replace(pool, blocks=values)
    else:
        raise AssertionError("unknown payload role")
    return x, qr, position, history, pool, params


def _guarded(test, args, error, **options):
    with contextlib.ExitStack() as stack:
        for name in ("_query_and_weights", "_score_row", "_select_pool"):
            stack.enter_context(patch.object(
                impl, name, side_effect=PrematureEvaluation(name)))
        for observe in (False, True):
            with test.assertRaises(error):
                fixture.run(*args, observe=observe, **options)


class ContractTests(unittest.TestCase):
    def test_metadata_union_precedes_all_payload_reads(self):
        args = fixture.make_fixture(position=8)
        payloads = _payloads(args)
        for role, values in enumerate(payloads):
            variant = _replaced(args, role, ExplodingPayload(len(values) + 1))
            _guarded(self, variant, ValueError)
        for role, values in enumerate(payloads[:-1]):
            variant = _replaced(args, role, ExplodingPayload(len(values)))
            _guarded(self, _replaced(variant, 7, payloads[-1][:-1]), ValueError)
        variant = _replaced(args, 0, ExplodingPayload(len(args[0])))
        pool = dataclasses.replace(args[4], visible_rows=8)
        _guarded(self, variant[:4] + (pool, variant[5]), ValueError)
        for role in (0, 5, 6):
            variant = _replaced(args, 7, ExplodingPayload(len(args[4].blocks)))
            variant = _replaced(variant, role, _payloads(args)[role][:-1])
            _guarded(self, variant, ValueError)

    def test_pool_position_rows_and_descriptor_types(self):
        args = fixture.make_fixture(position=8)
        for attribute, bad, error in (
                ("position", True, TypeError), ("position", 8.0, TypeError),
                ("position", -1, ValueError), ("position", 7, ValueError),
                ("visible_rows", True, TypeError),
                ("visible_rows", 9.0, TypeError),
                ("visible_rows", 0, ValueError),
                ("visible_rows", 8, ValueError),
                ("visible_rows", 10, ValueError)):
            pool = dataclasses.replace(args[4], **{attribute: bad})
            with self.subTest(attribute=attribute, value=bad):
                _guarded(self, args[:4] + (pool, args[5]), error)
        for index in (3, 4, 5):
            variant = list(args)
            variant[index] = object()
            _guarded(self, tuple(variant), TypeError)

    def test_pool_block_types_ranges_order_and_cardinality(self):
        args = fixture.make_fixture(position=16)
        for blocks, error in (
                ((0, 1), ValueError), ((0, 1, 2, 3), ValueError),
                ((0, 0, 2), ValueError), ((1, 0, 2), ValueError),
                ((0, 1, 3), ValueError), ((-1, 1, 2), ValueError),
                ((0, 1, 1 << 31), ValueError),
                ((False, 1, 2), TypeError), ((0, 1.0, 2), TypeError),
                ((0, None, 2), TypeError), (object(), TypeError),
                ((value for value in (0, 1, 2)), TypeError)):
            with self.subTest(blocks=type(blocks).__name__):
                _guarded(self, _replaced(args, 7, blocks), error)

    def test_missing_latest_rejected_before_history_read(self):
        args = fixture.make_fixture(position=8)
        rows = 16392
        history = full.FullIndexerHistory(
            ExplodingPayload(rows * fixture.INDEX_DIM // 2),
            ExplodingPayload(rows * fixture.INDEX_DIM // 32))
        pool = source.CandidatePool(rows - 1, rows, tuple(range(2048)))
        variant = args[:2] + (rows - 1, history, pool, args[5])
        _guarded(self, variant, ValueError)

    def test_all_consumed_encoding_types_widths_and_finite_domains(self):
        args = fixture.make_fixture(position=3)
        for role, values in enumerate(_payloads(args)[:-1]):
            width = 16 if role in (0, 1, 2) else 8
            invalid = [(True, TypeError), (None, TypeError), (1.5, TypeError),
                       (-1, ValueError), (1 << width, ValueError)]
            if width == 16:
                invalid += [(0x7F80, ValueError), (0xFF80, ValueError),
                            (0x7FC1, ValueError)]
            elif role == 3:
                invalid += [(0x7F, ValueError), (0xFF, ValueError)]
            elif role in (4, 6):
                invalid += [(0xFF, ValueError)]
            for bad, error in invalid:
                with self.subTest(role=role, value=bad):
                    variant = _replaced(args, role, tuple(values[:-1]) + (bad,))
                    _guarded(self, variant, error)
            for bad, error in ((object(), TypeError),
                               ((value for value in values), TypeError),
                               (tuple(values[:-1]), ValueError)):
                _guarded(self, _replaced(args, role, bad), error)
        view = memoryview(bytearray(2 * fixture.DIM)).cast(
            "H", shape=(fixture.DIM, 1))
        _guarded(self, _replaced(args, 0, view), TypeError)

    def test_private_metadata_and_position_are_checked(self):
        args = fixture.make_fixture(position=3)
        for position, error in ((True, TypeError), (1.0, TypeError),
                                (-1, ValueError), (1048576, ValueError)):
            _guarded(self, args[:2] + (position,) + args[3:], error)
        for key, value, error in (("dim", True, TypeError),
                                  ("dim", 31, ValueError),
                                  ("q_rank", 0, ValueError),
                                  ("heads", False, TypeError),
                                  ("heads", 0, ValueError),
                                  ("index_head_dim", 32, ValueError),
                                  ("index_head_dim", 65, ValueError),
                                  ("max_precision", True, TypeError),
                                  ("max_precision", 0, ValueError),
                                  ("max_precision", 12289, ValueError)):
            _guarded(self, args, error, **{key: value})
        for observe in (None, 1, "yes"):
            with self.assertRaises(TypeError):
                fixture.run(*args, observe=observe)
        params = dataclasses.replace(args[5], wq_b=object())
        _guarded(self, args[:5] + (params,), TypeError)
        params = dataclasses.replace(
            args[5], wq_b=dataclasses.replace(args[5].wq_b, n=160))
        _guarded(self, args[:5] + (params,), ValueError)

    def test_empty_and_future_history_lengths_are_rejected(self):
        args = fixture.make_fixture(position=0)
        for history in (full.FullIndexerHistory((), ()),
                        full.FullIndexerHistory(args[3].packed * 2,
                                                args[3].scales * 2)):
            _guarded(self, args[:3] + (history,) + args[4:], ValueError)
        self.assertEqual(fixture.run(*args), (0,))

    def test_last_pool_row_infinite_reconstruction_is_preflight_rejection(self):
        args = fixture.make_fixture(position=8)
        packed, scales = list(args[3].packed), list(args[3].scales)
        packed[-fixture.INDEX_DIM // 2:] = [0x77] * (fixture.INDEX_DIM // 2)
        scales[-fixture.INDEX_DIM // 32:] = [0xFE] * (fixture.INDEX_DIM // 32)
        history = full.FullIndexerHistory(tuple(packed), tuple(scales))
        _guarded(self, args[:3] + (history,) + args[4:], ValueError)
        for scale in (0, 0xFE):
            zero = full.FullIndexerHistory((0,) * len(packed),
                                           (scale,) * len(scales))
            self.assertEqual(len(fixture.run(*args[:3], zero, *args[4:])), 9)

    def test_each_consumed_payload_is_snapshotted_once(self):
        args = fixture.make_fixture(position=8)
        for observe in (False, True):
            sources = [OnePassPayload(values) for values in _payloads(args)]
            variant = args
            for role, values in enumerate(sources):
                variant = _replaced(variant, role, values)
            self.assertEqual(fixture.run(*variant, observe=observe),
                             fixture.run(*args, observe=observe))
            self.assertEqual([values.reads for values in sources],
                             [len(values) for values in sources])

    def test_all_snapshots_precede_query_and_survive_external_mutation(self):
        args = fixture.make_fixture(position=8)
        real = impl._query_and_weights
        for observe in (False, True):
            sources = [list(values) for values in _payloads(args)]
            variant = args
            for role, values in enumerate(sources):
                variant = _replaced(variant, role, values)

            calls = []

            def mutate_then_evaluate(*values, **options):
                calls.append(1)
                for payload in sources:
                    payload[:] = [0xFF] * len(payload)
                return real(*values, **options)

            with patch.object(impl, "_query_and_weights", mutate_then_evaluate):
                actual = fixture.run(*variant, observe=observe)
            self.assertEqual(calls, [1])
            self.assertTrue(all(payload == [0xFF] * len(payload)
                                for payload in sources))
            self.assertEqual(actual, fixture.run(*args, observe=observe))

    def test_sparse_history_only_pool_bytes_are_read_once(self):
        args = fixture.make_fixture(position=8)
        rows = 16401
        blocks = tuple(block for block in range((rows + 7) // 8)
                       if block not in (2, 5, 6))
        self.assertEqual(len(blocks), 2048)
        slots = tuple(j for block in blocks
                      for j in range(block * 8, min(block * 8 + 8, rows)))
        pool = source.CandidatePool(rows - 1, rows, blocks)
        query = ((0,) * (fixture.HEADS * fixture.INDEX_DIM),) * 2 + (
            (0,) * (fixture.HEADS * fixture.INDEX_DIM // 2),
            (127,) * (fixture.HEADS * fixture.INDEX_DIM // 32),
            (0,) * (fixture.HEADS * fixture.INDEX_DIM),
            (0,) * fixture.HEADS, (0,) * fixture.HEADS)
        for observe in (False, True):
            packed = GuardedHistory(rows, fixture.INDEX_DIM // 2, blocks, 0)
            scales = GuardedHistory(rows, fixture.INDEX_DIM // 32, blocks, 127)
            history = full.FullIndexerHistory(packed, scales)
            with patch.object(impl, "_query_and_weights", return_value=query), \
                    patch.object(impl, "_score_row", return_value=0) as score:
                result = fixture.run(*args[:2], rows - 1, history, pool,
                                     args[5], observe=observe)
            self.assertEqual(score.call_count, len(slots))
            self.assertEqual(result.output if observe else result, slots[:512])
            for payload in (packed, scales):
                self.assertEqual(len(payload.reads), len(slots) * payload.stride)
                self.assertEqual(set(payload.reads.values()), {1})
            if observe:
                self.assertEqual(result.pool_slots, slots)
                self.assertEqual(len(result.pool_score_bf16), len(slots))

    def test_context_limit_virtual_history_keeps_pool_bound(self):
        args = fixture.make_fixture(position=0)
        rows = 1048576
        blocks = tuple(range(0, 2047 * 64, 64)) + (rows // 8 - 1,)
        pool = source.CandidatePool(rows - 1, rows, blocks)
        slots = tuple(slot for block in blocks
                      for slot in range(block * 8, block * 8 + 8))
        query = ((0,) * (fixture.HEADS * fixture.INDEX_DIM),) * 2 + (
            (0,) * (fixture.HEADS * fixture.INDEX_DIM // 2),
            (127,) * (fixture.HEADS * fixture.INDEX_DIM // 32),
            (0,) * (fixture.HEADS * fixture.INDEX_DIM),
            (0,) * fixture.HEADS, (0,) * fixture.HEADS)
        packed = GuardedHistory(rows, fixture.INDEX_DIM // 2, blocks, 0)
        scales = GuardedHistory(rows, fixture.INDEX_DIM // 32, blocks, 127)
        history = full.FullIndexerHistory(packed, scales)
        with patch.object(impl, "_query_and_weights", return_value=query), \
                patch.object(impl, "_score_row", return_value=0) as score:
            result = fixture.run(*args[:2], rows - 1, history, pool,
                                 args[5], observe=True)
        self.assertEqual(result.pool_slots, slots)
        self.assertEqual(result.output, slots[:512])
        self.assertEqual(score.call_count, 16384)
        for payload in (packed, scales):
            self.assertEqual(len(payload.reads), 16384 * payload.stride)
            self.assertEqual(set(payload.reads.values()), {1})

    def test_materials_unchanged_and_descriptors_resnapshotted(self):
        args = fixture.make_fixture(position=3)
        for mode in ("success", "reject", "runtime", "exhaustion"):
            sources = [list(values) for values in _payloads(args)]
            if mode == "reject":
                sources[6][-1] = 0xFF
            variant = args
            for role, values in enumerate(sources):
                variant = _replaced(variant, role, values)
            before = tuple(tuple(values) for values in sources)
            with self.subTest(mode=mode):
                if mode == "success":
                    fixture.run(*variant)
                    sources[6][-1] = 0xFF
                    _guarded(self, variant, ValueError)
                    sources[6][-1] = before[6][-1]
                elif mode == "reject":
                    with self.assertRaises(ValueError):
                        fixture.run(*variant)
                else:
                    error = ValueError if mode == "runtime" else ArithmeticError
                    with patch.object(impl, "_query_and_weights", side_effect=error):
                        with self.assertRaises(error):
                            fixture.run(*variant)
                self.assertEqual(tuple(tuple(values) for values in sources), before)


class RuntimeDomainTests(unittest.TestCase):
    def test_injected_query_failure_and_exhaustion_propagate(self):
        args = fixture.make_fixture(position=3)
        for error in (ValueError, ArithmeticError):
            for observe in (False, True):
                with patch.object(impl, "_query_and_weights", side_effect=error), \
                        patch.object(impl, "_score_row",
                                     side_effect=PrematureEvaluation("score")):
                    with self.assertRaises(error):
                        fixture.run(*args, observe=observe)

    def test_injected_score_failure_never_reaches_selection(self):
        args = fixture.make_fixture(position=3)
        real = impl._score_row
        for observe in (False, True):
            count = [0]

            def failing_score(*values, **options):
                count[0] += 1
                if count[0] == 4:
                    raise ValueError("P0056 injected final-slot failure")
                return real(*values, **options)

            with patch.object(impl, "_score_row", failing_score), \
                    patch.object(impl, "_select_pool",
                                 side_effect=PrematureEvaluation("selection")):
                with self.assertRaises(ValueError):
                    fixture.run(*args, observe=observe)
            self.assertEqual(count[0], 4)


class RoutingTests(unittest.TestCase):
    def test_public_entries_fix_full_model_shape(self):
        args, sentinel = (object(),) * 6, object()
        for entry, observe in ((impl.reindex_indexer, False),
                               (impl.trace_reindex_indexer, True)):
            with patch.object(impl, "_reindex_indexer", return_value=sentinel) as core:
                self.assertIs(entry(*args), sentinel)
                core.assert_called_once_with(
                    *args, dim=5120, q_rank=1280, heads=32,
                    index_head_dim=128, observe=observe)

    def test_same_core_without_old_full_or_source_dispatch(self):
        args = fixture.make_fixture(position=8)
        for observe in (False, True):
            with contextlib.ExitStack() as stack:
                for module, names in ((full, ("full_indexer", "trace_full_indexer",
                                               "_full_indexer", "_prepare")),
                                      (source, ("candidate_indexer",
                                                "trace_candidate_indexer",
                                                "_candidate_indexer",
                                                "_candidate_prepare"))):
                    for name in names:
                        stack.enter_context(patch.object(
                            module, name, side_effect=PrematureEvaluation(name)))
                query = stack.enter_context(patch.object(
                    impl, "_query_and_weights", wraps=impl._query_and_weights))
                score = stack.enter_context(patch.object(
                    impl, "_score_row", wraps=impl._score_row))
                choose = stack.enter_context(patch.object(
                    impl, "_select_pool", wraps=impl._select_pool))
                actual = fixture.run(*args, observe=observe)
            self.assertEqual(query.call_count, 1)
            self.assertEqual(score.call_count, 9)
            self.assertEqual(choose.call_count, 1)
            self.assertEqual(actual.output if observe else actual, tuple(range(9)))

    def test_trace_is_frozen_and_has_only_contracted_seams(self):
        result = fixture.run(*fixture.make_fixture(position=3), observe=True)
        self.assertEqual(tuple(field.name for field in dataclasses.fields(result)),
                         ("output", "q_projected_bf16", "q_rotated_bf16",
                          "q_packed", "q_scales", "weights_projected_bf16",
                          "weights_scaled_bf16", "pool_slots", "pool_score_bf16"))
        for field in dataclasses.fields(result):
            self.assertIs(type(getattr(result, field.name)), tuple)
            with self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(result, field.name, ())


class EnvironmentTests(unittest.TestCase):
    class Fenv(ctypes.Structure):
        _fields_ = [("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
                    ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
                    ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
                    ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                    ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                    ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
                    ("mxcsr", ctypes.c_uint)]

    def test_no_accelerator_initialization(self):
        for name in ("torch", "tilelang", "triton", "cupy"):
            self.assertNotIn(name, sys.modules)

    def test_hostile_decimal_context_does_not_change_result(self):
        args = fixture.make_fixture(position=8)
        baseline = fixture.run(*args, observe=True)
        with decimal.localcontext() as ctx:
            ctx.prec, ctx.Emin, ctx.Emax = 3, -3, 3
            ctx.rounding = decimal.ROUND_FLOOR
            self.assertEqual(fixture.run(*args, observe=True), baseline)

    def test_representative_controls_and_existing_sticky_preserved(self):
        lib = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            getattr(lib, name).argtypes = (ctypes.POINTER(self.Fenv),)
            getattr(lib, name).restype = ctypes.c_int
        args = fixture.make_fixture(position=8)
        baseline = fixture.run(*args, observe=True)
        self.assertTrue(any(value & 0x7FFF for value in baseline.q_projected_bf16))
        saved = self.Fenv()
        self.assertEqual(lib.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        try:
            for controls in (0, 0x2000, 0x4000, 0x6000, 0x8040):
                for sticky in (0, 0x3F):
                    setting = self.Fenv.from_buffer_copy(bytes(saved))
                    setting.mxcsr = 0x1F80 | controls | sticky
                    setting.control = ((setting.control & ~0xC00) |
                                       ((controls >> 3) & 0xC00) | 0x3F)
                    setting.status = (setting.status & ~0x3F) | sticky
                    if lib.fesetenv(ctypes.byref(setting)):
                        failures.append("set failed")
                        continue
                    before = self.Fenv()
                    lib.fegetenv(ctypes.byref(before))
                    if fixture.run(*args, observe=True) != baseline:
                        failures.append("trace changed")
                    after = self.Fenv()
                    lib.fegetenv(ctypes.byref(after))
                    if (after.mxcsr & ~0x3F, after.control) != \
                            (before.mxcsr & ~0x3F, before.control):
                        failures.append("control changed")
                    if after.mxcsr & sticky != sticky or \
                            after.status & sticky != sticky:
                        failures.append("existing sticky cleared")
        finally:
            restored = lib.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        self.assertEqual(failures, [])


class HarnessTests(unittest.TestCase):
    def test_unmatched_filter_is_nonzero(self):
        main = cli.make_main("P0056_REINDEX_CONTRACT_CONTROL", {"all": (RoutingTests,)},
                             "P0056 unmatched control")
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["--case", "__p0056_missing__", "--json"]), 2)

    def test_error_and_skip_controls_are_nonzero(self):
        class ErrorCase(unittest.TestCase):
            def runTest(self):
                raise RuntimeError("P0056 error control")

        class SkipCase(unittest.TestCase):
            def runTest(self):
                self.skipTest("P0056 skip control")

        for case in (ErrorCase, SkipCase):
            main = cli.make_main("P0056_REINDEX_CONTRACT_CONTROL", {"all": (case,)},
                                 "P0056 harness control")
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([]), 1)
