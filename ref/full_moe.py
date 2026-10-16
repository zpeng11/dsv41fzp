"""P0031: single-token full MoE oracle under docs/MOE.md §6.

The oracle reuses the validated routed and shared-expert branches, joins their
outputs with the established integer FP32 addition, and converts once to BF16.
Union-level prechecks consume a single input snapshot, and the ordinary and
observation entry points share one core.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref.formats import _unsigned, fp32_bits_to_bf16
from ref.moe import (
    FP4Expert,
    RoutedTrace,
    _accumulate,
    _inputs as _routed_inputs,
    routed,
    trace_routed,
)
from ref.router import GateMatrix
from ref.shared_expert import (
    FP8Matrix,
    SharedExpertTrace,
    _inputs as _shared_inputs,
    shared_expert,
    trace_shared_expert,
)


@dataclass(frozen=True)
class MoETrace:
    """Both branch observations plus the joined FP32 bits and final BF16 output."""

    routed: RoutedTrace
    shared: SharedExpertTrace
    merged_bits: tuple[int, ...]
    output_bf16: tuple[int, ...]


def _prepare(
    input_bf16,
    gate,
    bias_bits,
    experts,
    shared_w1,
    shared_w2,
    shared_w3,
    image_token,
    bias_vl_bits,
):
    """Snapshot and validate both branches before either is evaluated."""
    inputs, gate, selected_bias, experts = _routed_inputs(
        input_bf16, gate, bias_bits, experts, image_token, bias_vl_bits
    )
    _, shared_w1, shared_w2, shared_w3 = _shared_inputs(
        inputs, shared_w1, shared_w2, shared_w3
    )
    if (gate.k, experts[0].w1.n) != (shared_w1.k, shared_w1.n):
        raise ValueError("routed and shared experts must share D and H")
    return inputs, gate, selected_bias, experts, shared_w1, shared_w2, shared_w3


def _merge(routed_bits, shared_bf16):
    """Add one BF16 shared output to the FP32 partial sum, then round to BF16."""
    partials = tuple(_unsigned(value, 32) for value in routed_bits)
    shared = tuple(_unsigned(value, 16) for value in shared_bf16)
    if len(partials) != len(shared):
        raise ValueError("routed and shared outputs must share D")
    merged_bits = _accumulate(partials, shared)
    return merged_bits, tuple(fp32_bits_to_bf16(value) for value in merged_bits)


def _evaluate(
    input_bf16,
    gate,
    bias_bits,
    experts,
    shared_w1,
    shared_w2,
    shared_w3,
    image_token,
    bias_vl_bits,
    *,
    observe,
):
    """Run both validated branches on one snapshot and join them on one core."""
    inputs, gate, bias, experts, shared_w1, shared_w2, shared_w3 = _prepare(
        input_bf16,
        gate,
        bias_bits,
        experts,
        shared_w1,
        shared_w2,
        shared_w3,
        image_token,
        bias_vl_bits,
    )
    if observe:
        routed_result = trace_routed(inputs, gate, bias, experts)
        shared_result = trace_shared_expert(inputs, shared_w1, shared_w2, shared_w3)
        routed_bits = routed_result.output_bits
        shared_bf16 = shared_result.output_bf16
    else:
        routed_bits = routed(inputs, gate, bias, experts)
        shared_bf16 = shared_expert(inputs, shared_w1, shared_w2, shared_w3)

    merged_bits, output_bf16 = _merge(routed_bits, shared_bf16)
    if observe:
        return MoETrace(routed_result, shared_result, merged_bits, output_bf16)
    return output_bf16


def moe(
    input_bf16: Sequence[int],
    gate: GateMatrix,
    bias_bits: Sequence[int],
    experts: Sequence[FP4Expert],
    shared_w1: FP8Matrix,
    shared_w2: FP8Matrix,
    shared_w3: FP8Matrix,
    *,
    image_token: bool = False,
    bias_vl_bits: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Evaluate routed FP4 experts and one FP8 shared expert into D BF16 bits."""
    return _evaluate(
        input_bf16,
        gate,
        bias_bits,
        experts,
        shared_w1,
        shared_w2,
        shared_w3,
        image_token,
        bias_vl_bits,
        observe=False,
    )


def trace_moe(
    input_bf16: Sequence[int],
    gate: GateMatrix,
    bias_bits: Sequence[int],
    experts: Sequence[FP4Expert],
    shared_w1: FP8Matrix,
    shared_w2: FP8Matrix,
    shared_w3: FP8Matrix,
    *,
    image_token: bool = False,
    bias_vl_bits: Sequence[int] | None = None,
) -> MoETrace:
    """Observe both branch cores, the joined FP32 bits, and the final BF16 output."""
    return _evaluate(
        input_bf16,
        gate,
        bias_bits,
        experts,
        shared_w1,
        shared_w2,
        shared_w3,
        image_token,
        bias_vl_bits,
        observe=True,
    )
