"""P0039 independent exact expectations for BF16 grouped-linear tests."""

from fractions import Fraction

import test_formats as fmt


_INF = 0x7F800000


def finite_fp32(bits):
    return (bits & 0x7FFFFFFF) < _INF


def value_fp32(bits):
    if not finite_fp32(bits):
        raise ValueError("finite FP32 expected")
    return fmt.expected_binary(bits, 23)


def value_bf16(bits):
    value = fmt.expected_binary(bits, 7)
    if value is None:
        raise ValueError("finite BF16 expected")
    return value


def multiply_bf16(left, right):
    exact = value_bf16(left) * value_bf16(right)
    negative_zero = exact == 0 and bool((left ^ right) & 0x8000)
    return fmt.nearest_fp32_bits(exact, negative_zero)


def add_fp32(left, right):
    exact = value_fp32(left) + value_fp32(right)
    negative_zero = exact == 0 and bool(left & right & 0x80000000)
    return fmt.nearest_fp32_bits(exact, negative_zero)


def expected_grouped(input_bf16, g, n, k, weight_bf16, fault=None):
    """Evaluate one independent model, optionally with a completing wrong rule."""
    accumulators = []
    for group in range(g):
        input_group = (group + 1) % g if fault == "swap-input-groups" else group
        for row in range(n):
            weight_group = (group + 1) % g if fault == "cross-group-weight" else group
            weight_row = (row + 1) % n if fault == "rotate-rows" else row
            columns = range(k - 1, -1, -1) if fault == "reverse-k" else range(k)
            products = tuple(
                multiply_bf16(
                    input_bf16[input_group * k + column],
                    weight_bf16[(weight_group * n + weight_row) * k + column],
                )
                for column in columns
            )
            if fault == "exact-dot":
                exact = sum((value_fp32(product) for product in products), Fraction(0))
                accumulator = fmt.nearest_fp32_bits(exact)
            elif fault == "step-fma":
                accumulator = 0
                for column in columns:
                    exact_product = (
                        value_bf16(input_bf16[input_group * k + column])
                        * value_bf16(
                            weight_bf16[
                                (weight_group * n + weight_row) * k + column
                            ]
                        )
                    )
                    accumulator = fmt.nearest_fp32_bits(
                        value_fp32(accumulator) + exact_product
                    )
            else:
                accumulator = 0
                for product in products:
                    if not finite_fp32(product):
                        raise ValueError("nonfinite product")
                    accumulator = add_fp32(accumulator, product)
                    if not finite_fp32(accumulator):
                        raise ValueError("nonfinite accumulator")
            accumulators.append(accumulator)
    output = tuple(
        (bits >> 16) & 0xFFFF
        if fault == "truncate-bf16"
        else fmt.nearest_bf16_bits(bits)
        for bits in accumulators
    )
    return output, tuple(accumulators)
