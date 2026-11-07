#!/usr/bin/env python3
"""P0066 bounded wire material and direct upper-reference comparison."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / 'tests/attn', ROOT / 'tests/core', ROOT / 'tests/quant'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import ratio1_reuse_attention_sublayer_test_support as fixture
from ref import ratio1_reuse_attention_sublayer as upper


def request(args, shape, observe):
    residual, incoming, position, state, shared, selection, params = args
    p = params.attention
    payloads = (
        residual, incoming, params.hc.fn_bits, params.hc.scale_bits,
        params.hc.base_bits, params.norm_weight_bf16, state.swa_bf16,
        shared.main_packed, shared.main_scales, selection.selected,
        p.wq_a.w_codes, p.wq_a.scale_b, p.q_norm_weight_bf16,
        p.wq_b.w_codes, p.wq_b.scale_b, p.wkv.w_codes, p.wkv.scale_b,
        p.kv_norm_weight_bf16, p.wo_a.weight_bf16,
        p.wo_b.w_codes, p.wo_b.scale_b, p.sink_bits,
    )
    lines = ['p0066-v1 ' + ' '.join(map(str, (*shape, position, int(observe))))]
    lines.extend(' '.join(map(str, (len(values), *values))) for values in payloads)
    return ('\n'.join(lines) + '\n').encode()


def expected(args, shape):
    return upper._run(*args, shape=shape, trace=True)


def compare(response, wanted, observe):
    lines = response.decode('ascii').splitlines()
    if lines[0] != f'p0066-v1 ok {wanted.output.state.next_position}':
        raise AssertionError('wrong response header/progress')
    values = [wanted.output.state.swa_bf16, wanted.output.residual_bf16,
              wanted.output.next_pre_bits, wanted.output.current_kv_bf16]
    if observe:
        values += [wanted.collapsed_bf16, wanted.normalized_bf16,
                   wanted.attention_hidden_bf16]
    if len(lines) != len(values) + 1:
        raise AssertionError('response field count')
    for index, (line, value) in enumerate(zip(lines[1:], values)):
        fields = tuple(map(int, line.split()))
        if fields != (len(value), *value):
            raise AssertionError(f'formal/trace payload differs at field {index}')
    return sum(len(v) for v in values)
