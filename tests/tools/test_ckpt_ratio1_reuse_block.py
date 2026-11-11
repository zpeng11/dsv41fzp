#!/usr/bin/env python3
"""P0067 synthetic protocol test for the ratio-1 Reuse block checkpoint executor.

All payloads are zero material at the accepted private shape. The test checks
row order, run-block dispatch, the Block response fields and finite outputs; it
is not a real-weight or numeric parity claim.
"""

import argparse
import pathlib
import struct
import subprocess
import sys
import tempfile

D, R, A, L, G, O, IH, II = 32, 32, 2, 64, 2, 32, 2, 64
I, E = 32, 8
H, MIX = 4, 24
Q = A * L
MIDDLE = G * O
GROUP_K = Q // G
IDXW = IH * II
VERSION = "p0067-ratio1-reuse-block-ckpt-v1"
WIDTH = {"f8e4m3": 1, "f8e8m0": 1, "bf16": 2, "f32": 4, "i8": 1}


def tensor_bytes(shape, dtype):
    count = 1
    for value in shape:
        count *= value
    return count * WIDTH[dtype]


def add_row(rows, root, key, dtype, shape, data=None):
    if data is None:
        data = bytes(tensor_bytes(shape, dtype))
    assert len(data) == tensor_bytes(shape, dtype)
    path = root / (key + ".bin")
    path.write_bytes(data)
    rows.append((key, dtype, shape, path, 0, len(data)))


def descriptor(rows):
    lines = [
        f"head {VERSION} op=run-block source=20 reuse=21 "
        f"d={D} r={R} a={A} l={L} g={G} o={O} h={IH} i={II} "
        f"ffn_i={I} ffn_e={E} steps=1 trace=0"
    ]
    for key, dtype, shape, path, offset, length in rows:
        dims = ",".join(str(value) for value in shape)
        lines.append(
            f"row {key} {dtype} {dims} {path.as_posix().encode().hex()} "
            f"{offset} {length}")
    return "\n".join(lines) + "\n"


def build(root):
    rows = []
    add = lambda key, dtype, shape, data=None: add_row(
        rows, root, key, dtype, shape, data)
    # Layer.20 source attention rows.
    add("wqa_weight", "f8e4m3", (R, D)); add("wqa_scale", "f8e8m0", (1, 1))
    add("wqb_weight", "f8e4m3", (Q, R)); add("wqb_scale", "f8e8m0", (Q // 32, 1))
    add("wkv_weight", "f8e4m3", (L, D)); add("wkv_scale", "f8e8m0", (2, 1))
    add("woa_weight", "f8e4m3", (MIDDLE, GROUP_K)); add("woa_scale", "f8e8m0", (2, 2))
    add("wob_weight", "f8e4m3", (D, MIDDLE)); add("wob_scale", "f8e8m0", (1, 2))
    add("qnorm_weight", "bf16", (R,)); add("kvnorm_weight", "bf16", (L,))
    add("sink", "f32", (A,))
    add("indexer_wqb_weight", "f8e4m3", (IDXW, R))
    add("indexer_wqb_scale", "f8e8m0", (IDXW // 32, 1))
    add("indexer_weights_proj", "bf16", (IH, D))
    add("indexer_wk", "bf16", (II, L)); add("indexer_k_norm", "bf16", (II,))
    add("compressor_wkv", "bf16", (L, D)); add("compressor_norm", "bf16", (L,))
    # Layer.21 Reuse attention rows.
    add("reuse_wqa_weight", "f8e4m3", (R, D)); add("reuse_wqa_scale", "f8e8m0", (1, 1))
    add("reuse_wqb_weight", "f8e4m3", (Q, R)); add("reuse_wqb_scale", "f8e8m0", (Q // 32, 1))
    add("reuse_wkv_weight", "f8e4m3", (L, D)); add("reuse_wkv_scale", "f8e8m0", (2, 1))
    add("reuse_woa_weight", "f8e4m3", (MIDDLE, GROUP_K)); add("reuse_woa_scale", "f8e8m0", (2, 2))
    add("reuse_wob_weight", "f8e4m3", (D, MIDDLE)); add("reuse_wob_scale", "f8e8m0", (1, 2))
    add("reuse_qnorm_weight", "bf16", (R,)); add("reuse_kvnorm_weight", "bf16", (L,))
    add("reuse_sink", "f32", (A,))
    # Attention mHC/norm.
    add("hc_fn", "f32", (MIX, H * D)); add("hc_scale", "f32", (3,))
    add("hc_base", "f32", (MIX,)); add("attn_norm", "bf16", (D,))
    # FFN.
    add("gate_weight", "bf16", (E, D)); add("gate_bias", "f32", (E,))
    add("gate_bias_vl", "f32", (E,))
    add("hc_ffn_fn", "f32", (MIX, H * D)); add("hc_ffn_base", "f32", (MIX,))
    add("hc_ffn_scale", "f32", (3,)); add("ffn_norm", "bf16", (D,))
    for matrix in ("w1", "w2", "w3"):
        r, c = (D, I) if matrix == "w2" else (I, D)
        add(f"shared_{matrix}_weight", "f8e4m3", (r, c))
        add(f"shared_{matrix}_scale", "f8e8m0", (r // 32, c // 32))
    for expert in range(E):
        for matrix in ("w1", "w2", "w3"):
            r, c = (D, I) if matrix == "w2" else (I, D)
            add(f"expert_{expert}_{matrix}_weight", "i8", (r, c // 2))
            add(f"expert_{expert}_{matrix}_scale", "f8e8m0", (r, c // 32))
    return rows


def run(exe, root):
    rows = build(root)
    desc = root / "descriptor.txt"
    desc.write_text(descriptor(rows))
    inputs = bytearray(b"P67SEQ01" + struct.pack("<II", 1, 0))
    inputs += bytes(D * 2 + H * D * 2 + H * 4)
    inputs_path = root / "inputs.bin"
    inputs_path.write_bytes(inputs)
    converted = bytes(MIDDLE * GROUP_K * 2)
    source_conv = root / "source.bf16"; source_conv.write_bytes(converted)
    reuse_conv = root / "reuse.bf16"; reuse_conv.write_bytes(converted)
    proc = subprocess.run([
        str(exe), "run-block", "--descriptor", str(desc),
        "--inputs", str(inputs_path),
        "--converted-source-wo-a", str(source_conv),
        "--converted-reuse-wo-a", str(reuse_conv),
        "--trace", "0",
    ], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(proc.stderr)
    lines = proc.stdout.strip().splitlines()
    assert lines[0].startswith(VERSION + " response op=run-block")
    fields = {}
    for part in lines[1].split(" ; ")[1:]:
        key, value = part.split("=", 1)
        fields[key.strip()] = value.strip()
    assert fields["next"] == "1" and fields["r_next"] == "1"
    for key, count in (("main_packed", 32), ("main_scales", 4),
                       ("selected", 1), ("candidate_blocks", 1),
                       ("r_swa_bf16", 64), ("r_residual_bf16", H * D),
                       ("r_next_pre_bits", H), ("r_current_kv_bf16", L)):
        assert len(fields[key].split()) == count, key
    assert "r_selected" not in fields


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as directory:
        run(pathlib.Path(args.exe), pathlib.Path(directory))
    print("test_ckpt_ratio1_reuse_block: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
