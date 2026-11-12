"""按 spec 张量布局生成合成 safetensors checkpoint，供真实权重对照的冒烟测试使用。

数值取小幅值有限编码，使参照与执行器在缩小形状下不触发有限域拒绝；超过 SPARSE_BYTES 的张量
写成稀疏全零区间（E4M3 零与 E8M0 最小 scale 均合法）。张量按元素宽度降序排列，使连续存放的
每个偏移都满足执行器的 dtype 对齐。
"""

import hashlib
import json
import math
import random
import struct
from pathlib import Path

from tools import ckpt_inventory as inv

SPARSE_BYTES = 1 << 28
SHARD = "model-00001-of-00001.safetensors"


def _rng(name):
    return random.Random(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little"))


def _payload(name, dtype, count):
    rng = _rng(name)
    if dtype == "BF16":
        return struct.pack(f"<{count}H", *(
            (rng.getrandbits(1) << 15) | (rng.randint(120, 124) << 7) | rng.getrandbits(7)
            for _ in range(count)))
    if dtype == "F32":
        return struct.pack(f"<{count}I", *(
            (rng.getrandbits(1) << 31) | (rng.randint(118, 122) << 23) | rng.getrandbits(23)
            for _ in range(count)))
    if dtype == "F8_E4M3":
        return bytes((rng.getrandbits(1) << 7) | (rng.randint(1, 6) << 3) | rng.getrandbits(3)
                     for _ in range(count))
    if dtype == "F8_E8M0":
        return bytes(rng.randint(120, 127) for _ in range(count))
    if dtype == "I8":
        return rng.randbytes(count)
    raise ValueError(dtype)


def write_checkpoint(root, layout, overrides=None):
    """layout 为 spec.layout(shape)；每个张量取允许 dtype 中的第一个。

    overrides 为 {name: bytes}，替换个别张量的默认载荷（长度须一致）。返回 checkpoint 目录。
    """
    overrides = overrides or {}
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    entries, cursor = {}, 0
    plan = []
    ordered = sorted(layout.items(), key=lambda item: -inv.DTYPE_BITS[item[1][0][0]])
    for name, (dtypes, shape) in ordered:
        dtype = dtypes[0]
        length = math.prod(shape) * inv.DTYPE_BITS[dtype] // 8
        entries[name] = {"dtype": dtype, "shape": list(shape),
                         "data_offsets": [cursor, cursor + length]}
        plan.append((name, dtype, math.prod(shape), cursor, length))
        cursor += length
    header = json.dumps(entries, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    with (root / SHARD).open("wb") as out:
        out.write(struct.pack("<Q", len(header)) + header)
        base = out.tell()
        for name, dtype, count, offset, length in plan:
            if name in overrides:
                if len(overrides[name]) != length:
                    raise ValueError(f"{name}: override length {len(overrides[name])} != {length}")
                out.seek(base + offset)
                out.write(overrides[name])
            elif length <= SPARSE_BYTES:
                out.seek(base + offset)
                out.write(_payload(name, dtype, count))
        out.truncate(base + cursor)
    (root / inv.INDEX_NAME).write_text(json.dumps(
        {"metadata": {"total_size": cursor}, "weight_map": {name: SHARD for name in entries}}))
    return root
