"""真实权重对照的共享库（D0060 / P0071）。

每个 spec（`tools/ckpt_specs/`）声明张量布局、合成输入、Python 参照调用、执行器请求与比较字段；
本库负责按名绑定 safetensors 张量、有界读取与解码、执行器调用、wo_a 转换核验、位级比较、
manifest 与命令行。溯源只记 manifest 的 version / git_sha / dirty。
"""

import argparse
import dataclasses
import importlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ref import dequant as ref_dequant  # noqa: E402
from tools import ckpt_inventory as inv  # noqa: E402

DTYPE_BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}
EXECUTOR_TIMEOUT = 48 * 3600
BAND = 32


class CheckFailure(Exception):
    """对照失败：code 为稳定分类，detail 为定位信息。"""

    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, str(detail)


@dataclasses.dataclass(frozen=True)
class Tensor:
    """safetensors shard 内一个张量的绝对字节区间。"""

    name: str
    path: str
    offset: int
    length: int
    dtype: str
    shape: tuple

    def read(self):
        fd = os.open(self.path, os.O_RDONLY)
        try:
            data = os.pread(fd, self.length, self.offset)
        finally:
            os.close(fd)
        if len(data) != self.length:
            raise CheckFailure("short_read", f"{self.name}: {len(data)} != {self.length}")
        return data

    def codes(self):
        """BF16 / F32 解为无符号整数 tuple，单字节编码保留为 bytes。"""
        data = self.read()
        if self.dtype == "BF16":
            return tuple(memoryview(data).cast("H"))
        if self.dtype == "F32":
            return tuple(memoryview(data).cast("I"))
        return data

    def fp32_bits(self):
        """F32 原样；BF16 按位左移 16 位精确拓宽为 FP32 位模式。"""
        if self.dtype == "BF16":
            return tuple(code << 16 for code in self.codes())
        return self.codes()

    def row_line(self, key, token, shape=None):
        """描述符文件协议的 `row <key> <dtype> <dims> <hexpath> <offset> <length>`。"""
        dims = ",".join(str(d) for d in (self.shape if shape is None else shape))
        return f"row {key} {token} {dims} {path_hex(self.path)} {self.offset} {self.length}"


@dataclasses.dataclass
class Context:
    """一次对照运行的输入：已绑定张量、执行器、步数、形状与工作目录。"""

    checkpoint: Path
    tensors: dict
    exes: list
    steps: int
    shape: tuple
    test_shape: bool
    workdir: Path
    coverage: dict | None = None


if sys.byteorder != "little":
    raise SystemExit("ckpt_lib requires a little-endian host")


def bind(checkpoint, layout):
    """layout 为 {name: (允许的 dtype 元组, shape)}；按 index 找 shard，dtype 与 shape 须一致。"""
    root = Path(checkpoint).absolute()
    try:
        weight_map = json.loads((root / inv.INDEX_NAME).read_text())["weight_map"]
    except (OSError, ValueError, KeyError) as exc:
        raise CheckFailure("binding", f"cannot read {inv.INDEX_NAME}: {exc}") from None
    shards, tensors = {}, {}
    for name, (dtypes, shape) in layout.items():
        shard_name = weight_map.get(name)
        if not isinstance(shard_name, str):
            raise CheckFailure("binding", f"missing tensor {name}")
        path = root / shard_name
        if path not in shards:
            try:
                shard = inv.read_header(str(path))
            except (OSError, inv.CheckError) as exc:
                raise CheckFailure("binding", f"{shard_name}: {exc}") from None
            shards[path] = (shard.data_start, {entry.name: entry for entry in shard.entries})
        data_start, entries = shards[path]
        entry = entries.get(name)
        if entry is None:
            raise CheckFailure("binding", f"{name} not in {shard_name}")
        if entry.dtype not in dtypes or tuple(entry.shape) != tuple(shape):
            raise CheckFailure("binding", f"{name}: {entry.dtype}{list(entry.shape)} "
                                          f"!= {'|'.join(dtypes)}{list(shape)}")
        tensors[name] = Tensor(name, str(path), data_start + entry.begin,
                               entry.end - entry.begin, entry.dtype, tuple(entry.shape))
    return tensors


def path_hex(path):
    return os.fsencode(str(Path(path).absolute())).hex()


def hex_tokens(values, width):
    """width 为每个元素的字节数，输出小写定宽十六进制、空格分隔。"""
    digits = 2 * width
    return " ".join(f"{value:0{digits}x}" for value in values)


def parse_hex(text, width, name=""):
    digits = 2 * width
    tokens = text.split()
    if any(len(token) != digits for token in tokens):
        raise CheckFailure("protocol", f"{name}: token width is not {digits} hex digits")
    try:
        return tuple(int(token, 16) for token in tokens)
    except ValueError:
        raise CheckFailure("protocol", f"{name}: non-hex token") from None


def parse_fields(line):
    """`prefix ; k=v ; k=v` → (prefix, {k: v})，重复键视为协议错误。"""
    parts = line.split(" ; ")
    fields = {}
    for part in parts[1:]:
        key, sep, value = part.partition("=")
        if not sep or key in fields:
            raise CheckFailure("protocol", f"bad or duplicate field {part[:40]!r}")
        fields[key] = value
    return parts[0], fields


def execute(exe, args=(), stdin=None):
    """运行执行器；非零退出或任何 stderr 输出都视为失败，返回 stdout 文本。"""
    try:
        proc = subprocess.run([str(exe), *args], input=stdin, capture_output=True,
                              text=True, timeout=EXECUTOR_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CheckFailure("executor", f"{exe}: {exc}") from None
    if proc.returncode != 0 or proc.stderr:
        raise CheckFailure("executor", f"{Path(exe).name} {' '.join(args)[:80]} "
                                       f"rc={proc.returncode}: {proc.stderr.strip()[:400]}")
    return proc.stdout


def verify_fp8_to_bf16(weight, scale, converted):
    """以 ref/dequant 按 32 行分带复算执行器产出的 wo_a BF16 转换，返回 BF16 编码 tuple。"""
    rows, cols = weight.shape
    scale_cols = cols // BAND
    data = Path(converted).read_bytes()
    if len(data) != 2 * rows * cols:
        raise CheckFailure("conversion", f"{weight.name}: converted size {len(data)}")
    actual = memoryview(data).cast("H")
    raw_weight, raw_scale = weight.read(), scale.read()
    for row in range(0, rows, BAND):
        expected = ref_dequant.dequantize_fp8_weights(
            ref_dequant.Tensor(raw_weight[row * cols:(row + BAND) * cols], (BAND, cols)),
            ref_dequant.Tensor(raw_scale[(row // BAND) * scale_cols:(row // BAND + 1) * scale_cols],
                               (1, scale_cols)),
            output="bf16").data
        band = actual[row * cols:(row + BAND) * cols]
        if tuple(band) != tuple(expected):
            index = next(i for i, (e, a) in enumerate(zip(expected, band)) if e != a)
            raise CheckFailure("conversion", f"{weight.name} row={row + index // cols} "
                                             f"col={index % cols}")
    return tuple(actual)


def _is_nan(value, width):
    if width == 2:
        return (value & 0x7FFF) > 0x7F80
    return (value & 0x7FFFFFFF) > 0x7F800000


def compare(name, expected, actual, nan_class_width=None):
    """逐元素位级比较；nan_class_width 给定时两侧同为 NaN 也算一致。返回比较元素数。"""
    expected, actual = tuple(expected), tuple(actual)
    if len(expected) != len(actual):
        raise CheckFailure("mismatch", f"{name}: length {len(actual)} != {len(expected)}")
    for index, (want, got) in enumerate(zip(expected, actual)):
        if want != got and not (nan_class_width and _is_nan(want, nan_class_width)
                                and _is_nan(got, nan_class_width)):
            raise CheckFailure("mismatch", f"{name}[{index}]: expected {want:#x}, got {got:#x}")
    return len(expected)


def use_bytes_backed_fp4_sequences():
    """让 ref/expert 把 FP4 打包权重保留为 bytes，避免完整专家表展开成整数 tuple 耗尽内存。

    width == 8 时任意字节都合法，原实现的逐元素检查是恒等映射，替换不改变数值语义。
    """
    from ref import expert as ref_expert
    original = ref_expert._encoded_sequence
    if getattr(original, "_bytes_backed", False):
        return

    def encoded(values, width):
        if width == 8 and isinstance(values, (bytes, bytearray)):
            return bytes(values)
        return original(values, width)

    encoded._bytes_backed = True
    ref_expert._encoded_sequence = encoded


def manifest():
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        sha = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        sha, dirty = None, None
    return {"version": (ROOT / "VERSION").read_text().strip(), "git_sha": sha, "dirty": dirty}


def load_spec(name):
    return importlib.import_module(f"tools.ckpt_specs.{name}")


def check(spec, checkpoint, exes, steps=None, test_shape=False, workdir=None):
    """绑定、运行 spec 并返回报告字典；对照失败抛 CheckFailure。"""
    shape = spec.TEST_SHAPE if test_shape else spec.MODEL_SHAPE
    if steps is None:
        steps = (getattr(spec, "TEST_DEFAULT_STEPS", spec.DEFAULT_STEPS)
                 if test_shape else spec.DEFAULT_STEPS)
    source = manifest()
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"ckpt-{spec.NAME}-") as scratch:
        work = Path(workdir) if workdir else Path(scratch)
        work.mkdir(parents=True, exist_ok=True)
        ctx = Context(Path(checkpoint).absolute(), bind(checkpoint, spec.layout(shape)),
                      [Path(exe).absolute() for exe in exes], steps, tuple(shape),
                      test_shape, work)
        comparisons = spec.check(ctx)
    report = {"spec": spec.NAME, "pass": True, **source, "checkpoint": str(ctx.checkpoint),
              "executors": [str(exe) for exe in ctx.exes], "steps": steps,
              "shape": list(shape), "test_shape": test_shape, "comparisons": comparisons,
              "seconds": round(time.monotonic() - started, 1)}
    if ctx.coverage is not None:
        report["coverage"] = ctx.coverage
    return report


def main(argv=None):
    from tools import ckpt_specs
    parser = argparse.ArgumentParser(description="真实权重对照：Python 参照与 C++ 执行器逐位比较")
    parser.add_argument("spec", choices=ckpt_specs.NAMES)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--exe", required=True, action="append", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--test-shape", action="store_true")
    args = parser.parse_args(argv)
    spec = load_spec(args.spec)
    try:
        report = check(spec, args.checkpoint, args.exe, args.steps, args.test_shape, args.workdir)
    except CheckFailure as exc:
        report = {"spec": spec.NAME, "pass": False, **manifest(),
                  "failure": {"code": exc.code, "detail": exc.detail}}
        print(f"{spec.NAME}: FAIL {exc}", file=sys.stderr)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if report["pass"]:
        print(f"{spec.NAME}: PASS {report['comparisons']} comparisons, "
              f"{report['steps']} steps, {report['seconds']} s")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
