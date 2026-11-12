"""真实权重对照 spec 的合成冒烟测试：缩小形状的合成 checkpoint 上，参照与真实执行器逐位一致。

运行：python3 tests/tools/test_ckpt_spec.py --spec NAME --exe PATH
"""

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "tools"))

import ckpt_synth  # noqa: E402
from tools import ckpt_lib  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--exe", required=True, action="append")
    args = parser.parse_args()
    spec = ckpt_lib.load_spec(args.spec)
    with tempfile.TemporaryDirectory(prefix=f"ckpt-synth-{spec.NAME}-") as scratch:
        overrides = spec.synthetic(spec.TEST_SHAPE) if hasattr(spec, "synthetic") else None
        checkpoint = ckpt_synth.write_checkpoint(Path(scratch) / "ckpt",
                                                 spec.layout(spec.TEST_SHAPE), overrides)
        report = ckpt_lib.check(spec, checkpoint, args.exe, getattr(spec, "TEST_STEPS", None),
                                test_shape=True, workdir=Path(scratch) / "work")
    print(f"{spec.NAME}: PASS {report['comparisons']} comparisons in {report['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
