#!/usr/bin/env python3
"""真实权重对照入口：`python3 tools/ckpt_check.py <spec> --checkpoint DIR --exe PATH [...]`。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import ckpt_lib  # noqa: E402

if __name__ == "__main__":
    sys.exit(ckpt_lib.main())
