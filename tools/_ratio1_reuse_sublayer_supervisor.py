"""P0066 narrow process-group supervisor.

The supervisor owns one worker process group.  Its only job is to enforce a
wall-clock deadline over the entire group (including a Python oracle, offline
conversion children, and executor children), to clean up any surviving
grandchild rather than report success, and to retain the worker's phase
timeline.  It is deliberately independent of the checkpoint tool so a fake
worker can exercise both "parent ignores TERM" and "parent exits but grandchild
ignores TERM" paths.
"""

import argparse
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


DEFAULT_TIMEOUT = 15 * 60
TERM_GRACE = 5.0
_POLL_SECONDS = 0.02


def _remember_lines(stream, sink, timeline, prefix, started):
    try:
        while True:
            raw = stream.readline()
            if not raw:
                break
            text = raw.decode("utf-8", errors="backslashreplace")
            sink.append(text)
            stripped = text.rstrip("\r\n")
            marker = prefix + " phase="
            if stripped.startswith(marker):
                fields = stripped[len(marker):].split()
                detail = dict(item.split("=", 1) for item in fields[1:] if "=" in item)
                phase = fields[0]
                timeline.append({
                    "offset_seconds": round(time.monotonic() - started, 6),
                    "phase": phase,
                    "line": stripped,
                    **{key: detail[key] for key in ("event", "role", "position", "boundary")
                       if key in detail},
                })
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _set_subreaper():
    """Adopt orphaned grandchildren in the isolated supervisor process only."""
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
    except (OSError, AttributeError):
        pass


def _reap_adopted(pgid):
    """Reap adopted processes that remain in the worker's process group."""
    while True:
        try:
            pid, _ = os.waitpid(-pgid, os.WNOHANG)
        except (ChildProcessError, OSError):
            return
        if pid == 0:
            return


def _live_group_exists(pgid):
    """Return whether a non-zombie process remains in the group."""
    proc = Path("/proc")
    if not proc.is_dir():
        return _group_exists(pgid)
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        close = stat.rfind(")")
        fields = stat[close + 2:].split() if close >= 0 else []
        if len(fields) < 3:
            continue
        state, pgrp = fields[0], fields[2]
        if state != "Z" and pgrp == str(pgid):
            return True
    return False


def _signal_group(pgid, number):
    try:
        os.killpg(pgid, number)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return False


def _group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_group_gone(pgid, seconds, reap):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if reap:
            _reap_adopted(pgid)
        if not _live_group_exists(pgid):
            if reap:
                _reap_adopted(pgid)
            return True
        time.sleep(_POLL_SECONDS)
    if reap:
        _reap_adopted(pgid)
    return not _live_group_exists(pgid)


def _stop_group(pgid, term_grace, reap):
    """TERM the group; always KILL after the grace even if the leader exited."""
    _signal_group(pgid, signal.SIGTERM)
    if _wait_group_gone(pgid, term_grace, reap):
        return {"term_sent": True, "kill_sent": False, "group_gone": True}
    _signal_group(pgid, signal.SIGKILL)
    gone = _wait_group_gone(pgid, term_grace, reap)
    return {"term_sent": True, "kill_sent": True, "group_gone": gone}


def _number(value, name, *, allow_zero=False):
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) < (0 if allow_zero else 1e-12)):
        requirement = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {requirement} number")
    return float(value)


def run_supervised(command, timeout_seconds=DEFAULT_TIMEOUT, *, env=None,
                   cwd=None, phase_prefix="P0066", term_grace=TERM_GRACE,
                   stdin=None, subreaper=False):
    """Run one worker process group under a hard deadline.

    Returns captured stdout/stderr, the leader's return code, wall time, timeout
    and leaked-group flags, and timestamped ``<prefix> phase=...`` lines.  On
    timeout the whole group receives SIGTERM and then SIGKILL after
    ``term_grace`` even if the group leader already exited.  A successful leader
    that leaves a surviving background process group is killed and reported as a
    leak, never as a clean pass.
    """
    timeout_seconds = (None if timeout_seconds is None
                       else _number(timeout_seconds, "timeout_seconds"))
    term_grace = _number(term_grace, "term_grace", allow_zero=True)
    if subreaper:
        _set_subreaper()
    started = time.monotonic()
    process = subprocess.Popen(
        [str(item) for item in command],
        stdin=subprocess.DEVNULL if stdin is None else stdin,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd,
        env=env, start_new_session=True,
    )
    pgid = process.pid
    stdout, stderr, timeline = [], [], []
    readers = (
        threading.Thread(
            target=_remember_lines,
            args=(process.stdout, stdout, timeline, phase_prefix, started),
            daemon=True),
        threading.Thread(
            target=_remember_lines,
            args=(process.stderr, stderr, timeline, phase_prefix, started),
            daemon=True),
    )
    for reader in readers:
        reader.start()
    timed_out = False
    cleanup = None
    leaked_children = False
    try:
        if timeout_seconds is None:
            process.wait()
        else:
            process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
    if timed_out:
        cleanup = _stop_group(pgid, term_grace, subreaper)
        try:
            process.wait(timeout=term_grace)
        except subprocess.TimeoutExpired:
            _signal_group(pgid, signal.SIGKILL)
            try:
                process.wait(timeout=term_grace)
            except subprocess.TimeoutExpired:
                pass
        leaked_children = True
    else:
        if _live_group_exists(pgid):
            cleanup = _stop_group(pgid, term_grace, subreaper)
            leaked_children = True
    for reader in readers:
        reader.join(timeout=max(term_grace, _POLL_SECONDS))
    if any(reader.is_alive() for reader in readers):
        leaked_children = True
        _signal_group(pgid, signal.SIGKILL)
        for reader in readers:
            reader.join(timeout=_POLL_SECONDS)
    if subreaper:
        _reap_adopted(pgid)
    elapsed = round(time.monotonic() - started, 6)
    active = []
    completed = None
    for item in timeline:
        if item.get("event") == "begin":
            active.append(item)
        elif item.get("event") in ("end", "error"):
            for index in range(len(active) - 1, -1, -1):
                if all(active[index].get(key) == item.get(key)
                       for key in ("phase", "role", "position", "boundary")):
                    del active[index]
                    break
            if item["event"] == "end":
                completed = item["phase"]
    return {
        "argv": [str(item) for item in command],
        "returncode": process.returncode,
        "timed_out": timed_out,
        "leaked_children": leaked_children,
        "cleanup": cleanup,
        "group_gone": not _live_group_exists(pgid),
        "elapsed_seconds": elapsed,
        "stdout": "".join(stdout),
        "stderr": "".join(stderr),
        "phase_timeline": timeline,
        "last_phase": timeline[-1]["phase"] if timeline else None,
        "active_phase": active[-1]["phase"] if active else None,
        "active_detail": active[-1] if active else None,
        "last_completed_phase": completed,
        "signal": (-process.returncode
                   if process.returncode is not None and process.returncode < 0
                   else None),
    }


def _split_timeout(argv):
    timeout = DEFAULT_TIMEOUT
    rest = []
    index = 0
    while index < len(argv):
        item = argv[index]
        if item == "--timeout":
            if index + 1 >= len(argv):
                raise SystemExit("--timeout requires a value")
            timeout = float(argv[index + 1])
            index += 2
            continue
        if item.startswith("--timeout="):
            timeout = float(item.split("=", 1)[1])
            index += 1
            continue
        rest.append(item)
        index += 1
    return timeout, rest


def main(argv=None):
    """Fake-worker-testable outer entry: --timeout S -- command ..."""
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--term-grace", type=float, default=TERM_GRACE)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a worker command is required after --")
    try:
        result = run_supervised(
            command, args.timeout, term_grace=args.term_grace, subreaper=True)
    except ValueError as error:
        print(f"RESULT FAIL argument: {error}", file=sys.stderr)
        return 2
    sys.stdout.write(result["stdout"])
    sys.stdout.flush()
    sys.stderr.write(result["stderr"])
    if result["timed_out"]:
        last = result["last_phase"] or "unknown"
        print(f"P0066 SUPERVISOR TIMEOUT phase={last} "
              f"elapsed={result['elapsed_seconds']}s",
              file=sys.stderr, flush=True)
        return 124
    if result["leaked_children"]:
        print(f"P0066 SUPERVISOR LEAKED CHILD GROUP "
              f"elapsed={result['elapsed_seconds']}s",
              file=sys.stderr, flush=True)
        return 1
    return 0 if result["returncode"] == 0 else result["returncode"]


if __name__ == "__main__":
    sys.exit(main())
