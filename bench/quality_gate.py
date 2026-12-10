#!/usr/bin/env python3
"""D0062 Tier B2 automated quality gate comparing baseline vs candidate runner envs."""

import argparse
import array
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.runner_client import RunnerClient, RunnerError  # noqa: E402
from tools import text_codec as codec  # noqa: E402

DEFAULT_MANIFEST = ROOT / "bench" / "prompts" / "manifest.json"
DEFAULT_THRESHOLDS = {
    "min_greedy_agreement": 0.95,
    "min_top1_agreement": 0.95,
    "max_abs_error": 0.5,
    "max_rel_error": 0.25,
    "min_cosine_similarity": 0.999,
    "max_nll_delta": 0.05,
    "max_ppl_delta": None,
    "max_ppl_rel_delta": 0.05,
    "min_needle_retention": 1.0,
    "min_dsml_retention": 1.0,
    "min_needle_hit_rate": None,
    "min_dsml_valid_rate": None,
}


class GateError(Exception):
    """Input, manifest, or runner execution failure."""


@dataclass(frozen=True)
class PromptCase:
    entry: dict
    raw_text: str
    prompt_ids: list[int]
    original_prompt_tokens: int
    truncated: bool


def _read_json_unique(raw: str) -> object:
    def unique(pairs):
        out = dict(pairs)
        if len(out) != len(pairs):
            raise GateError("duplicate JSON key")
        return out

    try:
        return json.loads(raw, object_pairs_hook=unique)
    except ValueError as error:
        raise GateError(f"invalid JSON: {error}") from error


def _split_csv_args(values: list[str] | None) -> list[str]:
    if not values:
        return []
    items: list[str] = []
    for raw in values:
        for part in raw.split(","):
            part = part.strip()
            if part:
                items.append(part)
    return items


def parse_env_spec(raw: str | None) -> dict[str, str]:
    """Parse an env override from JSON object string, .json file, or K=V pairs."""
    if raw is None or not raw.strip():
        return {}
    text = raw.strip()
    candidate_path = Path(text)
    if text.endswith(".json") and candidate_path.is_file():
        data = _read_json_unique(candidate_path.read_text(encoding="utf-8"))
    elif text.startswith("{"):
        data = _read_json_unique(text)
    else:
        data = {}
        for pair in text.split(","):
            pair = pair.strip()
            if not pair:
                continue
            if "=" not in pair:
                raise GateError(f"invalid env entry {pair!r}; expected KEY=VALUE")
            key, val = pair.split("=", 1)
            data[key.strip()] = val.strip()
    if not isinstance(data, dict):
        raise GateError("env specification must be a JSON object or KEY=VALUE pairs")
    parsed: dict[str, str] = {}
    for key, val in data.items():
        if not isinstance(key, str) or not key:
            raise GateError(f"invalid env key: {key!r}")
        if not isinstance(val, (str, int, float, bool)):
            raise GateError(f"invalid env value for {key}: {val!r}")
        parsed[key] = str(val)
    return parsed


def parse_thresholds(raw: str | None) -> dict:
    """Merge optional JSON threshold overrides onto D0062 Tier B2 defaults."""
    thresholds = dict(DEFAULT_THRESHOLDS)
    if raw is None or not raw.strip():
        return thresholds
    text = raw.strip()
    path = Path(text)
    if not text.startswith("{") and path.is_file():
        data = _read_json_unique(path.read_text(encoding="utf-8"))
    else:
        data = _read_json_unique(text)
    if not isinstance(data, dict):
        raise GateError("--thresholds must be a JSON object or JSON file path")
    unknown = set(data) - set(DEFAULT_THRESHOLDS)
    if unknown:
        raise GateError(f"unknown threshold keys: {sorted(unknown)}")
    for key, val in data.items():
        if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))
                                or not math.isfinite(float(val))):
            raise GateError(f"threshold {key} must be null or a finite number")
        thresholds[key] = None if val is None else float(val)
    return thresholds


def load_and_verify_manifest(manifest_path: Path, tokenizer, *,
                             categories: list[str], prompt_ids_filter: list[str],
                             max_prompt_tokens: int | None) -> tuple[dict, list[PromptCase]]:
    """Verify frozen manifest & SHA-256 digests, filter, and encode prompts."""
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise GateError(f"manifest not found or symlink: {manifest_path}")
    manifest_dir = manifest_path.parent
    manifest = _read_json_unique(manifest_path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict)
            or manifest.get("schema") != "df.bench.prompts.manifest/1"
            or type(manifest.get("version")) is not int
            or manifest["version"] != 1
            or not isinstance(manifest.get("prompts"), list)):
        raise GateError("invalid prompt manifest header")

    vocab = tokenizer.get_vocab_size()
    cases: list[PromptCase] = []
    seen_ids: set[str] = set()
    for entry in manifest["prompts"]:
        if not isinstance(entry, dict):
            raise GateError("manifest prompt entry must be an object")
        for req in ("id", "category", "path", "format", "bytes", "sha256",
                    "codec_options", "expected_checks"):
            if req not in entry:
                raise GateError(f"manifest entry missing {req}")
        pid = entry["id"]
        if not isinstance(pid, str) or pid in seen_ids:
            raise GateError(f"duplicate or invalid prompt id: {pid!r}")
        seen_ids.add(pid)
        rel_path = Path(entry["path"])
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise GateError(f"unsafe prompt path: {entry['path']!r}")
        file_path = manifest_dir / rel_path
        if not file_path.exists() or file_path.is_symlink() or not file_path.is_file():
            raise GateError(f"missing or non-regular prompt file: {file_path}")
        if file_path.resolve().parent != manifest_dir:
            raise GateError(f"prompt path escapes manifest directory: {file_path}")

        raw_bytes = file_path.read_bytes()
        if len(raw_bytes) != entry["bytes"]:
            raise GateError(f"{pid}: byte count mismatch ({len(raw_bytes)} != {entry['bytes']})")
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest != entry["sha256"]:
            raise GateError(f"{pid}: SHA-256 mismatch ({digest} != {entry['sha256']})")
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise GateError(f"{pid}: invalid UTF-8: {error}") from error

        if categories and entry["category"] not in categories:
            continue
        if prompt_ids_filter and pid not in prompt_ids_filter:
            continue

        fmt = entry["format"]
        opts = entry["codec_options"]
        if fmt == "raw_text":
            encoded = codec.encode_text(tokenizer, raw_text)
        elif fmt == "chat_messages":
            messages, defaults = codec.messages_from_json(_read_json_unique(raw_text))
            merged_opts = dict(defaults)
            merged_opts.update(opts)
            encoded = codec.encode_chat(tokenizer, messages, **merged_opts)
        else:
            raise GateError(f"{pid}: unsupported prompt format {fmt!r}")

        if not encoded:
            raise GateError(f"{pid}: encoded prompt is empty")
        if any(not 0 <= tid < vocab for tid in encoded):
            raise GateError(f"{pid}: prompt token outside tokenizer vocabulary")
        original_len = len(encoded)
        truncated = False
        if max_prompt_tokens is not None and len(encoded) > max_prompt_tokens:
            encoded = encoded[:max_prompt_tokens]
            truncated = True
        cases.append(PromptCase(
            entry=entry, raw_text=raw_text, prompt_ids=encoded,
            original_prompt_tokens=original_len, truncated=truncated,
        ))

    if prompt_ids_filter:
        missing_ids = sorted(set(prompt_ids_filter) - {c.entry["id"] for c in cases})
        if missing_ids:
            raise GateError(f"unknown prompt id(s): {missing_ids}")
    if categories:
        found_cats = {c.entry["category"] for c in cases}
        missing_cats = sorted(set(categories) - found_cats)
        if missing_cats:
            raise GateError(f"no prompts matched categories: {missing_cats}")
    if not cases:
        raise GateError("no prompts selected for evaluation")
    return manifest, cases


def _repo_metadata() -> dict:
    version_path = ROOT / "VERSION"
    version_base = version_path.read_text(encoding="utf-8").strip() if version_path.is_file() else "unknown"
    git_sha = ""
    dirty = False
    try:
        git_sha = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=normal"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(status)
    except (OSError, subprocess.SubprocessError):
        pass
    version = f"{version_base}+dirty" if dirty else version_base
    return {"version": version, "version_base": version_base, "git_sha": git_sha, "dirty": dirty}


def _hardware_info() -> dict:
    cpu_model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem_total_kib = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kib = int(line.split()[1])
                break
    except (OSError, ValueError):
        pass
    affinity_cpus = None
    try:
        affinity_cpus = len(os.sched_getaffinity(0))
    except OSError:
        pass
    return {
        "hostname": platform.node(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_count_online": os.cpu_count(),
        "cpu_count_affinity": affinity_cpus,
        "mem_total_kib": mem_total_kib,
    }


def _last_logits_vector(prompt_result: dict, vocab: int):
    last = None
    for vec in _iter_logits_vectors(prompt_result, vocab):
        last = vec
    return last


def _compute_continuation_nll(
    client,
    *,
    side_name: str,
    idx: int,
    pid: str,
    prompt_ids: list[int],
    continuation_nll_tokens: int,
    logits_start_step: int,
    replay_window: int,
    inline_logits: list[list[float]] | None,
    logits_path: Path | None,
    runner_vocab: int,
    work_dir: Path,
) -> tuple[float, int, int]:
    """Compute post-warmup teacher-forced continuation NLL on the tail k tokens."""
    if continuation_nll_tokens <= 0 or len(prompt_ids) <= continuation_nll_tokens:
        return 0.0, 0, 0
    cont_nll_sum = 0.0
    cont_nll_count = 0
    cont_non_finite = 0
    k = continuation_nll_tokens
    p_len = len(prompt_ids)
    if logits_start_step == 0:
        start_nll = p_len - 1 - k
        for step_off, vec in enumerate(_iter_logits_vectors(
            {"inline_logits": inline_logits or None,
             "logits_path": logits_path if (logits_path is not None and logits_path.is_file()) else None},
            runner_vocab,
        )):
            if start_nll <= step_off < p_len - 1:
                nll_i = _step_nll(vec, prompt_ids[step_off + 1])
                if math.isfinite(nll_i):
                    cont_nll_sum += nll_i
                    cont_nll_count += 1
                else:
                    cont_non_finite += 1
        return cont_nll_sum, cont_nll_count, cont_non_finite

    if client is None:
        raise GateError(f"runner client required to compute CED continuation NLL for {pid}")
    prefix_ids = prompt_ids[:-k]
    cont_ids = prompt_ids[-k:]
    nll_p_path = work_dir / f"{side_name}_{idx}_{pid}_nll_p.logits.bin"
    for _ in client.generate_stream(
        f"qg-nllp-{side_name}-{idx}",
        prefix_ids,
        0,
        sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
        stop_token_ids=[],
        reset=True,
        include_prompt_steps=False,
        extensions={"logits": {"path": str(nll_p_path)}},
    ):
        pass
    prev_vec = _last_logits_vector(
        {"inline_logits": None, "logits_path": nll_p_path}, runner_vocab
    )
    step_chunk = replay_window if replay_window > 0 else len(cont_ids)
    cont_pos = 0
    chunk_idx = 0
    while cont_pos < len(cont_ids):
        chunk = cont_ids[cont_pos:cont_pos + step_chunk]
        if prev_vec is not None:
            nll0 = _step_nll(prev_vec, chunk[0])
            if math.isfinite(nll0):
                cont_nll_sum += nll0
                cont_nll_count += 1
            else:
                cont_non_finite += 1
        nll_c_path = work_dir / f"{side_name}_{idx}_{pid}_nll_c{chunk_idx}.logits.bin"
        c_done = None
        for event in client.generate_stream(
            f"qg-nllc-{side_name}-{idx}-{chunk_idx}",
            chunk,
            0,
            sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
            stop_token_ids=[],
            reset=False,
            include_prompt_steps=False,
            extensions={"logits": {"path": str(nll_c_path)}},
        ):
            if event["type"] == "done":
                c_done = event
        c_ext = (
            ((c_done or {}).get("metrics") or {})
            .get("extensions", {})
            .get("logits", {})
        )
        c_start = int(c_ext.get("start_step", 0))
        prev_vec = None
        for step_off, vec in enumerate(_iter_logits_vectors(
            {"inline_logits": None, "logits_path": nll_c_path}, runner_vocab
        )):
            prev_vec = vec
            c_pos = c_start + step_off
            if c_pos + 1 < len(chunk):
                nll_i = _step_nll(vec, chunk[c_pos + 1])
                if math.isfinite(nll_i):
                    cont_nll_sum += nll_i
                    cont_nll_count += 1
                else:
                    cont_non_finite += 1
        cont_pos += len(chunk)
        chunk_idx += 1
    return cont_nll_sum, cont_nll_count, cont_non_finite


def _run_side(side_name: str, *, runner: str, checkpoint: str, engram_tables: str,
              tokenizer, cases: list[PromptCase], max_new_tokens: int,
              capacity: int, env_overrides: dict[str, str],
              work_dir: Path, continuation_nll_tokens: int = 0,
              precomputed_prompts: dict[str, dict] | None = None) -> dict:
    """Execute all selected prompts on one environment side using persistent stdio + logits."""
    side_env = os.environ.copy()
    side_env.update(env_overrides)
    eos_id = tokenizer.token_to_id(codec.EOS_TOKEN)
    vocab = tokenizer.get_vocab_size()
    stop_ids = [eos_id] if eos_id is not None and 0 <= eos_id < vocab else []
    reused = precomputed_prompts or {}
    pending_cases = [(idx, case) for idx, case in enumerate(cases) if case.entry["id"] not in reused]

    results: dict[str, dict] = {}
    ready: dict = {}
    runner_vocab = vocab
    has_logits_ext = True

    for case in cases:
        pid = case.entry["id"]
        if pid in reused:
            entry = dict(reused[pid])
            if isinstance(entry.get("logits_path"), str):
                entry["logits_path"] = Path(entry["logits_path"])
            if not ready and isinstance(entry.get("ready"), dict):
                ready = dict(entry["ready"])
                runner_vocab = int(ready.get("vocabulary", runner_vocab))
            results[pid] = entry

    if pending_cases:
        client = RunnerClient(runner, checkpoint, engram_tables, capacity, env=side_env)
        try:
            ready = client.ready or {}
            runner_vocab = int(ready.get("vocabulary", vocab))
            caps = ready.get("capabilities") or {}
            exts = caps.get("extensions")
            has_logits_ext = isinstance(exts, (list, tuple, set)) and "logits" in exts

            for idx, case in pending_cases:
                pid = case.entry["id"]
                logits_path = work_dir / f"{side_name}_{idx}_{pid}.logits.bin"
                inline_logits: list[list[float]] = []
                output_ids: list[int] = []
                done_event: dict | None = None
                req_ext = {"logits": {"path": str(logits_path)}} if has_logits_ext else None
                for event in client.generate_stream(
                    f"qg-{side_name}-{idx}",
                    case.prompt_ids,
                    max_new_tokens,
                    sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
                    stop_token_ids=stop_ids,
                    reset=True,
                    include_prompt_steps=has_logits_ext,
                    extensions=req_ext,
                ):
                    if event["type"] == "token":
                        if "generated_index" in event:
                            output_ids.append(int(event["output_token_id"]))
                        if has_logits_ext:
                            if "logits" in event:
                                inline_logits.append([float(x) for x in event["logits"]])
                            elif "logits_bits" in event:
                                inline_logits.append([
                                    struct.unpack("<f", struct.pack("<I", int(b)))[0]
                                    for b in event["logits_bits"]
                                ])
                    elif event["type"] == "done":
                        done_event = event

                ext_logits = (
                    ((done_event or {}).get("metrics") or {})
                    .get("extensions", {})
                    .get("logits", {})
                )
                logits_start_step = int(ext_logits.get("start_step", 0))
                ced_meta = ((done_event or {}).get("metrics") or {}).get("ced_prefill") or {}
                replay_window = int(ced_meta.get("replay_window", 0))
                cont_nll_sum, cont_nll_count, cont_non_finite = (0.0, 0, 0)
                if has_logits_ext:
                    cont_nll_sum, cont_nll_count, cont_non_finite = _compute_continuation_nll(
                        client,
                        side_name=side_name,
                        idx=idx,
                        pid=pid,
                        prompt_ids=case.prompt_ids,
                        continuation_nll_tokens=continuation_nll_tokens,
                        logits_start_step=logits_start_step,
                        replay_window=replay_window,
                        inline_logits=inline_logits or None,
                        logits_path=logits_path,
                        runner_vocab=runner_vocab,
                        work_dir=work_dir,
                    )

                results[pid] = {
                    "output_token_ids": output_ids,
                    "finish_reason": done_event.get("finish_reason") if done_event else "unknown",
                    "metrics": done_event.get("metrics", {}) if done_event else {},
                    "logits_path": logits_path if (has_logits_ext and logits_path.is_file()) else None,
                    "inline_logits": inline_logits if inline_logits else None,
                    "logits_start_step": logits_start_step,
                    "continuation_nll_sum": cont_nll_sum,
                    "continuation_nll_count": cont_nll_count,
                    "continuation_non_finite": cont_non_finite,
                }
        except RunnerError as error:
            raise GateError(f"{side_name} runner failed: {error}") from error
        finally:
            client.close()

    transport = "stdio_extension" if has_logits_ext else "cli_logits_fallback"
    if not has_logits_ext:
        for idx, case in pending_cases:
            pid = case.entry["id"]
            logits_path = work_dir / f"{side_name}_{idx}_{pid}.logits.bin"
            gen_steps = max(0, len(results[pid]["output_token_ids"]) - 1)
            cmd = [
                str(runner),
                "--checkpoint", str(checkpoint),
                "--engram-tables", str(engram_tables),
                "--tokens", codec.format_ids(case.prompt_ids, fmt="csv"),
                "--capacity", str(capacity),
                "--generate", str(gen_steps),
                "--logits", str(logits_path),
            ]
            if stop_ids:
                cmd.extend(["--stop-token-id", ",".join(str(x) for x in stop_ids)])
            proc = subprocess.run(cmd, env=side_env, capture_output=True, text=True, encoding="utf-8")
            if proc.returncode != 0:
                raise GateError(
                    f"{side_name} CLI --logits failed for {pid} (rc={proc.returncode}): "
                    f"{proc.stderr.strip()}"
                )
            results[pid]["logits_path"] = logits_path

    return {
        "ready": ready,
        "vocab": runner_vocab,
        "logits_transport": transport,
        "prompts": results,
    }


def _iter_logits_vectors(prompt_result: dict, vocab: int):
    """Yield float32 vectors step-by-step from inline logits or a binary logits file."""
    if prompt_result["inline_logits"] is not None:
        for vec in prompt_result["inline_logits"]:
            yield vec
        return
    path = prompt_result["logits_path"]
    if path is None or not path.is_file():
        raise GateError(f"missing logits output file: {path}")
    step_bytes = vocab * 4
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(step_bytes)
            if not chunk:
                break
            if len(chunk) != step_bytes:
                raise GateError(f"truncated logits file {path}: got {len(chunk)} bytes, expected {step_bytes}")
            arr = array.array("f")
            arr.frombytes(chunk)
            if sys.byteorder != "little":
                arr.byteswap()
            yield arr


def _argmax_tie_lowest(vec) -> int:
    best_idx = 0
    best_val = vec[0]
    for idx in range(1, len(vec)):
        val = vec[idx]
        if val > best_val:
            best_val = val
            best_idx = idx
    return best_idx


def _step_nll(vec, target_id: int) -> float:
    """Stable float64 cross-entropy -log_softmax(vec)[target_id]."""
    max_val = max(vec)
    if not math.isfinite(max_val):
        return math.nan
    sum_exp = 0.0
    for val in vec:
        sum_exp += math.exp(float(val) - float(max_val))
    log_z = float(max_val) + math.log(sum_exp)
    return log_z - float(vec[target_id])


def _compare_logits_vectors(b_vec, c_vec) -> tuple[float, float, float, int, bool]:
    """Compare one pair of logits vectors: (max_abs, max_rel, cosine, non_finite, top1_match)."""
    max_abs = 0.0
    max_rel = 0.0
    dot = 0.0
    norm_b = 0.0
    norm_c = 0.0
    non_finite = 0
    for bv, cv in zip(b_vec, c_vec):
        bf = float(bv)
        cf = float(cv)
        if not (math.isfinite(bf) and math.isfinite(cf)):
            non_finite += 1
            continue
        diff = abs(cf - bf)
        if diff > max_abs:
            max_abs = diff
        rel = diff / max(abs(bf), 1e-6)
        if rel > max_rel:
            max_rel = rel
        dot += bf * cf
        norm_b += bf * bf
        norm_c += cf * cf

    if max_abs == 0.0 and non_finite == 0:
        cosine = 1.0
    elif norm_b == 0.0 and norm_c == 0.0:
        cosine = 1.0
    elif norm_b == 0.0 or norm_c == 0.0:
        cosine = 0.0
    else:
        cosine = max(-1.0, min(1.0, dot / (math.sqrt(norm_b) * math.sqrt(norm_c))))
    top1_match = (_argmax_tie_lowest(b_vec) == _argmax_tie_lowest(c_vec)) if non_finite == 0 else False
    return max_abs, max_rel, cosine, non_finite, top1_match


def _check_dsml(tokenizer, output_ids: list[int], entry: dict) -> tuple[bool, str | None, int]:
    raw_text = codec.decode_ids(tokenizer, output_ids, skip_special_tokens=False)
    thinking_mode = entry["codec_options"].get("thinking_mode", "thinking")
    try:
        parsed = codec.parse_completion(raw_text, thinking_mode=thinking_mode)
    except codec.CodecError as error:
        return False, f"{error.code}: {error.detail}", 0
    calls = parsed.get("tool_calls", [])
    if entry["expected_checks"].get("expect_dsml_tools") and not calls:
        return False, "no tool calls parsed", 0
    return True, None, len(calls)


def evaluate_gate(cases: list[PromptCase], tokenizer, baseline: dict, candidate: dict,
                  thresholds: dict) -> dict:
    """Compute Tier B2 metrics and evaluate PASS/FAIL thresholds."""
    if baseline["vocab"] != candidate["vocab"]:
        raise GateError(f"vocabulary mismatch: {baseline['vocab']} != {candidate['vocab']}")
    vocab = baseline["vocab"]

    total_greedy_tokens = 0
    matched_greedy_tokens = 0
    total_logits_steps = 0
    top1_matches = 0
    max_abs_error = 0.0
    max_rel_error = 0.0
    min_cosine = 1.0
    cosine_sum = 0.0
    non_finite_count = 0

    nll_tokens = 0
    b_nll_sum = 0.0
    c_nll_sum = 0.0

    needle_prompts = 0
    b_needle_hits = 0
    c_needle_hits = 0

    dsml_prompts = 0
    b_dsml_valid = 0
    c_dsml_valid = 0

    prompt_reports: list[dict] = []

    for case in cases:
        pid = case.entry["id"]
        cat = case.entry["category"]
        checks = case.entry["expected_checks"]
        b_res = baseline["prompts"][pid]
        c_res = candidate["prompts"][pid]

        b_out = b_res["output_token_ids"]
        c_out = c_res["output_token_ids"]
        compared_out = max(len(b_out), len(c_out))
        matched_out = sum(
            1 for idx in range(min(len(b_out), len(c_out))) if b_out[idx] == c_out[idx]
        )
        total_greedy_tokens += compared_out
        matched_greedy_tokens += matched_out

        # Align logits steps while prompt/generated input history is identical.
        p_len = len(case.prompt_ids)
        aligned_limit = p_len
        for idx in range(min(len(b_out), len(c_out))):
            if b_out[idx] != c_out[idx]:
                break
            aligned_limit += 1

        p_steps = 0
        p_top1 = 0
        p_max_abs = 0.0
        p_max_rel = 0.0
        p_min_cos = 1.0
        p_non_finite = 0
        p_b_nll = 0.0
        p_c_nll = 0.0
        p_nll_count = 0

        b_start = int(b_res.get("logits_start_step", 0))
        c_start = int(c_res.get("logits_start_step", 0))
        common_start = max(b_start, c_start)
        b_iter = _iter_logits_vectors(b_res, vocab)
        c_iter = _iter_logits_vectors(c_res, vocab)
        for _ in range(common_start - b_start):
            next(b_iter, None)
        for _ in range(common_start - c_start):
            next(c_iter, None)
        for offset, (bv, cv) in enumerate(zip(b_iter, c_iter)):
            step_idx = common_start + offset
            if step_idx + 1 < p_len:
                target = case.prompt_ids[step_idx + 1]
                bn = _step_nll(bv, target)
                cn = _step_nll(cv, target)
                if math.isfinite(bn) and math.isfinite(cn):
                    p_b_nll += bn
                    p_c_nll += cn
                    p_nll_count += 1
                else:
                    p_non_finite += 1
            if step_idx >= aligned_limit:
                continue
            s_abs, s_rel, s_cos, s_nf, s_top1 = _compare_logits_vectors(bv, cv)
            p_steps += 1
            if s_top1:
                p_top1 += 1
            if s_abs > p_max_abs:
                p_max_abs = s_abs
            if s_rel > p_max_rel:
                p_max_rel = s_rel
            if s_cos < p_min_cos:
                p_min_cos = s_cos
            p_non_finite += s_nf
            cosine_sum += s_cos

        nll_source = "prompt"
        b_cont_cnt = int(b_res.get("continuation_nll_count", 0))
        c_cont_cnt = int(c_res.get("continuation_nll_count", 0))
        p_non_finite += int(b_res.get("continuation_non_finite", 0)) + int(
            c_res.get("continuation_non_finite", 0)
        )
        if p_nll_count == 0 and (b_cont_cnt > 0 or c_cont_cnt > 0):
            if b_cont_cnt != c_cont_cnt:
                raise GateError(
                    f"continuation NLL token count mismatch for {pid}: "
                    f"{b_cont_cnt} != {c_cont_cnt}"
                )
            p_b_nll = float(b_res["continuation_nll_sum"])
            p_c_nll = float(c_res["continuation_nll_sum"])
            p_nll_count = b_cont_cnt
            nll_source = "continuation"

        total_logits_steps += p_steps
        top1_matches += p_top1
        max_abs_error = max(max_abs_error, p_max_abs)
        max_rel_error = max(max_rel_error, p_max_rel)
        if p_steps > 0:
            min_cosine = min(min_cosine, p_min_cos)
        non_finite_count += p_non_finite
        nll_tokens += p_nll_count
        b_nll_sum += p_b_nll
        c_nll_sum += p_c_nll

        b_text = codec.decode_ids(tokenizer, b_out, skip_special_tokens=True)
        c_text = codec.decode_ids(tokenizer, c_out, skip_special_tokens=True)
        entry_report: dict = {
            "id": pid,
            "category": cat,
            "prompt_tokens": p_len,
            "original_prompt_tokens": case.original_prompt_tokens,
            "truncated": case.truncated,
            "logits_start_step": common_start,
            "nll_source": nll_source if p_nll_count else None,
            "baseline_output_tokens": b_out,
            "candidate_output_tokens": c_out,
            "greedy_agreement_rate": matched_out / compared_out if compared_out else 1.0,
            "logits_steps_compared": p_steps,
            "top1_agreement_rate": p_top1 / p_steps if p_steps else 1.0,
            "max_abs_error": p_max_abs,
            "max_rel_error": p_max_rel,
            "min_cosine_similarity": p_min_cos if p_steps else 1.0,
            "non_finite_logits_count": p_non_finite,
            "nll_tokens": p_nll_count,
            "baseline_mean_nll": (p_b_nll / p_nll_count) if p_nll_count else None,
            "candidate_mean_nll": (p_c_nll / p_nll_count) if p_nll_count else None,
        }

        if cat == "long_context_needle":
            needle_prompts += 1
            needle = checks["needle_substring"]
            b_hit = needle in b_text
            c_hit = needle in c_text
            if b_hit:
                b_needle_hits += 1
            if c_hit:
                c_needle_hits += 1
            entry_report["needle"] = {
                "substring": needle,
                "baseline_hit": b_hit,
                "candidate_hit": c_hit,
            }

        if cat == "dsml_tool_call":
            dsml_prompts += 1
            b_ok, b_err, b_calls = _check_dsml(tokenizer, b_out, case.entry)
            c_ok, c_err, c_calls = _check_dsml(tokenizer, c_out, case.entry)
            if b_ok:
                b_dsml_valid += 1
            if c_ok:
                c_dsml_valid += 1
            entry_report["dsml"] = {
                "baseline_valid": b_ok,
                "baseline_error": b_err,
                "baseline_tool_calls": b_calls,
                "candidate_valid": c_ok,
                "candidate_error": c_err,
                "candidate_tool_calls": c_calls,
            }

        prompt_reports.append(entry_report)

    greedy_rate = matched_greedy_tokens / total_greedy_tokens if total_greedy_tokens else 1.0
    top1_rate = top1_matches / total_logits_steps if total_logits_steps else 1.0
    mean_cos = cosine_sum / total_logits_steps if total_logits_steps else 1.0

    b_mean_nll = (b_nll_sum / nll_tokens) if nll_tokens else None
    c_mean_nll = (c_nll_sum / nll_tokens) if nll_tokens else None
    nll_delta = abs(c_mean_nll - b_mean_nll) if (b_mean_nll is not None and c_mean_nll is not None) else None
    b_ppl = math.exp(min(b_mean_nll, 700.0)) if b_mean_nll is not None else None
    c_ppl = math.exp(min(c_mean_nll, 700.0)) if c_mean_nll is not None else None
    ppl_delta = abs(c_ppl - b_ppl) if (b_ppl is not None and c_ppl is not None) else None
    ppl_rel_delta = (ppl_delta / b_ppl) if (ppl_delta is not None and b_ppl and b_ppl > 0.0) else None

    b_needle_rate = (b_needle_hits / needle_prompts) if needle_prompts else None
    c_needle_rate = (c_needle_hits / needle_prompts) if needle_prompts else None
    b_dsml_rate = (b_dsml_valid / dsml_prompts) if dsml_prompts else None
    c_dsml_rate = (c_dsml_valid / dsml_prompts) if dsml_prompts else None

    failed: list[str] = []
    if non_finite_count > 0:
        failed.append(f"non_finite_logits_count={non_finite_count} > 0")
    if greedy_rate < thresholds["min_greedy_agreement"]:
        failed.append(f"greedy_agreement_rate={greedy_rate:.6f} < {thresholds['min_greedy_agreement']}")
    if top1_rate < thresholds["min_top1_agreement"]:
        failed.append(f"top1_agreement_rate={top1_rate:.6f} < {thresholds['min_top1_agreement']}")
    if max_abs_error > thresholds["max_abs_error"]:
        failed.append(f"max_abs_error={max_abs_error:.6g} > {thresholds['max_abs_error']}")
    if max_rel_error > thresholds["max_rel_error"]:
        failed.append(f"max_rel_error={max_rel_error:.6g} > {thresholds['max_rel_error']}")
    if min_cosine < thresholds["min_cosine_similarity"]:
        failed.append(f"min_cosine_similarity={min_cosine:.6f} < {thresholds['min_cosine_similarity']}")
    if nll_delta is not None and nll_delta > thresholds["max_nll_delta"]:
        failed.append(f"nll_delta={nll_delta:.6g} > {thresholds['max_nll_delta']}")
    if ppl_delta is not None and thresholds["max_ppl_delta"] is not None and ppl_delta > thresholds["max_ppl_delta"]:
        failed.append(f"perplexity_delta={ppl_delta:.6g} > {thresholds['max_ppl_delta']}")
    if ppl_rel_delta is not None and thresholds["max_ppl_rel_delta"] is not None and ppl_rel_delta > thresholds["max_ppl_rel_delta"]:
        failed.append(f"perplexity_rel_delta={ppl_rel_delta:.6g} > {thresholds['max_ppl_rel_delta']}")

    if c_needle_rate is not None:
        if thresholds["min_needle_hit_rate"] is not None and c_needle_rate < thresholds["min_needle_hit_rate"]:
            failed.append(f"candidate_needle_hit_rate={c_needle_rate:.4f} < {thresholds['min_needle_hit_rate']}")
        if b_needle_rate and c_needle_rate < b_needle_rate * thresholds["min_needle_retention"]:
            failed.append(
                f"candidate_needle_hit_rate={c_needle_rate:.4f} < baseline*retention "
                f"({b_needle_rate * thresholds['min_needle_retention']:.4f})"
            )

    if c_dsml_rate is not None:
        if thresholds["min_dsml_valid_rate"] is not None and c_dsml_rate < thresholds["min_dsml_valid_rate"]:
            failed.append(f"candidate_dsml_valid_rate={c_dsml_rate:.4f} < {thresholds['min_dsml_valid_rate']}")
        if b_dsml_rate and c_dsml_rate < b_dsml_rate * thresholds["min_dsml_retention"]:
            failed.append(
                f"candidate_dsml_valid_rate={c_dsml_rate:.4f} < baseline*retention "
                f"({b_dsml_rate * thresholds['min_dsml_retention']:.4f})"
            )

    summary = {
        "verdict": "PASS" if not failed else "FAIL",
        "failed_checks": failed,
        "prompts_evaluated": len(cases),
        "greedy_tokens_compared": total_greedy_tokens,
        "greedy_tokens_matched": matched_greedy_tokens,
        "greedy_agreement_rate": greedy_rate,
        "logits_steps_compared": total_logits_steps,
        "top1_matched": top1_matches,
        "top1_agreement_rate": top1_rate,
        "max_abs_error": max_abs_error,
        "max_rel_error": max_rel_error,
        "min_cosine_similarity": min_cosine if total_logits_steps else 1.0,
        "mean_cosine_similarity": mean_cos,
        "non_finite_logits_count": non_finite_count,
        "nll_tokens_evaluated": nll_tokens,
        "baseline_mean_nll": b_mean_nll,
        "candidate_mean_nll": c_mean_nll,
        "nll_delta": nll_delta,
        "baseline_perplexity": b_ppl,
        "candidate_perplexity": c_ppl,
        "perplexity_delta": ppl_delta,
        "perplexity_rel_delta": ppl_rel_delta,
        "needle_prompts": needle_prompts,
        "baseline_needle_hits": b_needle_hits,
        "candidate_needle_hits": c_needle_hits,
        "baseline_needle_hit_rate": b_needle_rate,
        "candidate_needle_hit_rate": c_needle_rate,
        "dsml_prompts": dsml_prompts,
        "baseline_dsml_valid": b_dsml_valid,
        "candidate_dsml_valid": c_dsml_valid,
        "baseline_dsml_valid_rate": b_dsml_rate,
        "candidate_dsml_valid_rate": c_dsml_rate,
    }
    return {"summary": summary, "prompts": prompt_reports}


def render_markdown(report: dict) -> str:
    """Format a concise Markdown summary report for bench/results archiving."""
    s = report["summary"]
    repo = report["repo"]
    hw = report["hardware"]
    lines = [
        f"# D0062 Tier B2 Quality Gate Report — {s['verdict']}",
        "",
        f"- **Version**: `{repo['version']}` (`{repo['git_sha']}`, dirty=`{repo['dirty']}`)",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Hardware**: `{hw['machine']}` / `{hw['cpu_model']}` (affinity CPUs: `{hw['cpu_count_affinity']}`)",
        f"- **Logits Transport**: baseline=`{report['baseline']['logits_transport']}`, candidate=`{report['candidate']['logits_transport']}`",
        f"- **Prompts Evaluated**: `{s['prompts_evaluated']}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Verdict | **{s['verdict']}** |",
        f"| Greedy token agreement | {s['greedy_agreement_rate']:.6f} ({s['greedy_tokens_matched']}/{s['greedy_tokens_compared']}) |",
        f"| Top-1 agreement | {s['top1_agreement_rate']:.6f} ({s['top1_matched']}/{s['logits_steps_compared']}) |",
        f"| Max abs logits error | {s['max_abs_error']:.6g} |",
        f"| Max rel logits error | {s['max_rel_error']:.6g} |",
        f"| Min cosine similarity | {s['min_cosine_similarity']:.6f} |",
        f"| Teacher-forced NLL delta | {s['nll_delta'] if s['nll_delta'] is not None else 'N/A'} |",
        f"| Perplexity delta (rel) | {s['perplexity_rel_delta'] if s['perplexity_rel_delta'] is not None else 'N/A'} |",
        f"| Needle hit rate (base / cand) | {s['baseline_needle_hit_rate']} / {s['candidate_needle_hit_rate']} |",
        f"| DSML valid rate (base / cand) | {s['baseline_dsml_valid_rate']} / {s['candidate_dsml_valid_rate']} |",
    ]
    if s["failed_checks"]:
        lines.extend(["", "## Failed Checks", ""])
        for item in s["failed_checks"]:
            lines.append(f"- `{item}`")
    lines.extend([
        "",
        "## Per-Prompt Breakdown",
        "",
        "| Prompt | Category | Tokens | Greedy Agree | Top-1 Agree | Max Abs Err | Min Cosine |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for p in report["prompts"]:
        lines.append(
            f"| `{p['id']}` | `{p['category']}` | {p['prompt_tokens']} | "
            f"{p['greedy_agreement_rate']:.4f} | {p['top1_agreement_rate']:.4f} | "
            f"{p['max_abs_error']:.6g} | {p['min_cosine_similarity']:.6f} |"
        )
    return "\n".join(lines) + "\n"


def _write_outputs(output: Path, report: dict) -> tuple[Path, Path]:
    if output.suffix == ".json":
        json_path = output
        md_path = output.with_suffix(".md")
    elif output.suffix == ".md":
        md_path = output
        json_path = output.with_suffix(".json")
    else:
        output.mkdir(parents=True, exist_ok=True)
        json_path = output / "report.json"
        md_path = output / "report.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runner", "checkpoint", "engram-tables", "tokenizer"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--categories", action="append")
    parser.add_argument("--prompt-ids", action="append")
    parser.add_argument("--max-prompt-tokens", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--continuation-nll-tokens", type=int, default=0)
    parser.add_argument("--baseline-env", default="{}")
    parser.add_argument("--candidate-env", default="{}")
    parser.add_argument("--thresholds")
    parser.add_argument("--output")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    precomputed_baseline: dict[str, dict] | None = None,
    precomputed_candidate: dict[str, dict] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.max_prompt_tokens is not None and args.max_prompt_tokens < 1:
            raise GateError("--max-prompt-tokens must be >= 1")
        if args.max_new_tokens < 1:
            raise GateError("--max-new-tokens must be >= 1")
        if args.capacity is not None and args.capacity < 1:
            raise GateError("--capacity must be >= 1")
        if args.continuation_nll_tokens < 0:
            raise GateError("--continuation-nll-tokens must be >= 0")

        baseline_env = parse_env_spec(args.baseline_env)
        candidate_env = parse_env_spec(args.candidate_env)
        thresholds = parse_thresholds(args.thresholds)
        categories = _split_csv_args(args.categories)
        prompt_ids_filter = _split_csv_args(args.prompt_ids)

        tokenizer = codec.load_tokenizer(args.tokenizer)
        manifest, cases = load_and_verify_manifest(
            Path(args.manifest), tokenizer,
            categories=categories,
            prompt_ids_filter=prompt_ids_filter,
            max_prompt_tokens=args.max_prompt_tokens,
        )
        needed_capacity = max(len(c.prompt_ids) + args.max_new_tokens for c in cases)
        capacity = args.capacity if args.capacity is not None else needed_capacity
        if capacity < needed_capacity:
            raise GateError(f"--capacity {capacity} is smaller than needed {needed_capacity}")

        with tempfile.TemporaryDirectory(prefix="df-quality-gate-") as tmp_dir:
            work_dir = Path(tmp_dir)
            baseline = _run_side(
                "baseline", runner=args.runner, checkpoint=args.checkpoint,
                engram_tables=args.engram_tables, tokenizer=tokenizer,
                cases=cases, max_new_tokens=args.max_new_tokens,
                capacity=capacity, env_overrides=baseline_env, work_dir=work_dir,
                continuation_nll_tokens=args.continuation_nll_tokens,
                precomputed_prompts=precomputed_baseline,
            )
            candidate = _run_side(
                "candidate", runner=args.runner, checkpoint=args.checkpoint,
                engram_tables=args.engram_tables, tokenizer=tokenizer,
                cases=cases, max_new_tokens=args.max_new_tokens,
                capacity=capacity, env_overrides=candidate_env, work_dir=work_dir,
                continuation_nll_tokens=args.continuation_nll_tokens,
                precomputed_prompts=precomputed_candidate,
            )
            evaluated = evaluate_gate(cases, tokenizer, baseline, candidate, thresholds)

        repo_meta = _repo_metadata()
        report = {
            "schema": "df.quality_gate.report/1",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "version": repo_meta["version"],
            "git_sha": repo_meta["git_sha"],
            "dirty": repo_meta["dirty"],
            "repo": repo_meta,
            "hardware": _hardware_info(),
            "manifest": {
                "path": str(Path(args.manifest).resolve()),
                "schema": manifest["schema"],
                "version": manifest["version"],
            },
            "config": {
                "runner": str(args.runner),
                "checkpoint": str(args.checkpoint),
                "engram_tables": str(args.engram_tables),
                "tokenizer": str(args.tokenizer),
                "categories": categories,
                "prompt_ids": [c.entry["id"] for c in cases],
                "max_prompt_tokens": args.max_prompt_tokens,
                "max_new_tokens": args.max_new_tokens,
                "capacity": capacity,
                "baseline_env": baseline_env,
                "candidate_env": candidate_env,
                "thresholds": thresholds,
                "reused_baseline_prompts": sorted(
                    pid for pid in (precomputed_baseline or {})
                    if any(c.entry["id"] == pid for c in cases)
                ),
                "reused_candidate_prompts": sorted(
                    pid for pid in (precomputed_candidate or {})
                    if any(c.entry["id"] == pid for c in cases)
                ),
            },
            "baseline": {
                "logits_transport": baseline["logits_transport"],
                "ready": {
                    k: baseline["ready"].get(k)
                    for k in ("engine_version", "git_sha", "dirty", "capabilities")
                },
            },
            "candidate": {
                "logits_transport": candidate["logits_transport"],
                "ready": {
                    k: candidate["ready"].get(k)
                    for k in ("engine_version", "git_sha", "dirty", "capabilities")
                },
            },
            "summary": evaluated["summary"],
            "prompts": evaluated["prompts"],
        }
        if args.output:
            json_path, md_path = _write_outputs(Path(args.output), report)
            report["output_files"] = {"json": str(json_path), "markdown": str(md_path)}
        sys.stdout.write(json.dumps(report["summary"], ensure_ascii=False) + "\n")
        return 0 if evaluated["summary"]["verdict"] == "PASS" else 1
    except (GateError, codec.CodecError, OSError, ValueError) as error:
        print(f"quality_gate error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
