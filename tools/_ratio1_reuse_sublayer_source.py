"""P0066 narrow reader for the accepted P0061 layer.20 source record.

Bounded strict JSON, complete five-step schema and ref/tool closure checks, plus
disk and in-memory guard.  No ``ref``/tool import, no raw-weight read, no Full
oracle re-evaluation; callers compare source-Full values bitwise against records.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat as stat_module
import sys
from types import FunctionType, MappingProxyType
MAX_REPORT_BYTES = 32 * 1024 * 1024
MIN_EVIDENCE_STEPS = 5
FULL_MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)
SHAPE_KEYS = ("dim", "q_rank", "heads", "head_dim", "groups", "o_rank", "index_heads", "index_head_dim")
# P0061 final formal report recorded in plan/p0061-ratio1-attention-runtime-closure.md.
ACCEPTED_SHA256 = frozenset((
    "7d81c5788bf5c406a272e5185a40c878c9b29ec9d618fd401dc66d6b605f06e0",
))
_ALLOWLIST_OBJECT_INITIAL = ACCEPTED_SHA256
_ALLOWLIST_INITIAL = tuple(sorted(ACCEPTED_SHA256))
_SELF_FILE_SHA256 = (hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                     if "__file__" in globals() else None)
@dataclass(frozen=True, slots=True, repr=False)
class _Anchor:
    snapshot: object
    file_sha: object
    allowlist_obj: object
    allowlist: object
    def __repr__(self): return "<P0066_SOURCE_ANCHOR>"
_UNSEALED = _Anchor(None, _SELF_FILE_SHA256, _ALLOWLIST_OBJECT_INITIAL, _ALLOWLIST_INITIAL)
_SELF_INITIAL = _UNSEALED
WINDOW, TOPK, CANDIDATE_BLOCK, CANDIDATE_TOPK_BLOCKS = 128, 512, 8, 2048
META = ("position", "next", "rows", "selected_rows", "blocks", "pool_blocks", "pool_position", "pool_visible")
BF16 = ("swa_bf16", "hidden_bf16", "current_kv_bf16")
DATA = ("main_packed", "main_scales", "index_packed", "index_scales", *BF16, "selected", "candidate_blocks")
RECORD, OPTIONAL = frozenset((*META, *DATA)), frozenset(("qr_bf16",))
WIDTH = {"main_packed": 1, "main_scales": 1, "index_packed": 1, "index_scales": 1, "swa_bf16": 2,
         "hidden_bf16": 2, "current_kv_bf16": 2, "selected": 4, "candidate_blocks": 4, "qr_bf16": 2}
HEX, SHA, GIT = re.compile(r"[0-9a-f]+"), re.compile(r"[0-9a-f]{64}"), re.compile(r"[0-9a-f]{40}")
class SourceEvidenceError(ValueError):
    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail
@dataclass(frozen=True)
class SourceEvidence:
    """Accepted source report, immutable decoded records and identity summary."""
    path: str
    sha256: str
    report: dict
    records: tuple
    summary: dict
    synthetic: bool
    root: str
    initial: tuple
    @property
    def sha(self):
        return self.sha256
    def guard(self):
        return guard(self)
def _need(test, detail, code="source_evidence"):
    if not test:
        raise SourceEvidenceError(code, detail)
def _isint(value): return type(value) is int
def _sha(value, name, code="source_evidence"):
    _need(isinstance(value, str) and SHA.fullmatch(value) is not None, f"{name} is not a lowercase sha256", code); return value
def _eq(label, got, wanted, code="identity"): _need(got == wanted, f"{label} differs", code)
def _read(path):
    target = Path(path)
    try:
        info = target.stat()
        _need(stat_module.S_ISREG(info.st_mode), f"source report is not a file: {path}")
        _need(0 < info.st_size <= MAX_REPORT_BYTES, f"source report size {info.st_size} is outside bounds")
        with target.open("rb") as source:
            data = source.read(MAX_REPORT_BYTES + 1)
    except SourceEvidenceError:
        raise
    except OSError as error:
        raise SourceEvidenceError("source_evidence", f"cannot read {path}: {error}")
    _need(len(data) == info.st_size, f"source report short/growing read: {len(data)} != {info.st_size}")
    return data, target
def _constant(text): _need(False, f"JSON constant is not accepted: {text}")
def _pairs(items):
    result = {}
    for key, value in items:
        _need(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result
def _json(data):
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant)
    except UnicodeDecodeError as error:
        raise SourceEvidenceError("source_evidence", f"report is not UTF-8: {error}")
    except SourceEvidenceError:
        raise
    except json.JSONDecodeError as error:
        raise SourceEvidenceError("source_evidence", f"report is not strict JSON: {error}")
    _need(type(value) is dict, "source report root is not an object")
    return value
def _shape(value, name="shape"):
    if isinstance(value, dict):
        _need(set(value) == set(SHAPE_KEYS), f"{name} does not have eight fixed keys"); values = [value[key] for key in SHAPE_KEYS]
    else:
        values = list(value) if isinstance(value, (tuple, list)) else ()
    _need(len(values) == 8 and all(_isint(item) and item > 0 for item in values), f"{name} is not eight positive integers")
    return tuple(values)
def _hex(value, name, count, width):
    _need(type(value) is list and len(value) == count, f"{name} count differs")
    result = []
    for index, item in enumerate(value):
        _need(type(item) is str and len(item) == 2 * width and HEX.fullmatch(item), f"{name}[{index}] is not {width}-byte lowercase hex")
        result.append(int(item, 16))
    return tuple(result)
def _counts(shape, position):
    dim, rank, _, head_dim, _, _, _, index_dim = shape
    rows, selected = position + 1, min(TOPK, position + 1)
    blocks = (rows + CANDIDATE_BLOCK - 1) // CANDIDATE_BLOCK
    pool, local = min(CANDIDATE_TOPK_BLOCKS, blocks), min(rows, WINDOW - 1)
    return rows, selected, blocks, pool, {
        "main_packed": rows * head_dim // 2, "main_scales": rows * head_dim // 16,
        "index_packed": rows * index_dim // 2, "index_scales": rows * index_dim // 32,
        "swa_bf16": local * head_dim, "hidden_bf16": dim, "current_kv_bf16": head_dim,
        "selected": selected, "candidate_blocks": pool, "qr_bf16": rank}
def _finite(codes, name):
    _need(all((code & 0x7F80) != 0x7F80 or not code & 0x007F for code in codes), f"{name} contains a NaN BF16 code")
def _record(raw, shape, index):
    _need(type(raw) is dict and RECORD <= set(raw) <= RECORD | OPTIONAL, f"record {index} fields differ")
    rows, selected, blocks, pool, count = _counts(shape, index)
    for name, wanted in (("position", index), ("next", index + 1), ("rows", rows), ("selected_rows", selected),
                         ("blocks", blocks), ("pool_blocks", pool), ("pool_position", index), ("pool_visible", rows)):
        _need(_isint(raw[name]) and raw[name] == wanted, f"record {index}.{name} progression differs")
    record = {name: raw[name] for name in META}
    for name in DATA:
        record[name] = _hex(raw[name], f"record {index}.{name}", count[name], WIDTH[name])
    if "qr_bf16" in raw:
        record["qr_bf16"] = _hex(raw["qr_bf16"], f"record {index}.qr_bf16",
                                 count["qr_bf16"], WIDTH["qr_bf16"])
        _finite(record["qr_bf16"], f"record {index}.qr_bf16")
    for name in BF16:
        _finite(record[name], f"record {index}.{name}")
    selected = record["selected"]
    _need(all(0 <= slot < rows for slot in selected) and all(a < b for a, b in zip(selected, selected[1:])),
          f"record {index}.selected is not strictly ascending in the pool")
    blocks_seen = record["candidate_blocks"]
    _need(all(0 <= block < blocks for block in blocks_seen) and all(a < b for a, b in zip(blocks_seen, blocks_seen[1:])),
          f"record {index}.candidate_blocks is not strictly ascending")
    return MappingProxyType(record)
def _history(records, shape):
    head_dim = shape[3]
    for index in range(1, len(records)):
        old, new = records[index - 1], records[index]
        for name in ("main_packed", "main_scales", "index_packed", "index_scales"):
            _need(new[name][:len(old[name])] == old[name], f"record {index}.{name} does not extend the prefix")
        before, after = old["swa_bf16"], new["swa_bf16"]
        valid = after[:len(before)] == before if len(after) >= len(before) else False
        valid = valid or (len(after) == len(before) > head_dim and after[:-head_dim] == before[head_dim:])
        _need(valid, f"record {index}.swa_bf16 window is inconsistent")
def _inputs(report, shape):
    inputs, steps = report.get("inputs"), report["steps"]
    _need(type(inputs) is list and len(inputs) == steps, "inputs count differs from steps")
    result = []
    for index, item in enumerate(inputs):
        _need(type(item) is dict and set(item) == {"codes", "elements", "position", "sha256"}, f"input {index} schema differs")
        _need(_isint(item["position"]) and item["position"] == index and _isint(item["elements"])
              and item["elements"] == shape[0], f"input {index}.position/elements differs")
        codes = _hex(item["codes"], f"input {index}.codes", shape[0], 2)
        _finite(codes, f"input {index}")
        digest = hashlib.sha256(b"".join(c.to_bytes(2, "little") for c in codes)).hexdigest()
        _need(item["sha256"] == digest, f"input {index} bytes differ from sha256", "identity")
        result.append((codes, digest))
    return tuple(result)
def _actual(row, dim, index):
    if isinstance(row, dict):
        _need("source_bf16" in row or "codes" in row, f"actual row {index} has no codes")
        row = row.get("source_bf16", row.get("codes"))
    values = list(row) if isinstance(row, (tuple, list)) else ()
    _need(len(values) == dim, f"actual row {index} width differs")
    result = []
    for item in values:
        if isinstance(item, str):
            _need(len(item) == 4 and HEX.fullmatch(item), f"actual row {index} bad hex"); item = int(item, 16)
        _need(_isint(item) and 0 <= item <= 0xFFFF, f"actual row {index} is not uint16")
        result.append(item)
    return tuple(result)
def _sources(report, root, formal):
    window = report.get("evidence_window")
    if window is None:
        _need(not formal, "formal source report has no evidence window", "identity")
        return {"checked": 0, "ref": 0, "tools": 0, "current_match": True}
    _need(type(window) is dict, "evidence window is not an object")
    _need(not formal or window.get("stable") is True, "formal evidence window is not stable", "identity")
    start, end = window.get("start"), window.get("end")
    _need(type(start) is dict and type(end) is dict, "evidence start/end is missing")
    sources = start.get("sources")
    _need(type(sources) is list and sources == end.get("sources"), "start/end source closure differs", "identity")
    _need(not formal or start.get("git") == end.get("git"), "start/end git identity differs", "identity")
    seen, checked, refs, tools = set(), 0, 0, 0
    for item in sources:
        _need(type(item) is dict, "source closure entry is not an object")
        relative = item.get("relative")
        _need(isinstance(relative, str) and relative and not PurePosixPath(relative).is_absolute()
              and ".." not in PurePosixPath(relative).parts and relative not in seen, f"unsafe or duplicate path: {relative!r}")
        seen.add(relative)
        sha = _sha(item.get("sha256"), f"source {relative}.sha256")
        _need(item.get("loaded_sha256") == sha, f"source {relative} changed after loading", "identity")
        if relative.startswith(("ref/", "tools/")):
            refs += relative.startswith("ref/"); tools += relative.startswith("tools/")
            try:
                actual = hashlib.sha256((Path(root) / relative).read_bytes()).hexdigest()
            except OSError as error:
                raise SourceEvidenceError("identity", f"closure unreadable {relative}: {error}")
            _need(actual == sha, f"closure source differs: {relative}", "identity")
            checked += 1
    _need(not formal or (refs >= 45 and tools >= 1), "formal closure lacks ref/tool evidence", "identity")
    return {"checked": checked, "ref": refs, "tools": tools, "current_match": True}
def _fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
def _stable(value):
    try: return json.dumps(value, sort_keys=True, default=repr, allow_nan=False)
    except (TypeError, ValueError): return repr(value)
def _fn_state(name, fn):
    return (name, id(fn), id(fn.__code__), _stable(fn.__defaults__), _stable(fn.__kwdefaults__),
            fn.__module__, fn.__qualname__)
def _snapshot_self(_module_name=__name__, _fn=FunctionType):
    module = sys.modules.get(_module_name)
    namespace = vars(module) if module is not None else globals()
    items = []
    for name, obj in sorted(namespace.items()):
        if isinstance(obj, _fn) and obj.__module__ == _module_name:
            items.append(_fn_state(name, obj))
        elif isinstance(obj, type) and obj.__module__ == _module_name:
            methods = []
            for member_name, member in sorted(vars(obj).items()):
                if isinstance(member, (classmethod, staticmethod)): member = member.__func__
                if isinstance(member, property): member = member.fget
                if isinstance(member, _fn) and member.__module__ == _module_name:
                    methods.append(_fn_state(member_name, member))
            items.append(("class", name, id(obj), tuple(methods)))
    return tuple(items)
def self_identity(_snapshot=_snapshot_self, _anchor=_SELF_INITIAL):
    if (_SELF_INITIAL is not _anchor or _anchor.snapshot is None
            or _snapshot() != _anchor.snapshot):
        raise SourceEvidenceError("identity", "helper callable identity changed")
    if (_anchor.file_sha is None or "__file__" not in globals()
            or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != _anchor.file_sha):
        raise SourceEvidenceError("identity", "helper source file changed")
    if (ACCEPTED_SHA256 is not _anchor.allowlist_obj
            or tuple(sorted(ACCEPTED_SHA256)) != _anchor.allowlist):
        raise SourceEvidenceError("identity", "accepted allowlist object/value changed")
    return {"pass": True, "sha256": _anchor.file_sha, "allowlist": list(_anchor.allowlist),
            "callables": len(_anchor.snapshot)}
def guard(evidence, _selfcheck=self_identity):
    """Re-hash the report, re-check closure and reject in-memory/path drift."""
    _selfcheck()
    _need(isinstance(evidence, SourceEvidence), "guard needs SourceEvidence")
    _need(evidence.initial[2] is ACCEPTED_SHA256, "allowlist object was replaced", "identity")
    _need(evidence.initial[3] == tuple(sorted(ACCEPTED_SHA256)), "allowlist value changed", "identity")
    _need(evidence.initial[4] is _SELF_INITIAL, "helper self anchor was replaced", "identity")
    _eq("evidence path", evidence.path, evidence.summary.get("path"))
    _eq("evidence root", evidence.root, evidence.summary.get("root"))
    _need(_fingerprint(evidence.report) == evidence.initial[0], "in-memory report drifted", "identity")
    _need(_fingerprint(evidence.summary) == evidence.initial[1], "in-memory summary drifted", "identity")
    data, _ = _read(evidence.path)
    digest = hashlib.sha256(data).hexdigest()
    _need(digest == evidence.sha256, f"source report changed: {evidence.path}", "identity")
    _sources(evidence.report, evidence.root, not evidence.synthetic)
    return digest
def load_source(path, expected_sha256, shape, source_rows, *, root, synthetic=False):
    """Load the accepted source report and compare the supplied 1..5 row prefix."""
    self_identity()
    _sha(expected_sha256, "expected_sha256")
    data, target = _read(path)
    digest = hashlib.sha256(data).hexdigest()
    _need(digest == expected_sha256, f"source report sha256 differs: {digest}", "identity")
    accepted, report = digest in ACCEPTED_SHA256, _json(data)
    shape = _shape(shape, "requested shape")
    _eq("report shape", _shape(report.get("shape"), "report shape"), shape)
    _need((report.get("plan"), report.get("layer"), report.get("pass")) == ("P0061", 20, True), "source report plan/layer/pass differs")
    _need(type(report.get("test_shape")) is bool, "source report test_shape is not boolean")
    steps = report.get("steps")
    _need(_isint(steps) and steps >= MIN_EVIDENCE_STEPS, f"source steps must be an integer >= {MIN_EVIDENCE_STEPS}")
    if synthetic:
        _need(report["test_shape"] and shape != FULL_MODEL_SHAPE, "synthetic evidence requires a test shape")
        _need(report.get("formal_clean") is False and report.get("evidence_class") != "formal_clean", "synthetic source report claims formal evidence")
        _need(report.get("stage") != "formal" and report.get("requested_stage") != "formal", "synthetic source report claims the formal stage")
    else:
        _need(accepted, "source report sha256 is not in the accepted allowlist", "identity")
        _need(not report["test_shape"] and shape == FULL_MODEL_SHAPE, "formal evidence fixes the full model shape")
        _need((report.get("formal_clean"), report.get("dirty"), report.get("evidence_class"),
               report.get("stage"), report.get("requested_stage"))
              == (True, False, "formal_clean", "formal", "formal"),
              "formal source report cleanliness/stage differs")
    revision, checkpoint = report.get("revision"), report.get("checkpoint")
    _need(isinstance(revision, str) and GIT.fullmatch(revision), "source revision differs")
    _need(isinstance(checkpoint, str) and checkpoint, "source checkpoint is empty")
    _need("git_sha" not in report or (isinstance(report["git_sha"], str) and GIT.fullmatch(report["git_sha"])), "source git_sha differs")
    oracle = report.get("oracle")
    _need(type(oracle) is dict and oracle.get("steps") == steps, "source oracle steps differ")
    raw_records = oracle.get("records")
    _need(type(raw_records) is list and len(raw_records) == steps, "source records count differs")
    records = tuple(_record(raw, shape, index) for index, raw in enumerate(raw_records))
    _history(records, shape)
    inputs = _inputs(report, shape)
    _need(not _isint(source_rows) and isinstance(source_rows, (tuple, list)), "source_rows must be actual rows")
    actual, required = list(source_rows), len(source_rows)
    _need(1 <= required <= MIN_EVIDENCE_STEPS, f"requested source prefix must cover 1..{MIN_EVIDENCE_STEPS} steps")
    _need(required <= len(inputs), "accepted report lacks requested source-row gold")
    compared = 0
    for index, row in enumerate(actual):
        _need(_actual(row, shape[0], index) == inputs[index][0], f"actual source row {index} differs from gold", "identity")
        compared += 1
    closure, root_text = _sources(report, root, not synthetic), str(Path(root))
    summary = {
        "path": str(target), "root": root_text, "sha256": digest, "expected_sha256": expected_sha256,
        "accepted_allowlist": accepted, "synthetic": bool(synthetic), "plan": report.get("plan"),
        "stage": report.get("stage"), "evidence_class": report.get("evidence_class"),
        "formal_clean": report.get("formal_clean"), "dirty": report.get("dirty"), "layer": report.get("layer"),
        "steps": steps, "records": len(records), "source_rows": required, "input_rows_compared": compared,
        "shape": list(shape), "checkpoint": checkpoint, "revision": revision,
        "git_sha": report.get("git_sha"), "version": report.get("version"), "closure": closure,
        "ignored_identity": {
            "paths": ["VERSION", "docs/", "src/", "include/", "tests/", "P0061 C++ sources and executables"],
            "reason": "not inherited source-oracle identity for P0066",
            "compensation": "new executors' source-Full step/field values are compared "
                            "bitwise against accepted oracle.records; nothing is skipped"},
        "conversion_present": isinstance(report.get("conversion"), dict),
        "source": "accepted P0061 oracle.records; Full Python oracle not re-evaluated"}
    evidence = SourceEvidence(str(target), digest, report, records, summary, bool(synthetic),
                              root_text, (_fingerprint(report), _fingerprint(summary),
                                          ACCEPTED_SHA256, tuple(sorted(ACCEPTED_SHA256)), _SELF_INITIAL))
    guard(evidence)
    return evidence
def validate_binding(evidence, binding, source_tensor_order, short_keys):
    """Validate the twenty accepted layer.20 tensors against the current binding."""
    guard(evidence)
    report = evidence.report
    _eq("source revision", evidence.summary.get("revision"), getattr(binding, "revision", None))
    root = getattr(binding, "root", None)
    if root is not None:
        try: same = Path(root).resolve() == Path(report["checkpoint"]).resolve()
        except (OSError, TypeError): same = str(root) == report["checkpoint"]
        _need(same, "source checkpoint differs from current binding", "identity")
    order = tuple(source_tensor_order)
    _need(len(order) == 20 and len(set(order)) == 20, "tensor order is not twenty unique names")
    try: expected = {short_keys[name] for name in order}
    except KeyError as error: raise SourceEvidenceError("source_evidence", f"short key mapping missing {error}")
    entries = report.get("binding")
    _need(type(entries) is dict, "source report binding is not an object")
    _eq("source binding key set", set(entries), expected)
    _need(len(entries) == len(expected), "source binding key count differs", "identity")
    tensors = getattr(binding, "tensors", None)
    _need(isinstance(tensors, dict), "current binding has no tensor mapping")
    for name in order:
        _need(name in tensors, f"current binding lacks source tensor {name}", "identity")
        item, tensor = entries[short_keys[name]], tensors[name]
        _need(type(item) is dict, f"source binding entry {name} is not an object")
        for label, got, wanted in (
                ("name", item.get("name"), name), ("dtype", item.get("dtype"), getattr(tensor, "dtype", None)),
                ("offset", item.get("offset"), getattr(tensor, "offset", None)),
                ("length", item.get("length"), getattr(tensor, "length", None)),
                ("shape", list(item.get("shape") or ()), list(getattr(tensor, "shape", ())))):
            _eq(f"source binding {name}.{label}", got, wanted)
        payload = item.get("payload")
        _need(type(payload) is dict, f"source binding {name}.payload is not an object")
        _eq(f"source binding {name} payload sha256", payload.get("sha256"), getattr(tensor, "payload_sha256", None))
        _eq(f"source binding {name} payload storage", payload.get("storage"), getattr(tensor, "dtype", None))
        if "elements" in item and getattr(tensor, "codes", None) is not None:
            _eq(f"source binding {name}.elements", item["elements"], len(tensor.codes))
        try:
            same_path = (os.path.realpath(item.get("path"))
                         == os.path.realpath(getattr(tensor, "path", "")))
        except (OSError, TypeError):
            same_path = item.get("path") == getattr(tensor, "path", None)
        _need(same_path, f"source binding {name}.path differs", "identity")
        reads = item.get("reads")
        if reads is not None:
            _need(type(reads) is list and reads and type(reads[0]) is dict, f"source binding {name}.reads is empty")
            _need(reads[0].get("sha256") == payload.get("sha256") and reads[0].get("offset") == item.get("offset")
                  and reads[0].get("length") == item.get("length") and reads[0].get("tensor") == name,
                  f"source binding {name}.reads differs")
        if getattr(tensor, "dtype", None) == "BF16":
            widening = item.get("widening")
            _need(type(widening) is dict and widening.get("pass") is True, f"source binding {name}.widening is missing")
            _eq(f"source binding {name} widened sha256", widening.get("fp32_sha256"), getattr(tensor, "widened_sha256", None))
    guard(evidence)
    return None
def _widen(path, expected_bytes, rows, bands, block):
    size, raw_sha, wide_sha = 0, hashlib.sha256(), hashlib.sha256()
    try:
        with open(path, "rb") as source:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                _need(len(chunk) % 2 == 0, "converted payload is not 2-byte aligned")
                size += len(chunk)
                _need(size <= expected_bytes, "converted payload exceeds declared length", "identity")
                raw_sha.update(chunk)
                for index in range(0, len(chunk), 2):
                    bits = chunk[index] | (chunk[index + 1] << 8)
                    _need((bits & 0x7F80) != 0x7F80, "converted payload has a non-finite BF16 code")
                widened = bytearray(2 * len(chunk))
                widened[2::4], widened[3::4] = chunk[0::2], chunk[1::2]
                wide_sha.update(widened)
    except SourceEvidenceError: raise
    except OSError as error: raise SourceEvidenceError("source_evidence", f"cannot read converted payload {path}: {error}")
    _need(size == expected_bytes, f"converted payload size {size} != {expected_bytes}", "identity")
    _need(bands * block == rows, "reported conversion bands do not cover the rows")
    return raw_sha.hexdigest(), wide_sha.hexdigest()
def verify_source_conversion(evidence, path):
    """Read the new source ``wo_a`` payload and inherit the accepted verification."""
    guard(evidence)
    report, conversion = evidence.report, evidence.report.get("conversion")
    _need(type(conversion) is dict, "source report has no conversion record")
    converted, verification = conversion.get("converted"), conversion.get("verification")
    _need(type(converted) is dict and type(verification) is dict, "source converted/verification is missing")
    _need(conversion.get("all_finite") is True and verification.get("pass") is True, "source conversion is not an accepted finite pass")
    dim, _rank, heads, head_dim, groups, o_rank, _ih, _idx = _shape(report.get("shape"), "conversion shape")
    rows, cols = groups * o_rank, heads * head_dim // groups
    expected_bytes, elements = rows * cols * 2, rows * cols
    bands, block = verification.get("bands"), verification.get("block")
    _need(_isint(bands) and _isint(block) and bands > 0 and block > 0, "source conversion bands/block are invalid")
    _need(converted.get("bytes") == verification.get("bytes") == expected_bytes and verification.get("elements") == elements, "source conversion byte/element counts differ", "identity")
    _need(isinstance(verification.get("reference"), str) and verification["reference"], "source conversion reference is empty")
    raw_sha, wide_sha = _widen(path, expected_bytes, rows, bands, block)
    _eq("converted sha256", raw_sha, _sha(converted.get("sha256"), "converted.sha256"))
    _eq("verification sha256", raw_sha, _sha(verification.get("sha256"), "verification.sha256"))
    _eq("converted widened sha256", wide_sha, _sha(converted.get("widened_sha256"), "converted.widened_sha256"))
    raw, entries = conversion.get("raw"), report.get("binding")
    _need(type(raw) is dict and type(entries) is dict, "source conversion raw/binding is missing")
    for role in ("weight", "scale"):
        record = raw.get(role)
        _need(type(record) is dict, f"source conversion raw {role} is missing")
        matches = [item for item in entries.values() if type(item) is dict and item.get("name") == record.get("name")]
        _need(len(matches) == 1, f"source conversion raw {role} is not in binding")
        item, payload = matches[0], matches[0].get("payload")
        _need(type(payload) is dict and item.get("offset") == record.get("offset")
              and item.get("length") == record.get("length") and payload.get("sha256") == record.get("payload_sha256"),
              f"source conversion raw {role} differs from binding", "identity")
    guard(evidence)
    return {
        "pass": True, "path": str(Path(path)), "sha256": raw_sha, "bytes": expected_bytes,
        "widened_sha256": wide_sha, "elements": elements, "bands": bands, "block": block,
        "all_finite": True, "reference": verification["reference"],
        "inherited": {"report_sha256": evidence.sha256, "converted_sha256": converted["sha256"],
                      "verification": dict(verification),
                      "reason": "accepted P0061 independent verification inherited; dequant not repeated"}}
_SNAP = _snapshot_self()
_ANCHOR = _Anchor(_SNAP, _SELF_FILE_SHA256, _ALLOWLIST_OBJECT_INITIAL, _ALLOWLIST_INITIAL)
self_identity.__defaults__ = (_snapshot_self, _ANCHOR)
_SELF_INITIAL = _ANCHOR
if _snapshot_self() != _SNAP:
    raise SourceEvidenceError("identity", "final self snapshot differs from sealed anchor")
