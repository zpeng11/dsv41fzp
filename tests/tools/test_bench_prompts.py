#!/usr/bin/env python3
"""P0089 frozen prompts: inventory, byte integrity and codec acceptance."""

import argparse
import hashlib
import json
import re
import shutil
import sys
import unittest
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import text_codec as codec  # noqa: E402

PROMPTS = ROOT / "bench" / "prompts"
FORMATS = {
    "short_text": "raw_text",
    "code": "raw_text",
    "multi_turn_chat": "chat_messages",
    "dsml_tool_call": "chat_messages",
    "long_context_needle": "raw_text",
}
ENTRY_FIELDS = {"id", "category", "path", "format", "bytes", "sha256",
                "codec_options", "expected_checks"}
CHAT_OPTIONS = {"thinking_mode", "reasoning_effort", "drop_thinking",
                "add_generation_prompt", "add_bos"}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_json(data):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON key")
        return result

    return json.loads(data, object_pairs_hook=unique)


def positive(value):
    return type(value) is int and value > 0


def load_corpus(directory):
    """Load only regular, registered files and check their frozen bytes."""
    listing = {path.name: path for path in directory.iterdir()}
    for path in listing.values():
        require(not path.is_symlink() and path.is_file(), f"not a regular file: {path.name}")
    manifest = read_json(listing.pop("manifest.json").read_bytes().decode("utf-8"))
    listing.pop(".gitkeep", None)
    require(isinstance(manifest, dict) and set(manifest) == {"schema", "version", "created", "prompts"},
            "invalid manifest fields")
    require(manifest["schema"] == "df.bench.prompts.manifest/1" and
            type(manifest["version"]) is int and manifest["version"] == 1,
            "unsupported prompt manifest schema/version")
    require(date.fromisoformat(manifest["created"]).isoformat() == manifest["created"],
            "invalid creation date")
    require(isinstance(manifest["prompts"], list), "prompts must be an array")
    ids, paths, categories = set(), set(), set()
    for entry in manifest["prompts"]:
        require(isinstance(entry, dict) and set(entry) == ENTRY_FIELDS, "invalid prompt fields")
        name, path, category = entry["id"], entry["path"], entry["category"]
        require(re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", name) and name not in ids,
                f"invalid or duplicate prompt ID: {name!r}")
        require(category in FORMATS and entry["format"] == FORMATS[category],
                f"{name}: invalid category/format")
        suffix = ".txt" if entry["format"] == "raw_text" else ".json"
        require(path == name + suffix and path in listing and path not in paths,
                f"{name}: missing, unsafe or duplicate path")
        raw = listing[path].read_bytes()
        require(positive(entry["bytes"]) and len(raw) == entry["bytes"], f"{name}: byte count mismatch")
        require(hashlib.sha256(raw).hexdigest() == entry["sha256"], f"{name}: SHA-256 mismatch")
        ids.add(name)
        paths.add(path)
        categories.add(category)
        yield entry, raw.decode("utf-8")
    require(paths == set(listing), f"unregistered prompt files: {sorted(set(listing) - paths)}")
    require(categories == set(FORMATS), f"missing categories: {sorted(set(FORMATS) - categories)}")
    require("short_text_hello" in ids, "missing Hello world anchor")


def render(entry, text):
    name, category = entry["id"], entry["category"]
    options, checks = entry["codec_options"], entry["expected_checks"]
    require(isinstance(options, dict) and isinstance(checks, dict) and positive(checks.get("min_tokens")),
            f"{name}: invalid codec options/checks")
    if entry["format"] == "raw_text":
        require(not options, f"{name}: unexpected raw text options")
        if name == "short_text_hello":
            require(category == "short_text" and text == "Hello world" and
                    checks.get("baseline_anchor") == "P0083", "Hello world anchor has changed")
        if name == "short_text_zh":
            require(re.search(r"[\u4e00-\u9fff]", text), "missing Chinese text")
        return text

    require(set(options) == CHAT_OPTIONS and options["thinking_mode"] == "thinking" and
            options["reasoning_effort"] == "high" and
            all(options[key] is True for key in CHAT_OPTIONS - {"thinking_mode", "reasoning_effort"}),
            f"{name}: invalid thinking options")
    messages, defaults = codec.messages_from_json(read_json(text))
    require(all(options.get(key) == value for key, value in defaults.items()),
            f"{name}: manifest and message codec options differ")
    rendered = codec.render_chat(messages, **options)
    require(rendered.startswith(codec.BOS_TOKEN + codec.SYSTEM_TOKEN) and
            rendered.endswith(codec.ASSISTANT_TOKEN + codec.THINKING_START_TOKEN) and
            "Reasoning Effort: 75" in rendered, f"{name}: thinking prefix/regime changed")
    if category == "multi_turn_chat":
        omitted = checks["omitted_reasoning"]
        require([row["role"] for row in messages] == ["system", "user", "assistant", "user"] and
                omitted and messages[2]["reasoning_content"] == omitted and omitted not in rendered and
                messages[2]["content"] in rendered, f"{name}: history/thinking truncation changed")
    if category == "dsml_tool_call":
        require(checks.get("expect_dsml_tools") is True and messages[0].get("tools") and
                [row["role"] for row in messages] == ["system", "user", "assistant", "tool", "user"],
                f"{name}: missing DSML tool history")
        tool = checks["tool_name"]
        namespace = checks["tool_namespace"]
        invoke = f'<｜DSML｜ invoke name="{namespace}::{tool}">'
        pattern = "\n\n" + codec.DSML_CALLS + "\n" + invoke
        start = rendered.index(pattern)
        end = rendered.index(codec.DSML_CALLS_END, start) + len(codec.DSML_CALLS_END)
        reasoning, result = messages[2]["reasoning_content"], messages[3]["content"]
        require(reasoning and reasoning + codec.THINKING_END_TOKEN in rendered[:start] and
                result and result in rendered[end:], f"{name}: tool history lost reasoning/result")
        parsed = codec.parse_completion(reasoning + codec.THINKING_END_TOKEN + rendered[start:end])
        require(parsed["reasoning_content"] == reasoning and parsed["content"] == "" and
                len(parsed["tool_calls"]) == 1, f"{name}: DSML completion shape changed")
        call, = parsed["tool_calls"]
        require(call["type"] == "function" and call["namespace"] == namespace and
                call["function"]["name"] == tool and
                read_json(call["function"]["arguments"]) == checks["tool_arguments"],
                f"{name}: DSML function or typed arguments changed")
    return rendered


def synthetic_tokenizer(texts, directory):
    """Use a real tokenizer with one token per corpus character and lossless decoding."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = sorted(set().union(*map(set, texts)))
    tokenizer = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tokenizer.decoder = decoders.Fuse()
    path = str(directory / "synthetic.json")
    tokenizer.save(path)
    return codec.load_tokenizer(path)


def validate(directory, tokenizer_path=None):
    corpus = [(entry, render(entry, text)) for entry, text in load_corpus(directory)]
    with tempfile.TemporaryDirectory(prefix="p0089-bench-prompts-") as scratch:
        tokenizer = (codec.load_tokenizer(tokenizer_path) if tokenizer_path else
                     synthetic_tokenizer([text for _, text in corpus], Path(scratch)))
        for entry, text in corpus:
            name, checks = entry["id"], entry["expected_checks"]
            ids = codec.encode_text(tokenizer, text)
            require(len(ids) >= checks["min_tokens"], f"{name}: too few tokens")
            if tokenizer_path is None:
                require(codec.decode_ids(tokenizer, ids) == text, f"{name}: synthetic decode differs")
            if entry["category"] == "long_context_needle":
                needle = checks["needle_substring"]
                require(positive(checks["min_chars"]) and checks["min_chars"] > 16000 and
                        len(text) >= checks["min_chars"] and needle and text.count(needle) == 1,
                        f"{name}: expected a single needle in a long document")
                prefix, suffix = text.split(needle)
                head = len(codec.encode_text(tokenizer, prefix))
                tail = len(codec.encode_text(tokenizer, suffix))
                require(checks["min_prefix_tokens"] >= 1025 and checks["min_suffix_tokens"] >= 128 and
                        head >= checks["min_prefix_tokens"] and tail >= checks["min_suffix_tokens"] and
                        "Question:" in suffix, f"{name}: needle does not cross the intended boundaries")
                print(f"{name}: needle prefix/suffix {head}/{tail} tokens")
            print(f"{name}: PASS {len(ids)} tokens")


class ManifestContractTests(unittest.TestCase):
    """Mutate only disposable copies of the frozen corpus."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="p0089-prompt-contract-")
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name) / "prompts"
        shutil.copytree(PROMPTS, self.directory)
        self.manifest = read_json((self.directory / "manifest.json").read_text())

    def reject_manifest(self):
        (self.directory / "manifest.json").write_text(json.dumps(self.manifest))
        with self.assertRaises((ValueError, TypeError, KeyError)):
            list(load_corpus(self.directory))

    def test_duplicate_ids_and_escaping_paths(self):
        self.manifest["prompts"][1]["id"] = self.manifest["prompts"][0]["id"]
        self.reject_manifest()
        self.manifest["prompts"][1]["id"] = "short_text_zh"
        self.manifest["prompts"][0]["path"] = "../short_text_hello.txt"
        self.reject_manifest()

    def test_bytes_and_digest(self):
        entry = self.manifest["prompts"][0]
        entry["bytes"] += 1
        self.reject_manifest()
        entry["bytes"] -= 1
        entry["sha256"] = "0" * 64
        self.reject_manifest()

    def test_inventory_missing_extra_and_symlink(self):
        path = self.directory / "short_text_hello.txt"
        raw = path.read_bytes()
        path.unlink()
        with self.assertRaises(ValueError):
            list(load_corpus(self.directory))
        path.write_bytes(raw)
        extra = self.directory / "extra.txt"
        extra.write_text("unregistered")
        with self.assertRaises(ValueError):
            list(load_corpus(self.directory))
        extra.unlink()
        extra.symlink_to(path)
        with self.assertRaises(ValueError):
            list(load_corpus(self.directory))

    def test_missing_category(self):
        entry = self.manifest["prompts"].pop()
        (self.directory / entry["path"]).unlink()
        self.reject_manifest()

    def test_duplicate_json_keys(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            read_json('{"schema": 1, "schema": 2}')

    def test_codec_options_and_needle_expectations(self):
        corpus = list(load_corpus(self.directory))
        for entry, text in corpus:
            if entry["format"] == "chat_messages":
                entry["codec_options"]["drop_thinking"] = False
                with self.assertRaises(ValueError):
                    render(entry, text)
        entry = next(item for item in self.manifest["prompts"]
                     if item["category"] == "long_context_needle")
        entry["expected_checks"]["needle_substring"] = "absent needle"
        (self.directory / "manifest.json").write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, "single needle"):
            validate(self.directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, help="optional model tokenizer; default uses a synthetic vocab")
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ManifestContractTests))
    if not result.wasSuccessful():
        return 1
    try:
        validate(PROMPTS, args.tokenizer)
    except (OSError, ValueError, TypeError, KeyError, codec.CodecError) as error:
        print(f"bench prompts: FAIL {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
