#!/usr/bin/env python3
"""P0081 fixed text/chat byte, token-id and CLI protocol regressions."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("text_codec", ROOT / "tools/text_codec.py")
codec = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(codec)
sys.path.insert(0, str(ROOT))
from tools import text_generate as generation

BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
SYSTEM = "<｜System｜>"
USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"
EFFORT = "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"


class TextCodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tokenizers
        from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

        if tokenizers.__version__ != "0.22.1":
            raise RuntimeError("P0081 requires tokenizers==0.22.1")
        cls.temp = tempfile.TemporaryDirectory(prefix="p0081-text-codec-")
        cls.path = Path(cls.temp.name) / "tokenizer.json"
        cls.specials = [BOS, EOS, SYSTEM, USER, ASSISTANT, "<think>", "</think>"]
        cls.alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.!?:;-()\n你好世界é🙂"
        vocab = {text: index for index, text in enumerate(cls.specials)}
        vocab.update({text: 7 + index for index, text in enumerate(cls.alphabet)})
        tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
        tokenizer.add_special_tokens([AddedToken(text, special=True) for text in cls.specials])
        tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
        tokenizer.decoder = decoders.Fuse()
        tokenizer.save(str(cls.path))
        cls.tokenizer = codec.load_tokenizer(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def fixed_ids(self, text):
        """Map a literal expected prompt to the independently defined character vocabulary."""
        result = []
        while text:
            for index, special in enumerate(self.specials):
                if text.startswith(special):
                    result.append(index)
                    text = text[len(special):]
                    break
            else:
                result.append(7 + self.alphabet.index(text[0]))
                text = text[1:]
        return result

    def cli(self, command, *args, stdin=None):
        return subprocess.run(
            [sys.executable, str(ROOT / "tools/text_codec.py"), command,
             "--tokenizer", str(self.path), *args], input=stdin,
            capture_output=True, text=True, encoding="utf-8", check=False,
        )

    def assert_chat(self, messages, expected, **options):
        self.assertEqual(codec.render_chat(messages, **options).encode(), expected.encode())
        self.assertEqual(codec.encode_chat(self.tokenizer, messages, **options), self.fixed_ids(expected))

    def test_official_fixed_chat(self):
        # Official encoding/tests/test_input_2.json and test_output_2.txt, chat mode.
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "reasoning_content": "The user said hello, I should greet back.",
             "content": "Hi there! How can I help you?"},
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "reasoning_content": "The user asks about the capital of France. It is Paris.",
             "content": "The capital of France is Paris."},
        ]
        expected = (
            "<｜begin▁of▁sentence｜><｜System｜>You are a helpful assistant."
            "<｜User｜>Hello<｜Assistant｜></think>Hi there! How can I help you?<｜end▁of▁sentence｜>"
            "<｜User｜>What is the capital of France?<｜Assistant｜></think>"
            "The capital of France is Paris.<｜end▁of▁sentence｜>"
        )
        self.assert_chat(messages, expected, thinking_mode="chat")

    def test_text_and_decode(self):
        for text in ("", "你好世界", "é🙂\nHello", BOS + "你好" + EOS):
            with self.subTest(text=text):
                ids = self.fixed_ids(text)
                self.assertEqual(codec.encode_text(self.tokenizer, text), ids)
                self.assertEqual(codec.decode_ids(self.tokenizer, ids), text)
        ids = self.fixed_ids(BOS + "你好" + EOS)
        self.assertEqual(codec.decode_ids(self.tokenizer, ids, skip_special_tokens=True), "你好")
        self.assertEqual(codec.encode_text(self.tokenizer, "abc"), [7, 8, 9])
        self.assertEqual(codec.decode_ids(self.tokenizer, [0, 5, 6, 1]), BOS + "<think></think>" + EOS)

    def test_thinking_history_and_prefixes(self):
        messages = [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b", "reasoning_content": "old"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "d", "reasoning_content": "new"},
        ]
        expected = BOS + SYSTEM + EFFORT + USER + "a" + ASSISTANT + "</think>b" + EOS
        expected += USER + "c" + ASSISTANT + "<think>new</think>d" + EOS
        self.assert_chat(messages, expected)
        self.assert_chat(messages, expected, add_generation_prompt=False)
        self.assert_chat(messages, expected.replace("</think>b", "<think>old</think>b"), drop_thinking=False)
        self.assert_chat([], BOS)
        self.assert_chat([], "", add_bos=False)
        self.assert_chat([{"role": "system", "content": "a"}], BOS + SYSTEM + "a", thinking_mode="chat")
        self.assert_chat([{"role": "user", "content": "a"}], BOS + USER + "a", thinking_mode="chat", add_generation_prompt=False)
        self.assert_chat([{"role": "user", "content": "a"}], USER + "a" + ASSISTANT + "</think>", thinking_mode="chat", add_bos=False)
        partial = [*messages[:-1], dict(messages[-1], wo_eos=True)]
        self.assert_chat(partial, expected[:-len(EOS)])

    def test_merge_and_mid_system(self):
        messages = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
        self.assert_chat(messages, BOS + USER + "a\n\nb" + ASSISTANT + "</think>", thinking_mode="chat")
        messages = [{"role": "user", "content": "a"},
                    {"role": "assistant", "content": "b", "reasoning_content": "old"},
                    {"role": "system", "content": "c"}]
        expected = BOS + SYSTEM + EFFORT + USER + "a" + ASSISTANT + "</think>b" + EOS
        self.assert_chat(messages, expected + SYSTEM + "c" + ASSISTANT + "<think>")
        self.assert_chat(messages, expected + SYSTEM + "c", add_generation_prompt=False)

    def test_effort(self):
        for value, budget in ((None, 75), ("low", 50), ("high", 75), ("max", 100), (1, 1), (100, 100)):
            with self.subTest(value=value):
                prefix = EFFORT.replace("75", str(budget))
                self.assert_chat([{"role": "user", "content": "a"}],
                                 BOS + SYSTEM + prefix + USER + "a" + ASSISTANT + "<think>",
                                 reasoning_effort=value)
        for value in (True, 1.5, 0, 101, "medium", "75"):
            with self.subTest(value=value), self.assertRaises(codec.CodecError):
                codec.render_chat([], reasoning_effort=value)

    def test_tokenizer_artifact_boundaries(self):
        from tokenizers import Tokenizer, models, processors

        path = Path(self.temp.name) / "configured.json"
        tokenizer = Tokenizer.from_file(str(self.path))
        tokenizer.enable_truncation(max_length=2)
        tokenizer.enable_padding(length=8, pad_id=1, pad_token=EOS)
        tokenizer.post_processor = processors.TemplateProcessing(
            single=f"{BOS} $A {EOS}", special_tokens=[(BOS, 0), (EOS, 1)])
        tokenizer.save(str(path))
        loaded = codec.load_tokenizer(path)
        self.assertEqual(codec.encode_text(loaded, "abc"), [7, 8, 9])
        self.assertEqual(codec.encode_text(loaded, ""), [])
        result = self.cli("encode", "--tokenizer", str(path), "--text", "abc")
        self.assertEqual((result.returncode, result.stdout), (0, "[7,8,9]\n"))
        sparse = Tokenizer(models.WordLevel({"a": 2}, unk_token="missing"))
        self.assertEqual(codec.decode_ids(sparse, [2]), "a")
        with self.assertRaises(codec.CodecError):
            codec.decode_ids(sparse, [1])
        with self.assertRaises(codec.CodecError):
            codec.encode_text(sparse, "unknown")

    def test_cli_protocol(self):
        result = self.cli("encode", "--text", "abc")
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "[7,8,9]\n", ""))
        result = self.cli("encode", "--text-file", "-", "--ids-format", "csv", stdin="abc")
        self.assertEqual((result.returncode, result.stdout), (0, "7,8,9\n"))
        result = self.cli("decode", "--ids-file", "-", "--skip-special-tokens", stdin="0,7,8,9,1")
        self.assertEqual((result.returncode, result.stdout), (0, "abc"))
        result = self.cli("decode", "--ids", "[0,7,1]", "--keep-special-tokens")
        self.assertEqual((result.returncode, result.stdout), (0, BOS + "a" + EOS))
        payload = {"messages": [{"role": "user", "content": "abc"}], "thinking_mode": "thinking"}
        result = self.cli("chat", "--messages", "-", "--thinking-mode", "chat", stdin=json.dumps(payload))
        self.assertEqual((result.returncode, result.stdout), (0, "[0,3,7,8,9,4,6]\n"))
        result = self.cli("chat", "--messages", "-", "--thinking-mode", "chat", "--no-generation-prompt", "--no-bos", stdin=json.dumps(payload))
        self.assertEqual((result.returncode, result.stdout), (0, "[3,7,8,9]\n"))

    def test_generation_step_protocol(self):
        steps = [{"position": 1, "token_id": 7, "greedy_token": 10},
                 {"position": 2, "token_id": 8, "greedy_token": 9},
                 {"position": 3, "token_id": 9, "greedy_token": 7}]
        text = "\n".join(json.dumps(step) for step in steps)
        parsed = generation.parse_steps(text, [7, 8], 2)
        self.assertEqual([step["greedy_token"] for step in parsed[1:]], [9, 7])
        self.assertEqual(generation.parse_steps("\n".join(text.splitlines()[:2]), [7, 8], 1), steps[:2])
        invalid = ["", text + "\n{}", text.replace('"position": 2', '"position": true'),
                   text.replace('"token_id": 9', '"token_id": 10'),
                   text.replace('"greedy_token": 7', '"greedy_token": 129280'),
                   text.replace('"position": 1', '"position": 0'), "not-json\n{}\n{}"]
        for response in invalid:
            with self.subTest(response=response):
                with self.assertRaises(generation.codec.CodecError):
                    generation.parse_steps(response, [7, 8], 2)

    def test_generation_cli_input_boundary(self):
        base = [sys.executable, str(ROOT / "tools/text_generate.py"),
                "--tokenizer", str(self.path), "--runner", "/does-not-exist",
                "--checkpoint", "unused", "--engram-tables", "unused",
                "--capacity", "4", "--generate", "2"]
        for args, expected in [(["--text", ""], "prompt must encode"),
                               (["--text", "abc", "--capacity", "2"], "capacity"),
                               (["--text", "a", "--generate", "0"], "at least 1"),
                               (["--messages", "-"], "unsupported-role"),
                               (["--text", "a"], "FileNotFoundError")]:
            result = subprocess.run(base + args, input='[{"role":"invalid","content":"a"}]',
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result)
            self.assertEqual(result.stdout, "")
            self.assertIn(expected, result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_cli_rejects_unsupported_inputs(self):
        cases = [
            ([{"role": "tool", "content": "a"}], "unsupported-tools"),
            ([{"role": "user", "content": "a", "tool_calls": []}], "unsupported-tools"),
            ([{"role": "user", "content": [{"type": "text", "text": "a"}]}], "unsupported-multimodal"),
            ([{"role": "user", "content": "<image>a</image>"}], "unsupported-multimodal"),
            ([{"role": "latest_reminder", "content": "a"}], "unsupported-role"),
            ([{"role": "assistant", "thinking": "a"}], "unsupported-field"),
            ({"messages": [], "context": []}, "unsupported-field"),
            ({"messages": [], "reasoning_effort": "75"}, "invalid-reasoning-effort"),
        ]
        for payload, code in cases:
            with self.subTest(code=code, payload=payload):
                result = self.cli("chat", "--messages", "-", stdin=json.dumps(payload))
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn(code, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
        for value in ("[true]", "[-1]", "[1.5]", "[4294967296]", "1,,2"):
            result = self.cli("decode", "--ids", value)
            self.assertEqual(result.returncode, 2, result)
            self.assertEqual(result.stdout, "")
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
