#!/usr/bin/env python3
"""P0081 text/chat bytes and P0086 DSML tool-call codec regressions."""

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

# Official encoding.py TOOLS_TEMPLATE and DSML invocation shape (P0086).
TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""
GET_WEATHER = ('{"name": "get_weather", "description": "Get the weather for a specific location", '
               '"parameters": {"type": "object", "properties": {"location": {"type": "string", '
               '"description": "The city name"}, "unit": {"type": "string", "enum": ["celsius", '
               '"fahrenheit"], "description": "Temperature unit"}}, "required": ["location"]}}')
SEARCH = ('{"name": "search", "description": "Search the web for information", "parameters": '
          '{"type": "object", "properties": {"query": {"type": "string", "description": '
          '"Search query"}, "num_results": {"type": "integer", "description": "Number of results '
          'to return"}}, "required": ["query"]}}')
LOOKUP = ('{"name": "lookup", "description": "Look up a value", "parameters": {"type": "object", '
          '"properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}}}')
GET_WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the weather for a specific location",
    "parameters": {"type": "object", "properties": {
        "location": {"type": "string", "description": "The city name"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"],
                 "description": "Temperature unit"}}, "required": ["location"]}}}
SEARCH_TOOL = {"type": "function", "function": {
    "name": "search", "description": "Search the web for information",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "Search query"},
        "num_results": {"type": "integer", "description": "Number of results to return"}},
        "required": ["query"]}}}
LOOKUP_TOOL = {"type": "function", "function": {
    "name": "lookup", "description": "Look up a value",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}, "limit": {"type": "integer"}}}}}
LOOKUP_COMPLETION = (
    'reasoning</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">\n'
    '<｜DSML｜ parameter name="query" string="true">value</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="limit" string="false">2</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n</｜DSML｜ calls>' + EOS
)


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
        cls.alphabet += "<>｜/\"'{}[]_$=|`\\#°%"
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

    def parse_cli(self, *args, stdin=None):
        return subprocess.run(
            [sys.executable, str(ROOT / "tools/text_codec.py"), "parse", *args],
            input=stdin, capture_output=True, text=True, encoding="utf-8", check=False,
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

    def test_p0086_official_tools_and_cli(self):
        # Official encoding/tests/test_input_1.json and test_output_1.txt.
        payload = {"thinking_mode": "thinking", "tools": [GET_WEATHER_TOOL, SEARCH_TOOL],
                   "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What's the weather like in Beijing?"},
            {"role": "assistant", "reasoning_content":
             "The user wants the weather in Beijing. I should call get_weather.",
             "content": "", "tool_calls": [{"type": "function", "function": {
                 "name": "get_weather", "arguments": '{"location": "Beijing", "unit": "celsius"}'}}]},
            {"role": "tool", "tool_call_id": "call_0", "content":
             '{"temperature": 22, "condition": "sunny", "humidity": 45}'},
            {"role": "assistant", "reasoning_content":
             "Got the weather data. Let me format a nice response.", "content":
             "The weather in Beijing is currently sunny with a temperature of 22°C and 45% humidity."},
        ]}
        expected = (BOS + SYSTEM + EFFORT + "You are a helpful assistant.\n\n"
                    + TOOLS_TEMPLATE.format(schemas=GET_WEATHER + "\n" + SEARCH)
                    + USER + "What's the weather like in Beijing?" + ASSISTANT
                    + '<think>The user wants the weather in Beijing. I should call get_weather.</think>\n\n'
                    '<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
                    '<｜DSML｜ parameter name="location" string="true">Beijing</｜DSML｜ parameter>\n'
                    '<｜DSML｜ parameter name="unit" string="true">celsius</｜DSML｜ parameter>\n'
                    '</｜DSML｜ invoke>\n</｜DSML｜ calls>' + EOS + USER
                    + '<tool_result>{"temperature": 22, "condition": "sunny", "humidity": 45}</tool_result>'
                    + ASSISTANT + '<think>Got the weather data. Let me format a nice response.</think>'
                    'The weather in Beijing is currently sunny with a temperature of 22°C and 45% humidity.' + EOS)
        before = json.dumps(payload)
        messages, defaults = codec.messages_from_json(payload)
        self.assert_chat(messages, expected, **defaults)
        self.assertEqual(json.dumps(payload), before)
        encoded = self.cli("chat", "--messages", "-", stdin=before)
        self.assertEqual((encoded.returncode, encoded.stderr), (0, ""))
        self.assertEqual(json.loads(encoded.stdout), self.fixed_ids(expected))
        decoded = self.cli("decode", "--ids-file", "-", stdin=encoded.stdout)
        self.assertEqual((decoded.returncode, decoded.stdout), (0, expected))

    def test_p0086_results_and_tool_defaults(self):
        calls = [{"id": "first", "function": {"name": "f", "arguments": {}}},
                 {"function": {"id": "second", "name": "g", "arguments": {}}}]
        messages = [{"role": "user", "content": "a"},
                    {"role": "assistant", "reasoning_content": "old", "tool_calls": calls},
                    {"role": "tool", "tool_call_id": "second", "content": "b"},
                    {"role": "user", "content": "middle"},
                    {"role": "tool", "tool_call_id": "first", "content": "a"}]
        expected = (BOS + SYSTEM + EFFORT + USER + 'a' + ASSISTANT + '</think>\n\n'
                    '<｜DSML｜ calls>\n<｜DSML｜ invoke name="f">\n\n</｜DSML｜ invoke>\n'
                    '<｜DSML｜ invoke name="g">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>' + EOS
                    + USER + '<tool_result>a</tool_result>\n\nmiddle\n\n<tool_result>b</tool_result>'
                    + ASSISTANT + '<think>')
        self.assert_chat(messages, expected)
        payload = {"messages": messages, "tools": [LOOKUP_TOOL]}
        normalized, _ = codec.messages_from_json(payload)
        with_tools = (BOS + SYSTEM + EFFORT + "\n\n" + TOOLS_TEMPLATE.format(schemas=LOOKUP)
                      + expected[len(BOS + SYSTEM + EFFORT):].replace('</think>\n\n', '<think>old</think>\n\n'))
        self.assert_chat(normalized, with_tools)
        self.assertEqual(codec.messages_from_json({"messages": messages, "tools": []})[0], messages)
        self.assert_chat([{"role": "tool", "content": "a"}],
                         BOS + USER + '<tool_result>a</tool_result>' + ASSISTANT + '</think>',
                         thinking_mode="chat")

    def test_p0086_completion_and_parse_cli(self):
        # Official encoding/test_encoding.py V41_TOOL_CALL_OUTPUT.
        expected = {"role": "assistant", "content": "", "reasoning_content": "reasoning",
                    "tool_calls": [{"type": "function", "function": {
                        "name": "lookup", "arguments": '{"query": "value", "limit": 2}'}}]}
        for mode in ("thinking", "chat"):
            text = LOOKUP_COMPLETION if mode == "thinking" else LOOKUP_COMPLETION.split('</think>', 1)[1]
            result = dict(expected, reasoning_content="reasoning" if mode == "thinking" else "")
            self.assertEqual(codec.parse_completion(text, thinking_mode=mode), result)
            self.assertEqual(codec.parse_completion(text[:-len(EOS)], thinking_mode=mode), result)
            parsed = self.parse_cli("--thinking-mode", mode, "--text-file", "-", stdin=text)
            self.assertEqual((parsed.returncode, parsed.stderr), (0, ""))
            self.assertEqual(json.loads(parsed.stdout), result)
        official = LOOKUP_COMPLETION.replace('reasoning</think>', '  reason  </think>summary')
        combined = dict(expected, content="summary", reasoning_content="  reason  ")
        self.assertEqual(codec.parse_completion(official), combined)
        parsed = self.parse_cli("--text-file", "-", stdin=official)
        self.assertEqual((parsed.returncode, parsed.stderr), (0, ""))
        self.assertEqual(json.loads(parsed.stdout), combined)
        plain = self.parse_cli("--text", "reasoning</think>answer" + EOS)
        self.assertEqual(json.loads(plain.stdout), dict(expected, content="answer", tool_calls=[]))
        self.assertEqual(codec.parse_completion(EOS, thinking_mode="chat"),
                         dict(expected, content="", reasoning_content="", tool_calls=[]))
        for namespace in (None, "search", "files"):
            call = {"type": "function", "function": {"name": "lookup", "arguments": '{"query":"value","limit":2}'}}
            if namespace:
                call["namespace"] = namespace
            text = LOOKUP_COMPLETION.replace('name="lookup"', f'name="{namespace}::lookup"') if namespace else LOOKUP_COMPLETION
            self.assert_chat([{"role": "assistant", "reasoning_content": "reasoning", "tool_calls": [call]}],
                             SYSTEM + EFFORT + text, add_bos=False)
            parsed = codec.parse_completion(text)
            self.assertEqual(parsed["tool_calls"][0]["function"], expected["tool_calls"][0]["function"])
            self.assertEqual(parsed["tool_calls"][0].get("namespace"), namespace)

    def test_p0086_parameter_semantics(self):
        for value in ({}, {"s": '你好\n"x"', "n": None, "a": [True, 2], "o": {"x": False}},
                      '{"x":2}', json.dumps('{"x":2}'), 'raw', '[1,2]'):
            call = {"function": {"name": "lookup", "arguments": value}}
            text = codec.render_chat([{"role": "assistant", "tool_calls": [call]}],
                                     thinking_mode="chat", add_bos=False)
            parsed = json.loads(codec.parse_completion(text, thinking_mode="chat")["tool_calls"][0]["function"]["arguments"])
            expected = value if isinstance(value, dict) else ({"arguments": value} if value in ('raw', '[1,2]') else {"x": 2})
            self.assertEqual(parsed, expected)
        tool = {"type": "function", "namespace": {"name": "search", "description": "Search tools."},
                "function": LOOKUP_TOOL["function"]}
        schema = LOOKUP.replace('"name": "lookup"', '"name": "search::lookup"').replace(
            '"description": "Look up a value"', '"description": "Search tools.\\nLook up a value"')
        self.assert_chat([{"role": "system", "tools": [tool]}],
                         BOS + SYSTEM + "\n\n" + TOOLS_TEMPLATE.format(schemas=schema), thinking_mode="chat")

    def test_p0086_cli_boundaries(self):
        invalid = [LOOKUP_COMPLETION + 'tail', LOOKUP_COMPLETION.replace('</think>', ''),
                   LOOKUP_COMPLETION.replace('name="limit"', 'name="query"'),
                   LOOKUP_COMPLETION.replace('string="false">2', 'string="false">undefined'),
                   LOOKUP_COMPLETION.replace('</｜DSML｜ parameter>\n', '</｜DSML｜ parameter>', 1),
                   LOOKUP_COMPLETION.replace('</｜DSML｜ parameter>\n', '</｜DSML｜ parameter>junk\n', 1),
                   LOOKUP_COMPLETION.replace('string="false">2', 'string="false">' + '[' * 11000 + '0' + ']' * 11000),
                   LOOKUP_COMPLETION.replace('</｜DSML｜ calls>', ''),
                   LOOKUP_COMPLETION.replace('name="lookup"', 'name="a::b::c"'),
                   'reasoning</think>missing EOS']
        for text in invalid:
            with self.subTest(text=text[:80]):
                parsed = self.parse_cli("--text-file", "-", stdin=text)
                self.assertEqual((parsed.returncode, parsed.stdout), (2, ""))
                self.assertIn("invalid-completion", parsed.stderr)
                self.assertNotIn("Traceback", parsed.stderr)
        for payload in ({"messages": [], "tools": {}},
                        {"messages": [{"role": "system", "tools": []}], "tools": [LOOKUP_TOOL]},
                        [{"role": "assistant", "tool_calls": [{"function": {"name": "f"}}]}],
                        [{"role": "assistant", "tool_calls": [{"function": {"name": 'bad"name', "arguments": {}}}]}],
                        [{"role": "tool", "tool_call_id": 1, "content": "a"}]):
            result = self.cli("chat", "--messages", "-", stdin=json.dumps(payload))
            self.assertEqual((result.returncode, result.stdout), (2, ""))
            self.assertIn("invalid-tools", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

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
            ([{"role": "tool_result", "content": "a"}], "unsupported-tools"),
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
