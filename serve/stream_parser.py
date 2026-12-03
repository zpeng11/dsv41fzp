"""Incremental completion parser separating reasoning, content, stop strings and DSML tool calls."""

from tools import text_codec as codec

DSML_PREFIX = "\n\n" + codec.DSML_CALLS


class StreamParser:
    """Streams safe text deltas while delegating complete DSML blocks to text_codec."""

    def __init__(self, tokenizer, *, thinking_mode: str = "thinking",
                 stop_strings: list[str] | None = None):
        assert thinking_mode in ("chat", "thinking")
        self._tokenizer = tokenizer
        self._thinking_mode = thinking_mode
        self._stop_strings = list(stop_strings or ())
        self._ids: list[int] = []
        self._state = "thinking" if thinking_mode == "thinking" else "content"
        self._emitted_reasoning = 0
        self._content_start = 0
        self._emitted_content = 0
        self._saw_eos = False
        self._stopped_by_text = False
        self._tool_calls: list[dict] = []
        self._think_lookback = len(codec.THINKING_END_TOKEN) - 1
        self._content_lookback = max(
            [len(DSML_PREFIX) - 1] + [len(s) - 1 for s in self._stop_strings]
        )

    @staticmethod
    def _trim_incomplete_utf8(text: str) -> str:
        while text.endswith("\ufffd"):
            text = text[:-1]
        return text

    def _decoded(self) -> str:
        return codec.decode_ids(self._tokenizer, self._ids,
                                skip_special_tokens=False)

    def _earliest_stop(self, text: str) -> int:
        best = -1
        for stop in self._stop_strings:
            idx = text.find(stop)
            if idx >= 0 and (best < 0 or idx < best):
                best = idx
        return best

    def _strip_eos(self, raw: str) -> str:
        if raw.endswith(codec.EOS_TOKEN):
            self._saw_eos = True
            return raw[:-len(codec.EOS_TOKEN)]
        return raw

    def feed(self, token_id: int) -> tuple[list[dict], bool]:
        """Consume one generated token and return (OpenAI delta dicts, stop_hit)."""
        if self._stopped_by_text or self._tool_calls:
            return [], False
        self._ids.append(token_id)
        if self._state == "dsml":
            return self._finish_tools()

        text = self._strip_eos(self._decoded())
        deltas: list[dict] = []

        if self._state == "thinking":
            end_idx = text.find(codec.THINKING_END_TOKEN)
            if end_idx >= 0:
                piece = text[self._emitted_reasoning:end_idx]
                if piece:
                    deltas.append({"reasoning_content": piece})
                self._emitted_reasoning = end_idx
                self._content_start = end_idx + len(codec.THINKING_END_TOKEN)
                self._state = "content"
            else:
                safe_end = max(self._emitted_reasoning,
                               len(self._trim_incomplete_utf8(text)) - self._think_lookback)
                piece = text[self._emitted_reasoning:safe_end]
                if piece:
                    deltas.append({"reasoning_content": piece})
                    self._emitted_reasoning = safe_end
                return deltas, False

        if self._state == "content":
            body = text[self._content_start:]
            stop_idx = self._earliest_stop(body)
            dsml_idx = body.find(DSML_PREFIX)
            if stop_idx >= 0 and (dsml_idx < 0 or stop_idx < dsml_idx):
                piece = body[self._emitted_content:stop_idx]
                if piece:
                    deltas.append({"content": piece})
                self._emitted_content = stop_idx
                self._stopped_by_text = True
                return deltas, True
            if dsml_idx >= 0:
                piece = body[self._emitted_content:dsml_idx]
                if piece:
                    deltas.append({"content": piece})
                self._emitted_content = dsml_idx
                self._state = "dsml"
                tool_deltas, complete = self._finish_tools()
                return deltas + tool_deltas, complete
            safe_end = max(
                self._emitted_content,
                len(self._trim_incomplete_utf8(body)) - self._content_lookback,
            )
            piece = body[self._emitted_content:safe_end]
            if piece:
                deltas.append({"content": piece})
                self._emitted_content = safe_end

        return deltas, False

    def _finish_tools(self) -> tuple[list[dict], bool]:
        raw = self._decoded()
        end = raw.find(codec.DSML_CALLS_END)
        if end < 0:
            return [], False
        raw = raw[:end + len(codec.DSML_CALLS_END)]
        try:
            parsed = codec.parse_completion(raw, thinking_mode=self._thinking_mode)
        except codec.CodecError:
            return [], False
        self._tool_calls = [dict(call, id=f"call_{idx}")
                            for idx, call in enumerate(parsed["tool_calls"])]
        if not self._tool_calls:
            return [], False
        return [{"tool_calls": [dict(call, index=idx)
                                 for idx, call in enumerate(self._tool_calls)]}], True

    def finalize(self, runner_finish_reason: str) -> tuple[list[dict], str, list[dict]]:
        """Flush buffered text and parse any completed DSML block."""
        if self._tool_calls:
            return [], "tool_calls", self._tool_calls
        if self._stopped_by_text:
            return [], "stop", []

        raw = self._decoded() if self._ids else ""
        text = self._strip_eos(raw)
        deltas: list[dict] = []

        if self._state == "thinking":
            end_idx = text.find(codec.THINKING_END_TOKEN)
            if end_idx >= 0:
                piece = text[self._emitted_reasoning:end_idx]
                if piece:
                    deltas.append({"reasoning_content": piece})
                self._content_start = end_idx + len(codec.THINKING_END_TOKEN)
                self._state = "content"
            else:
                piece = text[self._emitted_reasoning:]
                if piece:
                    deltas.append({"reasoning_content": piece})
                reason = "stop" if (runner_finish_reason == "stop" or self._saw_eos) else "length"
                return deltas, reason, []

        if self._state == "content":
            body = text[self._content_start:]
            stop_idx = self._earliest_stop(body)
            dsml_idx = body.find(DSML_PREFIX)
            if stop_idx >= 0 and (dsml_idx < 0 or stop_idx < dsml_idx):
                piece = body[self._emitted_content:stop_idx]
                if piece:
                    deltas.append({"content": piece})
                return deltas, "stop", []
            if dsml_idx >= 0:
                piece = body[self._emitted_content:dsml_idx]
                if piece:
                    deltas.append({"content": piece})
                self._state = "dsml"
            else:
                piece = body[self._emitted_content:]
                if piece:
                    deltas.append({"content": piece})
                reason = "stop" if (runner_finish_reason == "stop" or self._saw_eos) else "length"
                return deltas, reason, []

        # Complete DSML blocks delegate strictly to tools/text_codec.py; truncated
        # blocks close cleanly with finish_reason="length".
        try:
            parsed = codec.parse_completion(raw, thinking_mode=self._thinking_mode)
        except codec.CodecError:
            reason = "length" if runner_finish_reason in ("length", "capacity") else "stop"
            return deltas, reason, []

        calls = []
        for idx, call in enumerate(parsed["tool_calls"]):
            entry = dict(call)
            entry["id"] = f"call_{idx}"
            calls.append(entry)
        if calls:
            sse_calls = [dict(call, index=idx) for idx, call in enumerate(calls)]
            deltas.append({"tool_calls": sse_calls})
            return deltas, "tool_calls", calls

        reason = "stop" if (runner_finish_reason == "stop" or self._saw_eos) else "length"
        return deltas, reason, []
