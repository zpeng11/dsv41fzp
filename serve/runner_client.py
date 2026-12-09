"""Subprocess IPC client for `df_model_run --serve-stdio` (df_model_run.stdio/1)."""

import collections
import json
import subprocess
import threading


class RunnerError(Exception):
    """Structured IPC or runner lifecycle failure."""

    def __init__(self, code: str, message: str, *, status_code: int = 502,
                 terminal: bool = False):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.status_code = status_code
        self.terminal = terminal


class RunnerClient:
    """Owns one persistent `df_model_run --serve-stdio` child process."""

    def __init__(self, runner: str, checkpoint: str, engram_tables: str,
                 capacity: int, *, wait_ready: bool = True,
                 env: dict[str, str] | None = None):
        cmd = [
            str(runner), "--serve-stdio",
            "--checkpoint", str(checkpoint),
            "--engram-tables", str(engram_tables),
            "--capacity", str(capacity),
        ]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
            env=env,
        )
        self._write_lock = threading.Lock()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=32)
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

        self.position = 0
        self.capacity = capacity
        self.peak_rss_kib = 0
        self.session_valid = True
        self.ready: dict | None = None
        if wait_ready:
            try:
                self.wait_ready()
            except BaseException:
                self.close()
                raise

    def wait_ready(self) -> dict:
        """Read the startup handshake before processing any other responses."""
        if self.ready is None:
            self.ready = self._read_ready()
        return self.ready

    def _drain_stderr(self) -> None:
        assert self._proc.stderr is not None
        for line in self._proc.stderr:
            self._stderr_tail.append(line.rstrip("\n"))

    def _stderr_summary(self) -> str:
        return " | ".join(self._stderr_tail) if self._stderr_tail else "no stderr"

    def is_alive(self) -> bool:
        return self._proc.poll() is None

    def _send(self, payload: dict) -> None:
        assert self._proc.stdin is not None
        line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        with self._write_lock:
            try:
                self._proc.stdin.write(line + "\n")
                self._proc.stdin.flush()
            except OSError as error:
                raise RunnerError(
                    "runner_unavailable",
                    f"runner stdin closed: {error} ({self._stderr_summary()})",
                    status_code=503,
                ) from error

    def _read_raw(self) -> dict:
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            rc = self._proc.poll()
            raise RunnerError(
                "runner_exited",
                f"runner exited unexpectedly (rc={rc}): {self._stderr_summary()}",
                status_code=503,
            )
        try:
            event = json.loads(line)
        except ValueError as error:
            raise RunnerError(
                "runner_protocol", f"invalid JSON from runner: {error}"
            ) from error
        if not isinstance(event, dict) or "type" not in event:
            raise RunnerError("runner_protocol", "missing event type")
        return event

    def _read_ready(self) -> dict:
        event = self._read_raw()
        if (event.get("type") != "ready" or
                event.get("protocol") != "df_model_run.stdio/1"):
            raise RunnerError(
                "runner_protocol", f"unexpected startup handshake: {event}")
        self.capacity = int(event["capacity"])
        return event

    def _read_for(self, req_id: str) -> dict:
        while True:
            event = self._read_raw()
            if (event.get("type") == "ok" and event.get("cancelled") is False
                    and event.get("id") != req_id):
                continue
            if event.get("id") != req_id:
                raise RunnerError(
                    "runner_protocol",
                    f"mismatched response id {event.get('id')!r} != {req_id!r}",
                )
            return event

    def _raise_if_error(self, event: dict) -> None:
        if event.get("type") != "error":
            return
        if "session_valid" in event:
            self.session_valid = bool(event["session_valid"])
        code = str(event.get("code", "runtime_error"))
        status = 400 if code in (
            "invalid_request", "invalid_json", "capacity_exceeded",
            "unsupported_extension") else 500
        raise RunnerError(code, str(event.get("message", "")), status_code=status,
                          terminal=True)

    def ping(self, req_id: str = "ping") -> dict:
        self._send({"id": req_id, "op": "ping"})
        event = self._read_for(req_id)
        self._raise_if_error(event)
        self.position = int(event["position"])
        self.capacity = int(event["capacity"])
        self.session_valid = bool(event["session_valid"])
        self.peak_rss_kib = int(event["peak_rss_kib"])
        return event

    def reset(self, req_id: str = "reset", capacity: int | None = None) -> dict:
        payload: dict = {"id": req_id, "op": "reset"}
        if capacity is not None:
            payload["capacity"] = capacity
        self._send(payload)
        event = self._read_for(req_id)
        self._raise_if_error(event)
        self.position = 0
        self.capacity = int(event["capacity"])
        self.session_valid = True
        return event

    def cancel(self, req_id: str) -> None:
        if self.is_alive():
            try:
                self._send({"id": req_id, "op": "cancel"})
            except RunnerError:
                pass

    def generate_stream(self, req_id: str, tokens: list[int],
                        max_new_tokens: int, *, sampling: dict,
                        stop_token_ids: list[int], reset: bool = True,
                        capacity: int | None = None, profile: bool = False,
                        include_prompt_steps: bool = False,
                        extensions: dict | None = None):
        payload: dict = {
            "id": req_id,
            "op": "generate",
            "reset": reset,
            "tokens": tokens,
            "max_new_tokens": max_new_tokens,
            "sampling": sampling,
            "stop_token_ids": stop_token_ids,
            "include_prompt_steps": include_prompt_steps,
            "profile": profile,
        }
        if capacity is not None:
            payload["capacity"] = capacity
        if extensions is not None:
            payload["extensions"] = extensions
        self._send(payload)
        return self._generation_events(req_id)

    def _generation_events(self, req_id: str):
        while True:
            event = self._read_for(req_id)
            self._raise_if_error(event)
            kind = event["type"]
            if kind == "token":
                self.position = int(event["position"])
                self.session_valid = True
                yield event
            elif kind == "done":
                self.position = int(event["position"])
                self.session_valid = True
                metrics = event.get("metrics", {})
                if "peak_rss_kib" in metrics:
                    self.peak_rss_kib = int(metrics["peak_rss_kib"])
                yield event
                return
            else:
                raise RunnerError("runner_protocol", f"unexpected event: {kind}")

    def close(self) -> None:
        if self.is_alive():
            try:
                self._send({"id": "shutdown", "op": "shutdown"})
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
        self._stderr_thread.join()
        for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
