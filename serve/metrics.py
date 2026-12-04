"""Thread-safe serving monitor for /health and /metrics (JSON + Prometheus)."""

import threading
import time


class MetricsStore:
    """Tracks runner readiness, queue depth, token counts and phase latencies."""

    def __init__(self, model_name: str):
        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._model_name = model_name
        self._state = "loading"
        self._engine_version = ""
        self._git_sha = ""
        self._dirty = False
        self._load: dict = {}
        self._peak_rss_kib = 0

        self._requests_total = 0
        self._requests_ok = 0
        self._requests_error = 0
        self._requests_rejected_queue = 0
        self._requests_cancelled = 0
        self._active = 0
        self._queued = 0

        self._prompt_tokens_total = 0
        self._completion_tokens_total = 0
        self._prefix_cache_hits = 0
        self._prefix_cache_misses = 0
        self._prefix_cache_tokens_reused = 0
        self._ttft_last = 0.0
        self._tpot_last = 0.0
        self._prompt_seconds = 0.0
        self._generation_seconds = 0.0
        self._lookup_seconds = 0.0
        self._model_seconds = 0.0
        self._sampling_seconds = 0.0
        self._reset_seconds = 0.0

    def set_ready(self, ready_info: dict) -> None:
        with self._lock:
            self._state = "ready"
            self._engine_version = str(ready_info.get("engine_version", ""))
            self._git_sha = str(ready_info.get("git_sha", ""))
            self._dirty = bool(ready_info.get("dirty", False))
            self._load = dict(ready_info.get("load", {}))

    def set_unhealthy(self) -> None:
        with self._lock:
            self._state = "unhealthy"

    def on_rejected(self) -> None:
        with self._lock:
            self._requests_total += 1
            self._requests_rejected_queue += 1

    def on_enqueue(self) -> None:
        with self._lock:
            self._requests_total += 1
            self._queued += 1

    def on_dequeue_start(self) -> None:
        with self._lock:
            self._queued -= 1
            self._active += 1
            if self._state == "ready":
                self._state = "busy"

    def on_prefix_cache(self, *, hit: bool, tokens_reused: int = 0) -> None:
        with self._lock:
            if hit:
                self._prefix_cache_hits += 1
                self._prefix_cache_tokens_reused += tokens_reused
            else:
                self._prefix_cache_misses += 1

    def on_finish(self, *, ok: bool, cancelled: bool = False,
                  prompt_tokens: int = 0, completion_tokens: int = 0,
                  ttft: float = 0.0, tpot: float = 0.0,
                  runner_metrics: dict | None = None) -> None:
        with self._lock:
            self._active -= 1
            if self._state == "busy" and self._active == 0:
                self._state = "ready"
            if cancelled:
                self._requests_cancelled += 1
            elif ok:
                self._requests_ok += 1
            else:
                self._requests_error += 1
            self._prompt_tokens_total += prompt_tokens
            self._completion_tokens_total += completion_tokens
            if ttft > 0.0:
                self._ttft_last = ttft
            if tpot > 0.0:
                self._tpot_last = tpot
            if runner_metrics:
                self._prompt_seconds += float(runner_metrics.get("prompt_seconds", 0.0))
                self._generation_seconds += float(runner_metrics.get("generation_seconds", 0.0))
                self._lookup_seconds += float(runner_metrics.get("lookup_seconds", 0.0))
                self._model_seconds += float(runner_metrics.get("model_seconds", 0.0))
                self._sampling_seconds += float(runner_metrics.get("sampling_seconds", 0.0))
                self._reset_seconds += float(runner_metrics.get("reset_seconds", 0.0))
                rss = int(runner_metrics.get("peak_rss_kib", 0))
                if rss > self._peak_rss_kib:
                    self._peak_rss_kib = rss

    def health(self, *, runner_alive: bool, position: int,
               capacity: int) -> tuple[int, dict]:
        with self._lock:
            state = self._state if runner_alive else "unhealthy"
            status_code = 200 if state in ("ready", "busy") else 503
            payload = {
                "status": state,
                "engine_version": self._engine_version,
                "git_sha": self._git_sha,
                "dirty": self._dirty,
                "model": self._model_name,
                "runner_alive": runner_alive,
                "active_requests": self._active,
                "queued_requests": self._queued,
                "session_position": position,
                "session_capacity": capacity,
                "uptime_seconds": round(time.monotonic() - self._started_at, 6),
            }
            return status_code, payload

    def json_snapshot(self, peak_rss_kib: int = 0) -> dict:
        with self._lock:
            rss = max(self._peak_rss_kib, peak_rss_kib)
            return {
                "schema": "df_serve.metrics/1",
                "engine_version": self._engine_version,
                "git_sha": self._git_sha,
                "dirty": self._dirty,
                "model": self._model_name,
                "uptime_seconds": round(time.monotonic() - self._started_at, 6),
                "load": dict(self._load),
                "peak_rss_kib": rss,
                "requests": {
                    "total": self._requests_total,
                    "ok": self._requests_ok,
                    "error": self._requests_error,
                    "rejected_queue": self._requests_rejected_queue,
                    "cancelled": self._requests_cancelled,
                    "active": self._active,
                    "queued": self._queued,
                },
                "tokens": {
                    "prompt_total": self._prompt_tokens_total,
                    "completion_total": self._completion_tokens_total,
                },
                "prefix_cache": {
                    "hits": self._prefix_cache_hits,
                    "misses": self._prefix_cache_misses,
                    "tokens_reused": self._prefix_cache_tokens_reused,
                },
                "latency": {
                    "ttft_seconds_last": self._ttft_last,
                    "tpot_seconds_last": self._tpot_last,
                    "prompt_seconds_total": self._prompt_seconds,
                    "generation_seconds_total": self._generation_seconds,
                    "lookup_seconds_total": self._lookup_seconds,
                    "model_seconds_total": self._model_seconds,
                    "sampling_seconds_total": self._sampling_seconds,
                    "reset_seconds_total": self._reset_seconds,
                },
                "extensions": {},
            }

    def prometheus_text(self, peak_rss_kib: int = 0) -> str:
        snap = self.json_snapshot(peak_rss_kib=peak_rss_kib)
        req = snap["requests"]
        tok = snap["tokens"]
        pc = snap["prefix_cache"]
        lat = snap["latency"]
        lines = [
            f'df_serve_uptime_seconds {snap["uptime_seconds"]}',
            f'df_serve_peak_rss_kib {snap["peak_rss_kib"]}',
            f'df_serve_load_seconds {snap["load"].get("load_seconds", 0.0)}',
            f'df_serve_requests_total{{status="ok"}} {req["ok"]}',
            f'df_serve_requests_total{{status="error"}} {req["error"]}',
            f'df_serve_requests_total{{status="rejected_queue"}} {req["rejected_queue"]}',
            f'df_serve_requests_total{{status="cancelled"}} {req["cancelled"]}',
            f'df_serve_requests_active {req["active"]}',
            f'df_serve_requests_queued {req["queued"]}',
            f'df_serve_prompt_tokens_total {tok["prompt_total"]}',
            f'df_serve_completion_tokens_total {tok["completion_total"]}',
            f'df_serve_prefix_cache_hits_total {pc["hits"]}',
            f'df_serve_prefix_cache_misses_total {pc["misses"]}',
            f'df_serve_prefix_cache_tokens_reused_total {pc["tokens_reused"]}',
            f'df_serve_ttft_seconds_last {lat["ttft_seconds_last"]}',
            f'df_serve_tpot_seconds_last {lat["tpot_seconds_last"]}',
            f'df_serve_prompt_seconds_total {lat["prompt_seconds_total"]}',
            f'df_serve_generation_seconds_total {lat["generation_seconds_total"]}',
            f'df_serve_model_seconds_total {lat["model_seconds_total"]}',
            f'df_serve_sampling_seconds_total {lat["sampling_seconds_total"]}',
            f'df_serve_reset_seconds_total {lat["reset_seconds_total"]}',
        ]
        return "\n".join(lines) + "\n"
