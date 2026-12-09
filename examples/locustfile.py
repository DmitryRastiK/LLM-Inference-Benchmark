"""Optional closed-loop comparator using the same streaming chat workload."""

import logging
import os
from contextlib import closing
from itertools import count
from pathlib import Path

import httpx
from gevent import Timeout, get_hub
from httpx_sse import EventSource, SSEError
from locust import User, events, task

from llm_bench.client import _choices, _decode_object, _finish_reason, _ProtocolError
from llm_bench.config import BenchConfig, ConfigError, load_config
from llm_bench.load import _prompt_rng


@events.init.add_listener
def load_profile(environment, **_):
    path = os.environ.get("BENCH_LOCUST_CONFIG")
    if not path:
        raise SystemExit("Set BENCH_LOCUST_CONFIG to the benchmark profile path")
    try:
        config = load_config(Path(path), os.environ)
    except ConfigError:
        raise SystemExit("Cannot read the benchmark profile") from None
    if (
        config.load.mode != "closed-loop"
        or not config.generation.stream
        or config.target.endpoint != "chat/completions"
    ):
        raise SystemExit(
            "Locust requires a closed-loop streaming Chat Completions profile"
        )
    if environment.host and environment.host.rstrip("/") != config.target.base_url:
        raise SystemExit("Set target.base_url or BENCH_BASE_URL to select the endpoint")
    CompletionUser.config = config
    # Synchronous dataset loading can leave gevent's cached timer behind.
    get_hub().loop.update_now()


class CompletionUser(User):
    config: BenchConfig
    client_ids = count()

    def on_start(self):
        for name in ("httpx", "httpcore"):
            logger = logging.getLogger(name)
            logger.setLevel(max(logger.level, logging.WARNING))
        headers = {"Accept": "text/event-stream"}
        if self.config.api_key is not None:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        self.http = httpx.Client(
            base_url=self.config.target.base_url,
            headers=headers,
            timeout=None,
            trust_env=False,
            follow_redirects=False,
        )
        self.prompts = _prompt_rng(
            self.config.workload.seed, "measurement", next(self.client_ids)
        )

    def on_stop(self):
        self.http.close()

    def wait_time(self):
        return self.config.load.think_time_s or 0.0

    @task
    def complete(self):
        workload, generation = self.config.workload, self.config.generation
        prompt_id = self.prompts.randrange(len(workload.prompts))
        caps = workload.max_tokens_by_prompt
        payload = {
            "model": self.config.target.model,
            "messages": [{"role": "user", "content": workload.prompts[prompt_id]}],
            "stream": True,
            "max_tokens": generation.max_tokens if caps is None else caps[prompt_id],
            "temperature": generation.temperature,
        }
        if generation.include_usage:
            payload["stream_options"] = {"include_usage": True}

        with self.environment.events.request.measure(
            "POST", "/v1/chat/completions"
        ) as sample:
            response = None
            try:
                with (
                    Timeout(self.config.load.timeout_s, TimeoutError),
                    self.http.stream(
                        "POST", "chat/completions", json=payload
                    ) as response,
                ):
                    response.raise_for_status()
                    _read_terminal_event(response)
            except TimeoutError:
                sample["exception"] = RuntimeError("request timeout")
            except httpx.HTTPStatusError as error:
                sample["exception"] = RuntimeError(f"HTTP {error.response.status_code}")
            except (SSEError, _ProtocolError, httpx.DecodingError):
                sample["exception"] = RuntimeError("invalid SSE response")
            except httpx.RequestError:
                sample["exception"] = RuntimeError("transport error")
            finally:
                if response is not None:
                    sample["response_length"] = response.num_bytes_downloaded


def _read_terminal_event(response: httpx.Response) -> None:
    content_type = response.headers.get("content-type", "").partition(";")[0]
    if content_type.strip().lower() != "text/event-stream":
        raise _ProtocolError
    response.headers["content-type"] = "text/event-stream"
    response.encoding = "utf-8-sig"
    finished = False
    with closing(EventSource(response).iter_sse()) as events:
        for event in events:
            if event.event == "error":
                raise _ProtocolError
            if not event.data:
                continue
            if event.data.strip() == "[DONE]":
                if finished:
                    return
                raise _ProtocolError
            choices = _choices(_decode_object(event.data))
            if choices:
                if finished or not isinstance(choices[0], dict):
                    raise _ProtocolError
                finished = _finish_reason(choices[0].get("finish_reason")) is not None
    raise _ProtocolError
