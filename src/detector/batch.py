"""Batch mode for API generators: the same prompts at about half price, with
replies arriving within 24 hours (usually much sooner) instead of seconds.

How it works. generate_mirrors.py runs its usual per-row logic (title, then
script, then retries) in one thread per source row, but hands each thread a
BatchGenerator. Its chat() does not call the API: it records the request and
waits. When every thread is waiting, BatchRunner sends all waiting requests as
provider batches, polls until one ends, and gives each thread its reply. A
title-then-script mirror therefore takes two batch rounds, plus one more for
each retry.

Nothing is paid for twice. Every reply is appended to a cache file, and every
submitted batch id is saved, both under the state directory. Re-running the
same command rebuilds the same requests (the per-row seeds are stable), takes
cached replies at once, and waits for batches that are still running instead of
re-sending their requests. Failed requests are not cached, so a re-run retries
them.

Request settings (reasoning effort, thinking, temperature) are the ones the
normal generator settles on; generate_mirrors.py makes one tiny direct call per
model first, so a parameter a model rejects is found in seconds, not after a
batch has failed.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from detector.generators import Refused, _UsageMixin, to_gemini_contents

BATCH_PROVIDERS = ("anthropic", "openai", "gemini")
_ctx = threading.local()


@dataclass
class Reply:
    status: str                  # "ok", "refused" or "error"
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    detail: str = ""


def set_task(task_id: str) -> None:
    """Name the work this thread is doing (e.g. 'openai:gpt-6.2-astra|123'). Request keys
    include it and a per-thread call number, so a retry that repeats the same prompt is
    still a new request (a new sample), while a re-run rebuilds identical keys."""
    _ctx.task, _ctx.calls = task_id, 0


def next_key(model: str, messages: list[dict], max_tokens: int, temperature) -> str:
    _ctx.calls = getattr(_ctx, "calls", 0) + 1
    blob = json.dumps([model, getattr(_ctx, "task", None), _ctx.calls, messages, max_tokens, temperature],
                      sort_keys=True, ensure_ascii=False)
    return "m" + hashlib.sha1(blob.encode("utf-8")).hexdigest()   # 41 chars: fits every provider's id limit


# ------------------------------------------------------------- provider adapters
# Each adapter: build(key, messages, max_tokens, temperature) -> one request;
# submit(requests) -> batch id; poll(id) -> (ended, status text);
# results(id, keys) -> iterable of (key, Reply).

class AnthropicBatches:
    chunk = 10_000               # limit is 100,000 requests / 256 MB per batch

    def __init__(self, gen):
        self.gen, self.client = gen, gen._client

    def build(self, key, messages, max_tokens, temperature):
        return {"custom_id": key, "params": {"model": self.gen.name, "max_tokens": max_tokens + 1024,
                                              "messages": messages, **self.gen._extra}}

    def submit(self, requests):
        return self.client.messages.batches.create(requests=requests).id

    def poll(self, batch_id):
        b = self.client.messages.batches.retrieve(batch_id)
        c = b.request_counts
        return b.processing_status == "ended", (f"{b.processing_status}: {c.succeeded} ok, {c.errored} errored, "
                                                f"{c.processing} processing")

    def results(self, batch_id, keys):
        for r in self.client.messages.batches.results(batch_id):
            res = r.result
            if res.type != "succeeded":
                yield r.custom_id, Reply("error", detail=f"{res.type}: {getattr(res, 'error', '')}"[:300])
                continue
            m = res.message
            text = "".join(b.text for b in m.content if b.type == "text")
            status = "refused" if m.stop_reason == "refusal" else "ok"
            yield r.custom_id, Reply(status, text, m.usage.input_tokens, m.usage.output_tokens)


class OpenAIBatches:
    chunk = 10_000               # limit is 50,000 requests / 200 MB per input file

    def __init__(self, gen):
        self.gen, self.client = gen, gen._client

    def build(self, key, messages, max_tokens, temperature):
        g = self.gen
        body = {"model": g.name, "messages": messages,
                # reasoning tokens count against max_completion_tokens (same rule as OpenAIGenerator)
                "max_completion_tokens": max_tokens + (0 if g.effort in ("none", None) else 2048)}
        if g.effort is not None:
            body["reasoning_effort"] = g.effort
        if g.sends_temperature:
            body["temperature"] = temperature
        return {"custom_id": key, "method": "POST", "url": "/v1/chat/completions", "body": body}

    def submit(self, requests):
        data = "\n".join(json.dumps(r, ensure_ascii=False) for r in requests).encode("utf-8")
        f = self.client.files.create(file=("mirrors.jsonl", data), purpose="batch")
        return self.client.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions",
                                          completion_window="24h").id

    def poll(self, batch_id):
        b = self.client.batches.retrieve(batch_id)
        c = b.request_counts
        text = b.status + (f": {c.completed}/{c.total} done, {c.failed} failed" if c else "")
        if b.errors and b.errors.data:
            text += " | " + "; ".join(str(e.message) for e in b.errors.data)[:300]
        return b.status in ("completed", "failed", "expired", "cancelled"), text

    def results(self, batch_id, keys):
        b = self.client.batches.retrieve(batch_id)
        for file_id in (b.output_file_id, b.error_file_id):
            if file_id:
                yield from parse_openai_lines(self.client.files.content(file_id).text)


def parse_openai_lines(text: str):
    """OpenAI batch output/error JSONL -> (key, Reply)."""
    for line in text.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        resp = r.get("response") or {}
        body = resp.get("body") or {}
        if r.get("error") or resp.get("status_code") != 200:
            err = r.get("error") or body.get("error") or {}
            msg = err.get("message", err) if isinstance(err, dict) else err
            yield r.get("custom_id"), Reply("error", detail=f"{resp.get('status_code')}: {msg}"[:300])
            continue
        usage = body.get("usage") or {}
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        refused = choice.get("finish_reason") == "content_filter" or bool(msg.get("refusal"))
        yield r.get("custom_id"), Reply("refused" if refused else "ok", msg.get("content") or "",
                                        usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0)


class GeminiBatches:
    chunk = 500                  # inline requests: the whole batch must stay under 20 MB
    ENDED = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED",
             "JOB_STATE_PARTIALLY_SUCCEEDED"}

    def __init__(self, gen):
        self.gen, self.client = gen, gen._client     # keep gen: its client closes when gen is collected

    def build(self, key, messages, max_tokens, temperature):
        cfg = {"max_output_tokens": max_tokens + (2048 if self.gen._thinking else 0)}
        if self.gen._thinking:
            cfg["thinking_config"] = {"thinking_level": "LOW"}
        return {"contents": to_gemini_contents(messages), "config": cfg, "metadata": {"key": key}}

    def submit(self, requests):
        return self.client.batches.create(model=self.gen.name, src=requests,
                                          config={"display_name": "mirrors"}).name

    def poll(self, batch_id):
        j = self.client.batches.get(name=batch_id)
        state = j.state.name if j.state else "UNKNOWN"
        return state in self.ENDED, state + (f" | {j.error}"[:300] if j.error else "")

    def results(self, batch_id, keys):
        j = self.client.batches.get(name=batch_id)
        responses = (j.dest.inlined_responses if j.dest else None) or []
        for i, r in enumerate(responses):
            key = (r.metadata or {}).get("key") or (keys[i] if i < len(keys) else None)   # order matches the input
            if r.error or r.response is None:
                yield key, Reply("error", detail=str(r.error)[:300])
                continue
            resp, um = r.response, r.response.usage_metadata
            tin = (um.prompt_token_count or 0) if um else 0
            tout = ((um.candidates_token_count or 0) + (um.thoughts_token_count or 0)) if um else 0
            text = resp.text or ""
            fb = resp.prompt_feedback
            refused = not text and fb is not None and bool(fb.block_reason)
            yield key, Reply("refused" if refused else "ok", text, tin, tout)


ADAPTERS = {"anthropic": AnthropicBatches, "openai": OpenAIBatches, "gemini": GeminiBatches}


# ------------------------------------------------------------------- generator
class BatchGenerator(_UsageMixin):
    """Drop-in for a generator (same chat() interface); requests go out in batches via the runner."""
    is_api = True

    def __init__(self, name: str, api, runner: "BatchRunner", state_dir: str | Path, sends_temperature=False,
                 label: str | None = None):
        self.name, self.api, self.runner = name, api, runner
        self.sends_temperature = sends_temperature
        stem = re.sub(r"[^\w.-]+", "_", label or name)
        state_dir = Path(state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = state_dir / f"{stem}.replies.jsonl"
        self.state_path = state_dir / f"{stem}.batches.json"
        self.replies: dict[str, Reply] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    key = d.pop("key")
                    self.replies[key] = Reply(**d)
        self.batches: list[dict] = json.loads(self.state_path.read_text()) if self.state_path.exists() else []
        self.open_keys = {k for b in self.batches if not b["done"] for k in b["keys"]}
        self.pending: dict[str, object] = {}    # key -> request, not yet submitted
        self.failed: dict[str, Reply] = {}      # this run only; re-runs retry them
        self.waiters: Counter = Counter()
        self.stopped: str | None = None
        self.submitted = 0
        runner.add(self)

    @classmethod
    def from_generator(cls, gen, provider: str, runner: "BatchRunner", state_dir):
        return cls(gen.name, ADAPTERS[provider](gen), runner, state_dir, gen.sends_temperature,
                   label=f"{provider}_{gen.name}")

    def chat(self, messages, max_tokens, temperature) -> str:
        key = next_key(self.name, messages, max_tokens, temperature)
        cv = self.runner.cv
        with cv:
            if key not in self.replies and key not in self.failed:
                if self.stopped:
                    raise RuntimeError(self.stopped)
                if key not in self.open_keys:
                    self.pending[key] = self.api.build(key, messages, max_tokens, temperature)
                self.waiters[key] += 1
                self.runner.waiting += 1
                cv.notify_all()
                cv.wait_for(lambda: key in self.replies or key in self.failed)
            reply = self.replies.get(key) or self.failed[key]
        if reply.status == "refused":
            raise Refused(reply.detail or None)
        if reply.status == "error":
            raise RuntimeError(reply.detail)
        return reply.text

    # --- called by the runner (cv held where noted)
    def _resolve(self, key, reply: Reply):
        """cv held. Record a reply and release the threads waiting on it."""
        if reply.status == "error":
            self.failed[key] = reply
        else:
            self.replies[key] = reply
        self.runner.waiting -= self.waiters.pop(key, 0)

    def _save_state(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.batches))
        tmp.replace(self.state_path)

    def submit(self, items: list[tuple[str, object]]):
        """Send pending requests in chunks. On failure, stop this generator for the run."""
        for start in range(0, len(items), self.api.chunk):
            part = items[start:start + self.api.chunk]
            try:
                batch_id = self.api.submit([req for _, req in part])
            except Exception as e:
                msg = f"{self.name}: batch submit failed ({type(e).__name__}: {str(e)[:300]})"
                print(msg)
                with self.runner.cv:
                    self.stopped = msg
                    for key, _ in items[start:]:
                        self._resolve(key, Reply("error", detail=msg))
                    self.runner.cv.notify_all()
                return
            keys = [k for k, _ in part]
            with self.runner.cv:
                self.batches.append({"id": batch_id, "keys": keys, "done": False, "created": time.time()})
                self.open_keys.update(keys)
                self._save_state()
            self.submitted += len(part)
            print(f"{self.name}: submitted batch {batch_id} ({len(part)} requests)")

    def collect(self, batch: dict):
        results = list(self.api.results(batch["id"], batch["keys"]))
        with self.runner.cv:
            seen = set()
            with self.cache_path.open("a", encoding="utf-8") as f:
                for key, reply in results:
                    if key is None:
                        continue
                    seen.add(key)
                    if reply.status != "error":
                        f.write(json.dumps({"key": key, **asdict(reply)}, ensure_ascii=False) + "\n")
                        self._add_usage(reply.input_tokens, reply.output_tokens)
                    self._resolve(key, reply)
            for key in batch["keys"]:
                if key not in seen:
                    self._resolve(key, Reply("error", detail="missing from batch results"))
            batch["done"] = True
            self.open_keys.difference_update(batch["keys"])
            self._save_state()
            n_err = sum(1 for _, r in results if r.status == "error") + len(set(batch["keys"]) - seen)
            if n_err == len(batch["keys"]) and n_err >= 3:
                # The whole batch failed (out of credit, spend limit, bad key...): retrying would only
                # send more failing batches. Stop this generator; a re-run resumes it.
                errs = [r.detail for _, r in results if r.status == "error"][:1] or ["no results returned"]
                self.stopped = f"{self.name}: every request in batch {batch['id']} failed ({errs[0]}); stopped"
                for key in list(self.pending) + list(self.waiters):
                    self._resolve(key, Reply("error", detail=self.stopped))
                self.pending = {}
                print(self.stopped)
            self.runner.cv.notify_all()
        print(f"{self.name}: batch {batch['id']} collected ({len(results) - n_err} replies, {n_err} failed)")

    def close(self):
        pass


# ---------------------------------------------------------------------- runner
class BatchRunner:
    """Runs task functions in threads; whenever all of them are waiting on replies, submits
    the waiting requests and polls the open batches until one ends."""

    def __init__(self, poll_seconds: float = 60):
        self.cv = threading.Condition()
        self.poll_seconds = poll_seconds
        self.collectors: list[BatchGenerator] = []
        self.waiting = 0
        self.live = 0
        self.errors: list[BaseException] = []

    def add(self, collector: BatchGenerator):
        self.collectors.append(collector)

    def run(self, tasks):
        if not tasks:
            return
        old = threading.stack_size()
        threading.stack_size(512 * 1024)          # thousands of mostly idle threads
        self.live = len(tasks)

        def wrap(fn):
            try:
                fn()
            except BaseException as e:            # never leave the runner waiting on a dead thread
                self.errors.append(e)
            finally:
                with self.cv:
                    self.live -= 1
                    self.cv.notify_all()

        threads = [threading.Thread(target=wrap, args=(t,), daemon=True) for t in tasks]
        try:
            for t in threads:
                t.start()
        finally:
            threading.stack_size(old)

        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.waiting >= self.live)
                if self.live == 0:
                    break
                todo = [(c, list(c.pending.items())) for c in self.collectors if c.pending]
                for c in self.collectors:
                    c.pending = {}
            for c, items in todo:
                c.submit(items)
            self._wait_for_a_batch()
        for t in threads:
            t.join()
        still_open = [b["id"] for c in self.collectors for b in c.batches if not b["done"]]
        if still_open:
            print(f"{len(still_open)} batch(es) still running at the provider: {still_open}. Their replies are "
                  f"not lost: re-run the same command later to collect them.")
        if self.errors:
            raise self.errors[0]

    def _wait_for_a_batch(self):
        """Poll open batches until at least one has ended and is collected."""
        while True:
            open_batches = [(c, b) for c in self.collectors for b in c.batches if not b["done"]]
            if not open_batches:
                with self.cv:
                    if self.waiting >= self.live > 0 and not any(c.pending for c in self.collectors):
                        raise RuntimeError("batch runner stalled: threads are waiting but nothing is queued")
                return
            collected = False
            for c, b in open_batches:
                try:
                    ended, status = c.api.poll(b["id"])
                except Exception as e:             # network blip: try again next poll
                    print(f"{c.name}: poll {b['id']} failed ({type(e).__name__}: {str(e)[:200]})")
                    continue
                print(f"{time.strftime('%H:%M:%S')} {c.name}: {b['id']} {status}")
                if ended:
                    c.collect(b)
                    collected = True
            if collected:
                return
            time.sleep(self.poll_seconds)
