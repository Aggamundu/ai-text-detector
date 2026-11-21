"""Batch mode without network: a fake provider stands in for the batch APIs."""
import json
from types import SimpleNamespace

import pytest

from detector.batch import (BatchGenerator, BatchRunner, GeminiBatches, OpenAIBatches, Reply, parse_openai_lines,
                            set_task)
from detector.generators import Refused


class FakeAPI:
    chunk = 3

    def __init__(self, fail_submit=False, refuse=(), error=()):
        self.submitted, self.batches = [], {}
        self.fail_submit, self.refuse, self.error = fail_submit, set(refuse), set(error)

    def build(self, key, messages, max_tokens, temperature):
        return {"key": key, "prompt": messages[-1]["content"]}

    def submit(self, requests):
        if self.fail_submit:
            raise RuntimeError("out of credit")
        bid = f"b{len(self.batches)}"
        self.batches[bid] = requests
        self.submitted.append(len(requests))
        return bid

    def poll(self, batch_id):
        return True, "ended"

    def results(self, batch_id, keys):
        for r in self.batches[batch_id]:
            if r["prompt"] in self.error:
                yield r["key"], Reply("error", detail="server error")
            elif r["prompt"] in self.refuse:
                yield r["key"], Reply("refused")
            else:
                yield r["key"], Reply("ok", f"reply to {r['prompt']}", 10, 20)


def two_step_tasks(gen, n, out):
    """Each task asks a 'title' then a 'script' that depends on the title (like the title strategy)."""
    def make(i):
        def task():
            set_task(f"row{i}")
            title = gen.chat([{"role": "user", "content": f"title {i}"}], 40, 0.7)
            out[i] = gen.chat([{"role": "user", "content": f"script for [{title}]"}], 500, 0.7)
        return task
    return [make(i) for i in range(n)]


def run(tmp_path, api, n=7):
    runner = BatchRunner(poll_seconds=0)
    gen = BatchGenerator("fake-model", api, runner, tmp_path)
    out = {}
    runner.run(two_step_tasks(gen, n, out))
    return gen, out


def test_two_rounds_and_chunking(tmp_path):
    api = FakeAPI()
    gen, out = run(tmp_path, api)
    assert out[4] == "reply to script for [reply to title 4]"
    assert len(out) == 7
    assert sum(api.submitted) == 14 and max(api.submitted) <= api.chunk   # 7 titles + 7 scripts, chunked
    assert gen.usage["calls"] == 14 and gen.usage["output"] == 280


def test_rerun_uses_cache_and_sends_nothing(tmp_path):
    _, first = run(tmp_path, FakeAPI())
    api = FakeAPI()
    gen, second = run(tmp_path, api)
    assert second == first
    assert api.submitted == [] and gen.submitted == 0


def test_repeated_prompt_in_one_task_is_a_new_request(tmp_path):
    api = FakeAPI()
    runner = BatchRunner(poll_seconds=0)
    gen = BatchGenerator("fake-model", api, runner, tmp_path)

    def task():
        set_task("row0")
        gen.chat([{"role": "user", "content": "same"}], 10, 0.7)
        gen.chat([{"role": "user", "content": "same"}], 10, 0.7)   # a retry: must be a fresh sample
    runner.run([task])
    assert sum(api.submitted) == 2


def test_errors_are_not_cached_and_refusals_raise(tmp_path):
    api = FakeAPI(refuse={"title 1"}, error={"title 2"})
    runner = BatchRunner(poll_seconds=0)
    gen = BatchGenerator("fake-model", api, runner, tmp_path)
    seen = {}

    def make(i):
        def task():
            set_task(f"row{i}")
            try:
                seen[i] = gen.chat([{"role": "user", "content": f"title {i}"}], 40, 0.7)
            except Refused:
                seen[i] = "refused"
            except RuntimeError as e:
                seen[i] = f"error: {e}"
        return task
    runner.run([make(i) for i in range(3)])
    assert seen == {0: "reply to title 0", 1: "refused", 2: "error: server error"}
    cached = [json.loads(line)["status"] for line in gen.cache_path.read_text().splitlines()]
    assert sorted(cached) == ["ok", "refused"]          # the error will be retried on a re-run


def test_submit_failure_stops_without_hanging(tmp_path):
    runner = BatchRunner(poll_seconds=0)
    gen = BatchGenerator("fake-model", FakeAPI(fail_submit=True), runner, tmp_path)
    results = []

    def make(i):
        def task():
            set_task(f"row{i}")
            for _ in range(3):                           # like mirror_one's retries
                try:
                    gen.chat([{"role": "user", "content": f"title {i}"}], 40, 0.7)
                except RuntimeError as e:
                    results.append(str(e))
        return task
    runner.run([make(i) for i in range(4)])
    assert len(results) == 12 and all("out of credit" in r for r in results)


def test_all_failed_batch_stops_that_generator_only(tmp_path):
    """Out of credit mid-run: the whole batch errors. That generator stops after one round
    (no retry batches); another generator in the same run finishes and its replies are cached."""
    runner = BatchRunner(poll_seconds=0)
    broke = FakeAPI(error={f"title {i}" for i in range(4)})
    fine = FakeAPI()
    g1 = BatchGenerator("broke-model", broke, runner, tmp_path)
    g2 = BatchGenerator("fine-model", fine, runner, tmp_path)
    out1, out2, errors = {}, {}, []

    def make(gen, out, i):
        def task():
            set_task(f"{gen.name}|{i}")
            for _ in range(3):                           # like mirror_one's retries
                try:
                    out[i] = gen.chat([{"role": "user", "content": f"title {i}"}], 40, 0.7)
                    return
                except RuntimeError as e:
                    errors.append(str(e))
        return task
    runner.run([make(g1, out1, i) for i in range(4)] + [make(g2, out2, i) for i in range(4)])
    assert out1 == {} and len(out2) == 4
    assert sum(broke.submitted) == 4                     # one round only, no retry batches
    assert g1.stopped and not g2.stopped
    assert len(g2.cache_path.read_text().splitlines()) == 4
    assert not g1.cache_path.exists() or g1.cache_path.read_text().strip() == ""


def test_running_batch_from_earlier_run_is_awaited_not_resent(tmp_path):
    api = FakeAPI()
    gen, first = run(tmp_path, api, n=2)
    # pretend the run stopped while the script batch was still open: drop those replies from the cache
    lines = gen.cache_path.read_text().splitlines()
    gen.cache_path.write_text("\n".join(l for l in lines if "script" not in l) + "\n")
    state = json.loads(gen.state_path.read_text())
    state[-1]["done"] = False
    gen.state_path.write_text(json.dumps(state))

    api2 = FakeAPI()
    api2.batches = api.batches                           # the provider still has the open batch
    gen2, second = run(tmp_path, api2, n=2)
    assert second == first and api2.submitted == []


def test_openai_build_uses_settled_parameters():
    g = SimpleNamespace(name="gpt-x", effort="low", sends_temperature=False, _client=None)
    req = OpenAIBatches(g).build("k1", [{"role": "user", "content": "hi"}], 100, 0.9)
    assert req["custom_id"] == "k1" and req["url"] == "/v1/chat/completions"
    assert req["body"] == {"model": "gpt-x", "messages": [{"role": "user", "content": "hi"}],
                           "max_completion_tokens": 2148, "reasoning_effort": "low"}
    g.effort, g.sends_temperature = "none", True
    body = OpenAIBatches(g).build("k1", [], 100, 0.9)["body"]
    assert body["max_completion_tokens"] == 100 and body["temperature"] == 0.9


def test_parse_openai_lines():
    ok = {"custom_id": "a", "response": {"status_code": 200, "body": {
        "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7}}}}
    refused = {"custom_id": "b", "response": {"status_code": 200, "body": {
        "choices": [{"finish_reason": "stop", "message": {"content": None, "refusal": "no"}}]}}}
    bad = {"custom_id": "c", "response": {"status_code": 400, "body": {"error": {"message": "bad param"}}}}
    out = dict(parse_openai_lines("\n".join(json.dumps(x) for x in (ok, refused, bad))))
    assert out["a"] == Reply("ok", "hello", 5, 7)
    assert out["b"].status == "refused"
    assert out["c"].status == "error" and "bad param" in out["c"].detail


@pytest.mark.parametrize("thinking", [True, False])
def test_gemini_build(thinking):
    g = SimpleNamespace(name="gemini-x", _thinking=thinking, _client=None)
    req = GeminiBatches(g).build("k9", [{"role": "user", "content": "hi"}], 100, 0.7)
    assert req["metadata"] == {"key": "k9"}
    assert req["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    assert req["config"]["max_output_tokens"] == (2148 if thinking else 100)
    assert ("thinking_config" in req["config"]) == thinking
