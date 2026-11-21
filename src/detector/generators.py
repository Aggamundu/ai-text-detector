"""Text generators for mirror generation: local Hugging Face models and API models.

A generator is named by a spec string:

    Qwen/Qwen2.5-1.5B-Instruct        local Hugging Face model (no prefix)
    anthropic:claude-haiku-5-5        Claude API      (ANTHROPIC_API_KEY)
    openai:gpt-6-luna                 OpenAI API      (OPENAI_API_KEY)
    gemini:gemini-3.8-flash           Gemini API      (GEMINI_API_KEY)

Every generator has the same interface: chat(messages, max_tokens, temperature)
returns the reply text. API keys are read from the environment or from a
git-ignored `.env` file in the project root (see load_dotenv).

Reasoning ("thinking") is kept off or minimal: it isn't needed to write a
350-word script, and hidden reasoning tokens are billed as output. Some
current models reject `temperature`; those generators ignore it and report
`sends_temperature = False`, so the output records temperature as blank.
"""
from __future__ import annotations

import os
import threading
from collections import Counter
from pathlib import Path

PROVIDERS = ("anthropic", "openai", "gemini")
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}


class Refused(Exception):
    """The provider declined to answer (safety refusal / content filter)."""


def parse_spec(spec: str) -> tuple[str, str]:
    """'openai:gpt-6-luna' -> ('openai', 'gpt-6-luna'); 'Qwen/Qwen2.5-1.5B' -> ('local', 'Qwen/...')."""
    prefix, sep, model = spec.partition(":")
    if sep and prefix.lower() in PROVIDERS:
        if not model.strip():
            raise ValueError(f"missing model name in {spec!r}")
        return prefix.lower(), model.strip()
    return "local", spec


def load_dotenv(path: str | Path = ".env") -> list[str]:
    """Minimal .env reader (KEY=value lines). Never overrides variables that
    are already set. Returns the names it set (never the values)."""
    p = Path(path)
    if not p.is_file():
        return []
    loaded = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def to_gemini_contents(messages: list[dict]) -> list[dict]:
    """Chat messages -> Gemini `contents` (assistant turns are role 'model')."""
    return [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages]


# ------------------------------------------------------------------- backends
class _UsageMixin:
    """Thread-safe token counts per generator, for cost reporting.
    'output' includes any hidden reasoning tokens (they're billed as output)."""

    def _add_usage(self, input_tokens=0, output_tokens=0):
        if not hasattr(self, "_usage_lock"):
            self._usage_lock, self.usage = threading.Lock(), Counter()
        with self._usage_lock:
            self.usage["input"] += int(input_tokens or 0)
            self.usage["output"] += int(output_tokens or 0)
            self.usage["calls"] += 1


class LocalGenerator(_UsageMixin):
    is_api = False
    sends_temperature = True

    def __init__(self, model: str):
        import torch
        from transformers import pipeline
        self.name = model
        self._pipe = pipeline("text-generation", model=model, dtype="auto",
                              device_map="auto" if torch.cuda.is_available() else None)

    def chat(self, messages, max_tokens, temperature) -> str:
        out = self._pipe(messages, max_new_tokens=max_tokens, do_sample=True, temperature=temperature, top_p=0.95)
        return out[0]["generated_text"][-1]["content"]

    def close(self):
        import torch
        del self._pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class AnthropicGenerator(_UsageMixin):
    """Current Claude models reject sampling parameters, so temperature is ignored."""
    is_api = True
    sends_temperature = False

    def __init__(self, model: str):
        import anthropic
        self.name = model
        self._client = anthropic.Anthropic(max_retries=5)
        if "haiku" in model:
            # Haiku 5.5 accepts disabled thinking at effort high or below.
            self._extra = {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}
        elif "sonnet-5-5" in model:
            # Sonnet 5.5 rejects "disabled"; "between_tools" means no thinking without tools.
            self._extra = {"thinking": {"type": "between_tools"}, "output_config": {"effort": "low"}}
        else:
            # Opus / Fable: thinking can't be turned off; keep it as small as possible.
            self._extra = {"output_config": {"effort": "low"}}

    def chat(self, messages, max_tokens, temperature) -> str:
        import anthropic
        try:
            resp = self._client.messages.create(model=self.name, max_tokens=max_tokens + 1024,
                                                messages=messages, **self._extra)
        except anthropic.BadRequestError as e:
            # older models (e.g. Haiku 4.5) reject `effort`; drop it once and remember
            if "effort" not in str(e).lower() or "output_config" not in self._extra:
                raise
            self._extra = {k: v for k, v in self._extra.items() if k != "output_config"}
            resp = self._client.messages.create(model=self.name, max_tokens=max_tokens + 1024,
                                                messages=messages, **self._extra)
        self._add_usage(resp.usage.input_tokens, resp.usage.output_tokens)
        if resp.stop_reason == "refusal":
            raise Refused(getattr(resp.stop_details, "category", None))
        return "".join(b.text for b in resp.content if b.type == "text")

    def close(self):
        pass


class OpenAIGenerator(_UsageMixin):
    """Starts with reasoning_effort='none' (which allows temperature). Models
    that don't support 'none' are switched to 'low' without temperature, as
    OpenAI's GPT-6 migration guide prescribes; the switch is remembered."""
    is_api = True

    def __init__(self, model: str):
        import openai
        self._openai = openai
        self.name = model
        self._client = openai.OpenAI(max_retries=5)
        self.effort = "none"
        self.sends_temperature = True

    def chat(self, messages, max_tokens, temperature) -> str:
        for _ in range(3):
            # Snapshot the settings: other threads may switch them mid-request, and the
            # retry decision must be about what THIS request sent.
            effort, send_temp = self.effort, self.sends_temperature
            kw = {"model": self.name, "messages": messages,
                  # reasoning tokens count against max_completion_tokens
                  "max_completion_tokens": max_tokens + (0 if effort in ("none", None) else 2048)}
            if effort is not None:
                kw["reasoning_effort"] = effort
            if send_temp:
                kw["temperature"] = temperature
            try:
                resp = self._client.chat.completions.create(**kw)
                break
            except self._openai.BadRequestError as e:
                msg = str(e).lower()
                if effort is not None and "unrecognized request argument" in msg and "reasoning_effort" in msg:
                    self.effort = None           # non-reasoning model (gpt-4o, gpt-4.1): no reasoning parameter
                elif effort == "none" and "reasoning" in msg:
                    self.effort, self.sends_temperature = "low", False
                elif send_temp and "temperature" in msg:
                    self.sends_temperature = False
                else:
                    raise
        else:
            raise RuntimeError(f"{self.name}: could not find accepted request parameters")
        if resp.usage:
            self._add_usage(resp.usage.prompt_tokens, resp.usage.completion_tokens)
        choice = resp.choices[0]
        if choice.finish_reason == "content_filter" or getattr(choice.message, "refusal", None):
            raise Refused(choice.finish_reason)
        return choice.message.content or ""

    def close(self):
        pass


class GeminiGenerator(_UsageMixin):
    """Uses thinking_level='low' and the model's default temperature (Google
    recommends leaving Gemini 3+ temperature at its default)."""
    is_api = True
    sends_temperature = False

    def __init__(self, model: str):
        from google import genai
        from google.genai import types
        self._types = types
        self.name = model
        self._client = genai.Client()
        self._thinking = True        # switched off for models without thinking levels (e.g. Gemma)

    def chat(self, messages, max_tokens, temperature) -> str:
        from google.genai import errors
        t = self._types
        for _ in range(2):
            thinking = self._thinking
            cfg = {"max_output_tokens": max_tokens + (2048 if thinking else 0)}   # thinking tokens count against this
            if thinking:
                cfg["thinking_config"] = t.ThinkingConfig(thinking_level="LOW")
            try:
                resp = self._client.models.generate_content(
                    model=self.name, contents=to_gemini_contents(messages), config=t.GenerateContentConfig(**cfg))
                break
            except errors.ClientError as e:
                if thinking and "thinking level is not supported" in str(e).lower():
                    self._thinking = False
                    continue
                raise
        um = resp.usage_metadata
        if um is not None:
            self._add_usage(um.prompt_token_count,
                            (um.candidates_token_count or 0) + (um.thoughts_token_count or 0))
        if not resp.text:
            fb = getattr(resp, "prompt_feedback", None)
            if fb is not None and getattr(fb, "block_reason", None):
                raise Refused(str(fb.block_reason))
            return ""
        return resp.text

    def close(self):
        pass


_BACKENDS = {"local": LocalGenerator, "anthropic": AnthropicGenerator,
             "openai": OpenAIGenerator, "gemini": GeminiGenerator}


def make_generator(spec: str):
    provider, model = parse_spec(spec)
    if provider in KEY_ENV and not os.environ.get(KEY_ENV[provider]):
        raise SystemExit(f"{KEY_ENV[provider]} is not set (needed for {spec}). Add it to the .env file "
                         "in the project root or set it in this terminal.")
    return _BACKENDS[provider](model)
