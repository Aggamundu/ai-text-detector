"""HTTP API for the Chrome extension.

    python scripts/serve.py --model runs/round3/model            # http://127.0.0.1:8000/docs

The extension reads the transcript from the YouTube page and POSTs it to /score.
The server splits it into ~350-word chunks exactly like the training data, scores
every chunk, and gives one verdict for the whole video.

Verdict rule: the video score is the MEAN of all chunk scores, so the headline always
reflects every section the extension lists. The threshold was checked under this rule on
the 12,292 human videos of the 30k set, every section scored (2026-11-20): the clean
calibration threshold was 0.368, the same as with the 3-section rule; 0.5 flags 1 video.
`verdict_chunks=k` instead averages k evenly spaced chunks (the older rule); changing the
rule means re-checking the threshold.

Settings (environment variables, or arguments to create_app):
  DETECTOR_MODEL            model dir (default runs/round3/model)
  DETECTOR_API_KEY          if set, requests need header  X-API-Key: <value>
  DETECTOR_ALLOWED_ORIGINS  extra CORS origins, comma-separated (chrome-extension://* is always allowed)
"""
from __future__ import annotations

import hashlib
import hmac
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .text import chunk_words

CHUNK_WORDS = 350
MIN_WORDS = 150
MAX_CHARS = 400_000          # ~3 hours of speech; longer requests are rejected


class ScoreRequest(BaseModel):
    text: str = Field(..., description="the video's transcript (captions joined with spaces)", max_length=MAX_CHARS)
    video_id: str | None = Field(None, max_length=64, description="optional, echoed back")


class ChunkScore(BaseModel):
    index: int
    start: int = Field(..., description="first word of the chunk (0-based) in text.split()")
    end: int = Field(..., description="one past the chunk's last word")
    words: int
    score: float = Field(..., description="P(AI) for this ~350-word chunk")
    in_verdict: bool = Field(..., description="whether this chunk counts toward the video score")


class ScoreResponse(BaseModel):
    video_id: str | None
    verdict: Literal["ai", "human", "too_short"]
    score: float | None = Field(None, description="video score: mean P(AI) of the verdict chunks")
    threshold: float
    n_words: int
    chunks: list[ChunkScore]
    model: str


def verdict_indices(n: int, k: int | None) -> list[int]:
    """Chunks that count toward the video score: all of them (k=None), or k evenly spaced ones
    (the same rule chunk_words(max_chunks=k) uses for the eval sets)."""
    if k is None or n <= k:
        return list(range(n))
    if k == 1:
        return [0]
    return sorted({round(j * (n - 1) / (k - 1)) for j in range(k)})


def create_app(detector=None, model_dir: str | None = None, api_key: str | None = None,
               verdict_chunks: int | None = None, cache_size: int = 512, allowed_origins: list[str] | None = None) -> FastAPI:
    """`detector` is anything with .score_many(list[str]) -> list[float] and .threshold
    (tests pass a fake); otherwise a Detector is loaded from model_dir / $DETECTOR_MODEL."""
    model_dir = model_dir or os.environ.get("DETECTOR_MODEL", "runs/round3/model")
    api_key = api_key if api_key is not None else os.environ.get("DETECTOR_API_KEY") or None
    extra = allowed_origins if allowed_origins is not None else \
        [o.strip() for o in os.environ.get("DETECTOR_ALLOWED_ORIGINS", "").split(",") if o.strip()]
    if detector is None:
        from .inference import Detector
        detector = Detector(model_dir)
    model_name = Path(model_dir).parent.name or Path(model_dir).name

    lock = threading.Lock()                 # one forward pass at a time: keeps GPU memory predictable
    cache: OrderedDict[str, tuple] = OrderedDict()

    app = FastAPI(title="YouTube AI transcript detector", version="1.0")
    app.add_middleware(CORSMiddleware, allow_origin_regex=r"^chrome-extension://[a-p]{32}$",
                       allow_origins=extra, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-API-Key"])

    def check_key(x_api_key: str | None = Header(None)):
        if api_key and not (x_api_key and hmac.compare_digest(x_api_key, api_key)):
            raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")

    @app.get("/health")
    def health():
        return {"ok": True, "model": model_name, "threshold": detector.threshold}

    @app.post("/score", response_model=ScoreResponse, dependencies=[Depends(check_key)])
    def score(req: ScoreRequest) -> ScoreResponse:
        n_words = len(req.text.split())
        if n_words < MIN_WORDS:
            return ScoreResponse(video_id=req.video_id, verdict="too_short", threshold=detector.threshold,
                                 n_words=n_words, chunks=[], model=model_name)

        key = hashlib.sha256(req.text.encode("utf-8")).hexdigest()
        if key in cache:
            cache.move_to_end(key)
            chunks, scores = cache[key]
        else:
            chunks = [c for _, c in chunk_words(req.text, size=CHUNK_WORDS, min_words=MIN_WORDS)[0]]
            with lock:
                scores = [float(s) for s in detector.score_many(chunks)]
            cache[key] = (chunks, scores)
            if len(cache) > cache_size:
                cache.popitem(last=False)

        used = set(verdict_indices(len(chunks), verdict_chunks))
        video_score = sum(scores[i] for i in used) / len(used)
        out, start = [], 0                   # chunks are consecutive runs of text.split(), so offsets add up
        for i, (c, s) in enumerate(zip(chunks, scores)):
            n = len(c.split())
            out.append(ChunkScore(index=i, start=start, end=start + n, words=n, score=s, in_verdict=i in used))
            start += n
        return ScoreResponse(
            video_id=req.video_id, verdict="ai" if video_score >= detector.threshold else "human",
            score=video_score, threshold=detector.threshold, n_words=n_words, model=model_name, chunks=out)

    return app


def app_from_env() -> FastAPI:
    """For `uvicorn detector.server:app_from_env --factory`."""
    return create_app()
