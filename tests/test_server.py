from fastapi.testclient import TestClient

from detector.server import create_app, verdict_indices


class FakeDetector:
    """Scores a chunk 0.9 if it contains the word 'robot', else 0.01."""
    threshold = 0.5

    def __init__(self):
        self.calls = 0

    def score_many(self, texts):
        self.calls += 1
        return [0.9 if "robot" in t else 0.01 for t in texts]


def client(**kw):
    det = FakeDetector()
    return TestClient(create_app(detector=det, model_dir="runs/test/model", **kw)), det


def words(n, w="word"):
    return " ".join([w] * n)


def test_health():
    c, _ = client()
    assert c.get("/health").json() == {"ok": True, "model": "test", "threshold": 0.5}


def test_too_short():
    c, det = client()
    r = c.post("/score", json={"text": words(100)}).json()
    assert r["verdict"] == "too_short" and r["chunks"] == [] and det.calls == 0


def test_human_and_ai_verdicts():
    c, _ = client()
    assert c.post("/score", json={"text": words(700)}).json()["verdict"] == "human"
    r = c.post("/score", json={"text": words(700, "robot"), "video_id": "abc"}).json()
    assert r["verdict"] == "ai" and r["video_id"] == "abc" and len(r["chunks"]) == 2
    assert abs(r["score"] - 0.9) < 1e-9


def test_verdict_uses_all_chunks_by_default():
    assert verdict_indices(10, None) == list(range(10))
    assert verdict_indices(2, 3) == [0, 1]
    assert verdict_indices(10, 3) == [0, 4, 9]          # same rounding as chunk_words(max_chunks=3)
    c, _ = client()
    r = c.post("/score", json={"text": words(3500)}).json()          # 10 chunks
    assert len(r["chunks"]) == 10 and all(ch["in_verdict"] for ch in r["chunks"])
    c3, _ = client(verdict_chunks=3)
    r = c3.post("/score", json={"text": words(3500)}).json()
    assert sum(ch["in_verdict"] for ch in r["chunks"]) == 3


def test_headline_is_mean_of_every_section():
    c, _ = client()
    text = " ".join([words(350), words(350, "robot"), words(350), words(350)])   # 1 of 4 sections AI-like
    r = c.post("/score", json={"text": text}).json()
    assert abs(r["score"] - (0.9 + 3 * 0.01) / 4) < 1e-9


def test_chunk_word_ranges_cover_the_text():
    c, _ = client()
    ch = c.post("/score", json={"text": words(1000)}).json()["chunks"]
    assert ch[0]["start"] == 0 and ch[-1]["end"] == 1000
    assert all(a["end"] == b["start"] for a, b in zip(ch, ch[1:]))
    assert all(x["end"] - x["start"] == x["words"] for x in ch)


def test_cache_skips_rescoring():
    c, det = client()
    body = {"text": words(700)}
    c.post("/score", json=body)
    c.post("/score", json=body)
    assert det.calls == 1


def test_api_key_required_when_set():
    c, _ = client(api_key="s3cret")
    assert c.post("/score", json={"text": words(700)}).status_code == 401
    assert c.post("/score", json={"text": words(700)}, headers={"X-API-Key": "nope"}).status_code == 401
    assert c.post("/score", json={"text": words(700)}, headers={"X-API-Key": "s3cret"}).status_code == 200


def test_cors_allows_extension_origin_only():
    c, _ = client()
    ext = "chrome-extension://" + "a" * 32
    ok = c.options("/score", headers={"Origin": ext, "Access-Control-Request-Method": "POST"})
    bad = c.options("/score", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == ext
    assert "access-control-allow-origin" not in bad.headers
