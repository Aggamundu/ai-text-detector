import os

import pytest

from detector.generators import load_dotenv, make_generator, parse_spec, to_gemini_contents


def test_parse_spec():
    assert parse_spec("anthropic:claude-haiku-5-5") == ("anthropic", "claude-haiku-5-5")
    assert parse_spec("OpenAI:gpt-6-luna") == ("openai", "gpt-6-luna")
    assert parse_spec("gemini:gemini-3.8-flash") == ("gemini", "gemini-3.8-flash")
    assert parse_spec("Qwen/Qwen2.5-1.5B-Instruct") == ("local", "Qwen/Qwen2.5-1.5B-Instruct")
    with pytest.raises(ValueError):
        parse_spec("openai:")


def test_gemini_roles():
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"}]
    assert [c["role"] for c in to_gemini_contents(msgs)] == ["user", "model", "user"]
    assert to_gemini_contents(msgs)[1]["parts"] == [{"text": "b"}]


def test_load_dotenv_never_overrides(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nDET_TEST_A="from-file"\nexport DET_TEST_B=b\nDET_TEST_C=from-file\n')
    monkeypatch.delenv("DET_TEST_A", raising=False)
    monkeypatch.delenv("DET_TEST_B", raising=False)
    monkeypatch.setenv("DET_TEST_C", "already-set")
    assert sorted(load_dotenv(env)) == ["DET_TEST_A", "DET_TEST_B"]
    assert os.environ["DET_TEST_A"] == "from-file" and os.environ["DET_TEST_B"] == "b"
    assert os.environ["DET_TEST_C"] == "already-set"
    assert load_dotenv(tmp_path / "missing.env") == []


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        make_generator("openai:gpt-6-luna")
