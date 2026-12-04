"""Production features: answer cache, rate limiter, LLM fallback, streaming, eval gate."""

import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from raglens.access import verify_token
from raglens.cache import TTLCache
from raglens.cli.main import app as cli_app
from raglens.engine import RAGEngine
from raglens.eval import regression
from raglens.llm import FallbackLLM, create_llm
from raglens.llm.base import BaseLLM, GenerationRequest, LLMError, split_for_streaming
from raglens.llm.fake import FakeLLM
from raglens.llm.ollama import OllamaLLM
from raglens.llm.openai_compat import OpenAICompatLLM
from raglens.pipeline.rag import StreamEvent
from raglens.ratelimit import RateLimiter
from tests.conftest import make_settings

REQUEST = GenerationRequest(
    system="s", prompt="p", question="What is BM25?", contexts=["BM25 is a ranking function."]
)
QUESTION = "How do isolation forests detect anomalies?"


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class BrokenLLM(BaseLLM):
    name = "broken"

    def generate(self, request: GenerationRequest) -> str:
        raise LLMError("provider down")


class HalfStreamLLM(BaseLLM):
    name = "half"

    def generate(self, request: GenerationRequest) -> str:
        return "unused"

    def stream(self, request: GenerationRequest) -> Iterator[str]:
        yield "partial "
        raise LLMError("connection dropped")


# ------------------------------------------------------------------------------ cache
def test_ttl_cache_lru_and_expiry() -> None:
    clock = Clock()
    cache: TTLCache[str] = TTLCache(max_entries=2, ttl_s=10, clock=clock)
    cache.put("a", "A")
    cache.put("b", "B")
    assert cache.get("a") == "A"  # a is now most recent
    cache.put("c", "C")  # evicts b
    assert cache.get("b") is None
    clock.now = 11
    assert cache.get("a") is None  # expired
    stats = cache.stats()
    assert (stats.hits, stats.misses, stats.entries) == (1, 2, 1)
    assert stats.hit_rate == pytest.approx(1 / 3)
    cache.clear()
    assert cache.stats().entries == 0


def test_ttl_cache_disabled_and_validation() -> None:
    cache: TTLCache[int] = TTLCache(max_entries=0)
    cache.put("k", 1)
    assert cache.get("k") is None
    assert TTLCache[int]().stats().hit_rate == 0.0
    with pytest.raises(ValueError):
        TTLCache[int](max_entries=-1)


def test_engine_caches_answers_and_invalidates_on_ingest(engine: RAGEngine, tmp_path: Path) -> None:
    first = engine.ask(QUESTION)
    second = engine.ask("  how do isolation   forests detect anomalies? ")
    assert not first.cached
    assert second.cached
    assert second.answer == first.answer
    assert not engine.ask(QUESTION, retriever="bm25").cached  # config is part of the key

    doc = tmp_path / "extra.md"
    doc.write_text("# Extra\n\nA new note about isolation forests and anomaly scores.\n")
    engine.ingest_paths([doc])
    assert not engine.ask(QUESTION).cached


# ------------------------------------------------------------------------------ rate limit
def test_rate_limiter_token_bucket() -> None:
    clock = Clock()
    limiter = RateLimiter(per_minute=60, burst=2, clock=clock, max_keys=2)
    assert limiter.check("a") == (True, 0)
    assert limiter.check("a") == (True, 0)
    allowed, retry = limiter.check("a")
    assert not allowed
    assert retry == 1
    clock.now = 1.0  # one token refilled at 1/s
    assert limiter.check("a")[0]
    assert limiter.check("b")[0]  # other clients have their own bucket
    limiter.check("c")  # exceeds max_keys: the oldest bucket is dropped
    assert len(limiter._buckets) == 2


def test_rate_limiter_disabled_and_validation() -> None:
    assert RateLimiter(0).check("x") == (True, 0)
    with pytest.raises(ValueError):
        RateLimiter(-1)
    with pytest.raises(ValueError):
        RateLimiter(10, burst=0)


# ------------------------------------------------------------------------------ fallback
def test_fallback_llm_generate() -> None:
    llm = FallbackLLM(BrokenLLM(), FakeLLM())
    answer = llm.generate(REQUEST)
    assert "[1]" in answer
    assert "broken failed" in llm.degraded_reason
    healthy = FallbackLLM(FakeLLM(), BrokenLLM())
    healthy.generate(REQUEST)
    assert healthy.degraded_reason == ""


def test_fallback_llm_stream() -> None:
    llm = FallbackLLM(BrokenLLM(), FakeLLM())
    assert "[1]" in "".join(llm.stream(REQUEST))
    assert llm.degraded_reason
    ok = FallbackLLM(FakeLLM(), BrokenLLM())
    assert "".join(ok.stream(REQUEST)) == FakeLLM().generate(REQUEST)
    late = FallbackLLM(HalfStreamLLM(), FakeLLM())
    with pytest.raises(LLMError, match="dropped"):
        list(late.stream(REQUEST))


def test_create_llm_wraps_fallback(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, llm_provider="ollama", llm_fallback="fake")
    llm = create_llm(settings)
    assert isinstance(llm, FallbackLLM)
    assert llm.name == "ollama"
    assert not isinstance(create_llm(make_settings(tmp_path, llm_fallback="fake")), FallbackLLM)


def test_pipeline_answer_with_fallback_is_flagged_and_not_cached(engine: RAGEngine) -> None:
    engine._llm = FallbackLLM(BrokenLLM(), FakeLLM())
    answer = engine.ask(QUESTION)
    assert not answer.refused
    assert answer.llm == "fake"
    assert any("primary LLM unavailable" in w for w in answer.warnings)
    assert not engine.ask(QUESTION).cached


# ------------------------------------------------------------------------------ streaming
def test_split_for_streaming_round_trips() -> None:
    text = "BM25 ranks  documents [1].\nNext line."
    pieces = list(split_for_streaming(text))
    assert "".join(pieces) == text
    assert len(pieces) > 3


def test_fake_llm_stream_pacing(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("raglens.llm.fake.time.sleep", sleeps.append)
    pieces = list(FakeLLM(stream_delay_ms=20).stream(REQUEST))
    assert "".join(pieces) == FakeLLM().generate(REQUEST)
    assert sleeps == [0.02] * len(pieces)
    with pytest.raises(ValueError):
        FakeLLM(stream_delay_ms=-1)


def test_ollama_stream_parses_ndjson() -> None:
    lines = [
        {"message": {"content": "BM25 "}, "done": False},
        {"message": {"content": "ranks [1]."}, "done": False},
        {"message": {"content": ""}, "done": True},
    ]
    body = "\n".join(json.dumps(line) for line in lines) + "\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, content=body.encode())

    llm = OllamaLLM(transport=httpx.MockTransport(handler))
    assert list(llm.stream(REQUEST)) == ["BM25 ", "ranks [1]."]


def test_ollama_stream_errors() -> None:
    bad = OllamaLLM(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b'{"error":"oom"}\n'))
    )
    with pytest.raises(LLMError, match="oom"):
        list(bad.stream(REQUEST))
    down = OllamaLLM(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
    with pytest.raises(LLMError, match="stream failed"):
        list(down.stream(REQUEST))


def test_openai_stream_parses_sse() -> None:
    events = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": "BM25 "}}]},
        {"choices": [{"delta": {"content": "ranks [1]."}}]},
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + ": ping\n\ndata: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, content=body.encode())

    llm = OpenAICompatLLM(api_key="k", transport=httpx.MockTransport(handler))
    assert list(llm.stream(REQUEST)) == ["BM25 ", "ranks [1]."]
    broken = OpenAICompatLLM(
        api_key="k", transport=httpx.MockTransport(lambda _: httpx.Response(401))
    )
    with pytest.raises(LLMError, match="stream failed"):
        list(broken.stream(REQUEST))


def test_engine_stream_matches_blocking_answer(engine: RAGEngine) -> None:
    events = list(engine.ask_stream(QUESTION))
    kinds = [e.event for e in events]
    assert kinds[0] == "retrieval" and kinds[-1] == "answer"
    assert kinds.count("token") > 3
    final = events[-1].data
    assert "".join(e.data for e in events if e.event == "token") == final.answer
    assert final.citations
    assert len(events[0].data) == 5
    blocking = engine.ask(QUESTION)
    assert blocking.cached  # the streamed answer filled the cache
    assert blocking.answer == final.answer

    replay = list(engine.ask_stream(QUESTION))
    assert [e.event for e in replay] == ["retrieval", "token", "answer"]
    assert replay[-1].data.cached


def test_engine_stream_refusal_has_no_tokens(engine: RAGEngine) -> None:
    events: list[StreamEvent] = list(engine.ask_stream("Who won the 2018 FIFA World Cup?"))
    assert [e.event for e in events] == ["retrieval", "answer"]
    assert events[-1].data.refused


# ------------------------------------------------------------------------------ eval gate
def _results(mrr: float, false_refusal: float) -> dict[str, object]:
    return {
        "reports": [
            {
                "config": "hybrid@512",
                "retrieval": {"mrr": mrr, "hit@5": 1.0},
                "answer": {"false_refusal_rate": false_refusal},
            }
        ]
    }


def test_regression_gate_directions() -> None:
    baseline = regression.Baseline(
        tolerance=0.02,
        configs={
            "hybrid@512": {
                "retrieval.mrr": 0.90,
                "retrieval.hit@5": 1.0,
                "answer.false_refusal_rate": 0.10,
            }
        },
    )
    assert not any(c.regressed for c in regression.compare(_results(0.95, 0.05), baseline))
    assert not any(c.regressed for c in regression.compare(_results(0.89, 0.11), baseline))
    failed = {c.metric for c in regression.compare(_results(0.85, 0.20), baseline) if c.regressed}
    assert failed == {"retrieval.mrr", "answer.false_refusal_rate"}
    missing = regression.compare({"reports": []}, baseline)
    assert all(c.regressed and c.current is None for c in missing)
    assert "FAIL" in regression.render(missing, 0.02)


def test_regression_cli_update_and_compare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = tmp_path / "results.json"
    results.write_text(json.dumps(_results(0.9, 0.1)))
    baseline = tmp_path / "baseline.json"
    args = ["--results", str(results), "--baseline", str(baseline), "--configs", "hybrid@512"]
    assert regression.main([*args, "--update"]) == 0
    assert json.loads(baseline.read_text())["configs"]["hybrid@512"]["retrieval.mrr"] == 0.9

    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert regression.main(args) == 0
    assert "PASS" in summary.read_text()
    results.write_text(json.dumps(_results(0.5, 0.1)))
    assert regression.main(args) == 1
    with pytest.raises(ValueError, match="not in results"):
        regression.build_baseline({"reports": []}, ["x"], regression.DEFAULT_METRICS, 0.02)


def test_committed_baseline_matches_the_banking_benchmark(tmp_path: Path) -> None:
    """The CI gate's baseline must pass against a fresh run of the same benchmark."""
    from raglens.eval.benchmark import main as benchmark_main

    out = tmp_path / "bench"
    code = benchmark_main(
        [
            "--corpus",
            "data/corpora/banking",
            "--dataset",
            "data/eval/banking_test.jsonl",
            "--out",
            str(out),
            "--chunk-sizes",
            "512",
            "--configs",
            "bm25,hybrid",
            "--hash-embedder",
        ]
    )
    assert code == 0
    assert regression.main(["--results", str(out / "eval_results.json")]) == 0


# ------------------------------------------------------------------------------ CLI token
def test_cli_token(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    monkeypatch.setenv("AUTH_SECRET", "cli-secret")
    result = runner.invoke(cli_app, ["token", "--user", "fiona", "--groups", "fincrime, x"])
    assert result.exit_code == 0, result.output
    principal = verify_token(result.output.strip(), "cli-secret")
    assert principal.user == "fiona"
    assert principal.groups == frozenset({"fincrime", "x", "public"})
    monkeypatch.setenv("AUTH_SECRET", "")
    assert runner.invoke(cli_app, ["token", "--user", "fiona"]).exit_code == 1
