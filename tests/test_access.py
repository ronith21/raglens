"""Access control: policy tagging, tokens, retrieval-time filtering and leak tests."""

import json
from pathlib import Path

import pytest

from raglens.access import (
    ACL_KEY,
    ANONYMOUS,
    AccessPolicy,
    AccessRule,
    AuthError,
    FilteredRetriever,
    Principal,
    can_read,
    issue_token,
    verify_token,
)
from raglens.embed.hash import HashEmbedder
from raglens.engine import RAGEngine
from raglens.eval import access_report
from raglens.ingest.models import Chunk
from raglens.llm.fake import FakeLLM
from tests.conftest import REPO_ROOT, make_settings

BANKING = REPO_ROOT / "data" / "corpora" / "banking"
POLICY = REPO_ROOT / "data" / "access" / "banking_policy.json"
FRAUD = "09_card_fraud_detection"
FRAUD_QUESTION = "Which velocity rules and device signals help detect card fraud?"


def _chunk(source: str, acl: list[str] | None = None) -> Chunk:
    metadata: dict[str, object] = {"source_path": source}
    if acl is not None:
        metadata[ACL_KEY] = acl
    return Chunk(chunk_id=f"{source}_0", doc_id=source, text="text", metadata=metadata)


@pytest.fixture
def banking_engine(tmp_path: Path) -> RAGEngine:
    settings = make_settings(tmp_path, corpus_dir=BANKING, access_policy_path=str(POLICY))
    engine = RAGEngine(settings, embedder=HashEmbedder(dimension=384), llm=FakeLLM())
    engine.load_or_build()
    return engine


def test_policy_first_match_wins_and_default() -> None:
    policy = AccessPolicy(
        rules=[
            AccessRule(pattern="secret_*.md", groups=["a"]),
            AccessRule(pattern="*.md", groups=["b"]),
        ],
        default_groups=["public"],
    )
    assert policy.enabled
    assert policy.groups_for("docs/secret_x.md") == ["a"]
    assert policy.groups_for("docs/other.md") == ["b"]
    assert policy.groups_for("docs/report.pdf") == ["public"]
    assert policy.groups_for("data/hr/salaries.txt") == ["public"]
    assert AccessPolicy(rules=[AccessRule(pattern="data/hr/*", groups=["hr"])]).groups_for(
        "data/hr/salaries.txt"
    ) == ["hr"]


def test_empty_policy_is_disabled() -> None:
    assert not AccessPolicy().enabled
    assert AccessPolicy(default_groups=["staff"]).enabled


def test_can_read() -> None:
    assert can_read(_chunk("a.md"), ANONYMOUS)  # untagged chunks are public
    assert can_read(_chunk("a.md", ["public"]), ANONYMOUS)
    assert not can_read(_chunk("a.md", ["fincrime"]), ANONYMOUS)
    assert can_read(_chunk("a.md", ["fincrime"]), Principal.of("f", ["fincrime"]))
    assert "public" in Principal.of("x", []).groups


def test_token_round_trip_and_tampering() -> None:
    token = issue_token("alice", ["fincrime", "fincrime"], "s3cret", ttl_s=60, now=lambda: 1000)
    principal = verify_token(token, "s3cret", now=lambda: 1030)
    assert principal.user == "alice"
    assert principal.groups == frozenset({"fincrime", "public"})

    header, _payload, signature = token.split(".")
    with pytest.raises(AuthError, match="expired"):
        verify_token(token, "s3cret", now=lambda: 1060)
    with pytest.raises(AuthError, match="signature"):
        verify_token(token, "other-secret", now=lambda: 1030)
    with pytest.raises(AuthError, match="signature"):
        forged = json.dumps({"sub": "alice", "groups": ["admin"], "exp": 9999}).encode()
        import base64

        forged_b64 = base64.urlsafe_b64encode(forged).rstrip(b"=").decode()
        verify_token(f"{header}.{forged_b64}.{signature}", "s3cret", now=lambda: 1030)
    with pytest.raises(AuthError, match="Malformed"):
        verify_token("not-a-token", "s3cret")
    with pytest.raises(AuthError, match="not configured"):
        verify_token(token, "")
    with pytest.raises(AuthError):
        issue_token("alice", [], "")
    with pytest.raises(ValueError):
        issue_token("alice", [], "s", ttl_s=0)


def test_token_rejects_wrong_algorithm_and_missing_claims() -> None:
    import base64
    import hashlib
    import hmac

    def make(header: dict[str, object], claims: dict[str, object]) -> str:
        enc = [
            base64.urlsafe_b64encode(json.dumps(part).encode()).rstrip(b"=").decode()
            for part in (header, claims)
        ]
        sig = hmac.new(b"k", f"{enc[0]}.{enc[1]}".encode(), hashlib.sha256).digest()
        return ".".join([*enc, base64.urlsafe_b64encode(sig).rstrip(b"=").decode()])

    with pytest.raises(AuthError, match="algorithm"):
        verify_token(make({"alg": "none"}, {"sub": "a", "groups": [], "exp": 10**10}), "k")
    with pytest.raises(AuthError, match="missing"):
        verify_token(make({"alg": "HS256"}, {"groups": [], "exp": 10**10}), "k")


def test_policy_tags_chunks_on_load(banking_engine: RAGEngine) -> None:
    tagged = {
        Path(c.metadata["source_path"]).stem: c.metadata[ACL_KEY] for c in banking_engine.chunks
    }
    assert tagged[FRAUD] == ["fincrime"]
    assert tagged["08_credit_scoring_models"] == ["credit-risk"]
    assert tagged["01_basel_iii_capital_requirements"] == ["public"]


def test_documents_are_filtered_per_user(banking_engine: RAGEngine) -> None:
    anonymous = {d.title for d in banking_engine.documents()}
    fiona = {d.title for d in banking_engine.documents(Principal.of("fiona", ["fincrime"]))}
    assert len(anonymous) == 10
    assert len(fiona) == 12
    assert len(banking_engine.documents(Principal.of("cro", ["fincrime", "credit-risk"]))) == 14


def test_restricted_passages_never_reach_anonymous_users(banking_engine: RAGEngine) -> None:
    answer = banking_engine.ask(FRAUD_QUESTION)
    sources = {Path(r.chunk.metadata["source_path"]).stem for r in answer.contexts}
    assert FRAUD not in sources
    assert all(can_read(r.chunk, ANONYMOUS) for r in answer.contexts)
    assert len(answer.contexts) == 5  # the filter over-fetches to keep a full result list

    fiona = banking_engine.ask(FRAUD_QUESTION, principal=Principal.of("fiona", ["fincrime"]))
    assert Path(fiona.contexts[0].chunk.metadata["source_path"]).stem == FRAUD
    assert not fiona.refused
    assert fiona.citations


def test_each_retriever_and_multi_query_is_filtered(banking_engine: RAGEngine) -> None:
    for retriever in ("bm25", "dense", "hybrid"):
        for multi_query in (False, True):
            answer = banking_engine.ask(FRAUD_QUESTION, retriever, multi_query=multi_query)
            assert all(can_read(r.chunk, ANONYMOUS) for r in answer.contexts), retriever


def test_rewriter_glossary_uses_only_readable_chunks(banking_engine: RAGEngine) -> None:
    public = banking_engine.rewriter()
    cro = banking_engine.rewriter(Principal.of("cro", ["fincrime", "credit-risk"]))
    assert public is not cro
    assert public is banking_engine.rewriter()
    assert set(public.acronyms) <= set(cro.acronyms)


def test_cache_is_kept_per_audience(banking_engine: RAGEngine) -> None:
    fiona = Principal.of("fiona", ["fincrime"])
    first = banking_engine.ask(FRAUD_QUESTION, principal=fiona)
    anonymous = banking_engine.ask(FRAUD_QUESTION)
    assert not anonymous.cached
    assert {r.chunk.doc_id for r in anonymous.contexts}.isdisjoint(
        {c.chunk.doc_id for c in first.contexts[:1]}
    )
    assert banking_engine.ask(FRAUD_QUESTION, principal=fiona).cached


def test_permission_change_applies_on_reload_without_reindex(
    banking_engine: RAGEngine, tmp_path: Path
) -> None:
    policy = json.loads(POLICY.read_text())
    policy["rules"] = [r for r in policy["rules"] if r["pattern"] != f"{FRAUD}.md"]
    new_path = tmp_path / "policy.json"
    new_path.write_text(json.dumps(policy))
    banking_engine.ask(FRAUD_QUESTION)  # warm the cache with the old permissions
    banking_engine.settings.access_policy_path = str(new_path)
    banking_engine.reload_policy()
    answer = banking_engine.ask(FRAUD_QUESTION)
    assert not answer.cached
    assert Path(answer.contexts[0].chunk.metadata["source_path"]).stem == FRAUD


def test_filtered_retriever_edge_cases(banking_engine: RAGEngine) -> None:
    base = banking_engine.retriever("hybrid")
    assert FilteredRetriever(base, ANONYMOUS, corpus_size=0).retrieve("x") == []
    assert FilteredRetriever(base, ANONYMOUS, corpus_size=10).retrieve("x", top_k=0) == []
    results = FilteredRetriever(base, ANONYMOUS, len(banking_engine.chunks)).retrieve(
        FRAUD_QUESTION, top_k=50
    )
    assert [r.rank for r in results] == list(range(1, len(results) + 1))
    assert all(r.metadata["acl_hidden_in_pool"] >= 0 for r in results)


def test_access_report_passes_and_detects_a_broken_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = REPO_ROOT / "data" / "eval" / "banking_test.jsonl"
    report = access_report.run_access_report(BANKING, POLICY, [dataset], tmp_path / "idx")
    assert report.passed
    assert report.checks > 500
    by_user = {r.user: r for r in report.roles}
    assert by_user["anonymous"].readable_documents == 10
    assert by_user["chief risk officer"].restricted_questions == 0
    assert by_user["anonymous"].restricted_questions > 0
    markdown = access_report.render_markdown(report)
    assert "PASS, 0 leaks" in markdown

    # Negative control: if the filter let everything through, the report must notice.
    monkeypatch.setattr(
        "raglens.access.FilteredRetriever.retrieve",
        lambda self, query, top_k=5: self.base.retrieve(query, top_k=top_k),
    )
    broken = access_report.run_access_report(BANKING, POLICY, [dataset], tmp_path / "idx2")
    assert not broken.passed
    assert "## Leaks" in access_report.render_markdown(broken)


def test_access_report_cli(tmp_path: Path) -> None:
    code = access_report.main(
        [
            "--corpus",
            str(BANKING),
            "--policy",
            str(POLICY),
            "--datasets",
            str(REPO_ROOT / "data" / "eval" / "banking_test.jsonl"),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 0
    assert (tmp_path / "out" / "access_report.md").exists()
    assert json.loads((tmp_path / "out" / "access_report.json").read_text())["leaks"] == 0
