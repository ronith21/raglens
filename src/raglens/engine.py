"""Application engine: owns the index, retrievers, reranker and LLM used by CLI, API and UI."""

import logging
import re
import threading
from collections import Counter
from collections.abc import Hashable, Iterator
from pathlib import Path

from pydantic import BaseModel

from raglens.access import ANONYMOUS, AccessPolicy, FilteredRetriever, Principal, can_read
from raglens.cache import TTLCache
from raglens.chunking.splitter import RecursiveCharacterChunker
from raglens.config import Settings
from raglens.embed.base import BaseEmbedder
from raglens.embed.hash import HashEmbedder
from raglens.embed.sentence_transformer import SentenceTransformerEmbedder
from raglens.ingest.models import Chunk
from raglens.ingest.parser import SUPPORTED_EXTENSIONS, ingest_directory, ingest_file
from raglens.llm import BaseLLM, create_llm
from raglens.pipeline.gate import LearnedGate, RefusalGate, RuleGate
from raglens.pipeline.rag import RAGAnswer, RAGPipeline, StreamEvent, retrieval_summary
from raglens.rerank.cross_encoder import CrossEncoderReranker
from raglens.retrieve.base import BaseRetriever
from raglens.retrieve.hybrid import HybridRetriever
from raglens.retrieve.multi_query import MultiQueryRetriever, QueryRewriter
from raglens.retrieve.store import IndexStore

logger = logging.getLogger(__name__)

RETRIEVERS = ("bm25", "dense", "hybrid")


class DocumentInfo(BaseModel):
    """Summary of one indexed document."""

    doc_id: str
    title: str
    source_path: str
    num_chunks: int


class IngestReport(BaseModel):
    """Outcome of an ingest call."""

    documents_added: int
    documents_skipped: int
    chunks_added: int
    total_documents: int
    total_chunks: int


def load_gate(settings: Settings, embedder_name: str) -> RefusalGate:
    """Build the refusal gate selected by ``settings.refusal_gate``.

    ``learned`` requires a compatible model file; ``auto`` falls back to the rule gate (with a
    warning) when the file is missing or was trained with a different embedder.
    """
    mode = settings.refusal_gate.lower()
    if mode not in ("auto", "rule", "learned"):
        raise ValueError(f"REFUSAL_GATE must be auto, rule or learned, not {mode!r}")
    rule = RuleGate(settings.min_query_coverage)
    if mode == "rule":
        return rule
    path = Path(settings.gate_model_path)
    if not path.exists():
        if mode == "learned":
            raise FileNotFoundError(f"Gate model not found at {path}; run `make gate`")
        return rule
    gate = LearnedGate.load(path)
    if not gate.compatible_with(embedder_name):
        message = (
            f"Gate model was trained with {gate.model.embedder!r} but the embedder is "
            f"{embedder_name!r}; retrain it with `make gate`"
        )
        if mode == "learned":
            raise ValueError(message)
        logger.warning("%s. Using the rule gate.", message)
        return rule
    return gate


def create_embedder(settings: Settings) -> BaseEmbedder:
    """Return the configured embedder (hash embedder when requested or as a fallback)."""
    if settings.use_hash_embedder:
        return HashEmbedder(dimension=settings.hash_embed_dim)
    return SentenceTransformerEmbedder(
        model_name=settings.embedding_model, device=settings.embedding_device
    )


def load_policy(settings: Settings) -> AccessPolicy:
    """The access policy at ``ACCESS_POLICY_PATH``, or an all-public policy when unset."""
    if not settings.access_policy_path:
        return AccessPolicy()
    return AccessPolicy.load(settings.access_policy_path)


class RAGEngine:
    """Thread-safe facade over indexing and question answering.

    Every question runs as a :class:`~raglens.access.Principal` (anonymous by default). When an
    access policy is configured, retrieval is wrapped in a
    :class:`~raglens.access.FilteredRetriever`, so passages the caller may not read never reach
    the reranker, the refusal gate, the LLM or the answer cache of another audience.
    """

    def __init__(
        self,
        settings: Settings,
        embedder: BaseEmbedder | None = None,
        llm: BaseLLM | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or create_embedder(settings)
        self._llm = llm
        self._reranker: CrossEncoderReranker | None = None
        self._rewriters: dict[str, QueryRewriter] = {}
        self._gate: RefusalGate | None = None
        self._lock = threading.RLock()
        self.policy = load_policy(settings)
        self.index_version = 0
        self.answer_cache: TTLCache[RAGAnswer] = TTLCache(
            settings.answer_cache_size, settings.answer_cache_ttl_s
        )
        self.chunker = RecursiveCharacterChunker(
            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
        )
        self.hybrid = HybridRetriever(
            embedder=self.embedder,
            rrf_k=settings.rrf_k,
            bm25_k1=settings.bm25_k1,
            bm25_b=settings.bm25_b,
        )

    # ------------------------------------------------------------------ index lifecycle
    @property
    def chunks(self) -> list[Chunk]:
        """All indexed chunks."""
        return self.hybrid.chunks

    def load_or_build(self) -> None:
        """Load the persisted index, or build it from ``settings.corpus_dir`` and save it."""
        index_dir = Path(self.settings.index_dir)
        with self._lock:
            if IndexStore.exists(index_dir):
                self.hybrid = IndexStore.load(index_dir, embedder=self.embedder)
                self._index_changed()
                logger.info("Loaded index with %d chunks from %s", len(self.chunks), index_dir)
                return
            corpus = Path(self.settings.corpus_dir)
            if corpus.is_dir():
                self.ingest_paths([corpus])
            else:
                logger.warning("Corpus directory %s not found; starting with empty index", corpus)

    def ingest_paths(self, paths: list[Path], rebuild: bool = False) -> IngestReport:
        """Ingest files and/or directories, re-index, and persist to ``settings.index_dir``.

        Documents whose ``doc_id`` is already indexed are skipped, so re-ingesting is idempotent.
        ``rebuild=True`` discards the existing index first.
        """
        documents = []
        for path in paths:
            if path.is_dir():
                documents.extend(ingest_directory(path))
            elif path.suffix.lower() in SUPPORTED_EXTENSIONS:
                documents.append(ingest_file(path))
            else:
                raise ValueError(f"Unsupported path for ingestion: {path}")

        with self._lock:
            existing = [] if rebuild else list(self.chunks)
            known = {c.doc_id for c in existing}
            new_docs = [d for d in documents if d.doc_id not in known]
            new_chunks = self.chunker.chunk_documents(new_docs)
            all_chunks = existing + new_chunks
            if new_chunks or rebuild:
                self.policy.tag(all_chunks)
                self.hybrid.index_chunks(all_chunks)
                IndexStore.save(self.hybrid, self.settings.index_dir)
                self._index_changed()
            return IngestReport(
                documents_added=len(new_docs),
                documents_skipped=len(documents) - len(new_docs),
                chunks_added=len(new_chunks),
                total_documents=len({c.doc_id for c in all_chunks}),
                total_chunks=len(all_chunks),
            )

    def _index_changed(self) -> None:
        """Re-apply the access policy and invalidate everything derived from the old index."""
        self.policy.tag(self.chunks)
        self.index_version += 1
        self._rewriters.clear()
        self.answer_cache.clear()

    def reload_policy(self) -> AccessPolicy:
        """Re-read ``ACCESS_POLICY_PATH`` and re-tag chunks; no re-embedding is needed."""
        with self._lock:
            self.policy = load_policy(self.settings)
            self._index_changed()
            return self.policy

    def readable_chunks(self, principal: Principal = ANONYMOUS) -> list[Chunk]:
        """Chunks ``principal`` may read (all of them when no policy is configured)."""
        if not self.policy.enabled:
            return self.chunks
        return [c for c in self.chunks if can_read(c, principal)]

    def documents(self, principal: Principal = ANONYMOUS) -> list[DocumentInfo]:
        """List documents ``principal`` may read, with chunk counts, sorted by source path."""
        visible = self.readable_chunks(principal)
        counts = Counter(c.doc_id for c in visible)
        first: dict[str, Chunk] = {}
        for chunk in visible:
            first.setdefault(chunk.doc_id, chunk)
        infos = [
            DocumentInfo(
                doc_id=doc_id,
                title=str(chunk.metadata.get("title", doc_id)),
                source_path=str(chunk.metadata.get("source_path", "")),
                num_chunks=counts[doc_id],
            )
            for doc_id, chunk in first.items()
        ]
        return sorted(infos, key=lambda d: d.source_path)

    # ------------------------------------------------------------------ components
    def retriever(self, name: str) -> BaseRetriever:
        """Return the named retriever (bm25, dense or hybrid) over the shared index."""
        mapping: dict[str, BaseRetriever] = {
            "bm25": self.hybrid.bm25_retriever,
            "dense": self.hybrid.dense_retriever,
            "hybrid": self.hybrid,
        }
        if name not in mapping:
            raise ValueError(f"Unknown retriever {name!r}; expected one of {RETRIEVERS}")
        return mapping[name]

    def rewriter(self, principal: Principal = ANONYMOUS) -> QueryRewriter:
        """Query rewriter whose acronym glossary is mined only from chunks ``principal`` can read.

        Query variants are shown to the user, so a glossary built from restricted documents
        could reveal their wording.
        """
        key = principal.cache_key if self.policy.enabled else "*"
        with self._lock:
            if key not in self._rewriters:
                self._rewriters[key] = QueryRewriter.from_chunks(self.readable_chunks(principal))
            return self._rewriters[key]

    @property
    def gate(self) -> RefusalGate:
        """The configured refusal gate (see ``REFUSAL_GATE``), created on first use."""
        if self._gate is None:
            self._gate = load_gate(self.settings, self.embedder.name)
        return self._gate

    @property
    def reranker(self) -> CrossEncoderReranker:
        """Lazily created cross-encoder reranker (pass-through if the model is unavailable)."""
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(model_name=self.settings.reranker_model)
        return self._reranker

    def llm(self, provider: str | None = None) -> BaseLLM:
        """The default LLM, or a fresh one for an explicitly requested provider."""
        if provider is None or (self._llm is not None and provider == self._llm.name):
            if self._llm is None:
                self._llm = create_llm(self.settings)
            return self._llm
        return create_llm(self.settings, provider)

    def pipeline(
        self,
        retriever: str = "hybrid",
        rerank: bool | None = None,
        top_k: int | None = None,
        llm_provider: str | None = None,
        multi_query: bool = False,
        principal: Principal = ANONYMOUS,
    ) -> RAGPipeline:
        """Assemble a pipeline for the requested configuration and caller."""
        use_rerank = self.settings.enable_reranker if rerank is None else rerank
        base = self.retriever(retriever)
        if self.policy.enabled:
            base = FilteredRetriever(base, principal, corpus_size=len(self.chunks))
        if multi_query:
            base = MultiQueryRetriever(base, self.rewriter(principal), rrf_k=self.settings.rrf_k)
        name = retriever + ("+mq" if multi_query else "") + ("+rerank" if use_rerank else "")
        return RAGPipeline(
            retriever=base,
            llm=self.llm(llm_provider),
            reranker=self.reranker if use_rerank else None,
            retriever_name=name,
            top_k=top_k or self.settings.default_top_k,
            rerank_candidates=self.settings.rerank_candidates,
            min_score=self.settings.min_relevance_threshold,
            min_query_coverage=self.settings.min_query_coverage,
            gate=self.gate,
            embedder=self.embedder,
        )

    def _cache_key(
        self,
        question: str,
        retriever: str,
        rerank: bool | None,
        top_k: int | None,
        llm_provider: str | None,
        multi_query: bool,
        principal: Principal,
    ) -> Hashable:
        """Everything that can change an answer: config, audience and index version."""
        normalized = re.sub(r"\s+", " ", question.strip().lower())
        return (
            normalized,
            retriever,
            self.settings.enable_reranker if rerank is None else rerank,
            top_k or self.settings.default_top_k,
            llm_provider or self.settings.llm_provider,
            multi_query,
            principal.cache_key if self.policy.enabled else "*",
            self.index_version,
        )

    def _remember(self, key: Hashable, answer: RAGAnswer) -> None:
        """Cache answers that came from a healthy primary LLM (degraded answers are not kept)."""
        if not any(w.startswith("primary LLM unavailable") for w in answer.warnings):
            self.answer_cache.put(key, answer)

    def ask(
        self,
        question: str,
        retriever: str = "hybrid",
        rerank: bool | None = None,
        top_k: int | None = None,
        llm_provider: str | None = None,
        multi_query: bool = False,
        principal: Principal = ANONYMOUS,
    ) -> RAGAnswer:
        """Answer a question for ``principal`` with the requested configuration."""
        with self._lock:
            key = self._cache_key(
                question, retriever, rerank, top_k, llm_provider, multi_query, principal
            )
            hit = self.answer_cache.get(key)
            if hit is not None:
                return hit.model_copy(update={"cached": True})
            pipe = self.pipeline(retriever, rerank, top_k, llm_provider, multi_query, principal)
            answer = pipe.ask(question)
            self._remember(key, answer)
            return answer

    def ask_stream(
        self,
        question: str,
        retriever: str = "hybrid",
        rerank: bool | None = None,
        top_k: int | None = None,
        llm_provider: str | None = None,
        multi_query: bool = False,
        principal: Principal = ANONYMOUS,
    ) -> Iterator[StreamEvent]:
        """Stream an answer: retrieval runs under the index lock, generation outside it.

        A cached answer is replayed as the same event sequence, so clients need one code path.
        """
        with self._lock:
            key = self._cache_key(
                question, retriever, rerank, top_k, llm_provider, multi_query, principal
            )
            hit = self.answer_cache.get(key)
            pipe = self.pipeline(retriever, rerank, top_k, llm_provider, multi_query, principal)
            prepared = None if hit is not None else pipe.prepare(question)
        if hit is not None:
            cached = hit.model_copy(update={"cached": True})
            yield StreamEvent(event="retrieval", data=retrieval_summary(cached.contexts))
            yield StreamEvent(event="token", data=cached.answer)
            yield StreamEvent(event="answer", data=cached)
            return
        assert prepared is not None
        for event in pipe.stream_prepared(prepared):
            if event.event == "answer":
                self._remember(key, event.data)
            yield event
