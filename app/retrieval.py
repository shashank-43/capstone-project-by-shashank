"""Policy retrieval for the support assistant (Part D, units 2-3).

One corpus, four retrievers, all returning ``[(doc_id, score), ...]``:

* ``dense_search``   -- cosine similarity over MiniLM embeddings in ChromaDB;
* ``bm25_search``    -- BM25Okapi over a letter/digit tokenizer;
* ``hybrid_search``  -- reciprocal rank fusion (k = 60) of the two rankings;
* ``cross_encoder_search`` -- the hybrid top 10 re-ordered by a cross-encoder.

Documents are indexed as ``"<doc_id>: <text>"`` everywhere, including the
BM25 corpus and the cross-encoder pairs, because customers quote policy
identifiers (``ZPOL-GC-04``) and a plain-text index would lose them.

Chroma note: the collection is created with cosine space, so similarity is
``1 - distance``. With Chroma's default squared-Euclidean space and unit
vectors the conversion would be ``1 - distance / 2`` instead; the explicit
configuration removes that ambiguity.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
HELP_CENTER_PATH = ROOT / "data" / "help_center.json"
CHROMA_DIR = ROOT / "chroma_store"
COLLECTION_NAME = "help_center_policies"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CHUNK_SIZE = 300
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
RRF_K = 60
TOP_K = 10

TOKEN_RE = re.compile(r"[a-z0-9]+")


# --------------------------------------------------------------------------- corpus
def load_documents() -> list[dict]:
    documents = json.loads(HELP_CENTER_PATH.read_text(encoding="utf-8"))
    assert len(documents) == 18, f"expected 18 policy documents, found {len(documents)}"
    return documents


def indexed_strings(documents: list[dict] | None = None) -> list[str]:
    """The exact strings that are embedded, BM25-indexed and cross-encoded."""
    documents = load_documents() if documents is None else documents
    return [f"{document['doc_id']}: {document['text']}" for document in documents]


@lru_cache(maxsize=1)
def document_by_id() -> dict[str, str]:
    return {
        document["doc_id"]: f"{document['doc_id']}: {document['text']}"
        for document in load_documents()
    }


def tokenize(text: str) -> list[str]:
    """Split on anything that is not a letter or digit.

    The brief's tokenizer: ``zPOL-GC-04`` becomes ``zpol``, ``gc``, ``04``, so a
    query containing ``GC-04`` can actually match. A whitespace split would keep
    the one hyphenated token and defeat exact-identifier questions.
    """
    return TOKEN_RE.findall(text.lower())


# ----------------------------------------------------------------------- chunking
def recursive_split(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    separators: list[str] | None = None,
) -> list[str]:
    """Own recursive character splitter: merge pieces until the next one overflows.

    Separators are tried in order; a piece that is still too long is split again
    with the remaining separators, and a piece with no separator left is cut at
    ``chunk_size`` characters. With 18 policies of at most 142 indexed
    characters this returns one chunk per document.
    """
    separators = list(SEPARATORS) if separators is None else list(separators)
    if len(text) <= chunk_size:
        return [text]
    for index, separator in enumerate(separators):
        if separator == "":
            break
        if separator not in text:
            continue
        chunks: list[str] = []
        current = ""
        for piece in text.split(separator):
            candidate = piece if not current else current + separator + piece
            if len(candidate) <= chunk_size:
                current = candidate
                continue
            if current:
                chunks.append(current)
            if len(piece) > chunk_size:
                chunks.extend(recursive_split(piece, chunk_size, separators[index + 1:]))
                current = ""
            else:
                current = piece
        if current:
            chunks.append(current)
        return chunks
    return [text[start:start + chunk_size] for start in range(0, len(text), chunk_size)]


# ---------------------------------------------------------------------- embeddings
@lru_cache(maxsize=1)
def load_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL_NAME, device="cpu")


def embed(texts: list[str], embedder: SentenceTransformer | None = None) -> np.ndarray:
    """Normalised sentence embeddings as float32, shape (n, 384)."""
    model = load_embedder() if embedder is None else embedder
    vectors = np.asarray(
        model.encode(list(texts), normalize_embeddings=True), dtype=np.float32
    )
    return vectors


def assert_embeddings(vectors: np.ndarray, expected_rows: int | None = None) -> float:
    """Assert 384 dimensions and unit length within 1e-6; return max deviation."""
    assert vectors.ndim == 2, f"expected a 2-D array, got shape {vectors.shape}"
    assert vectors.shape[1] == EMBED_DIM, f"expected {EMBED_DIM} dims, got {vectors.shape[1]}"
    if expected_rows is not None:
        assert vectors.shape[0] == expected_rows, (
            f"expected {expected_rows} vectors, got {vectors.shape[0]}"
        )
    deviation = float(np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1.0)))
    assert deviation <= 1e-6, f"unit-length assertion failed: max deviation {deviation}"
    return deviation


# -------------------------------------------------------------------------- chroma
@lru_cache(maxsize=1)
def get_client() -> chromadb.ClientAPI:
    CHROMA_DIR.mkdir(exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection() -> chromadb.Collection:
    return get_client().get_collection(COLLECTION_NAME)


# ----------------------------------------------------------------------- retrievers
def dense_search(query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
    """Cosine similarity = 1 - distance on the cosine-space collection."""
    vector = embed([query])
    result = get_collection().query(
        query_embeddings=vector.tolist(),
        n_results=top_k,
        include=["distances"],
    )
    ids = result["ids"][0]
    distances = result["distances"][0]
    return [(doc_id, 1.0 - float(distance)) for doc_id, distance in zip(ids, distances)]


@lru_cache(maxsize=1)
def load_bm25() -> tuple[list[str], BM25Okapi]:
    documents = load_documents()
    corpus = [tokenize(text) for text in indexed_strings(documents)]
    return [document["doc_id"] for document in documents], BM25Okapi(corpus)


def bm25_search(query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
    """BM25 ranking, keeping only documents with a positive score (per the brief)."""
    ids, index = load_bm25()
    scores = index.get_scores(tokenize(query))
    ranked = [
        (doc_id, float(score))
        for doc_id, score in zip(ids, scores)
        if float(score) > 0.0
    ]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked[:top_k]


def reciprocal_rank_fusion(
    rankings: list[list[tuple[str, float]]],
    k: int = RRF_K,
    top_n: int = TOP_K,
) -> list[tuple[str, float]]:
    """Fuse rankings by ``sum(1 / (k + rank))``; ties broken by smaller doc_id."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:top_n]


def hybrid_search(query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion of the dense and BM25 top-10 lists, k = 60."""
    return reciprocal_rank_fusion(
        [dense_search(query, top_k), bm25_search(query, top_k)],
        k=RRF_K,
        top_n=top_k,
    )


@lru_cache(maxsize=1)
def load_cross_encoder() -> CrossEncoder:
    return CrossEncoder(CROSS_ENCODER_NAME, device="cpu")


def cross_encoder_search(
    query: str,
    top_k: int = TOP_K,
    candidates: list[tuple[str, float]] | None = None,
) -> list[tuple[str, float]]:
    """Re-order the hybrid top 10 by cross-encoder relevance.

    Cross-encoder scores are ranking scores, not probabilities: they are
    compared with each other, never thresholded.
    """
    candidates = hybrid_search(query, top_k) if candidates is None else candidates
    if not candidates:
        return []
    texts = document_by_id()
    pairs = [[query, texts[doc_id]] for doc_id, _ in candidates]
    scores = load_cross_encoder().predict(pairs)
    ranked = [
        (doc_id, float(score))
        for (doc_id, _), score in zip(candidates, scores)
    ]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked


def rank_of(
    ranking: list[tuple[str, float]], expected_doc_id: str, top_k: int = TOP_K
) -> int | None:
    """1-based rank of the expected document in the top ``top_k``, else None."""
    for position, (doc_id, _) in enumerate(ranking[:top_k], start=1):
        if doc_id == expected_doc_id:
            return position
    return None
