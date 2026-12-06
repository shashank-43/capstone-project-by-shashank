"""Part D, unit 2: build the persisted policy vector index.

Run from the repository root::

    set PYTHONPATH=.
    python scripts/partD_build_index.py

Builds the 18-document help-centre corpus as ``"<doc_id>: <text>"`` strings,
embeds them with the local 384-dimensional MiniLM model (normalised), proves the
recursive splitter leaves every document as one chunk, and rebuilds the
persisted ChromaDB collection in cosine space with ``category`` metadata.

The collection is deleted and recreated on every run, so the script is
idempotent and ``chroma_store/`` (gitignored) is always reproducible from a
fresh clone. Every number quoted in section 2 of
``reports/partD_support_assistant.md`` is printed here.
"""
from __future__ import annotations

from pathlib import Path

import chromadb
import pandas as pd

from app.retrieval import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_DIM,
    TOP_K,
    assert_embeddings,
    document_by_id,
    embed,
    indexed_strings,
    load_documents,
    recursive_split,
)

ROOT = Path(__file__).resolve().parent.parent
DEMO_QUERY = "How long does a refund take after I cancel an order?"


def md(frame: pd.DataFrame, floatfmt: str = "{:.6f}") -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            value = row[col]
            if pd.api.types.is_integer_dtype(frame[col]):
                cells.append(str(int(value)))
            elif pd.api.types.is_float_dtype(frame[col]):
                cells.append(floatfmt.format(float(value)))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heading(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main() -> None:
    documents = load_documents()
    ids = [document["doc_id"] for document in documents]
    categories = [document["doc_id"].split("-")[1] for document in documents]
    corpus = indexed_strings(documents)

    heading("Corpus")
    print(f"documents: {len(documents)}")
    policy_lengths = [len(document["text"]) for document in documents]
    indexed_lengths = [len(text) for text in corpus]
    print(f"longest policy text alone: {max(policy_lengths)} characters")
    print(f"longest indexed string '<doc_id>: <text>': {max(indexed_lengths)} characters")
    print(f"shortest indexed string: {min(indexed_lengths)} characters")
    print(f"example indexed string: {corpus[3]!r}")
    print(f"categories: {pd.Series(categories).value_counts().sort_index().to_dict()}")

    heading("Recursive splitter at chunk size 300")
    table = pd.DataFrame(
        {
            "doc_id": ids,
            "policy_chars": policy_lengths,
            "indexed_chars": indexed_lengths,
            "chunks": [len(recursive_split(text, 300)) for text in corpus],
        }
    )
    print(md(table))
    assert (table["chunks"] == 1).all(), "a policy was split into more than one chunk"
    assert max(indexed_lengths) <= 300
    print(
        "\nAssertion passed: all 18 documents stay one chunk at chunk size 300.\n"
        "The longest indexed document is 142 characters, so the first split point "
        "never fires. Each policy is a self-contained sentence pair with its own "
        "identifier; cutting one would separate the identifier from its rule and "
        "leave two half-answers, which is why splitting is refused here."
    )

    heading("Embeddings")
    vectors = embed(corpus)
    deviation = assert_embeddings(vectors, expected_rows=len(corpus))
    print(f"model: all-MiniLM-L6-v2 | shape: {vectors.shape} | dtype: {vectors.dtype}")
    print(f"max |unit norm - 1|: {deviation:.3e} (asserted <= 1e-6)")
    print(f"asserted dimension {EMBED_DIM} for every vector")

    heading("Build the persisted ChromaDB collection")
    CHROMA_DIR.mkdir(exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"removed existing collection {COLLECTION_NAME!r} (rebuild is idempotent)")
    except Exception:  # collection does not exist on a clean checkout
        print("no existing collection found")
    collection = client.create_collection(
        COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=ids,
        documents=corpus,
        embeddings=vectors.tolist(),
        metadatas=[{"category": category} for category in categories],
    )
    print(f"collection {COLLECTION_NAME!r} created with cosine space")
    print(f"collection count: {collection.count()}")
    print(f"persisted at {CHROMA_DIR.relative_to(ROOT)}/ (gitignored)")

    heading("Metadata-filtered query")
    print(f"query: {DEMO_QUERY!r}")
    print("filter: {'category': 'RF'} (refund policies only)")
    query_vector = embed([DEMO_QUERY])
    result = collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=3,
        where={"category": "RF"},
        include=["distances", "metadatas"],
    )
    output = pd.DataFrame(
        {
            "doc_id": result["ids"][0],
            "category": [meta["category"] for meta in result["metadatas"][0]],
            "cosine_similarity": [1.0 - float(distance) for distance in result["distances"][0]],
            "text": [document_by_id()[doc_id] for doc_id in result["ids"][0]],
        }
    )
    print(md(output))
    print(
        f"\nsimilarity = 1 - distance; the unfiltered top-{TOP_K} is rebuilt by the "
        "retrievers in scripts/partD_retrieval_eval.py"
    )

    heading("Reopen check")
    reopened = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME)
    print(f"reopened collection count: {reopened.count()} (expected {len(documents)})")
    assert reopened.count() == len(documents)


if __name__ == "__main__":
    main()
