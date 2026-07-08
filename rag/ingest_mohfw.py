"""
AAROGYA-DHRUVA — Real RAG Pipeline (ChromaDB + SentenceTransformers)
=====================================================================
Ingests MoHFW maternal health guidelines into a persistent ChromaDB vector store
with real dense embeddings from all-MiniLM-L6-v2.
"""

from __future__ import annotations

import logging
import os
import re
from typing import List, Dict, Any, Optional

logger = logging.getLogger("rag")

# ---------------------------------------------------------------------------
# Globals (lazy-loaded)
# ---------------------------------------------------------------------------
_chroma_client = None
_collection = None
_embedder = None

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "rag_db")
COLLECTION_NAME = "mohfw_maternal_health"


def _get_embedder():
    """Lazy-load SentenceTransformer model."""
    global _embedder
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading SentenceTransformer model: all-MiniLM-L6-v2")
            _embedder = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Embedding model loaded successfully.")
        except ImportError:
            logger.warning("sentence-transformers not installed. RAG will use keyword fallback.")
            _embedder = "UNAVAILABLE"
    return _embedder


def _get_collection():
    """Lazy-load or create ChromaDB collection."""
    global _chroma_client, _collection
    if _collection is None:
        try:
            import chromadb
            os.makedirs(DB_PATH, exist_ok=True)
            _chroma_client = chromadb.PersistentClient(path=DB_PATH)
            _collection = _chroma_client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info("ChromaDB collection '%s' loaded (%d documents).",
                        COLLECTION_NAME, _collection.count())
        except ImportError:
            logger.warning("chromadb not installed. RAG will use keyword fallback.")
            _collection = "UNAVAILABLE"
    return _collection


# ---------------------------------------------------------------------------
# Text Chunking
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> List[Dict[str, str]]:
    """Split text into overlapping chunks by paragraph boundaries."""
    # Split by double newlines (paragraphs) or chapter headers
    paragraphs = re.split(r'\n\n+', text)

    chunks = []
    current_chunk = ""
    chapter = "General"

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # Detect chapter headers
        if para.startswith("### CHAPTER") or para.startswith("## "):
            chapter = para.replace("#", "").strip()
            if current_chunk:
                chunks.append({"text": current_chunk.strip(), "source": chapter})
                current_chunk = ""
            continue

        # Add paragraph to current chunk
        if len(current_chunk.split()) + len(para.split()) > chunk_size:
            if current_chunk:
                chunks.append({"text": current_chunk.strip(), "source": chapter})
            # Start new chunk with overlap from end of previous
            words = current_chunk.split()
            overlap_text = " ".join(words[-overlap:]) if len(words) > overlap else ""
            current_chunk = overlap_text + " " + para
        else:
            current_chunk += "\n" + para

    if current_chunk.strip():
        chunks.append({"text": current_chunk.strip(), "source": chapter})

    return chunks


# ---------------------------------------------------------------------------
# Ingest Guidelines into ChromaDB
# ---------------------------------------------------------------------------
def ingest_guidelines(corpus_path: Optional[str] = None) -> int:
    """Load MoHFW guidelines from text file, chunk, embed, and store in ChromaDB."""
    if corpus_path is None:
        corpus_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data", "mohfw_guidelines_corpus.txt"
        )

    if not os.path.exists(corpus_path):
        logger.error("Corpus file not found: %s", corpus_path)
        return 0

    with open(corpus_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    chunks = chunk_text(raw_text)
    logger.info("Generated %d chunks from corpus.", len(chunks))

    collection = _get_collection()
    if collection == "UNAVAILABLE":
        logger.error("ChromaDB not available. Cannot ingest.")
        return 0

    # Check if already ingested
    if collection.count() >= len(chunks):
        logger.info("Collection already has %d documents. Skipping re-ingestion.", collection.count())
        return collection.count()

    # Clear and re-ingest
    embedder = _get_embedder()

    ids = []
    documents = []
    metadatas = []
    embeddings_list = []

    for i, chunk in enumerate(chunks):
        doc_id = f"mohfw_chunk_{i:04d}"
        ids.append(doc_id)
        documents.append(chunk["text"])
        metadatas.append({"source": chunk["source"], "chunk_index": i})

    # Compute embeddings
    if embedder != "UNAVAILABLE":
        logger.info("Computing embeddings for %d chunks...", len(documents))
        raw_embeddings = embedder.encode(documents, show_progress_bar=True, batch_size=16)
        embeddings_list = [emb.tolist() for emb in raw_embeddings]

        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings_list,
        )
    else:
        # Add without embeddings (ChromaDB will use its default embedding)
        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

    logger.info("Ingested %d chunks into ChromaDB.", len(chunks))
    return len(chunks)


# ---------------------------------------------------------------------------
# Semantic Search (Real RAG Retrieval)
# ---------------------------------------------------------------------------
def rag_retrieve(query: str, k: int = 3) -> List[str]:
    """Retrieve top-k relevant guideline chunks for the given query."""
    if not query or not query.strip():
        return ["No query provided. Please enter patient symptoms or vitals."]

    collection = _get_collection()

    if collection == "UNAVAILABLE":
        return _keyword_fallback(query, k)

    if collection.count() == 0:
        logger.warning("ChromaDB collection is empty. Run ingest first. Using fallback.")
        return _keyword_fallback(query, k)

    try:
        embedder = _get_embedder()
        if embedder != "UNAVAILABLE":
            query_embedding = embedder.encode([query])[0].tolist()
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(k, collection.count()),
            )
        else:
            results = collection.query(
                query_texts=[query],
                n_results=min(k, collection.count()),
            )

        if results and results["documents"]:
            return results["documents"][0]
        return _keyword_fallback(query, k)

    except Exception as e:
        logger.error("ChromaDB query failed: %s. Using keyword fallback.", e)
        return _keyword_fallback(query, k)


# ---------------------------------------------------------------------------
# Keyword Fallback over the REAL corpus (works without embedding dependencies)
# ---------------------------------------------------------------------------
_corpus_chunks_cache: Optional[List[Dict[str, str]]] = None


def _load_corpus_chunks() -> List[Dict[str, str]]:
    """Load and chunk the real MoHFW corpus file (cached)."""
    global _corpus_chunks_cache
    if _corpus_chunks_cache is None:
        corpus_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data", "mohfw_guidelines_corpus.txt"
        )
        if not os.path.exists(corpus_path):
            raise FileNotFoundError(f"MoHFW corpus file not found: {corpus_path}")
        with open(corpus_path, "r", encoding="utf-8") as f:
            _corpus_chunks_cache = chunk_text(f.read())
    return _corpus_chunks_cache


def _keyword_fallback(query: str, k: int = 3) -> List[str]:
    """Keyword-based retrieval over the REAL corpus when ChromaDB is unavailable."""
    chunks = _load_corpus_chunks()
    query_words = set(w.lower() for w in query.replace("/", " ").split() if len(w) > 2)
    scored = []
    for chunk in chunks:
        chunk_lower = chunk["text"].lower()
        score = sum(1 for w in query_words if w in chunk_lower)
        scored.append((score, chunk["text"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [text for _, text in scored[:k]]


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    count = ingest_guidelines()
    print(f"\nIngested {count} chunks.")

    # Test query
    print("\n--- Test Query: 'BP 150/95 headache blurred vision' ---")
    results = rag_retrieve("BP 150/95 headache blurred vision")
    for i, r in enumerate(results, 1):
        # Safely print on Windows console
        safe_r = r[:200].encode('ascii', errors='ignore').decode('ascii')
        print(f"\n[{i}] {safe_r}...")
