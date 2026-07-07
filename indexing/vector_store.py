"""
indexing/vector_store.py

PURPOSE:
    Unified vector store wrapper.
    Same interface for Qdrant, ChromaDB, FAISS.

FALLBACK CHAIN:
    Primary  : Qdrant (local file mode)
    Fallback : ChromaDB (local file mode)
    Fallback : FAISS (in-memory + disk save)

QDRANT API NOTE:
    qdrant-client >= 1.7 uses query_points() instead of search()
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
import numpy as np

from utils.logger import get_logger, get_fallback_logger, safe_extra, log_latency
from utils.fallback_manager import FallbackChain
from config import config

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


# ---------------------------------------------------------------------------
# SEARCH RESULT BUILDER
# ---------------------------------------------------------------------------

def make_search_result(
    chunk_id: str,
    text: str,
    score: float,
    metadata: dict,
    source_store: str,
) -> dict:
    """Standardized search result dict."""
    return {
        "chunk_id":     chunk_id,
        "text":         text,
        "score":        score,
        "metadata":     metadata,
        "source_store": source_store,
    }


# ---------------------------------------------------------------------------
# QDRANT PROVIDER
# ---------------------------------------------------------------------------

class QdrantProvider:
    """Qdrant local file mode — primary vector store."""

    def __init__(self, path: str, collection: str, dimension: int):
        self.path = path
        self.collection = collection
        self.dimension = dimension
        self._client = None

    def initialize(self) -> None:
        """Connect to local Qdrant and create collection if needed."""
        from qdrant_client import QdrantClient
        from qdrant_client.models import (
            Distance, VectorParams, OptimizersConfigDiff
        )

        Path(self.path).mkdir(parents=True, exist_ok=True)
        self._client = QdrantClient(path=self.path)

        existing = [c.name for c in self._client.get_collections().collections]

        if self.collection not in existing:
            self._client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=self.dimension,
                    distance=Distance.COSINE,
                ),
                optimizers_config=OptimizersConfigDiff(
                    indexing_threshold=0,
                ),
            )
            logger.info(
                "Qdrant collection created",
                extra=safe_extra(
                    collection=self.collection,
                    dimension=self.dimension,
                )
            )
        else:
            logger.info(
                "Qdrant collection exists",
                extra=safe_extra(collection=self.collection)
            )

    def add(self, chunks: list[dict], vectors: np.ndarray) -> None:
        """Insert chunks with their vectors."""
        from qdrant_client.models import PointStruct

        points = []
        for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
            payload = {
                "chunk_id":        chunk.get("chunk_id", ""),
                "parent_id":       chunk.get("parent_id") or "",
                "text":            chunk.get("text", ""),
                "source":          chunk.get("source", ""),
                "file_hash":       chunk.get("file_hash", ""),
                "page":            chunk.get("page", 0),
                "section":         chunk.get("section", ""),
                "company":         chunk.get("company", ""),
                "year":            chunk.get("year", ""),
                "type":            chunk.get("type", "text"),
                "embedding_model": chunk.get("embedding_model", ""),
                "chunk_index":     chunk.get("chunk_index", 0),
            }
            point_id = abs(hash(chunk.get("chunk_id", str(idx)))) % (2**63)
            points.append(PointStruct(
                id=point_id,
                vector=vector.tolist(),
                payload=payload,
            ))

        self._client.upsert(
            collection_name=self.collection,
            points=points,
        )
        logger.info(
            "Qdrant upsert complete",
            extra=safe_extra(
                collection=self.collection,
                count=len(points),
            )
        )

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        filters: Optional[dict] = None,
    ) -> list[dict]:
        """
        Search for similar vectors.
        Uses query_points() — compatible with qdrant-client >= 1.7
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        qdrant_filter = None
        if filters:
            conditions = []
            for key, value in filters.items():
                conditions.append(
                    FieldCondition(key=key, match=MatchValue(value=value))
                )
            if conditions:
                qdrant_filter = Filter(must=conditions)

        # query_points() is the correct API for qdrant-client >= 1.7
        response = self._client.query_points(
            collection_name=self.collection,
            query=query_vector.tolist(),
            limit=top_k,
            query_filter=qdrant_filter,
            with_payload=True,
        )

        # response.points contains the results
        points = response.points if hasattr(response, 'points') else response

        return [
            make_search_result(
                chunk_id=r.payload.get("chunk_id", ""),
                text=r.payload.get("text", ""),
                score=float(r.score),
                metadata=r.payload,
                source_store="qdrant",
            )
            for r in points
        ]

    def delete_by_file_hash(self, file_hash: str) -> None:
        """Delete all chunks from a specific file."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        self._client.delete(
            collection_name=self.collection,
            points_selector=Filter(
                must=[FieldCondition(
                    key="file_hash",
                    match=MatchValue(value=file_hash)
                )]
            ),
        )
        logger.info(
            "Qdrant chunks deleted by file_hash",
            extra=safe_extra(
                file_hash=file_hash[:12],
                collection=self.collection,
            )
        )

    def count(self) -> int:
        """Return total vector count."""
        info = self._client.get_collection(self.collection)
        return info.points_count or 0
    
    def close(self) -> None:
        """Explicitly close Qdrant client to avoid shutdown warnings."""
        try:
            if self._client:
                self._client.close()
        except Exception:
            pass



# ---------------------------------------------------------------------------
# CHROMADB PROVIDER
# ---------------------------------------------------------------------------

class ChromaProvider:
    """ChromaDB local file mode — fallback vector store."""

    def __init__(self, path: str, collection: str, dimension: int):
        self.path = path
        self.collection = collection
        self.dimension = dimension
        self._client = None
        self._collection = None

    def initialize(self) -> None:
        import chromadb
        Path(self.path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.path)
        self._collection = self._client.get_or_create_collection(
            name=self.collection,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB collection initialized",
            extra=safe_extra(
                collection=self.collection,
                path=self.path,
            )
        )

    def add(self, chunks: list[dict], vectors: np.ndarray) -> None:
        ids, embeddings, documents, metadatas = [], [], [], []
        for chunk, vector in zip(chunks, vectors):
            chunk_id = chunk.get("chunk_id", "")
            ids.append(chunk_id)
            embeddings.append(vector.tolist())
            documents.append(chunk.get("text", ""))
            metadatas.append({
                "chunk_id":        chunk_id,
                "parent_id":       chunk.get("parent_id") or "",
                "source":          chunk.get("source", ""),
                "file_hash":       chunk.get("file_hash", ""),
                "page":            str(chunk.get("page", 0)),
                "section":         chunk.get("section", ""),
                "company":         chunk.get("company", ""),
                "year":            chunk.get("year", ""),
                "type":            chunk.get("type", "text"),
                "embedding_model": chunk.get("embedding_model", ""),
            })

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info(
            "ChromaDB upsert complete",
            extra=safe_extra(collection=self.collection, count=len(ids))
        )

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        filters: Optional[dict] = None,
    ) -> list[dict]:
        where = None
        if filters:
            where = {k: str(v) for k, v in filters.items()}

        count = self._collection.count()
        if count == 0:
            return []

        results = self._collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=min(top_k, count),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        if results and results["ids"] and results["ids"][0]:
            for idx in range(len(results["ids"][0])):
                distance = results["distances"][0][idx]
                score = 1 - distance
                output.append(make_search_result(
                    chunk_id=results["ids"][0][idx],
                    text=results["documents"][0][idx],
                    score=float(score),
                    metadata=results["metadatas"][0][idx],
                    source_store="chromadb",
                ))
        return output

    def delete_by_file_hash(self, file_hash: str) -> None:
        results = self._collection.get(where={"file_hash": file_hash})
        if results and results["ids"]:
            self._collection.delete(ids=results["ids"])

    def count(self) -> int:
        return self._collection.count()


# ---------------------------------------------------------------------------
# FAISS PROVIDER
# ---------------------------------------------------------------------------

class FAISSProvider:
    """FAISS in-memory + disk — second fallback vector store."""

    def __init__(self, path: str, dimension: int):
        self.path = path
        self.dimension = dimension
        self._index = None
        self._chunks: list[dict] = []
        self._index_file = str(Path(path) / "faiss.index")
        self._chunks_file = str(Path(path) / "faiss_chunks.json")

    def initialize(self) -> None:
        import faiss
        Path(self.path).mkdir(parents=True, exist_ok=True)

        if Path(self._index_file).exists():
            try:
                self._index = faiss.read_index(self._index_file)
                with open(self._chunks_file, "r") as f:
                    self._chunks = json.load(f)
                logger.info(
                    "FAISS index loaded from disk",
                    extra=safe_extra(vectors=self._index.ntotal)
                )
                return
            except Exception as e:
                logger.warning(
                    "FAISS load failed — creating new",
                    extra=safe_extra(error=str(e))
                )

        self._index = faiss.IndexFlatIP(self.dimension)
        self._chunks = []
        logger.info("FAISS new index created",
                    extra=safe_extra(dimension=self.dimension))

    def add(self, chunks: list[dict], vectors: np.ndarray) -> None:
        import faiss as f_module

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normalized = (vectors / norms).astype(np.float32)

        self._index.add(normalized)
        self._chunks.extend(chunks)

        f_module.write_index(self._index, self._index_file)
        with open(self._chunks_file, "w") as f:
            json.dump(self._chunks, f)

        logger.info(
            "FAISS index updated",
            extra=safe_extra(added=len(chunks), total=self._index.ntotal)
        )

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        filters: Optional[dict] = None,
    ) -> list[dict]:
        if self._index is None or self._index.ntotal == 0:
            return []

        norm = np.linalg.norm(query_vector)
        query_norm = (query_vector / norm if norm > 0 else query_vector)
        query_2d = query_norm.reshape(1, -1).astype(np.float32)
        actual_k = min(top_k, self._index.ntotal)

        scores, indices = self._index.search(query_2d, actual_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]

            if filters:
                skip = any(
                    str(chunk.get(k, "")) != str(v)
                    for k, v in filters.items()
                )
                if skip:
                    continue

            results.append(make_search_result(
                chunk_id=chunk.get("chunk_id", ""),
                text=chunk.get("text", ""),
                score=float(score),
                metadata=chunk,
                source_store="faiss",
            ))
        return results

    def delete_by_file_hash(self, file_hash: str) -> None:
        import faiss
        self._chunks = [
            c for c in self._chunks
            if c.get("file_hash") != file_hash
        ]
        self._index = faiss.IndexFlatIP(self.dimension)
        logger.warning("FAISS: index rebuilt after deletion")

    def count(self) -> int:
        return self._index.ntotal if self._index else 0


# ---------------------------------------------------------------------------
# VECTOR STORE MANAGER — Main Interface
# ---------------------------------------------------------------------------

class VectorStoreManager:
    """
    Unified vector store with Qdrant → ChromaDB → FAISS fallback.
    App code only touches this class.
    """

    def __init__(self, embedding_manager):
        self._em = embedding_manager
        self._provider = None
        self._provider_name: Optional[str] = None
        self._dimension: Optional[int] = None
        logger.info("VectorStoreManager initialized")

    def initialize(self, idx_config: dict) -> str:
        """Initialize vector store using fallback chain."""
        self._dimension = self._em.dimension

        def try_qdrant():
            p = QdrantProvider(
                path=idx_config["qdrant_path"],
                collection=idx_config["qdrant_collection"],
                dimension=self._dimension,
            )
            p.initialize()
            return p

        def try_chroma():
            p = ChromaProvider(
                path=idx_config["chroma_path"],
                collection=idx_config["chroma_collection"],
                dimension=self._dimension,
            )
            p.initialize()
            return p

        def try_faiss():
            p = FAISSProvider(
                path=idx_config["faiss_path"],
                dimension=self._dimension,
            )
            p.initialize()
            return p

        chain = FallbackChain(name="VectorStore", raise_on_exhausted=True)
        result = chain.execute(
            providers=[
                ("Qdrant",   try_qdrant),
                ("ChromaDB", try_chroma),
                ("FAISS",    try_faiss),
            ],
            quality_impact_on_fallback="Fallback store active — results remain valid"
        )

        self._provider = result.value
        self._provider_name = result.provider

        logger.info(
            "Vector store ready",
            extra=safe_extra(
                provider=self._provider_name,
                is_fallback=result.is_fallback,
                dimension=self._dimension,
            )
        )
        return self._provider_name

    def add_chunks(self, chunks: list[dict], batch_size: int = 100) -> None:
        """Embed and insert chunks into vector store."""
        if not chunks:
            logger.warning("add_chunks called with empty list")
            return

        model_name = self._em.model_name

        with log_latency(logger, f"add_chunks:n={len(chunks)}"):
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]
                texts = [c["text"] for c in batch]

                vectors = self._em.embed_texts(texts)

                for chunk in batch:
                    chunk["embedding_model"] = model_name

                self._provider.add(batch, vectors)

                logger.info(
                    "Batch indexed",
                    extra=safe_extra(
                        batch=f"{i//batch_size + 1}",
                        size=len(batch),
                        total_progress=f"{min(i+batch_size, len(chunks))}/{len(chunks)}",
                    )
                )

    def search(
        self,
        query: str,
        top_k: int = config.RETRIEVAL_TOP_K,
        filters: Optional[dict] = None,
        score_threshold: float = config.SIMILARITY_THRESHOLD,
    ) -> list[dict]:
        """
        Search vector store for similar chunks.
        Delegates to active provider (Qdrant / ChromaDB / FAISS).
        """
        if self._provider is None:
            raise RuntimeError(
                "VectorStore not initialized. Call initialize() first."
            )

        with log_latency(logger, "vector_search"):
            try:
                query_vector = self._em.embed_query(query)

                # Delegate to the active provider's search method
                results = self._provider.search(
                    query_vector=query_vector,
                    top_k=top_k,
                    filters=filters,
                )

                # Apply score threshold
                filtered = [
                    r for r in results
                    if r["score"] >= score_threshold
                ]

                logger.info(
                    "Vector search complete",
                    extra=safe_extra(
                        query_preview=query[:50],
                        raw_results=len(results),
                        after_threshold=len(filtered),
                        threshold=score_threshold,
                        provider=self._provider_name,
                    )
                )

                return filtered

            except Exception as e:
                logger.error(
                    "Vector search failed",
                    extra=safe_extra(
                        query=query[:50],
                        error=str(e),
                    )
                )
                return []

    def delete_by_file_hash(self, file_hash: str) -> None:
        """Delete all chunks from a file."""
        if self._provider:
            self._provider.delete_by_file_hash(file_hash)

    def count(self) -> int:
        """Total vectors in store."""
        return self._provider.count() if self._provider else 0

    @property
    def provider_name(self) -> Optional[str]:
        return self._provider_name
    
    def close(self) -> None:
        """Close vector store connection cleanly."""
        try:
            if self._provider and hasattr(self._provider, 'close'):
                self._provider.close()
        except Exception:
            pass


    
