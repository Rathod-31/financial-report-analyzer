"""
indexing/bm25_handler.py

PURPOSE:
    BM25 keyword-based retrieval handler.
    Critical for financial queries with exact numbers/terms.
    Vector search misses exact matches — BM25 catches them.

DESIGN:
    BM25 index persisted as pickle file.
    Chunks store persisted as JSON for rebuild.
    
FALLBACK CHAIN:
    Primary  : Load persisted BM25 index from disk
    Fallback : Rebuild BM25 from chunks_store.json
    Fallback : Build from provided chunks directly
    If all fail → vector-only mode (logged clearly)

WHY BM25 MATTERS FOR FINANCIAL RAG:
    Query: "revenue in 2023"
    Vector: may return semantically similar but wrong year
    BM25:   exact match on "2023" + "revenue" → precise

USAGE:
    from indexing.bm25_handler import BM25Handler
    handler = BM25Handler()
    handler.build_index(chunks)
    results = handler.search("total revenue 2023", top_k=10)
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Optional

from utils.logger import get_logger, get_fallback_logger, safe_extra, log_latency
from utils.fallback_manager import try_with_fallback
from config import config

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


# ---------------------------------------------------------------------------
# TOKENIZER
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """
    Tokenize text for BM25 indexing.
    Preserves financial terms and numbers.
    Also normalizes numbers: $4,820M → adds both '4820' and '$4,820m' tokens

    Args:
        text: Input text

    Returns:
        List of tokens (lowercase)
    """
    if not text:
        return []

    text_lower = text.lower()

    # Extract and normalize financial numbers BEFORE removing punctuation
    # Pattern: optional $ + digits + optional commas + optional decimal + optional suffix
    number_pattern = re.compile(r'\$?[\d,]+\.?\d*[mbk%]?')
    normalized_numbers = []
    for match in number_pattern.finditer(text_lower):
        raw = match.group()
        # Normalize: remove $, commas → pure number string
        normalized = re.sub(r'[\$,]', '', raw)
        if normalized and normalized != raw:
            normalized_numbers.append(normalized)

    # Standard tokenization
    clean = re.sub(r"[^\w\s]", " ", text_lower)
    tokens = clean.split()

    # Filter very short tokens
    tokens = [t for t in tokens if len(t) >= 2 or t.isdigit()]

    # Add normalized numbers
    tokens.extend(normalized_numbers)

    return tokens





# ---------------------------------------------------------------------------
# BM25 HANDLER
# ---------------------------------------------------------------------------

class BM25Handler:
    """
    Manages BM25 index for keyword-based retrieval.

    Fallback chain for loading:
    1. Load persisted index from disk
    2. Rebuild from chunks_store.json
    3. Build fresh from provided chunks

    Usage:
        handler = BM25Handler()

        # Build fresh
        handler.build_index(chunks)

        # OR load existing
        handler.load_index()

        # Search
        results = handler.search("net income 2023", top_k=10)
    """

    def __init__(
        self,
        index_path: Path = config.BM25_INDEX_PATH,
        chunks_store_path: Path = config.CHUNKS_STORE_PATH,
    ):
        self.index_path = Path(index_path)
        self.chunks_store_path = Path(chunks_store_path)
        self._bm25 = None
        self._chunks: list[dict] = []
        self._tokenized_corpus: list[list[str]] = []
        self._is_ready = False

        logger.info(
            "BM25Handler initialized",
            extra=safe_extra(
                index_path=str(self.index_path),
                chunks_store=str(self.chunks_store_path),
            )
        )

    @property
    def is_ready(self) -> bool:
        """True if BM25 index is loaded and ready."""
        return self._is_ready and self._bm25 is not None

    def build_index(
        self,
        chunks: list[dict],
        save: bool = True,
    ) -> None:
        """
        Build BM25 index from scratch from a list of chunks.

        Args:
            chunks: List of chunk dicts (all types — text + tables)
            save: Whether to persist index to disk

        Raises:
            ValueError: If chunks is empty
        """
        from rank_bm25 import BM25Okapi

        if not chunks:
            raise ValueError("Cannot build BM25 index from empty chunks list")

        logger.info(
            "Building BM25 index",
            extra=safe_extra(chunk_count=len(chunks))
        )

        with log_latency(logger, "bm25_build"):
            # Tokenize all chunks
            self._chunks = chunks
            self._tokenized_corpus = [
                tokenize(chunk.get("text", ""))
                for chunk in chunks
            ]

            # Filter out empty tokenized docs
            valid_pairs = [
                (tokens, chunk)
                for tokens, chunk in zip(self._tokenized_corpus, chunks)
                if tokens  # skip empty
            ]

            if not valid_pairs:
                raise ValueError("All chunks tokenized to empty — cannot build index")

            valid_tokens, valid_chunks = zip(*valid_pairs)
            self._tokenized_corpus = list(valid_tokens)
            self._chunks = list(valid_chunks)

            self._bm25 = BM25Okapi(self._tokenized_corpus)
            self._is_ready = True

        logger.info(
            "BM25 index built",
            extra=safe_extra(
                documents=len(self._chunks),
                avg_tokens=int(
                    sum(len(t) for t in self._tokenized_corpus)
                    / max(len(self._tokenized_corpus), 1)
                ),
            )
        )

        if save:
            self._save_index()
            self._save_chunks_store()

    def load_index(self) -> bool:
        """
        Load BM25 index using fallback chain.

        Fallback chain:
        1. Load persisted pickle index
        2. Rebuild from chunks_store.json
        3. Return False (caller handles BM25-unavailable)

        Returns:
            True if index loaded successfully
        """
        loaded, method = try_with_fallback(
            chain_name="BM25Load",
            providers=[
                ("LoadPickle",      self._load_from_pickle),
                ("RebuildFromJSON", self._rebuild_from_chunks_store),
            ],
            default=False,
            quality_impact=(
                "BM25 rebuild from JSON — "
                "index rebuilt correctly but slower startup"
            )
        )

        if not loaded:
            fb_logger.log_degraded_mode(
                mode="vector-only",
                reason="BM25 index unavailable — all load methods failed"
            )
            self._is_ready = False
            return False

        logger.info(
            "BM25 index ready",
            extra=safe_extra(
                load_method=method,
                documents=len(self._chunks),
            )
        )
        return True

    def _load_from_pickle(self) -> bool:
        """Load BM25 index from pickle file."""
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"BM25 pickle not found: {self.index_path}"
            )

        with open(self.index_path, "rb") as f:
            data = pickle.load(f)

        self._bm25 = data["bm25"]
        self._chunks = data["chunks"]
        self._tokenized_corpus = data["tokenized_corpus"]
        self._is_ready = True

        logger.info(
            "BM25 loaded from pickle",
            extra=safe_extra(
                path=str(self.index_path),
                documents=len(self._chunks),
            )
        )
        return True

    def _rebuild_from_chunks_store(self) -> bool:
        """Rebuild BM25 from persisted chunks JSON."""
        from rank_bm25 import BM25Okapi

        if not self.chunks_store_path.exists():
            raise FileNotFoundError(
                f"Chunks store not found: {self.chunks_store_path}"
            )

        with open(self.chunks_store_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                raise ValueError("chunks_store.json is empty")
            stored = json.loads(content)

        chunks = stored.get("chunks", [])
        if not chunks:
            raise ValueError("No chunks in chunks_store.json")

        logger.warning(
            "Rebuilding BM25 from chunks_store.json",
            extra=safe_extra(chunk_count=len(chunks))
        )

        self._chunks = chunks
        self._tokenized_corpus = [
            tokenize(c.get("text", "")) for c in chunks
        ]
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        self._is_ready = True

        # Save pickle so next load is fast
        self._save_index()

        return True

    def _save_index(self) -> None:
        """Persist BM25 index to pickle."""
        try:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "bm25": self._bm25,
                "chunks": self._chunks,
                "tokenized_corpus": self._tokenized_corpus,
            }
            with open(self.index_path, "wb") as f:
                pickle.dump(data, f)

            logger.info(
                "BM25 index saved",
                extra=safe_extra(
                    path=str(self.index_path),
                    documents=len(self._chunks),
                )
            )
        except Exception as e:
            logger.error(
                "Failed to save BM25 index",
                extra=safe_extra(error=str(e))
            )

    def _save_chunks_store(self) -> None:
        """Save chunks as JSON for rebuild fallback."""
        try:
            self.chunks_store_path.parent.mkdir(parents=True, exist_ok=True)

            # Save serializable chunk data only
            serializable_chunks = []
            for chunk in self._chunks:
                safe_chunk = {
                    k: v for k, v in chunk.items()
                    if isinstance(v, (str, int, float, bool, type(None)))
                }
                serializable_chunks.append(safe_chunk)

            with open(self.chunks_store_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"chunks": serializable_chunks,
                     "count": len(serializable_chunks)},
                    f,
                    indent=2
                )

            logger.info(
                "Chunks store saved",
                extra=safe_extra(
                    path=str(self.chunks_store_path),
                    count=len(serializable_chunks),
                )
            )
        except Exception as e:
            logger.error(
                "Failed to save chunks store",
                extra=safe_extra(error=str(e))
            )

    def add_chunks(self, new_chunks: list[dict], save: bool = True) -> None:
        """
        Add new chunks to existing index.
        Rebuilds index with combined chunks.

        Args:
            new_chunks: New chunks to add
            save: Whether to persist updated index
        """
        combined = self._chunks + new_chunks
        logger.info(
            "Adding chunks to BM25 — rebuilding",
            extra=safe_extra(
                existing=len(self._chunks),
                new=len(new_chunks),
                total=len(combined),
            )
        )
        self.build_index(combined, save=save)

    def remove_by_file_hash(self, file_hash: str, save: bool = True) -> None:
        """
        Remove all chunks from a specific file.
        Used for re-ingestion.

        Args:
            file_hash: SHA256 hash of file to remove
            save: Whether to persist updated index
        """
        original = len(self._chunks)
        remaining = [
            c for c in self._chunks
            if c.get("file_hash") != file_hash
        ]
        removed = original - len(remaining)

        if removed > 0:
            logger.info(
                "Removing chunks from BM25 by file_hash",
                extra=safe_extra(
                    file_hash=file_hash[:12],
                    removed=removed,
                    remaining=len(remaining),
                )
            )
            if remaining:
                self.build_index(remaining, save=save)
            else:
                self._chunks = []
                self._tokenized_corpus = []
                self._bm25 = None
                self._is_ready = False

    def search(
        self,
        query: str,
        top_k: int = config.BM25_TOP_K,
        filters: Optional[dict] = None,
    ) -> list[dict]:
        """
        BM25 keyword search.

        Args:
            query: Search query string
            top_k: Number of results to return
            filters: Optional metadata filters

        Returns:
            List of result dicts with chunk + score,
            sorted by BM25 score descending
        """
        if not self.is_ready:
            logger.warning("BM25 search called but index not ready")
            return []

        if not query or not query.strip():
            return []

        with log_latency(logger, "bm25_search"):
            query_tokens = tokenize(query)

            if not query_tokens:
                logger.warning(
                    "Query tokenized to empty",
                    extra=safe_extra(query=query[:50])
                )
                return []

            scores = self._bm25.get_scores(query_tokens)

            # Get top-k indices
            top_indices = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True
            )[:top_k * 2]  # get extra for filtering

            results = []
            for idx in top_indices:
                if idx >= len(self._chunks):
                    continue

                score = float(scores[idx])
                if score <= 0:
                    continue

                chunk = self._chunks[idx]

                # Apply filters
                if filters:
                    skip = False
                    for key, value in filters.items():
                        if str(chunk.get(key, "")) != str(value):
                            skip = True
                            break
                    if skip:
                        continue

                results.append({
                    "chunk_id":    chunk.get("chunk_id", ""),
                    "text":        chunk.get("text", ""),
                    "score":       score,
                    "metadata":    chunk,
                    "source_store": "bm25",
                })

                if len(results) >= top_k:
                    break

            logger.info(
                "BM25 search complete",
                extra=safe_extra(
                    query_preview=query[:50],
                    tokens=len(query_tokens),
                    results=len(results),
                )
            )

            return results

    def get_stats(self) -> dict:
        """Return BM25 index statistics."""
        return {
            "is_ready": self._is_ready,
            "document_count": len(self._chunks),
            "index_path": str(self.index_path),
            "chunks_store_path": str(self.chunks_store_path),
            "avg_tokens": int(
                sum(len(t) for t in self._tokenized_corpus)
                / max(len(self._tokenized_corpus), 1)
            ) if self._tokenized_corpus else 0,
        }
    
