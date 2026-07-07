"""
indexing/embedder.py

PURPOSE:
    Load embedding models and generate embeddings.
    Enforce MODEL → INDEX mapping — never cross-query.

CRITICAL RULE:
    MODEL CHANGE = INDEX CHANGE
    BGE embeddings → qdrant_bge_index ONLY
    MiniLM embeddings → qdrant_minilm_index ONLY
    Even if dimensions match (both 384), semantic spaces differ.

FALLBACK CHAIN:
    Primary  : BAAI/bge-small-en-v1.5
    Fallback : all-MiniLM-L6-v2
    Emergency: paraphrase-MiniLM-L6-v2
    Final    : None (caller must degrade to BM25-only)

USAGE:
    from indexing.embedder import EmbeddingManager
    em = EmbeddingManager()
    result = em.get_embedder()
    embedder = result.value
    model_name = result.provider
    
    vectors = em.embed_texts(["text1", "text2"])
    query_vec = em.embed_query("what is revenue?")
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from utils.logger import get_logger, get_fallback_logger, safe_extra, log_latency
from utils.fallback_manager import FallbackChain, ProviderResult
from config import config

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


# ---------------------------------------------------------------------------
# MODEL REGISTRY
# Maps model name → expected dimension
# ---------------------------------------------------------------------------

MODEL_DIMENSION_MAP = {
    "BAAI/bge-small-en-v1.5":    384,
    "all-MiniLM-L6-v2":          384,
    "paraphrase-MiniLM-L6-v2":   384,
    "nomic-embed-text":           768,
}


# ---------------------------------------------------------------------------
# MODEL LOADER FUNCTIONS
# ---------------------------------------------------------------------------

def _load_bge_model():
    """Load BAAI/bge-small-en-v1.5 embedding model."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config.EMBEDDING_MODEL_PRIMARY)
    # Validate dimension
    test_vec = model.encode(["test"], normalize_embeddings=True)
    dim = test_vec.shape[1]
    expected = MODEL_DIMENSION_MAP.get(config.EMBEDDING_MODEL_PRIMARY, dim)
    if dim != expected:
        raise ValueError(
            f"BGE dimension mismatch: got {dim}, expected {expected}"
        )
    logger.info(
        "BGE model loaded",
        extra=safe_extra(
            model=config.EMBEDDING_MODEL_PRIMARY,
            dimension=dim,
        )
    )
    return model


def _load_minilm_model():
    """Load all-MiniLM-L6-v2 fallback embedding model."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config.EMBEDDING_MODEL_FALLBACK)
    test_vec = model.encode(["test"], normalize_embeddings=True)
    dim = test_vec.shape[1]
    logger.info(
        "MiniLM model loaded",
        extra=safe_extra(
            model=config.EMBEDDING_MODEL_FALLBACK,
            dimension=dim,
        )
    )
    return model


def _load_paraphrase_model():
    """Load paraphrase-MiniLM-L6-v2 emergency fallback."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config.EMBEDDING_MODEL_EMERGENCY)
    test_vec = model.encode(["test"], normalize_embeddings=True)
    dim = test_vec.shape[1]
    logger.info(
        "Paraphrase model loaded",
        extra=safe_extra(
            model=config.EMBEDDING_MODEL_EMERGENCY,
            dimension=dim,
        )
    )
    return model


# ---------------------------------------------------------------------------
# EMBEDDING MANAGER
# ---------------------------------------------------------------------------

class EmbeddingManager:
    """
    Manages embedding model loading with fallback chain.

    CRITICAL:
        Tracks which model is active.
        Caller must query the correct index for the active model.
        Use get_index_config() to know which index to use.

    Usage:
        em = EmbeddingManager()

        # Get active model
        result = em.get_embedder()
        print(result.provider)  # "BAAI/bge-small-en-v1.5"

        # Embed texts
        vectors = em.embed_texts(["revenue was $4.8B"])

        # Get matching index config
        idx_config = em.get_index_config()
        # Use idx_config["qdrant_collection"] for vector store
    """

    def __init__(self):
        self._model = None
        self._model_name: Optional[str] = None
        self._dimension: Optional[int] = None
        self._load_result: Optional[ProviderResult] = None
        logger.info("EmbeddingManager initialized")

    def get_embedder(self) -> ProviderResult:
        """
        Load embedding model using fallback chain.
        Caches loaded model — only loads once per session.

        Returns:
            ProviderResult with .value = loaded model
                                .provider = model name

        Raises:
            RuntimeError if all models fail to load
        """
        # Return cached if already loaded
        if self._model is not None and self._load_result is not None:
            return self._load_result

        chain = FallbackChain(
            name="EmbeddingModel",
            raise_on_exhausted=False
        )

        result = chain.execute(
            providers=[
                (config.EMBEDDING_MODEL_PRIMARY,   _load_bge_model),
                (config.EMBEDDING_MODEL_FALLBACK,  _load_minilm_model),
                (config.EMBEDDING_MODEL_EMERGENCY, _load_paraphrase_model),
            ],
            quality_impact_on_fallback=(
                "FALLBACK EMBEDDING MODEL ACTIVE — "
                "Must use matching fallback index. "
                "Do NOT query primary index with fallback embeddings."
            )
        )

        if result is None:
            fb_logger.log_degraded_mode(
                mode="BM25-only",
                reason="All embedding models failed to load"
            )
            raise RuntimeError(
                "All embedding models failed. System degraded to BM25-only mode."
            )

        self._model = result.value
        self._model_name = result.provider
        self._load_result = result

        # Compute actual dimension
        test_vec = self._model.encode(
            ["dimension check"],
            normalize_embeddings=True
        )
        self._dimension = int(test_vec.shape[1])

        logger.info(
            "Active embedding model set",
            extra=safe_extra(
                active_model=self._model_name,
                dimension=self._dimension,
                is_fallback=result.is_fallback,
            )
        )

        if result.is_fallback:
            logger.warning(
                "EMBEDDING FALLBACK ACTIVE — index selection adjusted",
                extra=safe_extra(
                    fallback_model=self._model_name,
                    note="Query only the index built with this model",
                )
            )

        return result

    @property
    def model_name(self) -> Optional[str]:
        """Active model name. None if not loaded yet."""
        return self._model_name

    @property
    def dimension(self) -> Optional[int]:
        """Active model embedding dimension."""
        return self._dimension

    @property
    def is_fallback(self) -> bool:
        """True if fallback model is active."""
        if self._load_result is None:
            return False
        return self._load_result.is_fallback

    def get_index_config(self) -> dict:
        """
        Get the correct vector store config for the active model.

        RULE: MODEL CHANGE = INDEX CHANGE
        Returns the index paths/collections matching the active model.
        NEVER use primary index config when fallback model is active.

        Returns:
            Dict with qdrant_path, qdrant_collection, chroma_path,
            chroma_collection, faiss_path

        Raises:
            RuntimeError if model not loaded yet
        """
        if self._model_name is None:
            raise RuntimeError(
                "Embedder not loaded. Call get_embedder() first."
            )

        index_map = config.MODEL_INDEX_MAP
        if self._model_name not in index_map:
            # Unknown model — use primary index as best guess + warn
            logger.warning(
                "Unknown model — using primary index config",
                extra=safe_extra(
                    active_model=self._model_name,
                    warning="Cross-model query risk if model != primary",
                )
            )
            return index_map[config.EMBEDDING_MODEL_PRIMARY]

        idx_config = index_map[self._model_name]
        logger.info(
            "Index config resolved",
            extra=safe_extra(
                active_model=self._model_name,
                collection=idx_config.get("qdrant_collection"),
            )
        )
        return idx_config

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        Auto-loads model if not loaded.

        Args:
            texts: List of text strings
            batch_size: Batch size for encoding
            normalize: L2-normalize vectors (recommended for cosine sim)

        Returns:
            numpy array of shape (len(texts), dimension)

        Raises:
            RuntimeError if no embedding model available
        """
        if self._model is None:
            self.get_embedder()

        if not texts:
            return np.array([])

        # Filter empty texts
        clean_texts = [t if t.strip() else "empty" for t in texts]

        with log_latency(logger, f"embed_texts:n={len(clean_texts)}"):
            try:
                vectors = self._model.encode(
                    clean_texts,
                    batch_size=batch_size,
                    normalize_embeddings=normalize,
                    show_progress_bar=False,
                )
                logger.info(
                    "Texts embedded",
                    extra=safe_extra(
                        count=len(clean_texts),
                        shape=str(vectors.shape),
                        model=self._model_name,
                    )
                )
                return vectors

            except Exception as e:
                logger.error(
                    "Embedding failed",
                    extra=safe_extra(
                        error=str(e),
                        model=self._model_name,
                        text_count=len(clean_texts),
                    )
                )
                raise

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """
        Generate embedding for a single query string.
        BGE models benefit from query prefix.

        Args:
            query: Query text
            normalize: L2-normalize (recommended)

        Returns:
            numpy array of shape (dimension,)
        """
        if self._model is None:
            self.get_embedder()

        # BGE query prefix improves retrieval quality
        if self._model_name and "bge" in self._model_name.lower():
            query_text = f"Represent this sentence for searching relevant passages: {query}"
        else:
            query_text = query

        with log_latency(logger, "embed_query"):
            try:
                vector = self._model.encode(
                    [query_text],
                    normalize_embeddings=normalize,
                    show_progress_bar=False,
                )[0]

                logger.info(
                    "Query embedded",
                    extra=safe_extra(
                        query_preview=query[:50],
                        dimension=len(vector),
                        model=self._model_name,
                    )
                )
                return vector

            except Exception as e:
                logger.error(
                    "Query embedding failed",
                    extra=safe_extra(
                        error=str(e),
                        query=query[:50],
                    )
                )
                raise

    def validate_dimension(self, expected_dim: int) -> bool:
        """
        Validate active model dimension matches expected.
        Use before inserting into vector store.

        Args:
            expected_dim: Expected embedding dimension

        Returns:
            True if dimensions match
        """
        if self._dimension is None:
            return False

        match = self._dimension == expected_dim
        if not match:
            logger.error(
                "DIMENSION MISMATCH — index/model incompatible",
                extra=safe_extra(
                    active_dim=self._dimension,
                    expected_dim=expected_dim,
                    active_model=self._model_name,
                )
            )
        return match

