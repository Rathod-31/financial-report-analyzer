"""
config.py

PURPOSE:
    Central configuration file for Financial Chatbot.
    Loads all settings from .env
    Single source of truth for paths, model names, thresholds.
    Every module imports from here — never hardcodes values.

USAGE:
    from config import config
    print(config.GROQ_MODEL_PRIMARY)
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# LOAD .env
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# BASE PATHS
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()


class Config:
    """
    Central config class.
    All values loaded from .env with safe defaults.
    """

    # -----------------------------------------------------------------------
    # PROJECT PATHS
    # -----------------------------------------------------------------------
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_PDF_DIR: Path = BASE_DIR / "data" / "raw_pdfs"
    STORAGE_DIR: Path = BASE_DIR / "storage"
    LOG_DIR: Path = BASE_DIR / "logs"
    TESTS_DIR: Path = BASE_DIR / "tests"

    # Test PDFs
    CLEAN_PDF_PATH: Path = BASE_DIR / "data" / "clean_financial_report.pdf"
    NOISY_PDF_PATH: Path = BASE_DIR / "data" / "noisy_financial_report.pdf"

    # -----------------------------------------------------------------------
    # LOGGING
    # -----------------------------------------------------------------------
    LOG_FILE: Path = BASE_DIR / "logs" / "financial_analyzer.log"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # -----------------------------------------------------------------------
    # GROQ — Answer Generation (PRIMARY)
    # -----------------------------------------------------------------------
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL_PRIMARY: str = os.getenv(
        "GROQ_MODEL_PRIMARY", "llama-3.3-70b-versatile"
    )
    GROQ_MODEL_FALLBACK1: str = os.getenv(
        "GROQ_MODEL_FALLBACK1", "llama-3.1-8b-instant"
    )
    GROQ_MODEL_FALLBACK2: str = os.getenv(
        "GROQ_MODEL_FALLBACK2", "gemma2-9b-it"
    )

    @property
    def GROQ_MODELS_IN_ORDER(self) -> list:
        """Returns Groq models in fallback priority order."""
        return [
            self.GROQ_MODEL_PRIMARY,
            self.GROQ_MODEL_FALLBACK1,
            self.GROQ_MODEL_FALLBACK2,
        ]

    # -----------------------------------------------------------------------
    # OLLAMA — Local Fallback LLMs
    # Updated based on actual installed models
    # -----------------------------------------------------------------------
    OLLAMA_BASE_URL: str = os.getenv(
        "OLLAMA_BASE_URL", "http://localhost:11434"
    )
    OLLAMA_MODEL_PRIMARY: str = os.getenv(
        "OLLAMA_MODEL_PRIMARY", "llama3.2:3b"
    )
    OLLAMA_MODEL_FALLBACK1: str = os.getenv(
        "OLLAMA_MODEL_FALLBACK1", "llama3.1:8b"
    )
    OLLAMA_MODEL_FALLBACK2: str = os.getenv(
        "OLLAMA_MODEL_FALLBACK2", "llama3.1:8b"
    )

    @property
    def OLLAMA_MODELS_IN_ORDER(self) -> list:
        """Returns Ollama models in fallback priority order."""
        return [
            self.OLLAMA_MODEL_PRIMARY,
            self.OLLAMA_MODEL_FALLBACK1,
            self.OLLAMA_MODEL_FALLBACK2,
        ]

    # -----------------------------------------------------------------------
    # EMBEDDING MODELS
    # CRITICAL: MODEL CHANGE = INDEX CHANGE
    # Never query BGE index with MiniLM vectors or vice versa
    # -----------------------------------------------------------------------
    EMBEDDING_MODEL_PRIMARY: str = os.getenv(
        "EMBEDDING_MODEL_PRIMARY", "BAAI/bge-small-en-v1.5"
    )
    EMBEDDING_MODEL_FALLBACK: str = os.getenv(
        "EMBEDDING_MODEL_FALLBACK", "all-MiniLM-L6-v2"
    )
    EMBEDDING_MODEL_EMERGENCY: str = os.getenv(
        "EMBEDDING_MODEL_EMERGENCY", "paraphrase-MiniLM-L6-v2"
    )

    # Embedding dimension map — must match model output exactly
    EMBEDDING_DIMENSIONS: dict = {
        "BAAI/bge-small-en-v1.5": 384,
        "all-MiniLM-L6-v2": 384,
        "paraphrase-MiniLM-L6-v2": 384,
        "nomic-embed-text": 768,
    }

    # -----------------------------------------------------------------------
    # QDRANT — Primary Vector Store (local file mode)
    # -----------------------------------------------------------------------
    QDRANT_MODE: str = os.getenv("QDRANT_MODE", "local")

    # BGE index paths and collection
    QDRANT_PATH_BGE: Path = BASE_DIR / "storage" / "qdrant_bge"
    QDRANT_COLLECTION_BGE: str = os.getenv(
        "QDRANT_COLLECTION_BGE", "financial_bge"
    )

    # MiniLM index paths and collection
    QDRANT_PATH_MINILM: Path = BASE_DIR / "storage" / "qdrant_minilm"
    QDRANT_COLLECTION_MINILM: str = os.getenv(
        "QDRANT_COLLECTION_MINILM", "financial_minilm"
    )

    # -----------------------------------------------------------------------
    # CHROMADB — Fallback Vector Store
    # -----------------------------------------------------------------------
    CHROMA_PATH_BGE: Path = BASE_DIR / "storage" / "chroma_bge"
    CHROMA_PATH_MINILM: Path = BASE_DIR / "storage" / "chroma_minilm"
    CHROMA_COLLECTION_BGE: str = os.getenv(
        "CHROMA_COLLECTION_BGE", "financial_bge"
    )
    CHROMA_COLLECTION_MINILM: str = os.getenv(
        "CHROMA_COLLECTION_MINILM", "financial_minilm"
    )

    # -----------------------------------------------------------------------
    # FAISS — Second Fallback Vector Store
    # -----------------------------------------------------------------------
    FAISS_PATH_BGE: Path = BASE_DIR / "storage" / "faiss_bge"
    FAISS_PATH_MINILM: Path = BASE_DIR / "storage" / "faiss_minilm"

    # -----------------------------------------------------------------------
    # MODEL → INDEX MAPPING
    # This is the single source of truth for which index to use
    # per embedding model. Never cross-query.
    # -----------------------------------------------------------------------
    @property
    def MODEL_INDEX_MAP(self) -> dict:
        """
        Maps embedding model name to its vector store paths/collections.
        RULE: Query must go to matching index ONLY.
        """
        return {
            self.EMBEDDING_MODEL_PRIMARY: {
                "qdrant_path": str(self.QDRANT_PATH_BGE),
                "qdrant_collection": self.QDRANT_COLLECTION_BGE,
                "chroma_path": str(self.CHROMA_PATH_BGE),
                "chroma_collection": self.CHROMA_COLLECTION_BGE,
                "faiss_path": str(self.FAISS_PATH_BGE),
            },
            self.EMBEDDING_MODEL_FALLBACK: {
                "qdrant_path": str(self.QDRANT_PATH_MINILM),
                "qdrant_collection": self.QDRANT_COLLECTION_MINILM,
                "chroma_path": str(self.CHROMA_PATH_MINILM),
                "chroma_collection": self.CHROMA_COLLECTION_MINILM,
                "faiss_path": str(self.FAISS_PATH_MINILM),
            },
        }

    # -----------------------------------------------------------------------
    # BM25
    # -----------------------------------------------------------------------
    BM25_INDEX_PATH: Path = BASE_DIR / "storage" / "bm25_index.pkl"
    CHUNKS_STORE_PATH: Path = BASE_DIR / "storage" / "chunks_store.json"

    # -----------------------------------------------------------------------
    # RETRIEVAL SETTINGS
    # -----------------------------------------------------------------------
    RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "20"))
    RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "5"))
    SIMILARITY_THRESHOLD: float = float(
        os.getenv("SIMILARITY_THRESHOLD", "0.3")
    )
    BM25_TOP_K: int = int(os.getenv("BM25_TOP_K", "20"))
    RRF_K: int = int(os.getenv("RRF_K", "60"))

    # -----------------------------------------------------------------------
    # CHUNKING SETTINGS
    # -----------------------------------------------------------------------
    PARENT_CHUNK_SIZE: int = int(os.getenv("PARENT_CHUNK_SIZE", "1500"))
    PARENT_CHUNK_OVERLAP: int = int(os.getenv("PARENT_CHUNK_OVERLAP", "200"))
    CHILD_CHUNK_SIZE: int = int(os.getenv("CHILD_CHUNK_SIZE", "400"))
    CHILD_CHUNK_OVERLAP: int = int(os.getenv("CHILD_CHUNK_OVERLAP", "50"))

    # -----------------------------------------------------------------------
    # RERANKER
    # -----------------------------------------------------------------------
    RERANKER_PRIMARY: str = os.getenv(
        "RERANKER_PRIMARY", "BAAI/bge-reranker-base"
    )
    RERANKER_FALLBACK: str = os.getenv(
        "RERANKER_FALLBACK", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    # -----------------------------------------------------------------------
    # STREAMLIT
    # -----------------------------------------------------------------------
    APP_TITLE: str = os.getenv("APP_TITLE", "Financial Report Analyzer")
    STREAMLIT_MAX_UPLOAD_MB: int = int(
        os.getenv("STREAMLIT_MAX_UPLOAD_MB", "200")
    )

    # -----------------------------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------------------------
    def validate(self) -> dict:
        """
        Validate critical config values at startup.
        Returns dict with status and any warnings.
        """
        warnings = []
        errors = []

        if not self.GROQ_API_KEY:
            errors.append("GROQ_API_KEY not set in .env")

        if not self.OLLAMA_BASE_URL:
            warnings.append("OLLAMA_BASE_URL not set — local fallback unavailable")

        # Ensure storage directories exist
        dirs_to_create = [
            self.DATA_DIR,
            self.RAW_PDF_DIR,
            self.STORAGE_DIR,
            self.LOG_DIR,
            self.QDRANT_PATH_BGE,
            self.QDRANT_PATH_MINILM,
            self.CHROMA_PATH_BGE,
            self.CHROMA_PATH_MINILM,
            self.FAISS_PATH_BGE,
            self.FAISS_PATH_MINILM,
        ]

        for d in dirs_to_create:
            d.mkdir(parents=True, exist_ok=True)

        return {
            "status": "ERROR" if errors else "OK",
            "errors": errors,
            "warnings": warnings,
        }

    def __repr__(self) -> str:
        return (
            f"Config("
            f"BASE_DIR={self.BASE_DIR}, "
            f"GROQ_PRIMARY={self.GROQ_MODEL_PRIMARY}, "
            f"EMBED_PRIMARY={self.EMBEDDING_MODEL_PRIMARY}, "
            f"QDRANT_MODE={self.QDRANT_MODE})"
        )


# ---------------------------------------------------------------------------
# SINGLETON INSTANCE — import this everywhere
# ---------------------------------------------------------------------------
config = Config()

