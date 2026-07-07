"""
ingestion/pipeline.py

PURPOSE:
    Single entry point for full document ingestion.
    Called by Streamlit app when user uploads PDFs.
    Handles: load → extract → clean → chunk → embed → index

DESIGN:
    - Hash check first → skip unchanged files
    - Per-file error isolation → one bad file doesn't stop others
    - Returns ingestion result for UI display
    - Supports multiple PDFs in one call

USAGE:
    from ingestion.pipeline import IngestionPipeline
    pipeline = IngestionPipeline()
    result = pipeline.ingest_files(
        file_paths=["data/raw_pdfs/report.pdf"],
        metadata={"company": "ACME", "year": "2023"}
    )
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from utils.logger import get_logger, get_fallback_logger, safe_extra, log_latency
from utils.hash_utils import HashRegistry, compute_file_hash
from ingestion.loader import PDFLoader
from ingestion.table_extractor import TableExtractor
from ingestion.cleaner import TextCleaner
from ingestion.chunker import DocumentChunker
from indexing.embedder import EmbeddingManager
from indexing.vector_store import VectorStoreManager
from indexing.bm25_handler import BM25Handler
from config import config

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


class IngestionPipeline:
    """
    Full document ingestion pipeline.

    Usage:
        pipeline = IngestionPipeline()
        pipeline.initialize()
        result = pipeline.ingest_files(["report.pdf"])
        retrieval_components = pipeline.get_retrieval_components()
    """

    def __init__(self):
        self._loader     = PDFLoader()
        self._extractor  = TableExtractor()
        self._cleaner    = TextCleaner()
        self._chunker    = DocumentChunker()
        self._registry   = HashRegistry()
        self._em         = EmbeddingManager()
        self._vsm: Optional[VectorStoreManager] = None
        self._bm25: Optional[BM25Handler]       = None
        self._parent_lookup: dict               = {}
        self._all_parents: list[dict]           = []
        self._initialized                       = False
        logger.info("IngestionPipeline created")

    def initialize(self) -> dict:
        """
        Initialize embedding model and vector store.
        Must be called before ingest_files().

        Returns:
            Dict with initialization status
        """
        try:
            self._em.get_embedder()
            idx_config = self._em.get_index_config()

            self._vsm = VectorStoreManager(embedding_manager=self._em)
            self._vsm.initialize(idx_config)

            self._bm25 = BM25Handler()
            # Try loading existing index
            self._bm25.load_index()

            self._initialized = True

            logger.info(
                "IngestionPipeline initialized",
                extra=safe_extra(
                    embedding_model=self._em.model_name,
                    vector_provider=self._vsm.provider_name,
                    bm25_ready=self._bm25.is_ready,
                    existing_vectors=self._vsm.count(),
                )
            )

            return {
                "status": "ready",
                "embedding_model": self._em.model_name,
                "vector_provider": self._vsm.provider_name,
                "bm25_ready": self._bm25.is_ready,
                "existing_vector_count": self._vsm.count(),
            }

        except Exception as e:
            logger.error(
                "Pipeline initialization failed",
                extra=safe_extra(error=str(e))
            )
            return {"status": "error", "error": str(e)}

    def ingest_files(
        self,
        file_paths: list[str | Path],
        metadata_override: Optional[dict] = None,
    ) -> dict:
        """
        Ingest multiple PDF files.

        Args:
            file_paths: List of PDF file paths
            metadata_override: Optional metadata to apply to all files
                               (company, year override)

        Returns:
            Dict with ingestion results per file
        """
        if not self._initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")

        results = {}
        total_new_chunks  = []
        total_new_parents = []

        for fp in file_paths:
            fp = Path(fp)
            file_result = self._ingest_single_file(fp, metadata_override)
            results[fp.name] = file_result

            if file_result["status"] == "indexed":
                total_new_chunks.extend(file_result.get("index_chunks", []))
                total_new_parents.extend(file_result.get("parents", []))

        # Update BM25 with all new chunks
        if total_new_chunks:
            try:
                if self._bm25.is_ready:
                    self._bm25.add_chunks(total_new_chunks, save=True)
                else:
                    self._bm25.build_index(total_new_chunks, save=True)
            except Exception as e:
                logger.error(
                    "BM25 update failed",
                    extra=safe_extra(error=str(e))
                )

        # Update parent lookup
        for parent in total_new_parents:
            self._parent_lookup[parent["chunk_id"]] = parent
        self._all_parents.extend(total_new_parents)

        summary = {
            "files_processed": len(file_paths),
            "files_indexed": sum(
                1 for r in results.values()
                if r["status"] == "indexed"
            ),
            "files_skipped": sum(
                1 for r in results.values()
                if r["status"] == "skipped"
            ),
            "files_failed": sum(
                1 for r in results.values()
                if r["status"] == "failed"
            ),
            "total_new_chunks": len(total_new_chunks),
            "total_vectors": self._vsm.count(),
            "results": results,
        }

        logger.info(
            "Ingestion batch complete",
            extra=safe_extra(
                files=summary["files_processed"],
                indexed=summary["files_indexed"],
                new_chunks=summary["total_new_chunks"],
            )
        )

        return summary

    def _ingest_single_file(
        self,
        file_path: Path,
        metadata_override: Optional[dict],
    ) -> dict:
        """Ingest one PDF file with full pipeline."""
        start = time.time()
        filename = file_path.name

        # Hash check
        check = self._registry.check_file(file_path)

        if check["status"] == "unchanged":
            return {
                "status": "skipped",
                "reason": "File unchanged since last ingestion",
                "filename": filename,
            }

        if check["status"] == "changed":
            # Remove old chunks before re-indexing
            old_hash = check["previous_hash"]
            try:
                self._vsm.delete_by_file_hash(old_hash)
                self._bm25.remove_by_file_hash(old_hash)
                logger.info(
                    "Old chunks removed for re-ingestion",
                    extra=safe_extra(
                        source_file=filename,
                        old_hash=old_hash[:12],
                    )
                )
            except Exception as e:
                logger.warning(
                    "Could not remove old chunks",
                    extra=safe_extra(error=str(e))
                )

        file_hash = check["current_hash"]

        try:
            # Load
            pages = self._loader.load(file_path)
            if not pages:
                self._registry.mark_failed(file_path, "No pages extracted")
                return {
                    "status": "failed",
                    "reason": "No pages extracted",
                    "filename": filename,
                }

            # Extract tables
            tables = self._extractor.extract_from_file(file_path)

            # Clean
            cleaned_pages = self._cleaner.clean_pages(pages)

            # Auto-detect metadata
            sample_text = " ".join(
                p.get("cleaned_text", p.get("text", ""))
                for p in cleaned_pages[:2]
            )
            from ingestion.chunker import detect_company_year
            company, year = detect_company_year(sample_text, filename)

            metadata = {
                "company":   metadata_override.get("company", company)
                             if metadata_override else company,
                "year":      metadata_override.get("year", year)
                             if metadata_override else year,
                "source":    filename,
                "file_hash": file_hash,
            }

            # Chunk
            chunk_result = self._chunker.chunk_document(
                pages=cleaned_pages,
                tables=tables,
                metadata=metadata,
            )

            parents  = chunk_result["parents"]
            children = chunk_result["children"]
            tables_c = chunk_result["tables"]
            index_chunks = children + tables_c

            # Embed + index into vector store
            self._vsm.add_chunks(index_chunks)

            # Mark as indexed
            self._registry.mark_indexed(file_path, file_hash, len(index_chunks))

            latency_ms = round((time.time() - start) * 1000, 2)

            logger.info(
                "File ingestion complete",
                extra=safe_extra(
                    source_file=filename,
                    parents=len(parents),
                    children=len(children),
                    tables=len(tables_c),
                    latency_ms=latency_ms,
                )
            )

            return {
                "status":       "indexed",
                "filename":     filename,
                "company":      metadata["company"],
                "year":         metadata["year"],
                "pages":        len(pages),
                "tables":       len(tables),
                "parents":      parents,
                "index_chunks": index_chunks,
                "chunk_stats":  chunk_result["stats"],
                "latency_ms":   latency_ms,
            }

        except Exception as e:
            self._registry.mark_failed(file_path, str(e))
            logger.error(
                "File ingestion failed",
                extra=safe_extra(
                    source_file=filename,
                    error=str(e),
                )
            )
            return {
                "status": "failed",
                "reason": str(e),
                "filename": filename,
            }

    def get_retrieval_components(self) -> dict:
        from retrieval.reranker import Reranker
        reranker = Reranker()
        return {
            "vector_store":   self._vsm,
            "bm25":           self._bm25,
            "parent_lookup":  self._parent_lookup,
            "embedding_model": self._em.model_name,
            "reranker":       reranker,
        }

    def get_stats(self) -> dict:
        """Return current pipeline stats."""
        return {
            "initialized":     self._initialized,
            "vector_count":    self._vsm.count() if self._vsm else 0,
            "bm25_doc_count":  len(self._bm25._chunks) if self._bm25 else 0,
            "parent_count":    len(self._parent_lookup),
            "indexed_files":   self._registry.get_all_indexed_files(),
            "embedding_model": self._em.model_name,
        }
    
