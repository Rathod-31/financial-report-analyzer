"""
ingestion/loader.py

PURPOSE:
    Load PDF files and extract raw text with metadata.
    Page-level extraction with per-page error resilience.

FALLBACK CHAIN:
    Primary  : PDFPlumber (better layout, table-aware)
    Fallback : PyPDF     (simpler but more robust)
    Safety   : Per-page try/except — bad page = skip + log, not crash

OUTPUT FORMAT:
    List of PageData dicts:
    {
        "page_number": int,        # 1-indexed
        "text": str,               # raw extracted text
        "width": float,            # page width in points
        "height": float,           # page height in points
        "source": str,             # filename
        "file_hash": str,          # SHA256 of full file
        "extraction_method": str,  # "pdfplumber" or "pypdf"
        "has_tables": bool,        # True if PDFPlumber found tables
        "word_count": int,         # approximate word count
    }

USAGE:
    from ingestion.loader import PDFLoader
    loader = PDFLoader()
    pages = loader.load("data/clean_financial_report.pdf")
    for page in pages:
        print(page["page_number"], page["text"][:100])
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from utils.logger import get_logger, get_fallback_logger, safe_extra, log_latency
from utils.hash_utils import compute_file_hash
from utils.fallback_manager import try_with_fallback

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


# ---------------------------------------------------------------------------
# PAGE DATA TYPE
# ---------------------------------------------------------------------------

def make_page_data(
    page_number: int,
    text: str,
    source: str,
    file_hash: str,
    extraction_method: str,
    width: float = 0.0,
    height: float = 0.0,
    has_tables: bool = False,
) -> dict:
    """Build standardized page data dict."""
    return {
        "page_number": page_number,
        "text": text.strip(),
        "width": width,
        "height": height,
        "source": source,
        "file_hash": file_hash,
        "extraction_method": extraction_method,
        "has_tables": has_tables,
        "word_count": len(text.split()),
    }


# ---------------------------------------------------------------------------
# PDFPLUMBER LOADER
# ---------------------------------------------------------------------------

def _load_with_pdfplumber(
    file_path: Path,
    file_hash: str,
    source: str,
) -> list[dict]:
    """
    Extract text from PDF using PDFPlumber.
    Per-page extraction with individual page error handling.

    Args:
        file_path: Path to PDF
        file_hash: Pre-computed file hash
        source: Filename for metadata

    Returns:
        List of page data dicts

    Raises:
        Exception: If PDF cannot be opened at all (triggers PyPDF fallback)
    """
    import pdfplumber

    pages_data = []
    failed_pages = []

    with pdfplumber.open(str(file_path)) as pdf:
        total_pages = len(pdf.pages)
        logger.info(
            "PDFPlumber opened PDF",
            extra=safe_extra(
                source_file=source,
                total_pages=total_pages,
            )
        )

        for page_num, page in enumerate(pdf.pages, start=1):
            try:
                # Extract text
                text = page.extract_text() or ""

                # Check for tables on this page
                tables = page.find_tables()
                has_tables = len(tables) > 0

                page_data = make_page_data(
                    page_number=page_num,
                    text=text,
                    source=source,
                    file_hash=file_hash,
                    extraction_method="pdfplumber",
                    width=float(page.width or 0),
                    height=float(page.height or 0),
                    has_tables=has_tables,
                )
                pages_data.append(page_data)

                logger.info(
                    f"Page extracted",
                    extra=safe_extra(
                        source_file=source,
                        page=page_num,
                        words=page_data["word_count"],
                        has_tables=has_tables,
                    )
                )

            except Exception as e:
                # Page-level failure — skip page, continue
                failed_pages.append(page_num)
                logger.warning(
                    f"PDFPlumber failed on page — skipping",
                    extra=safe_extra(
                        source_file=source,
                        page=page_num,
                        error=str(e),
                    )
                )
                continue

    if failed_pages:
        logger.warning(
            "Some pages failed extraction",
            extra=safe_extra(
                source_file=source,
                failed_pages=failed_pages,
                failed_count=len(failed_pages),
                success_count=len(pages_data),
            )
        )

    logger.info(
        "PDFPlumber extraction complete",
        extra=safe_extra(
            source_file=source,
            pages_extracted=len(pages_data),
            pages_failed=len(failed_pages),
        )
    )
    return pages_data


# ---------------------------------------------------------------------------
# PYPDF FALLBACK LOADER
# ---------------------------------------------------------------------------

def _load_with_pypdf(
    file_path: Path,
    file_hash: str,
    source: str,
) -> list[dict]:
    """
    Extract text from PDF using PyPDF.
    Used as fallback when PDFPlumber fails.

    Args:
        file_path: Path to PDF
        file_hash: Pre-computed file hash
        source: Filename for metadata

    Returns:
        List of page data dicts

    Raises:
        Exception: If PDF cannot be opened at all
    """
    from pypdf import PdfReader

    pages_data = []
    failed_pages = []

    reader = PdfReader(str(file_path))
    total_pages = len(reader.pages)

    logger.info(
        "PyPDF opened PDF",
        extra=safe_extra(
            source_file=source,
            total_pages=total_pages,
        )
    )

    for page_num, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""

            page_data = make_page_data(
                page_number=page_num,
                text=text,
                source=source,
                file_hash=file_hash,
                extraction_method="pypdf",
                # PyPDF does not expose page dimensions easily
                width=0.0,
                height=0.0,
                has_tables=False,  # PyPDF cannot detect tables
            )
            pages_data.append(page_data)

            logger.info(
                "Page extracted via PyPDF",
                extra=safe_extra(
                    source_file=source,
                    page=page_num,
                    words=page_data["word_count"],
                )
            )

        except Exception as e:
            failed_pages.append(page_num)
            logger.warning(
                "PyPDF failed on page — skipping",
                extra=safe_extra(
                    source_file=source,
                    page=page_num,
                    error=str(e),
                )
            )
            continue

    if failed_pages:
        logger.warning(
            "PyPDF: some pages failed",
            extra=safe_extra(
                source_file=source,
                failed_pages=failed_pages,
            )
        )

    logger.info(
        "PyPDF extraction complete",
        extra=safe_extra(
            source_file=source,
            pages_extracted=len(pages_data),
            pages_failed=len(failed_pages),
        )
    )
    return pages_data


# ---------------------------------------------------------------------------
# MAIN LOADER CLASS
# ---------------------------------------------------------------------------

class PDFLoader:
    """
    Production PDF loader with fallback chain.

    Primary  : PDFPlumber
    Fallback : PyPDF
    Safety   : Per-page error isolation

    Usage:
        loader = PDFLoader()
        pages = loader.load("data/report.pdf")

        # Check what method was used
        if any(p["extraction_method"] == "pypdf" for p in pages):
            print("Warning: PDFPlumber failed, used PyPDF fallback")
    """

    def __init__(self):
        logger.info("PDFLoader initialized")

    def load(
        self,
        file_path: str | Path,
        force_method: Optional[str] = None,
    ) -> list[dict]:
        """
        Load a PDF file and extract text page by page.

        Args:
            file_path: Path to PDF file
            force_method: Optional — force "pdfplumber" or "pypdf"
                          (used for testing fallback behavior)

        Returns:
            List of page data dicts (empty list if complete failure)

        Fallback:
            PDFPlumber fails → PyPDF
            Both fail → empty list + error log (no crash)
        """
        file_path = Path(file_path)
        source = file_path.name

        # Validate file exists
        if not file_path.exists():
            logger.error(
                "PDF file not found",
                extra=safe_extra(source_file=str(file_path))
            )
            return []

        if file_path.suffix.lower() != ".pdf":
            logger.warning(
                "File is not a PDF",
                extra=safe_extra(
                    source_file=source,
                    suffix=file_path.suffix
                )
            )

        # Compute file hash
        try:
            file_hash = compute_file_hash(file_path)
        except Exception as e:
            logger.warning(
                f"Cannot compute file hash — using empty hash",
                extra=safe_extra(source_file=source, error=str(e))
            )
            file_hash = "unknown"

        logger.info(
            "Starting PDF load",
            extra=safe_extra(
                source_file=source,
                force_method=force_method or "auto",
                file_hash_prefix=file_hash[:12],
            )
        )

        # Build provider list based on force_method
        if force_method == "pdfplumber":
            providers = [
                ("PDFPlumber", lambda: _load_with_pdfplumber(
                    file_path, file_hash, source
                )),
            ]
        elif force_method == "pypdf":
            providers = [
                ("PyPDF", lambda: _load_with_pypdf(
                    file_path, file_hash, source
                )),
            ]
        else:
            # Default: PDFPlumber first, PyPDF fallback
            providers = [
                ("PDFPlumber", lambda: _load_with_pdfplumber(
                    file_path, file_hash, source
                )),
                ("PyPDF", lambda: _load_with_pypdf(
                    file_path, file_hash, source
                )),
            ]

        with log_latency(logger, f"pdf_load:{source}"):
            pages, provider_used = try_with_fallback(
                chain_name="PDFLoader",
                providers=providers,
                default=[],
                quality_impact=(
                    "PyPDF may miss layout info and tables — "
                    "table extraction will degrade to text-only"
                )
            )

        if not pages:
            logger.error(
                "PDF load completely failed — no pages extracted",
                extra=safe_extra(source_file=source)
            )
            return []

        # Warn if image-only PDF detected
        empty_pages = [
            p["page_number"] for p in pages
            if p["word_count"] == 0
        ]
        if len(empty_pages) == len(pages):
            logger.warning(
                "ALL pages have zero words — PDF may be image-based (scanned). "
                "OCR not supported in this version.",
                extra=safe_extra(
                    source_file=source,
                    empty_pages=len(empty_pages),
                )
            )
        elif empty_pages:
            logger.warning(
                "Some pages have zero words — may be image pages",
                extra=safe_extra(
                    source_file=source,
                    empty_page_numbers=empty_pages,
                )
            )

        logger.info(
            "PDF load complete",
            extra=safe_extra(
                source_file=source,
                provider=provider_used,
                total_pages=len(pages),
                total_words=sum(p["word_count"] for p in pages),
            )
        )

        return pages

    def load_multiple(
        self,
        file_paths: list[str | Path],
    ) -> dict[str, list[dict]]:
        """
        Load multiple PDFs.
        Returns dict mapping filename → pages list.
        One PDF failure does not affect others.

        Args:
            file_paths: List of paths to PDF files

        Returns:
            Dict: {filename: [page_data, ...]}
        """
        results = {}
        total = len(file_paths)

        logger.info(
            f"Loading {total} PDF files",
            extra=safe_extra(total_files=total)
        )

        for idx, fp in enumerate(file_paths, start=1):
            fp = Path(fp)
            logger.info(
                f"Loading file {idx}/{total}",
                extra=safe_extra(
                    source_file=fp.name,
                    progress=f"{idx}/{total}",
                )
            )
            try:
                pages = self.load(fp)
                results[fp.name] = pages
            except Exception as e:
                logger.error(
                    f"Unexpected error loading file — skipping",
                    extra=safe_extra(
                        source_file=fp.name,
                        error=str(e),
                    )
                )
                results[fp.name] = []

        success_count = sum(1 for v in results.values() if v)
        logger.info(
            "Multi-file load complete",
            extra=safe_extra(
                total=total,
                successful=success_count,
                failed=total - success_count,
            )
        )
        return results
    
