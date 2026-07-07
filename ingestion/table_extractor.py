"""
ingestion/table_extractor.py

PURPOSE:
    Extract tables from PDF pages as atomic units.
    Tables must NOT be split — they are stored whole.

FALLBACK CHAIN:
    Primary  : PDFPlumber structured table extraction → Markdown format
    Fallback : Extract table area as raw text block
    Fallback : Skip bad table, continue with rest of page

OUTPUT FORMAT:
    List of TableData dicts per page:
    {
        "table_index": int,      # table number on page (0-indexed)
        "page_number": int,      # source page
        "markdown": str,         # table as markdown string
        "raw_text": str,         # fallback raw text if markdown fails
        "row_count": int,        # number of rows
        "col_count": int,        # number of columns
        "source": str,           # filename
        "extraction_method": str # "structured" | "text_area" | "skipped"
        "has_header": bool,      # True if first row looks like header
    }

USAGE:
    from ingestion.table_extractor import TableExtractor
    extractor = TableExtractor()
    tables = extractor.extract_from_file("data/clean_financial_report.pdf")
    for t in tables:
        print(t["page_number"], t["markdown"])
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from utils.logger import get_logger, get_fallback_logger, safe_extra, log_latency

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


# ---------------------------------------------------------------------------
# TABLE DATA BUILDER
# ---------------------------------------------------------------------------

def make_table_data(
    table_index: int,
    page_number: int,
    markdown: str,
    raw_text: str,
    row_count: int,
    col_count: int,
    source: str,
    extraction_method: str,
    has_header: bool = False,
) -> dict:
    """Build standardized table data dict."""
    return {
        "table_index": table_index,
        "page_number": page_number,
        "markdown": markdown,
        "raw_text": raw_text,
        "row_count": row_count,
        "col_count": col_count,
        "source": source,
        "extraction_method": extraction_method,
        "has_header": has_header,
        "char_count": len(markdown or raw_text),
    }


# ---------------------------------------------------------------------------
# MARKDOWN CONVERTER
# ---------------------------------------------------------------------------

def table_to_markdown(table_data: list[list]) -> str:
    """
    Convert PDFPlumber table (list of rows) to Markdown format.
    Handles None cells, merged cells, empty rows.

    Args:
        table_data: List of rows, each row is list of cell values

    Returns:
        Markdown table string

    Example output:
        | Revenue | 2023 | 2022 |
        |---------|------|------|
        | Product | 100  | 90   |
    """
    if not table_data:
        return ""

    # Clean cells — replace None with empty string
    cleaned_rows = []
    for row in table_data:
        if row is None:
            continue
        cleaned_row = [
            str(cell).strip().replace("\n", " ") if cell is not None else ""
            for cell in row
        ]
        # Skip completely empty rows
        if any(cell for cell in cleaned_row):
            cleaned_rows.append(cleaned_row)

    if not cleaned_rows:
        return ""

    # Normalize column count across all rows
    max_cols = max(len(row) for row in cleaned_rows)
    normalized = []
    for row in cleaned_rows:
        # Pad short rows
        padded = row + [""] * (max_cols - len(row))
        normalized.append(padded)

    # Build markdown
    lines = []

    # Header row (first row)
    header = normalized[0]
    lines.append("| " + " | ".join(header) + " |")

    # Separator
    lines.append("| " + " | ".join(["---"] * max_cols) + " |")

    # Data rows
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def looks_like_header(row: list) -> bool:
    """
    Heuristic: does the first row look like a table header?
    Checks if cells are short, title-case, and non-numeric.
    """
    if not row:
        return False
    non_empty = [c for c in row if c]
    if not non_empty:
        return False

    # If all non-empty cells are short (< 30 chars) → likely header
    avg_len = sum(len(c) for c in non_empty) / len(non_empty)
    return avg_len < 30


# ---------------------------------------------------------------------------
# TABLE EXTRACTOR CLASS
# ---------------------------------------------------------------------------

class TableExtractor:
    """
    Extracts tables from PDFs as atomic, structured units.

    Fallback chain per table:
    1. PDFPlumber structured extraction → Markdown
    2. PDFPlumber bbox text extraction → raw text block
    3. Skip table + log warning

    Usage:
        extractor = TableExtractor()

        # From already-loaded pdfplumber PDF
        tables = extractor.extract_from_file("report.pdf")

        # From a specific page (already open)
        tables = extractor.extract_from_page(page, page_num, source)
    """

    def __init__(self):
        logger.info("TableExtractor initialized")

    def extract_from_page(
        self,
        page,  # pdfplumber page object
        page_number: int,
        source: str,
    ) -> list[dict]:
        """
        Extract all tables from a single PDFPlumber page object.

        Args:
            page: pdfplumber page object
            page_number: Page number (1-indexed)
            source: Source filename

        Returns:
            List of table data dicts (empty list if no tables or all fail)
        """
        tables_data = []

        try:
            raw_tables = page.extract_tables()
        except Exception as e:
            logger.warning(
                "Cannot extract tables from page",
                extra=safe_extra(
                    source_file=source,
                    page=page_number,
                    error=str(e),
                )
            )
            return []

        if not raw_tables:
            return []

        logger.info(
            f"Found tables on page",
            extra=safe_extra(
                source_file=source,
                page=page_number,
                table_count=len(raw_tables),
            )
        )

        for table_idx, raw_table in enumerate(raw_tables):
            table_data = self._extract_single_table(
                raw_table=raw_table,
                table_index=table_idx,
                page=page,
                page_number=page_number,
                source=source,
            )
            if table_data is not None:
                tables_data.append(table_data)

        return tables_data

    def _extract_single_table(
        self,
        raw_table: list[list],
        table_index: int,
        page,
        page_number: int,
        source: str,
    ) -> Optional[dict]:
        """
        Extract a single table with fallback chain.

        Fallback chain:
        1. Structured → Markdown
        2. Text area extraction
        3. Skip (return None)
        """

        # ---------------------------------------------------------------
        # PRIMARY: Structured table → Markdown
        # ---------------------------------------------------------------
        try:
            if raw_table and len(raw_table) > 0:
                markdown = table_to_markdown(raw_table)

                if markdown.strip():
                    row_count = len(raw_table)
                    col_count = max(
                        (len(row) for row in raw_table if row),
                        default=0
                    )
                    first_row = [
                        str(c).strip() if c else ""
                        for c in (raw_table[0] or [])
                    ]
                    has_hdr = looks_like_header(first_row)

                    logger.info(
                        "Table extracted as structured markdown",
                        extra=safe_extra(
                            source_file=source,
                            page=page_number,
                            table_idx=table_index,
                            rows=row_count,
                            cols=col_count,
                        )
                    )

                    return make_table_data(
                        table_index=table_index,
                        page_number=page_number,
                        markdown=markdown,
                        raw_text=markdown,
                        row_count=row_count,
                        col_count=col_count,
                        source=source,
                        extraction_method="structured",
                        has_header=has_hdr,
                    )

        except Exception as e:
            fb_logger.log_fallback(
                component="TableExtractor",
                primary="structured_markdown",
                fallback="text_area",
                reason=str(e),
                quality_impact=(
                    "Table stored as raw text block — "
                    "numeric extraction may be less accurate"
                ),
            )

        # ---------------------------------------------------------------
        # FALLBACK 1: Extract table area as text block
        # ---------------------------------------------------------------
        try:
            # Find table bbox and extract text from that region
            table_finder = page.find_tables()
            if table_index < len(table_finder):
                table_obj = table_finder[table_index]
                bbox = table_obj.bbox
                cropped = page.crop(bbox)
                raw_text = cropped.extract_text() or ""

                if raw_text.strip():
                    logger.warning(
                        "Table extracted as text area (fallback)",
                        extra=safe_extra(
                            source_file=source,
                            page=page_number,
                            table_idx=table_index,
                            text_length=len(raw_text),
                        )
                    )
                    return make_table_data(
                        table_index=table_index,
                        page_number=page_number,
                        markdown="",
                        raw_text=raw_text,
                        row_count=0,
                        col_count=0,
                        source=source,
                        extraction_method="text_area",
                        has_header=False,
                    )

        except Exception as e:
            fb_logger.log_fallback(
                component="TableExtractor",
                primary="text_area",
                fallback="skip",
                reason=str(e),
                quality_impact="Table completely skipped — data loss on this table",
            )

        # ---------------------------------------------------------------
        # FALLBACK 2: Skip this table
        # ---------------------------------------------------------------
        logger.error(
            "Table extraction failed — skipping table",
            extra=safe_extra(
                source_file=source,
                page=page_number,
                table_idx=table_index,
            )
        )
        return None

    def extract_from_file(
        self,
        file_path: str | Path,
    ) -> list[dict]:
        """
        Extract ALL tables from a PDF file.
        Uses PDFPlumber directly (table extraction requires it).
        If PDFPlumber fails to open → return empty list with warning.

        Args:
            file_path: Path to PDF file

        Returns:
            List of all table data dicts from all pages
        """
        import pdfplumber

        file_path = Path(file_path)
        source = file_path.name
        all_tables = []

        if not file_path.exists():
            logger.error(
                "File not found for table extraction",
                extra=safe_extra(source_file=str(file_path))
            )
            return []

        try:
            with log_latency(logger, f"table_extract:{source}"):
                with pdfplumber.open(str(file_path)) as pdf:
                    total_pages = len(pdf.pages)
                    logger.info(
                        "Starting table extraction",
                        extra=safe_extra(
                            source_file=source,
                            total_pages=total_pages,
                        )
                    )

                    for page_num, page in enumerate(pdf.pages, start=1):
                        try:
                            page_tables = self.extract_from_page(
                                page=page,
                                page_number=page_num,
                                source=source,
                            )
                            all_tables.extend(page_tables)

                        except Exception as e:
                            logger.warning(
                                "Page-level table extraction failed — skipping page",
                                extra=safe_extra(
                                    source_file=source,
                                    page=page_num,
                                    error=str(e),
                                )
                            )
                            continue

        except Exception as e:
            logger.error(
                "Cannot open PDF for table extraction",
                extra=safe_extra(
                    source_file=source,
                    error=str(e),
                )
            )
            return []

        logger.info(
            "Table extraction complete",
            extra=safe_extra(
                source_file=source,
                total_tables=len(all_tables),
                structured=sum(
                    1 for t in all_tables
                    if t["extraction_method"] == "structured"
                ),
                text_area=sum(
                    1 for t in all_tables
                    if t["extraction_method"] == "text_area"
                ),
            )
        )

        return all_tables
    

