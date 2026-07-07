"""
ingestion/cleaner.py

PURPOSE:
    Clean raw extracted PDF text before chunking.
    Remove noise that would pollute retrieval and generation.

WHAT WE CLEAN:
    1. Repeated headers/footers (same line appearing 3+ times across pages)
    2. Excessive whitespace and blank lines
    3. Boilerplate patterns (CONFIDENTIAL, page numbers, draft stamps)
    4. OCR-like noise (partially — preserve numbers and financial terms)
    5. Broken line joins (lines that are artificially split mid-sentence)

WHAT WE DO NOT CLEAN:
    - Financial numbers (never strip digits)
    - Table content (handled separately by table_extractor)
    - Meaningful punctuation

FALLBACK:
    If any cleaning step fails → skip that step, continue with previous state
    Never crash — return whatever we have

USAGE:
    from ingestion.cleaner import TextCleaner
    cleaner = TextCleaner()
    cleaned_pages = cleaner.clean_pages(pages)  # list of page dicts from loader
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Optional

from utils.logger import get_logger, get_fallback_logger, safe_extra

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


# ---------------------------------------------------------------------------
# BOILERPLATE PATTERNS
# These are regex patterns for common PDF noise
# ---------------------------------------------------------------------------

BOILERPLATE_PATTERNS = [
    # Page number patterns
    r"^page\s+\d+\s+of\s+\d+$",
    r"^\d+\s+of\s+\d+$",
    r"^-\s*\d+\s*-$",

    # Draft/confidential stamps
    r"confidential\s*\|.*\|.*draft",
    r"draft\s+v[\d.]+",
    r"not\s+for\s+distribution",
    r"unauthorized\s+reproduction\s+prohibited",

    # Common boilerplate phrases
    r"all\s+rights\s+reserved",
    r"forward[- ]looking\s+statements?",
    r"this\s+document\s+is\s+confidential",
    r"see\s+notes?\s+to\s+financial\s+statements?",

    # Header/footer separators
    r"^[-=]{20,}$",

    # CIK / ticker boilerplate
    r"cik[:\s]+\d+",
    r"ticker[:\s]+[a-z]+\s*\|",
]

COMPILED_BOILERPLATE = [
    re.compile(p, re.IGNORECASE | re.MULTILINE)
    for p in BOILERPLATE_PATTERNS
]


# ---------------------------------------------------------------------------
# HEADER/FOOTER DETECTOR
# ---------------------------------------------------------------------------

def detect_repeated_lines(
    pages: list[dict],
    min_occurrences: int = 3,
    max_line_length: int = 200,
) -> set[str]:
    """
    Detect lines that repeat across many pages — likely headers/footers.

    Strategy:
        Count each unique line across all pages.
        If a line appears in >= min_occurrences pages → it's boilerplate.

    Args:
        pages: List of page data dicts from loader
        min_occurrences: Minimum times a line must appear to be flagged
        max_line_length: Only check lines shorter than this

    Returns:
        Set of line strings that are likely headers/footers
    """
    line_counter: Counter = Counter()

    for page in pages:
        text = page.get("text", "")
        lines = text.split("\n")
        # Count unique lines per page (avoid counting duplicate lines
        # within same page)
        unique_lines_this_page = set()
        for line in lines:
            stripped = line.strip()
            if (
                stripped
                and len(stripped) <= max_line_length
                and stripped not in unique_lines_this_page
            ):
                line_counter[stripped] += 1
                unique_lines_this_page.add(stripped)

    repeated = {
        line for line, count in line_counter.items()
        if count >= min_occurrences
    }

    if repeated:
        logger.info(
            "Detected repeated header/footer lines",
            extra=safe_extra(
                repeated_count=len(repeated),
                examples=list(repeated)[:3],
            )
        )

    return repeated


# ---------------------------------------------------------------------------
# TEXT CLEANER CLASS
# ---------------------------------------------------------------------------

class TextCleaner:
    """
    Cleans raw PDF text for better retrieval quality.

    Cleaning pipeline (each step has fallback):
    1. Detect and remove repeated headers/footers
    2. Remove boilerplate patterns
    3. Fix broken line joins
    4. Normalize whitespace
    5. Remove empty lines

    Usage:
        cleaner = TextCleaner()
        cleaned_pages = cleaner.clean_pages(pages)

        # Or clean single text
        cleaned = cleaner.clean_text("raw text here", repeated_lines=set())
    """

    def __init__(
        self,
        min_header_occurrences: int = 3,
        fix_line_breaks: bool = True,
        remove_boilerplate: bool = True,
    ):
        self.min_header_occurrences = min_header_occurrences
        self.fix_line_breaks = fix_line_breaks
        self.remove_boilerplate = remove_boilerplate
        logger.info(
            "TextCleaner initialized",
            extra=safe_extra(
                min_header_occurrences=min_header_occurrences,
                fix_line_breaks=fix_line_breaks,
                remove_boilerplate=remove_boilerplate,
            )
        )

    def clean_pages(self, pages: list[dict]) -> list[dict]:
        """
        Clean a list of page dicts from PDFLoader.
        Returns new list with cleaned text — originals unchanged.

        Args:
            pages: List of page data dicts

        Returns:
            List of page dicts with cleaned text added as 'cleaned_text'
            Original 'text' field preserved for debugging
        """
        if not pages:
            logger.warning("clean_pages received empty page list")
            return []

        # Step 1: Detect repeated lines across all pages
        repeated_lines = set()
        try:
            repeated_lines = detect_repeated_lines(
                pages,
                min_occurrences=self.min_header_occurrences,
            )
        except Exception as e:
            fb_logger.log_fallback(
                component="TextCleaner",
                primary="header_footer_detection",
                fallback="skip_detection",
                reason=str(e),
                quality_impact=(
                    "Headers/footers may remain in text — "
                    "retrieval noise slightly higher"
                ),
            )

        # Step 2: Clean each page
        cleaned_pages = []
        for page in pages:
            try:
                cleaned = self._clean_single_page(page, repeated_lines)
                cleaned_pages.append(cleaned)
            except Exception as e:
                # If cleaning fails for a page → keep original text
                fb_logger.log_fallback(
                    component="TextCleaner",
                    primary="full_clean",
                    fallback="raw_text",
                    reason=str(e),
                    quality_impact="Page kept uncleaned — minor noise in retrieval",
                )
                page_copy = dict(page)
                page_copy["cleaned_text"] = page.get("text", "")
                page_copy["cleaning_applied"] = False
                cleaned_pages.append(page_copy)

        total_original = sum(p.get("word_count", 0) for p in pages)
        total_cleaned = sum(
            len(p.get("cleaned_text", "").split())
            for p in cleaned_pages
        )

        logger.info(
            "Page cleaning complete",
            extra=safe_extra(
                pages_processed=len(cleaned_pages),
                words_before=total_original,
                words_after=total_cleaned,
                words_removed=total_original - total_cleaned,
                repeated_lines_removed=len(repeated_lines),
            )
        )

        return cleaned_pages

    def _clean_single_page(
        self,
        page: dict,
        repeated_lines: set[str],
    ) -> dict:
        """
        Clean a single page dict.

        Args:
            page: Page data dict from loader
            repeated_lines: Set of lines to remove (headers/footers)

        Returns:
            New page dict with 'cleaned_text' field added
        """
        text = page.get("text", "")
        original_text = text

        # ---------------------------------------------------------------
        # STEP A: Remove repeated header/footer lines
        # ---------------------------------------------------------------
        try:
            text = self._remove_repeated_lines(text, repeated_lines)
        except Exception as e:
            logger.warning(
                "Header/footer removal failed — skipping step",
                extra=safe_extra(
                    page=page.get("page_number"),
                    error=str(e),
                )
            )

        # ---------------------------------------------------------------
        # STEP B: Remove boilerplate patterns
        # ---------------------------------------------------------------
        if self.remove_boilerplate:
            try:
                text = self._remove_boilerplate(text)
            except Exception as e:
                logger.warning(
                    "Boilerplate removal failed — skipping step",
                    extra=safe_extra(
                        page=page.get("page_number"),
                        error=str(e),
                    )
                )

        # ---------------------------------------------------------------
        # STEP C: Fix broken line joins
        # ---------------------------------------------------------------
        if self.fix_line_breaks:
            try:
                text = self._fix_line_breaks(text)
            except Exception as e:
                logger.warning(
                    "Line break fixing failed — skipping step",
                    extra=safe_extra(
                        page=page.get("page_number"),
                        error=str(e),
                    )
                )

        # ---------------------------------------------------------------
        # STEP D: Normalize whitespace
        # ---------------------------------------------------------------
        try:
            text = self._normalize_whitespace(text)
        except Exception as e:
            logger.warning(
                "Whitespace normalization failed — skipping step",
                extra=safe_extra(
                    page=page.get("page_number"),
                    error=str(e),
                )
            )

        # Build cleaned page dict
        page_copy = dict(page)
        page_copy["cleaned_text"] = text
        page_copy["original_text"] = original_text
        page_copy["cleaning_applied"] = True
        page_copy["cleaned_word_count"] = len(text.split())

        logger.info(
            "Page cleaned",
            extra=safe_extra(
                page=page.get("page_number"),
                words_before=page.get("word_count", 0),
                words_after=page_copy["cleaned_word_count"],
            )
        )

        return page_copy

    def _remove_repeated_lines(
        self,
        text: str,
        repeated_lines: set[str],
    ) -> str:
        """Remove lines that are identified as repeated headers/footers."""
        if not repeated_lines:
            return text

        lines = text.split("\n")
        filtered = [
            line for line in lines
            if line.strip() not in repeated_lines
        ]
        return "\n".join(filtered)

    def _remove_boilerplate(self, text: str) -> str:
        """Remove common boilerplate patterns using regex."""
        lines = text.split("\n")
        clean_lines = []

        for line in lines:
            stripped = line.strip()
            is_boilerplate = False

            for pattern in COMPILED_BOILERPLATE:
                if pattern.search(stripped):
                    is_boilerplate = True
                    break

            if not is_boilerplate:
                clean_lines.append(line)

        return "\n".join(clean_lines)

    def _fix_line_breaks(self, text: str) -> str:
        """
        Fix artificially broken lines.
        If a line ends without punctuation and next line starts lowercase
        → they are likely one sentence split across lines.

        Example:
            "The total revenue for fiscal"
            "year 2023 was $4,820 million."
        Becomes:
            "The total revenue for fiscal year 2023 was $4,820 million."
        """
        lines = text.split("\n")
        if len(lines) <= 1:
            return text

        result = []
        i = 0
        while i < len(lines):
            current = lines[i].rstrip()

            if (
                i + 1 < len(lines)
                and current  # not empty
                and len(current) > 20  # not a short label
                and not current.endswith((".", "!", "?", ":", ";", ","))
                and not current.endswith(("-", "—"))
                and lines[i + 1].strip()  # next line not empty
                and lines[i + 1].strip()[0].islower()  # next starts lowercase
            ):
                # Join with space
                result.append(current + " " + lines[i + 1].strip())
                i += 2
            else:
                result.append(current)
                i += 1

        return "\n".join(result)

    def _normalize_whitespace(self, text: str) -> str:
        """
        Normalize whitespace:
        - Collapse multiple spaces → single space
        - Collapse 3+ newlines → 2 newlines (preserve paragraph breaks)
        - Strip leading/trailing whitespace
        """
        # Collapse multiple spaces (not newlines)
        text = re.sub(r"[ \t]+", " ", text)

        # Collapse 3+ newlines → 2 (paragraph separator)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Strip
        text = text.strip()

        return text

    def clean_text(
        self,
        text: str,
        repeated_lines: Optional[set] = None,
    ) -> str:
        """
        Clean a single text string directly.
        Useful for cleaning individual chunks or test inputs.

        Args:
            text: Raw text to clean
            repeated_lines: Optional set of lines to remove

        Returns:
            Cleaned text string
        """
        if repeated_lines is None:
            repeated_lines = set()

        fake_page = {
            "text": text,
            "page_number": 0,
            "word_count": len(text.split()),
        }

        try:
            cleaned_page = self._clean_single_page(fake_page, repeated_lines)
            return cleaned_page["cleaned_text"]
        except Exception as e:
            logger.warning(
                "clean_text failed — returning original",
                extra=safe_extra(error=str(e))
            )
            return text
        
