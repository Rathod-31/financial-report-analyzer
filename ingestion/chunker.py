"""
ingestion/chunker.py

PURPOSE:
    Split cleaned text into parent-child chunks for retrieval.
    Tables are stored as atomic chunks — never split.

DESIGN:
    Parent chunks  → large context (1500 chars) — fetched for answer generation
    Child chunks   → small retrieval units (400 chars) — used for vector search
    Table chunks   → atomic, never split — stored as single chunk
    
    Parent-child mapping stored via parent_id field
    If parent-child fails → degrade to direct chunk retrieval

FALLBACK CHAIN:
    Primary  : RecursiveCharacterTextSplitter (parent + child)
    Fallback : CharacterTextSplitter
    Fallback : Paragraph split (split on double newline)
    Fallback : Line split
    Final    : Return full page as single chunk

METADATA PER CHUNK:
    chunk_id, parent_id, company, year, page, section,
    type, source, embedding_model, file_hash, chunk_index

USAGE:
    from ingestion.chunker import DocumentChunker
    chunker = DocumentChunker()
    result = chunker.chunk_document(
        pages=cleaned_pages,
        tables=extracted_tables,
        metadata={"company": "ACME", "year": "2023", "source": "acme_2023.pdf"}
    )
    parent_chunks = result["parents"]
    child_chunks  = result["children"]
    table_chunks  = result["tables"]
"""

from __future__ import annotations

import re
from typing import Optional

from utils.logger import get_logger, get_fallback_logger, safe_extra, log_latency
from utils.hash_utils import compute_chunk_id, compute_text_hash
from utils.fallback_manager import try_with_fallback
from config import config

logger = get_logger(__name__)
fb_logger = get_fallback_logger(__name__)


# ---------------------------------------------------------------------------
# SECTION DETECTOR
# Extracts section name from text for metadata
# ---------------------------------------------------------------------------

SECTION_PATTERNS = [
    re.compile(r"^\d+\.\s+(.+)$", re.MULTILINE),        # "1. Executive Summary"
    re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE),        # "## Section Name"
    re.compile(r"^([A-Z][A-Z\s]{5,50})$", re.MULTILINE), # "RISK FACTORS"
]


def detect_section(text: str) -> str:
    """
    Detect section name from chunk text.
    Used for metadata tagging.

    Args:
        text: Chunk text

    Returns:
        Section name string or "general"
    """
    for pattern in SECTION_PATTERNS:
        match = pattern.search(text[:300])  # check first 300 chars only
        if match:
            section = match.group(1).strip()
            if 3 < len(section) < 80:
                return section
    return "general"


def detect_company_year(text: str, source: str) -> tuple[str, str]:
    """
    Try to extract company name and year from text or filename.

    Args:
        text: Sample text from document
        source: Filename

    Returns:
        Tuple of (company, year)
    """
    # Try year from text
    year_match = re.search(r"\b(20\d{2})\b", text[:500])
    year = year_match.group(1) if year_match else "unknown"

    # Try company from filename
    # e.g., apple_2023.pdf → apple
    stem = source.replace(".pdf", "").replace("_", " ").replace("-", " ")
    # Remove year from stem
    company = re.sub(r"\b20\d{2}\b", "", stem).strip()
    company = company if company else "unknown"

    return company, year


# ---------------------------------------------------------------------------
# CHUNK BUILDER
# ---------------------------------------------------------------------------

def build_chunk(
    text: str,
    chunk_type: str,        # "text" | "table"
    page: int,
    source: str,
    file_hash: str,
    chunk_index: int,
    parent_id: Optional[str],
    company: str,
    year: str,
    section: str,
    embedding_model: str = "",
) -> dict:
    """
    Build a standardized chunk dict with full metadata.

    Args:
        text: Chunk content
        chunk_type: "text" or "table"
        page: Source page number
        source: Source filename
        file_hash: SHA256 of source file
        chunk_index: Position index within parent
        parent_id: Parent chunk ID (None for parent chunks)
        company: Company name
        year: Fiscal year
        section: Section name
        embedding_model: Will be filled when embedded

    Returns:
        Chunk dict with all metadata fields
    """
    chunk_id = compute_chunk_id(text, page, source)

    return {
        # Content
        "text": text.strip(),
        "chunk_id": chunk_id,

        # Hierarchy
        "parent_id": parent_id,
        "chunk_index": chunk_index,

        # Source metadata
        "source": source,
        "file_hash": file_hash,
        "page": page,
        "section": section,

        # Document metadata
        "company": company,
        "year": year,
        "type": chunk_type,

        # Embedding (filled later by embedder)
        "embedding_model": embedding_model,

        # Stats
        "char_count": len(text),
        "word_count": len(text.split()),
    }


# ---------------------------------------------------------------------------
# TEXT SPLITTERS
# ---------------------------------------------------------------------------
def _split_recursive(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split using LangChain RecursiveCharacterTextSplitter."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def _split_character(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split using LangChain CharacterTextSplitter."""
    from langchain_text_splitters import CharacterTextSplitter
    splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separator="\n",
    )
    return splitter.split_text(text)



def _split_paragraph(text: str, chunk_size: int) -> list[str]:
    """Split on double newlines (paragraph boundaries)."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return [text] if text.strip() else []

    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) <= chunk_size:
            current = (current + "\n\n" + para).strip()
        else:
            if current:
                chunks.append(current)
            current = para

    if current:
        chunks.append(current)

    return chunks if chunks else [text]


def _split_line(text: str, chunk_size: int) -> list[str]:
    """Last resort: split on single newlines."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if not lines:
        return [text] if text.strip() else []

    chunks = []
    current = ""

    for line in lines:
        if len(current) + len(line) <= chunk_size:
            current = (current + "\n" + line).strip()
        else:
            if current:
                chunks.append(current)
            current = line

    if current:
        chunks.append(current)

    return chunks if chunks else [text]


def split_text_with_fallback(
    text: str,
    chunk_size: int,
    overlap: int,
    label: str = "splitter",
) -> tuple[list[str], str]:
    """
    Split text using fallback chain.
    Returns (chunks_list, method_used).

    Fallback chain:
    1. RecursiveCharacterTextSplitter
    2. CharacterTextSplitter
    3. Paragraph split
    4. Line split
    5. Return as single chunk
    """
    if not text or not text.strip():
        return [], "empty"

    chunks, method = try_with_fallback(
        chain_name=f"TextSplitter:{label}",
        providers=[
            ("RecursiveChar",
             lambda: _split_recursive(text, chunk_size, overlap)),
            ("CharSplitter",
             lambda: _split_character(text, chunk_size, overlap)),
            ("ParagraphSplit",
             lambda: _split_paragraph(text, chunk_size)),
            ("LineSplit",
             lambda: _split_line(text, chunk_size)),
        ],
        default=[text],
        quality_impact="chunking quality degrades — retrieval may be less precise"
    )

    # Filter empty chunks
    chunks = [c for c in chunks if c and c.strip()]

    if not chunks:
        chunks = [text.strip()]
        method = "passthrough"

    return chunks, method


# ---------------------------------------------------------------------------
# MAIN CHUNKER CLASS
# ---------------------------------------------------------------------------

class DocumentChunker:
    """
    Splits documents into parent-child chunks for RAG retrieval.

    Parent chunks  : Large context windows for answer generation
    Child chunks   : Small retrieval units for vector search
    Table chunks   : Atomic — stored whole, never split

    Parent-child design:
        - Each parent chunk is split into N child chunks
        - Each child chunk has parent_id pointing to its parent
        - At retrieval time: retrieve child → fetch parent for context

    Usage:
        chunker = DocumentChunker()
        result = chunker.chunk_document(
            pages=cleaned_pages,
            tables=extracted_tables,
            metadata={"company": "ACME", "year": "2023",
                      "source": "acme_2023.pdf", "file_hash": "abc123"}
        )
    """

    def __init__(
        self,
        parent_chunk_size: int = config.PARENT_CHUNK_SIZE,
        parent_chunk_overlap: int = config.PARENT_CHUNK_OVERLAP,
        child_chunk_size: int = config.CHILD_CHUNK_SIZE,
        child_chunk_overlap: int = config.CHILD_CHUNK_OVERLAP,
    ):
        self.parent_chunk_size = parent_chunk_size
        self.parent_chunk_overlap = parent_chunk_overlap
        self.child_chunk_size = child_chunk_size
        self.child_chunk_overlap = child_chunk_overlap

        logger.info(
            "DocumentChunker initialized",
            extra=safe_extra(
                parent_size=parent_chunk_size,
                parent_overlap=parent_chunk_overlap,
                child_size=child_chunk_size,
                child_overlap=child_chunk_overlap,
            )
        )

    def chunk_document(
        self,
        pages: list[dict],
        tables: list[dict],
        metadata: dict,
    ) -> dict:
        """
        Chunk an entire document into parent, child, and table chunks.

        Args:
            pages: Cleaned page dicts from TextCleaner
            tables: Table dicts from TableExtractor
            metadata: Document-level metadata dict with keys:
                      company, year, source, file_hash

        Returns:
            Dict with keys:
                parents : list of parent chunk dicts
                children: list of child chunk dicts
                tables  : list of table chunk dicts
                stats   : summary statistics
        """
        source   = metadata.get("source", "unknown")
        file_hash = metadata.get("file_hash", "")
        company  = metadata.get("company", "unknown")
        year     = metadata.get("year", "unknown")

        # Auto-detect company/year if not provided
        if company == "unknown" and pages:
            sample_text = " ".join(
                p.get("cleaned_text", p.get("text", ""))
                for p in pages[:2]
            )
            detected_company, detected_year = detect_company_year(
                sample_text, source
            )
            if company == "unknown":
                company = detected_company
            if year == "unknown":
                year = detected_year

        logger.info(
            "Starting document chunking",
            extra=safe_extra(
                source_file=source,
                total_pages=len(pages),
                total_tables=len(tables),
                company=company,
                year=year,
            )
        )

        parent_chunks = []
        child_chunks  = []
        table_chunks  = []

        with log_latency(logger, f"chunking:{source}"):

            # -----------------------------------------------------------
            # STEP 1: Build table chunks (atomic — never split)
            # -----------------------------------------------------------
            table_chunks = self._chunk_tables(
                tables=tables,
                source=source,
                file_hash=file_hash,
                company=company,
                year=year,
            )

            # -----------------------------------------------------------
            # STEP 2: Build parent-child text chunks
            # -----------------------------------------------------------
            parents, children = self._chunk_text_pages(
                pages=pages,
                source=source,
                file_hash=file_hash,
                company=company,
                year=year,
            )

            parent_chunks = parents
            child_chunks  = children

        stats = {
            "parent_count": len(parent_chunks),
            "child_count": len(child_chunks),
            "table_count": len(table_chunks),
            "total_chunks": len(parent_chunks) + len(child_chunks) + len(table_chunks),
            "source": source,
            "company": company,
            "year": year,
        }

        logger.info(
            "Document chunking complete",
            extra=safe_extra(
                source_file=source,
                parents=stats["parent_count"],
                children=stats["child_count"],
                tables=stats["table_count"],
                total=stats["total_chunks"],
            )
        )

        return {
            "parents":  parent_chunks,
            "children": child_chunks,
            "tables":   table_chunks,
            "stats":    stats,
        }

    def _chunk_tables(
        self,
        tables: list[dict],
        source: str,
        file_hash: str,
        company: str,
        year: str,
    ) -> list[dict]:
        """
        Convert table dicts into atomic table chunks.
        Tables are NEVER split — stored whole.

        Args:
            tables: List of table data dicts from TableExtractor

        Returns:
            List of table chunk dicts
        """
        table_chunks = []

        for idx, table in enumerate(tables):
            try:
                # Use markdown if available, else raw_text
                content = table.get("markdown") or table.get("raw_text", "")
                if not content.strip():
                    logger.warning(
                        "Empty table content — skipping",
                        extra=safe_extra(
                            source_file=source,
                            page=table.get("page_number"),
                            table_idx=idx,
                        )
                    )
                    continue

                page = table.get("page_number", 0)
                section = f"Table {idx + 1} (Page {page})"

                chunk = build_chunk(
                    text=content,
                    chunk_type="table",
                    page=page,
                    source=source,
                    file_hash=file_hash,
                    chunk_index=idx,
                    parent_id=None,   # tables have no parent
                    company=company,
                    year=year,
                    section=section,
                )

                # Add table-specific metadata
                chunk["table_index"]        = table.get("table_index", idx)
                chunk["row_count"]          = table.get("row_count", 0)
                chunk["col_count"]          = table.get("col_count", 0)
                chunk["extraction_method"]  = table.get("extraction_method", "")
                chunk["has_header"]         = table.get("has_header", False)

                table_chunks.append(chunk)

                logger.info(
                    "Table chunk created",
                    extra=safe_extra(
                        source_file=source,
                        page=page,
                        table_idx=idx,
                        chars=chunk["char_count"],
                    )
                )

            except Exception as e:
                logger.error(
                    "Failed to create table chunk — skipping",
                    extra=safe_extra(
                        source_file=source,
                        table_idx=idx,
                        error=str(e),
                    )
                )
                continue

        return table_chunks

    def _chunk_text_pages(
        self,
        pages: list[dict],
        source: str,
        file_hash: str,
        company: str,
        year: str,
    ) -> tuple[list[dict], list[dict]]:
        """
        Build parent-child text chunks from cleaned pages.

        Strategy:
        1. Combine all page text into a single document string
           (with page boundary markers)
        2. Split into parent chunks
        3. Split each parent into child chunks
        4. Link children to parent via parent_id

        Args:
            pages: Cleaned page dicts

        Returns:
            Tuple of (parent_chunks, child_chunks)
        """
        parent_chunks = []
        child_chunks  = []

        # Build page-aware text blocks
        # Each page becomes a text block with page number tracked
        page_blocks = []
        for page in pages:
            text = page.get("cleaned_text") or page.get("text", "")
            if not text.strip():
                continue
            page_blocks.append({
                "text": text,
                "page": page.get("page_number", 0),
                "word_count": page.get("cleaned_word_count",
                                       page.get("word_count", 0)),
            })

        if not page_blocks:
            logger.warning(
                "No text blocks to chunk",
                extra=safe_extra(source_file=source)
            )
            return [], []

        # Combine all text for splitting
        # Track page number per character position
        full_text_parts = []
        page_map = {}  # char_offset → page_number
        current_offset = 0

        for block in page_blocks:
            page_map[current_offset] = block["page"]
            full_text_parts.append(block["text"])
            current_offset += len(block["text"]) + 2  # +2 for \n\n separator

        full_text = "\n\n".join(full_text_parts)

        # -------------------------------------------------------------------
        # SPLIT INTO PARENT CHUNKS
        # -------------------------------------------------------------------
        parent_texts, parent_method = split_text_with_fallback(
            text=full_text,
            chunk_size=self.parent_chunk_size,
            overlap=self.parent_chunk_overlap,
            label="parent",
        )

        logger.info(
            "Parent chunks created",
            extra=safe_extra(
                source_file=source,
                count=len(parent_texts),
                method=parent_method,
                avg_chars=int(
                    sum(len(t) for t in parent_texts) / max(len(parent_texts), 1)
                ),
            )
        )

        # -------------------------------------------------------------------
        # BUILD PARENT CHUNKS + SPLIT INTO CHILDREN
        # -------------------------------------------------------------------
        for parent_idx, parent_text in enumerate(parent_texts):
            if not parent_text.strip():
                continue

            # Detect page for this parent (approximate)
            page_num = self._detect_page_for_chunk(
                chunk_text=parent_text,
                page_blocks=page_blocks,
            )

            section = detect_section(parent_text)

            # Build parent chunk
            parent_chunk = build_chunk(
                text=parent_text,
                chunk_type="text",
                page=page_num,
                source=source,
                file_hash=file_hash,
                chunk_index=parent_idx,
                parent_id=None,          # parent has no parent
                company=company,
                year=year,
                section=section,
            )
            parent_chunk["is_parent"] = True
            parent_chunks.append(parent_chunk)

            # -----------------------------------------------------------
            # SPLIT PARENT INTO CHILDREN
            # -----------------------------------------------------------
            try:
                child_texts, child_method = split_text_with_fallback(
                    text=parent_text,
                    chunk_size=self.child_chunk_size,
                    overlap=self.child_chunk_overlap,
                    label=f"child_of_parent_{parent_idx}",
                )

                for child_idx, child_text in enumerate(child_texts):
                    if not child_text.strip():
                        continue

                    child_chunk = build_chunk(
                        text=child_text,
                        chunk_type="text",
                        page=page_num,
                        source=source,
                        file_hash=file_hash,
                        chunk_index=child_idx,
                        parent_id=parent_chunk["chunk_id"],
                        company=company,
                        year=year,
                        section=section,
                    )
                    child_chunk["is_parent"] = False
                    child_chunk["split_method"] = child_method
                    child_chunks.append(child_chunk)

            except Exception as e:
                # Parent-child split failed → use parent as direct chunk
                fb_logger.log_fallback(
                    component="Chunker",
                    primary="parent_child_split",
                    fallback="parent_as_direct_chunk",
                    reason=str(e),
                    quality_impact=(
                        "Child chunks not created for this parent — "
                        "retrieval will use parent chunk directly"
                    ),
                )
                # Add parent itself as a child (direct retrieval mode)
                direct_chunk = dict(parent_chunk)
                direct_chunk["parent_id"] = parent_chunk["chunk_id"]
                direct_chunk["is_parent"] = False
                direct_chunk["split_method"] = "direct_fallback"
                child_chunks.append(direct_chunk)

        logger.info(
            "Text chunking complete",
            extra=safe_extra(
                source_file=source,
                parents=len(parent_chunks),
                children=len(child_chunks),
                avg_children_per_parent=round(
                    len(child_chunks) / max(len(parent_chunks), 1), 1
                ),
            )
        )

        return parent_chunks, child_chunks

    def _detect_page_for_chunk(
        self,
        chunk_text: str,
        page_blocks: list[dict],
    ) -> int:
        """
        Find which page a chunk most likely came from.
        Uses text overlap matching.

        Args:
            chunk_text: Chunk text to locate
            page_blocks: List of page text blocks

        Returns:
            Page number (best match) or 0 if not found
        """
        if not page_blocks:
            return 0

        # Use first 100 chars of chunk to find matching page
        probe = chunk_text[:100].strip()
        if not probe:
            return page_blocks[0]["page"]

        best_page = page_blocks[0]["page"]
        best_overlap = 0

        for block in page_blocks:
            block_text = block["text"]
            # Count matching characters
            overlap = sum(
                1 for char in probe
                if char in block_text[:200]
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_page = block["page"]

        return best_page

    def build_parent_lookup(self, parent_chunks: list[dict]) -> dict[str, dict]:
        """
        Build a fast lookup dict for parent chunks.
        Used at retrieval time to fetch parent context.

        Args:
            parent_chunks: List of parent chunk dicts

        Returns:
            Dict mapping chunk_id → parent_chunk dict
        """
        lookup = {chunk["chunk_id"]: chunk for chunk in parent_chunks}
        logger.info(
            "Parent lookup built",
            extra=safe_extra(parent_count=len(lookup))
        )
        return lookup
    
