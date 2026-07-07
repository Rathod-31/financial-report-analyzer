"""
retrieval/query_classifier.py

PURPOSE:
    Classify queries before retrieval.
    Rule-based first — avoid unnecessary LLM calls.
    Only use LLM for genuinely ambiguous cases.

QUERY TYPES:
    simple      → single fact, single document, single year
                  "What was net income in 2023?"

    comparison  → compare across years or companies
                  "Compare revenue in 2022 vs 2023"
                  "How did Apple vs Microsoft perform?"

    multi_part  → multiple questions in one
                  "What was revenue and what were risk factors?"

    table       → explicitly asks for tabular data
                  "Show me the balance sheet"
                  "Give me income statement data"

    broad       → vague, needs broad retrieval
                  "Tell me about the company"
                  "Summarize the report"

USAGE:
    from retrieval.query_classifier import QueryClassifier
    clf = QueryClassifier()
    result = clf.classify("Compare 2022 vs 2023 revenue")
    print(result.query_type)    # "comparison"
    print(result.needs_decomp)  # True
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from utils.logger import get_logger, safe_extra

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# QUERY CLASSIFICATION RESULT
# ---------------------------------------------------------------------------

@dataclass
class QueryClassification:
    """Result of query classification."""
    query: str
    query_type: str          # simple/comparison/multi_part/table/broad
    needs_decomp: bool       # True if query should be decomposed
    confidence: str          # high/medium/low
    detected_years: list[str]
    detected_companies: list[str]
    detected_metrics: list[str]
    is_numeric: bool         # True if query asks for specific numbers
    reasoning: str           # Why this classification

    def __repr__(self):
        return (
            f"QueryClassification(type={self.query_type}, "
            f"needs_decomp={self.needs_decomp}, "
            f"years={self.detected_years}, "
            f"metrics={self.detected_metrics})"
        )


# ---------------------------------------------------------------------------
# PATTERN LIBRARIES
# ---------------------------------------------------------------------------

COMPARISON_PATTERNS = [
    r"\bvs\.?\b",
    r"\bversus\b",
    r"\bcompare\b",
    r"\bcomparison\b",
    r"\bdifference\b",
    r"\bchange\b.*\bfrom\b",
    r"\bgrowth\b.*\bfrom\b",
    r"\b(2020|2021|2022|2023|2024)\b.*\b(2020|2021|2022|2023|2024)\b",
    r"\byear[- ]over[- ]year\b",   # fixed: handles "year over year" with spaces
    r"\byoy\b",
    r"\bprevious year\b",
    r"\bprior year\b",
    r"\blast year\b",
    r"\bhow did.*change\b",         # added: "how did revenue change"
    r"\bq[1-4]\b.*\bq[1-4]\b",
]



TABLE_PATTERNS = [
    r"\bbalance sheet\b",
    r"\bincome statement\b",
    r"\bcash flow statement\b",
    r"\bfinancial statements?\b",
    r"\btable\b",
    r"\bbreakdown\b",
    r"\blist\b.*\b(all|every)\b",
    r"\bshow\b.*\b(all|statement|sheet)\b",
    r"\bsegment\b.*\b(data|breakdown|analysis)\b",
]

MULTI_PART_PATTERNS = [
    r"\band\b.*\?\s",           # "X? and Y?"
    r"\band\b.*(what|how|why)", # "revenue and what are risks"
    r"\balso\b",
    r"\bin addition\b",
    r"\bfurthermore\b",
    r"\bmoreover\b",
    r";\s*(what|how|why|when)",
]

BROAD_PATTERNS = [
    r"^(tell me about|describe|explain|summarize|overview|summary)",
    r"^(what is|who is)\s+\w+\s*$",  # very short what/who
    r"\boverall\b",
    r"\bgeneral\b.*\bperformance\b",
    r"\bhow.*doing\b",
    r"\bkey highlights?\b",
    r"\bmain points?\b",
]

NUMERIC_PATTERNS = [
    r"\$[\d,]+",
    r"\d+[\.,]\d+\s*(million|billion|M|B|%)",
    r"\b(revenue|income|profit|loss|assets|liabilities|equity|cash|ebitda|eps)\b",
    r"\b(how much|what amount|what was the|what were the)\b",
    r"\b(total|net|gross|operating)\b.*\b(revenue|income|profit|margin)\b",
]

YEAR_PATTERN = re.compile(r"\b(20\d{2}|FY\d{2,4}|fiscal\s+\d{4})\b", re.IGNORECASE)
COMPANY_PATTERN = re.compile(
    r"\b(apple|microsoft|google|alphabet|amazon|meta|tesla|nvidia|acme|"
    r"inc\.|corp\.|corporation|ltd\.)\b",
    re.IGNORECASE
)
METRIC_KEYWORDS = [
    "revenue", "income", "profit", "loss", "margin", "ebitda", "eps",
    "assets", "liabilities", "equity", "cash", "debt", "dividend",
    "earnings", "sales", "cost", "expense", "capex", "fcf", "roi",
    "roa", "roe", "pe ratio", "market cap", "shares", "buyback",
]


# ---------------------------------------------------------------------------
# QUERY CLASSIFIER
# ---------------------------------------------------------------------------

class QueryClassifier:
    """
    Rule-based query classifier.
    No LLM calls — pure pattern matching.
    Fast, deterministic, interpretable.

    Fallback: if classification confidence is low,
    default to "simple" type (safe degradation).
    """

    def __init__(self):
        # Pre-compile patterns
        self._comparison = [
            re.compile(p, re.IGNORECASE) for p in COMPARISON_PATTERNS
        ]
        self._table = [
            re.compile(p, re.IGNORECASE) for p in TABLE_PATTERNS
        ]
        self._multi_part = [
            re.compile(p, re.IGNORECASE) for p in MULTI_PART_PATTERNS
        ]
        self._broad = [
            re.compile(p, re.IGNORECASE) for p in BROAD_PATTERNS
        ]
        self._numeric = [
            re.compile(p, re.IGNORECASE) for p in NUMERIC_PATTERNS
        ]
        logger.info("QueryClassifier initialized (rule-based)")

    def classify(self, query: str) -> QueryClassification:
        """
        Classify a query into type + metadata.

        Args:
            query: User query string

        Returns:
            QueryClassification dataclass
        """
        query = query.strip()
        query_lower = query.lower()

        if not query:
            return QueryClassification(
                query=query,
                query_type="simple",
                needs_decomp=False,
                confidence="high",
                detected_years=[],
                detected_companies=[],
                detected_metrics=[],
                is_numeric=False,
                reasoning="Empty query — default to simple",
            )

        # Extract entities
        years = YEAR_PATTERN.findall(query)
        companies = COMPANY_PATTERN.findall(query_lower)
        metrics = [m for m in METRIC_KEYWORDS if m in query_lower]

        # Check numeric intent
        is_numeric = any(p.search(query) for p in self._numeric)

        # Score each type
        comparison_score = sum(
            1 for p in self._comparison if p.search(query)
        )
        table_score = sum(
            1 for p in self._table if p.search(query)
        )
        multi_part_score = sum(
            1 for p in self._multi_part if p.search(query)
        )
        broad_score = sum(
            1 for p in self._broad if p.search(query)
        )

        # Multi-year = comparison signal
        if len(years) >= 2:
            comparison_score += 2

        # Multi-company = comparison signal
        if len(companies) >= 2:
            comparison_score += 2

        # Classify based on scores
        if comparison_score >= 2:
            query_type = "comparison"
            needs_decomp = True
            confidence = "high" if comparison_score >= 3 else "medium"
            reasoning = f"Comparison signals: score={comparison_score}, years={years}"

        elif table_score >= 1:
            query_type = "table"
            needs_decomp = False
            confidence = "high"
            reasoning = f"Table signals: score={table_score}"

        elif multi_part_score >= 2:
            query_type = "multi_part"
            needs_decomp = True
            confidence = "medium"
            reasoning = f"Multi-part signals: score={multi_part_score}"

        elif broad_score >= 1 and not is_numeric:
            query_type = "broad"
            needs_decomp = False
            confidence = "medium"
            reasoning = f"Broad query signals: score={broad_score}"

        else:
            query_type = "simple"
            needs_decomp = False
            confidence = "high"
            reasoning = "No special signals — simple factual query"

        result = QueryClassification(
            query=query,
            query_type=query_type,
            needs_decomp=needs_decomp,
            confidence=confidence,
            detected_years=list(set(years)),
            detected_companies=list(set(companies)),
            detected_metrics=metrics[:5],
            is_numeric=is_numeric,
            reasoning=reasoning,
        )

        logger.info(
            "Query classified",
            extra=safe_extra(
                query_type=query_type,
                needs_decomp=needs_decomp,
                confidence=confidence,
                years=years,
                metrics=metrics[:3],
            )
        )

        return result
    
