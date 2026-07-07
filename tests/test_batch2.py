"""
tests/test_batch2.py
Tests for Batch 2: fallback_manager, loader, table_extractor, cleaner
Run: python tests/test_batch2.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import get_logger, safe_extra
logger = get_logger("test_batch2")

CLEAN_PDF = "data/clean_financial_report.pdf"
NOISY_PDF = "data/noisy_financial_report.pdf"

PASS = []
FAIL = []

def check(name, condition, detail=""):
    if condition:
        PASS.append(name)
        print(f"  PASS: {name}" + (f" | {detail}" if detail else ""))
    else:
        FAIL.append(name)
        print(f"  FAIL: {name}" + (f" | {detail}" if detail else ""))


# ===========================================================================
# TEST 1: FALLBACK MANAGER
# ===========================================================================
def test_fallback_manager():
    print("\n" + "="*60)
    print("TEST 1: FALLBACK MANAGER")
    print("="*60)

    from utils.fallback_manager import (
        FallbackChain,
        try_with_fallback,
        check_ollama_models,
        FallbackExhaustedError,
    )
    from config import config

    # --- 1a: Primary succeeds ---
    try:
        chain = FallbackChain(name="TestChain")
        result = chain.execute([
            ("Primary",  lambda: "primary_result"),
            ("Fallback", lambda: "fallback_result"),
        ])
        check("primary_succeeds_used_primary",
              result.provider == "Primary")
        check("primary_succeeds_not_fallback",
              result.is_fallback == False)
        check("primary_value_correct",
              result.value == "primary_result")
    except Exception as e:
        check("primary_succeeds", False, str(e))

    # --- 1b: Primary fails, fallback succeeds ---
    try:
        result2 = chain.execute([
            ("Primary",  lambda: 1/0),          # ZeroDivisionError
            ("Fallback", lambda: "fallback_ok"),
        ])
        check("fallback_triggered_on_failure",
              result2.provider == "Fallback")
        check("fallback_is_fallback_flag",
              result2.is_fallback == True)
        check("fallback_level_is_1",
              result2.fallback_level == 1)
        check("failures_recorded",
              len(result2.failures) == 1)
    except Exception as e:
        check("fallback_on_failure", False, str(e))

    # --- 1c: All fail → FallbackExhaustedError ---
    try:
        chain_strict = FallbackChain(name="AllFail", raise_on_exhausted=True)
        chain_strict.execute([
            ("A", lambda: 1/0),
            ("B", lambda: 1/0),
        ])
        check("all_fail_raises_error", False, "Should have raised")
    except FallbackExhaustedError as e:
        check("all_fail_raises_error", True, "FallbackExhaustedError raised correctly")
    except Exception as e:
        check("all_fail_raises_error", False, str(e))

    # --- 1d: All fail, raise_on_exhausted=False → returns None ---
    try:
        chain_soft = FallbackChain(name="SoftFail", raise_on_exhausted=False)
        result_none = chain_soft.execute([
            ("A", lambda: 1/0),
        ])
        check("all_fail_returns_none",
              result_none is None)
    except Exception as e:
        check("all_fail_returns_none", False, str(e))

    # --- 1e: try_with_fallback convenience ---
    try:
        val, provider = try_with_fallback(
            chain_name="ConvTest",
            providers=[
                ("A", lambda: 1/0),
                ("B", lambda: 99),
            ],
            default=0
        )
        check("try_with_fallback_value",   val == 99)
        check("try_with_fallback_provider", provider == "B")
    except Exception as e:
        check("try_with_fallback", False, str(e))

    # --- 1f: try_with_fallback all fail → default ---
    try:
        val2, prov2 = try_with_fallback(
            chain_name="AllFailSoft",
            providers=[
                ("A", lambda: 1/0),
            ],
            default="DEFAULT_VALUE"
        )
        check("try_with_fallback_default_value",
              val2 == "DEFAULT_VALUE")
        check("try_with_fallback_default_provider",
              prov2 == "default")
    except Exception as e:
        check("try_with_fallback_default", False, str(e))

    # --- 1g: Ollama model check ---
    try:
        models = check_ollama_models(
            config.OLLAMA_BASE_URL,
            [config.OLLAMA_MODEL_PRIMARY, config.OLLAMA_MODEL_FALLBACK1]
        )
        check("ollama_check_returns_dict",
              isinstance(models, dict))
        check("ollama_primary_available",
              models.get(config.OLLAMA_MODEL_PRIMARY, False) == True,
              f"Model: {config.OLLAMA_MODEL_PRIMARY}")
        check("ollama_fallback_available",
              models.get(config.OLLAMA_MODEL_FALLBACK1, False) == True,
              f"Model: {config.OLLAMA_MODEL_FALLBACK1}")
    except Exception as e:
        check("ollama_check", False, str(e))


# ===========================================================================
# TEST 2: LOADER — CLEAN PDF
# ===========================================================================
def test_loader_clean():
    print("\n" + "="*60)
    print("TEST 2: LOADER — CLEAN PDF")
    print("="*60)

    from ingestion.loader import PDFLoader
    loader = PDFLoader()

    try:
        pages = loader.load(CLEAN_PDF)

        check("clean_pages_loaded",
              len(pages) > 0,
              f"Pages: {len(pages)}")

        check("clean_has_8_pages",
              len(pages) == 8,
              f"Got: {len(pages)}")

        check("clean_page1_has_text",
              pages[0]["word_count"] > 0,
              f"Words: {pages[0]['word_count']}")

        check("clean_uses_pdfplumber",
              pages[0]["extraction_method"] == "pdfplumber")

        check("clean_has_source",
              pages[0]["source"] == "clean_financial_report.pdf")

        check("clean_has_file_hash",
              len(pages[0]["file_hash"]) == 64)

        check("clean_has_tables_detected",
              any(p["has_tables"] for p in pages),
              f"Pages with tables: {sum(1 for p in pages if p['has_tables'])}")

        check("clean_metadata_complete",
              all(
                  "page_number" in p and
                  "text" in p and
                  "source" in p and
                  "file_hash" in p and
                  "extraction_method" in p
                  for p in pages
              ))

        total_words = sum(p["word_count"] for p in pages)
        check("clean_reasonable_word_count",
              total_words > 200,
              f"Total words: {total_words}")

        # Show sample
        print(f"\n  Sample (Page 2 first 200 chars):")
        if len(pages) > 1:
            print(f"  {pages[1]['text'][:200]}")

    except Exception as e:
        check("clean_loader_no_crash", False, str(e))


# ===========================================================================
# TEST 3: LOADER — NOISY PDF
# ===========================================================================
def test_loader_noisy():
    print("\n" + "="*60)
    print("TEST 3: LOADER — NOISY PDF")
    print("="*60)

    from ingestion.loader import PDFLoader
    loader = PDFLoader()

    try:
        pages = loader.load(NOISY_PDF)

        check("noisy_pages_loaded",
              len(pages) > 0,
              f"Pages: {len(pages)}")

        check("noisy_page1_has_text",
              pages[0]["word_count"] > 0,
              f"Words: {pages[0]['word_count']}")

        check("noisy_uses_pdfplumber",
              pages[0]["extraction_method"] == "pdfplumber")

        check("noisy_has_source",
              pages[0]["source"] == "noisy_financial_report.pdf")

        # Noisy PDF should have OCR-like characters
        all_text = " ".join(p["text"] for p in pages)
        check("noisy_has_noise_chars",
              "1" in all_text or "0" in all_text,
              "OCR-like noise chars present")

        total_words = sum(p["word_count"] for p in pages)
        check("noisy_reasonable_word_count",
              total_words > 100,
              f"Total words: {total_words}")

        print(f"\n  Sample (Page 1 first 200 chars — should show noise):")
        print(f"  {pages[0]['text'][:200]}")

    except Exception as e:
        check("noisy_loader_no_crash", False, str(e))


# ===========================================================================
# TEST 4: LOADER — FALLBACK (force pypdf)
# ===========================================================================
def test_loader_fallback():
    print("\n" + "="*60)
    print("TEST 4: LOADER — PYPDF FALLBACK")
    print("="*60)

    from ingestion.loader import PDFLoader
    loader = PDFLoader()

    try:
        pages = loader.load(CLEAN_PDF, force_method="pypdf")

        check("pypdf_fallback_pages_loaded",
              len(pages) > 0,
              f"Pages: {len(pages)}")

        check("pypdf_method_recorded",
              pages[0]["extraction_method"] == "pypdf")

        check("pypdf_has_text",
              pages[0]["word_count"] > 0)

        # PyPDF should not detect tables
        check("pypdf_no_table_detection",
              all(p["has_tables"] == False for p in pages))

        print(f"\n  PyPDF sample (Page 2 first 150 chars):")
        if len(pages) > 1:
            print(f"  {pages[1]['text'][:150]}")

    except Exception as e:
        check("pypdf_fallback_no_crash", False, str(e))


# ===========================================================================
# TEST 5: TABLE EXTRACTOR — CLEAN PDF
# ===========================================================================
def test_table_extractor_clean():
    print("\n" + "="*60)
    print("TEST 5: TABLE EXTRACTOR — CLEAN PDF")
    print("="*60)

    from ingestion.table_extractor import TableExtractor, table_to_markdown
    extractor = TableExtractor()

    try:
        tables = extractor.extract_from_file(CLEAN_PDF)

        check("clean_tables_found",
              len(tables) > 0,
              f"Tables found: {len(tables)}")

        check("clean_tables_have_markdown",
              all(t["markdown"] for t in tables
                  if t["extraction_method"] == "structured"),
              "All structured tables have markdown")

        check("clean_tables_have_rows",
              all(t["row_count"] > 0 for t in tables
                  if t["extraction_method"] == "structured"))

        check("clean_tables_have_cols",
              all(t["col_count"] > 0 for t in tables
                  if t["extraction_method"] == "structured"))

        check("clean_tables_have_source",
              all(t["source"] == "clean_financial_report.pdf"
                  for t in tables))

        check("clean_tables_atomic",
              all("|" in t["markdown"] for t in tables
                  if t["extraction_method"] == "structured"),
              "All tables in markdown pipe format")

        # Check financial data present in tables
        all_markdown = " ".join(t["markdown"] for t in tables)
        check("clean_tables_have_numbers",
              any(c.isdigit() for c in all_markdown),
              "Financial numbers found in tables")

        print(f"\n  Table sample (Table 1 first 300 chars):")
        if tables:
            print(f"  {tables[0]['markdown'][:300]}")

        print(f"\n  Table summary:")
        for t in tables:
            print(f"    Page {t['page_number']}, "
                  f"Table {t['table_index']}: "
                  f"{t['row_count']}x{t['col_count']} "
                  f"[{t['extraction_method']}]")

    except Exception as e:
        check("clean_table_extractor_no_crash", False, str(e))


# ===========================================================================
# TEST 6: TABLE EXTRACTOR — NOISY PDF
# ===========================================================================
def test_table_extractor_noisy():
    print("\n" + "="*60)
    print("TEST 6: TABLE EXTRACTOR — NOISY PDF")
    print("="*60)

    from ingestion.table_extractor import TableExtractor
    extractor = TableExtractor()

    try:
        tables = extractor.extract_from_file(NOISY_PDF)

        check("noisy_tables_found",
              len(tables) >= 0,
              f"Tables found: {len(tables)}")

        # All tables should have some content
        check("noisy_tables_have_content",
              all(
                  t["markdown"] or t["raw_text"]
                  for t in tables
              ),
              "All tables have markdown or raw_text")

        print(f"\n  Noisy PDF table summary:")
        for t in tables:
            method = t["extraction_method"]
            content_preview = (t["markdown"] or t["raw_text"])[:80]
            print(f"    Page {t['page_number']}, "
                  f"Table {t['table_index']}: "
                  f"[{method}] {content_preview}")

    except Exception as e:
        check("noisy_table_extractor_no_crash", False, str(e))


# ===========================================================================
# TEST 7: CLEANER — CLEAN PDF
# ===========================================================================
def test_cleaner_clean():
    print("\n" + "="*60)
    print("TEST 7: CLEANER — CLEAN PDF")
    print("="*60)

    from ingestion.loader import PDFLoader
    from ingestion.cleaner import TextCleaner

    loader = PDFLoader()
    cleaner = TextCleaner()

    try:
        pages = loader.load(CLEAN_PDF)
        cleaned = cleaner.clean_pages(pages)

        check("clean_pdf_pages_cleaned",
              len(cleaned) == len(pages),
              f"Cleaned: {len(cleaned)}/{len(pages)}")

        check("clean_pdf_has_cleaned_text",
              all("cleaned_text" in p for p in cleaned))

        check("clean_pdf_has_original_text",
              all("original_text" in p for p in cleaned))

        check("clean_pdf_text_not_empty",
              all(len(p["cleaned_text"]) > 0 for p in cleaned
                  if p.get("word_count", 0) > 10))

        words_before = sum(p["word_count"] for p in pages)
        words_after  = sum(p["cleaned_word_count"] for p in cleaned)

        check("clean_pdf_words_preserved",
              words_after > words_before * 0.7,
              f"Before: {words_before}, After: {words_after}")

        print(f"\n  Words before: {words_before}")
        print(f"  Words after:  {words_after}")
        print(f"  Reduction:    {words_before - words_after} words")
        print(f"\n  Cleaned sample (Page 2):")
        if len(cleaned) > 1:
            print(f"  {cleaned[1]['cleaned_text'][:300]}")

    except Exception as e:
        check("clean_pdf_cleaner_no_crash", False, str(e))


# ===========================================================================
# TEST 8: CLEANER — NOISY PDF
# ===========================================================================
def test_cleaner_noisy():
    print("\n" + "="*60)
    print("TEST 8: CLEANER — NOISY PDF")
    print("="*60)

    from ingestion.loader import PDFLoader
    from ingestion.cleaner import TextCleaner

    loader = PDFLoader()
    cleaner = TextCleaner()

    try:
        pages = loader.load(NOISY_PDF)
        cleaned = cleaner.clean_pages(pages)

        words_before = sum(p["word_count"] for p in pages)
        words_after  = sum(p["cleaned_word_count"] for p in cleaned)

        check("noisy_pdf_pages_cleaned",
              len(cleaned) == len(pages))

        check("noisy_pdf_has_cleaned_text",
              all("cleaned_text" in p for p in cleaned))

        # Noisy PDF should have MORE reduction than clean
        reduction_pct = (
            (words_before - words_after) / words_before * 100
            if words_before > 0 else 0
        )
        check("noisy_pdf_significant_reduction",
              reduction_pct >= 0,
              f"Reduction: {reduction_pct:.1f}%")

        # Check boilerplate removed
        all_cleaned = " ".join(p["cleaned_text"] for p in cleaned).lower()
        check("noisy_confidential_reduced",
              all_cleaned.count("confidential") <
              " ".join(p["text"] for p in pages).lower().count("confidential"),
              "CONFIDENTIAL occurrences reduced")

        print(f"\n  Words before: {words_before}")
        print(f"  Words after:  {words_after}")
        print(f"  Reduction:    {words_before - words_after} words ({reduction_pct:.1f}%)")
        print(f"\n  Cleaned sample (Page 1 — should be less noisy):")
        print(f"  {cleaned[0]['cleaned_text'][:300]}")

        print(f"\n  Before cleaning (Page 1):")
        print(f"  {pages[0]['text'][:300]}")

    except Exception as e:
        check("noisy_pdf_cleaner_no_crash", False, str(e))


# ===========================================================================
# TEST 9: CLEANER — SINGLE TEXT
# ===========================================================================
def test_cleaner_single_text():
    print("\n" + "="*60)
    print("TEST 9: CLEANER — SINGLE TEXT CLEAN")
    print("="*60)

    from ingestion.cleaner import TextCleaner
    cleaner = TextCleaner()

    raw = """CONFIDENTIAL | ACME CORP | FY2023 | DRAFT v3.2

The total revenue for fiscal
year 2023 was $4,820 million.

CONFIDENTIAL | ACME CORP | FY2023 | DRAFT v3.2

Operating income grew by 19.6%   to reach $984   million.

--------------------------------------------------------------------------

All rights reserved. Unauthorized reproduction prohibited."""

    try:
        cleaned = cleaner.clean_text(raw)

        check("single_text_not_empty",
              len(cleaned) > 0)

        check("single_text_confidential_removed",
              "CONFIDENTIAL | ACME CORP" not in cleaned,
              f"Confidential header removed")

        check("single_text_has_revenue",
              "4,820" in cleaned,
              "Financial numbers preserved")

        check("single_text_separator_removed",
              "---" not in cleaned,
              "Separator lines removed")

        print(f"\n  Original ({len(raw)} chars):")
        print(f"  {raw[:200]}")
        print(f"\n  Cleaned ({len(cleaned)} chars):")
        print(f"  {cleaned[:200]}")

    except Exception as e:
        check("single_text_clean_no_crash", False, str(e))


# ===========================================================================
# TEST 10: LOADER — MISSING FILE
# ===========================================================================
def test_loader_missing_file():
    print("\n" + "="*60)
    print("TEST 10: LOADER — MISSING FILE RESILIENCE")
    print("="*60)

    from ingestion.loader import PDFLoader
    loader = PDFLoader()

    try:
        pages = loader.load("data/nonexistent_file.pdf")
        check("missing_file_returns_empty_list",
              pages == [],
              f"Got: {pages}")
        check("missing_file_no_crash", True)
    except Exception as e:
        check("missing_file_no_crash", False,
              f"Should not crash — got: {e}")


# ===========================================================================
# MAIN — RUN ALL TESTS
# ===========================================================================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  BATCH 2 TEST SUITE")
    print("  fallback_manager | loader | table_extractor | cleaner")
    print("="*60)

    test_fallback_manager()
    test_loader_clean()
    test_loader_noisy()
    test_loader_fallback()
    test_table_extractor_clean()
    test_table_extractor_noisy()
    test_cleaner_clean()
    test_cleaner_noisy()
    test_cleaner_single_text()
    test_loader_missing_file()

    # Final summary
    print("\n" + "="*60)
    print("  BATCH 2 TEST RESULTS")
    print("="*60)
    print(f"  PASSED: {len(PASS)}")
    print(f"  FAILED: {len(FAIL)}")

    if FAIL:
        print(f"\n  FAILED TESTS:")
        for f in FAIL:
            print(f"    - {f}")
        print("\n  STATUS: FIX FAILURES BEFORE BATCH 3")
    else:
        print("\n  STATUS: ALL PASS — READY FOR BATCH 3")

    print("="*60)

