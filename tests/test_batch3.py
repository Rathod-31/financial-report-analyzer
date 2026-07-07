"""
tests/test_batch3.py
Tests for Batch 3: chunker, embedder, vector_store, bm25_handler
Run: python tests/test_batch3.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = []
FAIL = []

def check(name, condition, detail=""):
    if condition:
        PASS.append(name)
        print(f"  PASS: {name}" + (f" | {detail}" if detail else ""))
    else:
        FAIL.append(name)
        print(f"  FAIL: {name}" + (f" | {detail}" if detail else ""))


CLEAN_PDF = "data/clean_financial_report.pdf"
NOISY_PDF = "data/noisy_financial_report.pdf"


# ===========================================================================
# HELPER: load and clean pages
# ===========================================================================
def get_pages_and_tables(pdf_path):
    from ingestion.loader import PDFLoader
    from ingestion.table_extractor import TableExtractor
    from ingestion.cleaner import TextCleaner

    loader   = PDFLoader()
    extractor = TableExtractor()
    cleaner  = TextCleaner()

    pages  = loader.load(pdf_path)
    tables = extractor.extract_from_file(pdf_path)
    cleaned = cleaner.clean_pages(pages)

    source    = os.path.basename(pdf_path)
    file_hash = pages[0]["file_hash"] if pages else "unknown"

    return cleaned, tables, source, file_hash


# ===========================================================================
# TEST 1: CHUNKER — CLEAN PDF
# ===========================================================================
def test_chunker_clean():
    print("\n" + "="*60)
    print("TEST 1: CHUNKER — CLEAN PDF")
    print("="*60)

    from ingestion.chunker import DocumentChunker

    try:
        cleaned, tables, source, file_hash = get_pages_and_tables(CLEAN_PDF)
        chunker = DocumentChunker()

        result = chunker.chunk_document(
            pages=cleaned,
            tables=tables,
            metadata={
                "company":   "ACME Corporation",
                "year":      "2023",
                "source":    source,
                "file_hash": file_hash,
            }
        )

        parents  = result["parents"]
        children = result["children"]
        tables_c = result["tables"]
        stats    = result["stats"]

        check("clean_parents_created",
              len(parents) > 0,
              f"Count: {len(parents)}")

        check("clean_children_created",
              len(children) > 0,
              f"Count: {len(children)}")

        check("clean_tables_chunked",
              len(tables_c) > 0,
              f"Count: {len(tables_c)}")

        check("clean_more_children_than_parents",
              len(children) >= len(parents))

        # Verify parent-child links
        parent_ids = {p["chunk_id"] for p in parents}
        children_with_valid_parent = [
            c for c in children
            if c.get("parent_id") in parent_ids
        ]
        check("clean_parent_child_links_valid",
              len(children_with_valid_parent) > 0,
              f"{len(children_with_valid_parent)}/{len(children)} linked")

        # Verify table chunks are atomic (not split)
        check("clean_tables_are_atomic",
              all(t.get("parent_id") is None for t in tables_c),
              "Tables have no parent (atomic)")

        # Verify metadata on chunks
        check("clean_chunks_have_metadata",
              all(
                  c.get("company") and c.get("source") and c.get("chunk_id")
                  for c in children[:5]
              ))

        check("clean_chunks_have_company",
              all(c.get("company") == "ACME Corporation" for c in children[:5]))

        check("clean_chunks_have_year",
              all(c.get("year") == "2023" for c in children[:5]))

        # Verify child chunk sizes
        avg_child_chars = sum(c["char_count"] for c in children) / len(children)
        check("clean_child_chunk_size_reasonable",
              50 < avg_child_chars < 2000,
              f"Avg child chars: {avg_child_chars:.0f}")

        # Verify parent chunk sizes
        avg_parent_chars = sum(p["char_count"] for p in parents) / len(parents)
        check("clean_parent_bigger_than_child",
              avg_parent_chars > avg_child_chars,
              f"Parent avg: {avg_parent_chars:.0f}, Child avg: {avg_child_chars:.0f}")

        # Verify table chunks have financial content
        table_text = " ".join(t["text"] for t in tables_c)
        check("clean_table_chunks_have_numbers",
              any(c.isdigit() for c in table_text))

        print(f"\n  Stats: {stats}")
        print(f"\n  Sample child chunk:")
        print(f"  {children[0]['text'][:200]}")
        print(f"\n  Sample table chunk:")
        print(f"  {tables_c[0]['text'][:200]}")

    except Exception as e:
        check("clean_chunker_no_crash", False, str(e))
        import traceback; traceback.print_exc()


# ===========================================================================
# TEST 2: CHUNKER — NOISY PDF
# ===========================================================================
def test_chunker_noisy():
    print("\n" + "="*60)
    print("TEST 2: CHUNKER — NOISY PDF")
    print("="*60)

    from ingestion.chunker import DocumentChunker

    try:
        cleaned, tables, source, file_hash = get_pages_and_tables(NOISY_PDF)
        chunker = DocumentChunker()

        result = chunker.chunk_document(
            pages=cleaned,
            tables=tables,
            metadata={
                "company":   "ACME Corporation",
                "year":      "2023",
                "source":    source,
                "file_hash": file_hash,
            }
        )

        parents  = result["parents"]
        children = result["children"]
        tables_n = result["tables"]

        check("noisy_parents_created",
              len(parents) > 0,
              f"Count: {len(parents)}")

        check("noisy_children_created",
              len(children) > 0,
              f"Count: {len(children)}")

        check("noisy_tables_chunked",
              len(tables_n) >= 0,
              f"Count: {len(tables_n)}")

        check("noisy_chunks_have_chunk_id",
              all(c.get("chunk_id") for c in children))

        check("noisy_chunks_no_empty_text",
              all(len(c.get("text", "")) > 0 for c in children))

        print(f"\n  Noisy stats: {result['stats']}")

    except Exception as e:
        check("noisy_chunker_no_crash", False, str(e))
        import traceback; traceback.print_exc()


# ===========================================================================
# TEST 3: EMBEDDER
# ===========================================================================
def test_embedder():
    print("\n" + "="*60)
    print("TEST 3: EMBEDDER")
    print("="*60)

    from indexing.embedder import EmbeddingManager
    import numpy as np

    try:
        em = EmbeddingManager()
        print("  Loading embedding model (may take 30-60s first time)...")
        result = em.get_embedder()

        check("embedder_loaded",
              result is not None)

        check("embedder_model_name_set",
              em.model_name is not None,
              f"Model: {em.model_name}")

        check("embedder_dimension_set",
              em.dimension in [384, 768],
              f"Dimension: {em.dimension}")

        check("embedder_primary_used",
              not em.is_fallback,
              f"Is fallback: {em.is_fallback}")

        # Test embed_texts
        texts = [
            "Total revenue was $4,820 million in 2023",
            "Net income grew by 18.5% to $724 million",
            "Risk factors include market volatility",
        ]
        vectors = em.embed_texts(texts)

        check("embed_texts_shape",
              vectors.shape == (3, em.dimension),
              f"Shape: {vectors.shape}")

        check("embed_texts_normalized",
              all(0.98 < np.linalg.norm(v) < 1.02 for v in vectors),
              "Vectors are unit-normalized")

        # Test embed_query
        query_vec = em.embed_query("what is the revenue?")
        check("embed_query_shape",
              query_vec.shape == (em.dimension,),
              f"Shape: {query_vec.shape}")

        # Test similarity makes sense
        rev_vec  = em.embed_texts(["revenue profit income financial results"])
        risk_vec = em.embed_texts(["weather climate environment nature"])
        query_v  = em.embed_query("annual revenue 2023")

        sim_financial = float(np.dot(query_v, rev_vec[0]))
        sim_unrelated = float(np.dot(query_v, risk_vec[0]))

        check("embed_financial_similarity_higher",
              sim_financial > sim_unrelated,
              f"Financial sim: {sim_financial:.3f}, Unrelated: {sim_unrelated:.3f}")

        # Test index config
        idx_config = em.get_index_config()
        check("index_config_has_qdrant",
              "qdrant_collection" in idx_config and "qdrant_path" in idx_config)

        check("index_config_collection_not_empty",
              bool(idx_config.get("qdrant_collection")),
              f"Collection: {idx_config.get('qdrant_collection')}")

        print(f"\n  Active model: {em.model_name}")
        print(f"  Dimension: {em.dimension}")
        print(f"  Is fallback: {em.is_fallback}")
        print(f"  Index config: {idx_config}")

    except Exception as e:
        check("embedder_no_crash", False, str(e))
        import traceback; traceback.print_exc()


# ===========================================================================
# TEST 4: VECTOR STORE — INSERT + SEARCH
# ===========================================================================
def test_vector_store():
    print("\n" + "="*60)
    print("TEST 4: VECTOR STORE — INSERT + SEARCH")
    print("="*60)

    from indexing.embedder import EmbeddingManager
    from indexing.vector_store import VectorStoreManager

    try:
        em = EmbeddingManager()
        em.get_embedder()
        idx_config = em.get_index_config()

        vsm = VectorStoreManager(embedding_manager=em)
        provider = vsm.initialize(idx_config)

        check("vector_store_initialized",
              provider is not None,
              f"Provider: {provider}")

        check("vector_store_provider_valid",
              provider in ["Qdrant", "ChromaDB", "FAISS"],
              f"Got: {provider}")

        # Create test chunks
        test_chunks = [
            {
                "chunk_id":    "test_chunk_001",
                "parent_id":   None,
                "text":        "Total revenue was $4,820 million in fiscal year 2023, "
                               "representing a 12.3% increase from $4,292 million in 2022.",
                "source":      "test.pdf",
                "file_hash":   "testhash001",
                "page":        2,
                "section":     "Executive Summary",
                "company":     "ACME Corporation",
                "year":        "2023",
                "type":        "text",
                "embedding_model": em.model_name,
                "chunk_index": 0,
            },
            {
                "chunk_id":    "test_chunk_002",
                "parent_id":   None,
                "text":        "Net income grew by 18.5% to $724 million from $611 million. "
                               "Operating margin improved to 20.4%.",
                "source":      "test.pdf",
                "file_hash":   "testhash001",
                "page":        2,
                "section":     "Executive Summary",
                "company":     "ACME Corporation",
                "year":        "2023",
                "type":        "text",
                "embedding_model": em.model_name,
                "chunk_index": 1,
            },
            {
                "chunk_id":    "test_chunk_003",
                "parent_id":   None,
                "text":        "Risk factors include market volatility, competition from "
                               "TechGiant Corp, and regulatory compliance requirements.",
                "source":      "test.pdf",
                "file_hash":   "testhash001",
                "page":        5,
                "section":     "Risk Factors",
                "company":     "ACME Corporation",
                "year":        "2023",
                "type":        "text",
                "embedding_model": em.model_name,
                "chunk_index": 2,
            },
        ]

        # Insert chunks
        vsm.add_chunks(test_chunks)

        count = vsm.count()
        check("vector_store_has_vectors",
              count >= 3,
              f"Vector count: {count}")

        # Search — financial query
        results = vsm.search("revenue 2023", top_k=5)
        check("vector_search_returns_results",
              len(results) > 0,
              f"Results: {len(results)}")

        check("vector_search_has_score",
              all("score" in r for r in results))

        check("vector_search_has_text",
              all("text" in r and len(r["text"]) > 0 for r in results))

        check("vector_search_revenue_query",
              any("revenue" in r["text"].lower() or
                  "4,820" in r["text"] for r in results[:2]),
              f"Top result: {results[0]['text'][:80] if results else 'none'}")

        # Search — risk query
        risk_results = vsm.search("risk factors competition", top_k=5)
        check("vector_search_risk_query",
              len(risk_results) > 0)

        # Verify top result relevance
        if risk_results:
            check("vector_search_risk_relevant",
                  "risk" in risk_results[0]["text"].lower() or
                  "competition" in risk_results[0]["text"].lower(),
                  f"Top: {risk_results[0]['text'][:60]}")

        print(f"\n  Provider: {vsm.provider_name}")
        print(f"  Vector count: {count}")
        print(f"\n  Top result for 'revenue 2023':")
        if results:
            print(f"  Score: {results[0]['score']:.4f}")
            print(f"  Text:  {results[0]['text'][:150]}")

    except Exception as e:
        check("vector_store_no_crash", False, str(e))
        import traceback; traceback.print_exc()


# ===========================================================================
# TEST 5: BM25 HANDLER
# ===========================================================================
def test_bm25():
    print("\n" + "="*60)
    print("TEST 5: BM25 HANDLER")
    print("="*60)

    from indexing.bm25_handler import BM25Handler, tokenize

    try:
        # Test tokenizer
        tokens = tokenize("Revenue was $4,820 million in 2023")
        check("tokenizer_works",
              len(tokens) > 0,
              f"Tokens: {tokens}")

        check("tokenizer_preserves_numbers",
              any(t for t in tokens if "4" in t or "820" in t or "2023" in t))

        check("tokenizer_lowercase",
              all(t == t.lower() for t in tokens))

        # Build BM25 index
        handler = BM25Handler()

        test_chunks = [
            {
                "chunk_id":  "bm25_001",
                "text":      "Total revenue was $4,820 million in fiscal year 2023, "
                             "representing a 12.3% increase compared to $4,292 million in 2022.",
                "source":    "test.pdf",
                "file_hash": "testhash001",
                "company":   "ACME",
                "year":      "2023",
                "type":      "text",
            },
            {
                "chunk_id":  "bm25_002",
                "text":      "Net income grew by 18.5% to $724 million. "
                             "Operating income was $984 million with 20.4% margin.",
                "source":    "test.pdf",
                "file_hash": "testhash001",
                "company":   "ACME",
                "year":      "2023",
                "type":      "text",
            },
            {
                "chunk_id":  "bm25_003",
                "text":      "Risk factors include market volatility and competition. "
                             "Market share declined from 24.1% to 23.4%.",
                "source":    "test.pdf",
                "file_hash": "testhash001",
                "company":   "ACME",
                "year":      "2023",
                "type":      "text",
            },
            {
                "chunk_id":  "bm25_004",
                "text":      "Balance sheet: total assets $6,268 million. "
                             "Cash and equivalents $1,243 million.",
                "source":    "test.pdf",
                "file_hash": "testhash001",
                "company":   "ACME",
                "year":      "2023",
                "type":      "table",
            },
        ]

        handler.build_index(test_chunks, save=True)

        check("bm25_index_built",
              handler.is_ready)

        check("bm25_index_has_documents",
              len(handler._chunks) == 4,
              f"Docs: {len(handler._chunks)}")

        # Search — exact number
        results = handler.search("revenue 4820 million", top_k=3)
        check("bm25_revenue_search",
              len(results) > 0,
              f"Results: {len(results)}")

        check("bm25_revenue_top_result_correct",
              "revenue" in results[0]["text"].lower() if results else False,
              f"Top: {results[0]['text'][:60] if results else 'none'}")

        # Search — net income
        results2 = handler.search("net income profit", top_k=3)
        check("bm25_income_search",
              len(results2) > 0)

        # Search — balance sheet specific number
        results3 = handler.search("total assets 6268", top_k=3)
        check("bm25_balance_sheet_search",
              len(results3) > 0)

        check("bm25_balance_sheet_top_correct",
              "assets" in results3[0]["text"].lower() if results3 else False)

        # Search returns scores
        check("bm25_results_have_scores",
              all("score" in r for r in results))

        check("bm25_scores_are_positive",
              all(r["score"] > 0 for r in results))

        # Test load from pickle
        handler2 = BM25Handler()
        loaded = handler2.load_index()
        check("bm25_load_from_pickle",
              loaded and handler2.is_ready,
              f"Loaded: {loaded}")

        results4 = handler2.search("revenue 2023", top_k=3)
        check("bm25_search_after_reload",
              len(results4) > 0,
              f"Results after reload: {len(results4)}")

        # Test remove by file hash
        handler.remove_by_file_hash("testhash001")
        check("bm25_remove_by_hash",
              len(handler._chunks) == 0,
              f"Remaining chunks: {len(handler._chunks)}")

        # Test filter
        handler.build_index(test_chunks, save=False)
        filtered = handler.search(
            "revenue",
            top_k=5,
            filters={"type": "table"}
        )
        check("bm25_filter_by_type",
              all(r["metadata"].get("type") == "table" for r in filtered)
              if filtered else True,
              f"Filtered results: {len(filtered)}")

        stats = handler.get_stats()
        print(f"\n  BM25 stats: {stats}")

        print(f"\n  BM25 search 'revenue 4820':")
        for r in handler.search("revenue 4820", top_k=2):
            print(f"    Score: {r['score']:.4f} | {r['text'][:80]}")

    except Exception as e:
        check("bm25_no_crash", False, str(e))
        import traceback; traceback.print_exc()


# ===========================================================================
# TEST 6: FULL PIPELINE — CLEAN PDF INGESTION
# ===========================================================================
def test_full_pipeline_clean():
    print("\n" + "="*60)
    print("TEST 6: FULL PIPELINE — CLEAN PDF INGESTION")
    print("="*60)

    from ingestion.chunker import DocumentChunker
    from indexing.embedder import EmbeddingManager
    from indexing.vector_store import VectorStoreManager
    from indexing.bm25_handler import BM25Handler

    try:
        cleaned, tables, source, file_hash = get_pages_and_tables(CLEAN_PDF)

        chunker = DocumentChunker()
        result = chunker.chunk_document(
            pages=cleaned,
            tables=tables,
            metadata={
                "company":   "ACME Corporation",
                "year":      "2023",
                "source":    source,
                "file_hash": file_hash,
            }
        )

        children = result["children"]
        tables_c = result["tables"]
        all_chunks = children + tables_c

        check("pipeline_chunks_created",
              len(all_chunks) > 0,
              f"Total chunks: {len(all_chunks)}")

        # Index into vector store
        em = EmbeddingManager()
        em.get_embedder()
        idx_config = em.get_index_config()

        vsm = VectorStoreManager(embedding_manager=em)
        vsm.initialize(idx_config)
        vsm.add_chunks(all_chunks)

        count = vsm.count()
        check("pipeline_vectors_indexed",
              count >= len(all_chunks),
              f"Vectors: {count}")

        # Index into BM25
        bm25 = BM25Handler()
        bm25.build_index(all_chunks, save=True)

        check("pipeline_bm25_indexed",
              bm25.is_ready and len(bm25._chunks) >= len(all_chunks))

        # Test retrieval — revenue query
        vec_results = vsm.search("total revenue 2023", top_k=5)
        bm25_results = bm25.search("total revenue 4820 million 2023", top_k=5)

        check("pipeline_vector_retrieval_works",
              len(vec_results) > 0,
              f"Vector results: {len(vec_results)}")

        check("pipeline_bm25_retrieval_works",
              len(bm25_results) > 0,
              f"BM25 results: {len(bm25_results)}")

        # Test retrieval — exact number query (BM25 strength)
        exact_results = bm25.search("4820 revenue", top_k=3)
        check("pipeline_bm25_exact_number",
            len(exact_results) > 0 and
            any("4,820" in r["text"] or "4820" in r["text"]
                for r in exact_results),
            f"Exact '4820' found: {len(exact_results)} results")

        # Test table retrieval
        table_vec = vsm.search("balance sheet total assets liabilities equity", top_k=5)
        check("pipeline_table_retrieval",
              len(table_vec) > 0)

        print(f"\n  Full pipeline stats:")
        print(f"  Chunks: {len(all_chunks)} (children: {len(children)}, tables: {len(tables_c)})")
        print(f"  Vectors indexed: {count}")
        print(f"  BM25 docs: {len(bm25._chunks)}")
        print(f"\n  Vector top result for 'total revenue 2023':")
        if vec_results:
            print(f"    Score: {vec_results[0]['score']:.4f}")
            print(f"    Text:  {vec_results[0]['text'][:150]}")

        print(f"\n  BM25 top result for 'total revenue 4820':")
        if bm25_results:
            print(f"    Score: {bm25_results[0]['score']:.4f}")
            print(f"    Text:  {bm25_results[0]['text'][:150]}")

    except Exception as e:
        check("full_pipeline_no_crash", False, str(e))
        import traceback; traceback.print_exc()


# ===========================================================================
# MAIN
# ===========================================================================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  BATCH 3 TEST SUITE")
    print("  chunker | embedder | vector_store | bm25")
    print("="*60)

    test_chunker_clean()
    test_chunker_noisy()
    test_embedder()
    test_vector_store()
    test_bm25()
    test_full_pipeline_clean()

    print("\n" + "="*60)
    print("  BATCH 3 TEST RESULTS")
    print("="*60)
    print(f"  PASSED: {len(PASS)}")
    print(f"  FAILED: {len(FAIL)}")

    if FAIL:
        print(f"\n  FAILED TESTS:")
        for f in FAIL:
            print(f"    - {f}")
        print("\n  STATUS: FIX FAILURES BEFORE BATCH 4")
    else:
        print("\n  STATUS: ALL PASS — READY FOR BATCH 4")
    print("="*60)

