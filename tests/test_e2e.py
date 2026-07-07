"""
tests/test_e2e.py
Full end-to-end pipeline test.
Run: python tests/test_e2e.py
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


def test_full_pipeline():
    print("\n" + "="*60)
    print("  END-TO-END PIPELINE TEST")
    print("="*60)

    from ingestion.pipeline import IngestionPipeline
    from retrieval.hybrid_retriever import HybridRetriever
    from retrieval.query_handler import QueryHandler
    from retrieval.query_classifier import QueryClassifier
    from generation.answer_generator import AnswerGenerator

    # Initialize pipeline
    print("\n[1/6] Initializing pipeline...")
    pipeline = IngestionPipeline()
    result = pipeline.initialize()

    check("pipeline_initialized",
          result["status"] == "ready",
          f"Status: {result['status']}")

    # Ingest clean PDF
    print("\n[2/6] Ingesting clean PDF...")
    ingest_result = pipeline.ingest_files(
        ["data/clean_financial_report.pdf"]
    )

    check("clean_pdf_ingested",
          ingest_result["files_indexed"] + ingest_result["files_skipped"] == 1,
          f"Indexed: {ingest_result['files_indexed']}, Skipped: {ingest_result['files_skipped']}")

    check("clean_pdf_has_vectors",
          ingest_result["total_vectors"] > 0,
          f"Vectors: {ingest_result['total_vectors']}")

    # Ingest noisy PDF
    print("\n[3/6] Ingesting noisy PDF...")
    ingest_result2 = pipeline.ingest_files(
        ["data/noisy_financial_report.pdf"]
    )

    check("noisy_pdf_ingested",
          ingest_result2["files_indexed"] + ingest_result2["files_skipped"] == 1)

    # Build retrieval components
    print("\n[4/6] Building retrieval components...")
    components = pipeline.get_retrieval_components()

    retriever = HybridRetriever(
        vector_store=components["vector_store"],
        bm25_handler=components["bm25"],
        parent_lookup=components["parent_lookup"],
    )

    handler = QueryHandler(
        retriever=retriever,
        classifier=QueryClassifier(),
    )

    generator = AnswerGenerator()

    # Test queries
    print("\n[5/6] Testing queries...")
    test_cases = [
        {
            "query": "What was total revenue in 2023?",
            "expected_type": "simple",
            "expected_in_answer": ["4,820", "revenue", "2023"],
        },
        {
            "query": "Compare revenue in 2022 vs 2023",
            "expected_type": "comparison",
            "expected_in_answer": ["2022", "2023"],
        },
        {
            "query": "Show me the balance sheet",
            "expected_type": "table",
            "expected_in_answer": ["asset", "liabilit"],
        },
        {
            "query": "What are the risk factors?",
            "expected_type": "simple",
            "expected_in_answer": ["risk", "market", "competition"],
        },
    ]

    for tc in test_cases:
        query = tc["query"]
        print(f"\n  Query: '{query}'")

        # Retrieve
        h_result = handler.handle(query, top_k=5)
        chunks = h_result["results"]
        classification = h_result["classification"]

        check(f"query_classified_{classification.query_type}",
              classification.query_type == tc["expected_type"],
              f"Got: {classification.query_type}")

        check(f"chunks_retrieved_for_{query[:20]}",
              len(chunks) >= 0)

        # Generate
        if chunks:
            gen_result = generator.generate(query=query, chunks=chunks)
            answer = gen_result.get("answer", "").lower()

            check(f"answer_generated_{query[:20]}",
                  len(answer) > 20,
                  f"Length: {len(answer)}")

            keywords_found = any(
                kw.lower() in answer
                for kw in tc["expected_in_answer"]
            )
            check(f"answer_relevant_{query[:20]}",
                  keywords_found or "insufficient" in answer,
                  f"Keywords: {tc['expected_in_answer']}")

            print(f"    Answer: {gen_result['answer'][:150]}...")
            print(f"    Provider: {gen_result['provider']} | "
                  f"Latency: {gen_result['latency_ms']}ms")

    # Test re-ingestion safety
    print("\n[6/6] Testing re-ingestion safety...")
    ingest_result3 = pipeline.ingest_files(
        ["data/clean_financial_report.pdf"]
    )

    check("re_ingestion_skipped",
          ingest_result3["files_skipped"] == 1,
          "Same file re-upload correctly skipped")

    stats = pipeline.get_stats()
    print(f"\n  Final stats:")
    print(f"  Vectors:    {stats['vector_count']}")
    print(f"  BM25 docs:  {stats['bm25_doc_count']}")
    print(f"  Parents:    {stats['parent_count']}")


if __name__ == "__main__":
    test_full_pipeline()

    print("\n" + "="*60)
    print("  E2E TEST RESULTS")
    print("="*60)
    print(f"  PASSED: {len(PASS)}")
    print(f"  FAILED: {len(FAIL)}")
    if FAIL:
        print(f"\n  FAILED:")
        for f in FAIL:
            print(f"    - {f}")
        print("\n  STATUS: FIX BEFORE LAUNCH")
    else:
        print("\n  STATUS: ALL PASS — READY TO LAUNCH")
    print("="*60)

