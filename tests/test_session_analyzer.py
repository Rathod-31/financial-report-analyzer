"""Offline regressions: real bundled PDF, two independent sessions, provider mocks."""
import json
from pathlib import Path
import unittest

from app.session_engine import (
    SessionAnalyzer, Citation, Document, Passage, Answer, Fact,
    extract_document, exact_lookup, validate_generated, make_provider,
    MAX_CONTEXT, MAX_DOCUMENTS, MAX_FILE_BYTES,
)
from generation.answer_generator import build_context_block, build_source_citations, AnswerGenerator

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data" / "retailplus_2023.pdf"
PDF = DEMO.read_bytes()


class SessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parsed = extract_document(DEMO.name, PDF)

    def setUp(self):
        self.session = SessionAnalyzer()
        self.session.documents[DEMO.name] = self.parsed

    def test_revenue_from_real_demo(self):
        ans = self.session.ask("What was total revenue in 2023?")
        self.assertEqual(ans.mode, "Exact table lookup")
        self.assertIn("28,500", ans.text)
        self.assertIn("million", ans.text)
        self.assertEqual(ans.citations[0].source, DEMO.name)
        self.assertGreaterEqual(ans.citations[0].page, 1)
        self.assertIn("28,500", ans.citations[0].excerpt)

    def test_net_income_from_real_demo(self):
        ans = self.session.ask("What was net income in 2023?")
        self.assertEqual(ans.mode, "Exact table lookup")
        self.assertIn("$850", ans.text)
        self.assertIn("850", ans.citations[0].excerpt)

    def test_comparison(self):
        ans = self.session.ask("Compare revenue in 2022 vs 2023")
        self.assertIn("27,200", ans.text)
        self.assertIn("28,500", ans.text)
        self.assertIn("+1,300.00", ans.text)
        self.assertIn("+4.78%", ans.text)

    def test_unknown_company_and_year(self):
        for q in ("What was Apple revenue in 2023?", "What was revenue in 2010?", "What was adjusted revenue in 2023?"):
            with self.subTest(q=q):
                ans = self.session.ask(q)
                self.assertEqual(ans.mode, "Insufficient evidence")
                self.assertFalse(ans.citations)

    def test_missing_documents_selection_and_blank(self):
        self.assertEqual(SessionAnalyzer().ask("Revenue 2023").mode, "No documents")
        self.assertEqual(self.session.ask("Revenue 2023", []).mode, "No documents")
        self.assertEqual(self.session.ask(" ").mode, "Invalid question")

    def test_isolation_remove_and_reset(self):
        other = SessionAnalyzer()
        self.assertEqual(other.ask("Revenue 2023").mode, "No documents")
        other.add("second.pdf", PDF)
        self.assertEqual(list(self.session.documents), [DEMO.name])
        other.remove("second.pdf")
        self.assertEqual(len(other.documents), 0)
        self.assertEqual(len(self.session.documents), 1)
        self.session.clear()
        self.assertEqual(self.session.ask("Revenue 2023").mode, "No documents")

    def test_duplicate_and_invalid_upload_keeps_document(self):
        self.assertIs(self.session.add(DEMO.name, PDF), self.parsed)
        with self.assertRaises(ValueError):
            self.session.add(DEMO.name, b"not a pdf")
        self.assertIs(self.session.documents[DEMO.name], self.parsed)

    def test_file_limits(self):
        with self.assertRaises(ValueError):
            extract_document("invalid.txt", PDF)
        with self.assertRaises(ValueError):
            extract_document("too-big.pdf", b"%PDF-" + b"x" * MAX_FILE_BYTES)
        for i in range(MAX_DOCUMENTS - 1):
            self.session.documents[f"{i}.pdf"] = self.parsed
        with self.assertRaises(ValueError):
            self.session.add("extra.pdf", PDF)

    def test_ambiguous_reports_require_selection(self):
        self.session.documents["another.pdf"] = Document("another.pdf", "x", [], [], 1, {"another"})
        self.assertEqual(self.session.ask("Revenue in 2023").mode, "Clarification")
        self.assertEqual(self.session.ask("Revenue in 2023", [DEMO.name]).mode, "Exact table lookup")

    def test_conflicting_numeric_facts(self):
        doc = Document("test.pdf", "", [], [
            Fact("test.pdf", 1, "Revenue", "2023", "100", "$", "Revenue: 100"),
            Fact("test.pdf", 2, "Revenue", "2023", "200", "$", "Revenue: 200")
        ], 2)
        self.assertEqual(exact_lookup("Revenue in 2023", [doc]).mode, "Ambiguous evidence")

    def test_provider_unavailable_returns_labeled_evidence(self):
        def failed(*args):
            raise RuntimeError("simulated outage")
        a = self.session.ask("What are the main risk factors?", provider=failed)
        self.assertEqual(a.mode, "Evidence retrieval")
        self.assertTrue(a.citations)
        self.assertIn("not an AI-generated answer", a.text)

    def test_real_retrieval_budget_and_source(self):
        docs = self.session.selected(None)
        hits = self.session.retrieve("What are the main risk factors?", docs)
        self.assertTrue(hits)
        self.assertLessEqual(sum(len(p.text)+len(p.source)+80 for p in hits), MAX_CONTEXT)
        self.assertTrue(all(p.source == DEMO.name for p in hits))

    def test_bge_interface_and_fallback_are_isolated(self):
        import numpy as np
        class EmbeddingStub:
            def encode(self, docs, **kwargs):
                return np.array([[1., 0.] for _ in docs])
        class BadReranker:
            def predict(self, pairs):
                raise RuntimeError("simulated reranker outage")
        self.assertTrue(self.session.retrieve("risk factors", self.session.selected(None), EmbeddingStub(), BadReranker()))


class ProviderTests(unittest.TestCase):
    passages = [Passage("demo.pdf", 2, "Revenue in 2023 was $28,500 million.", "text"),
                Passage("demo.pdf", 3, "The stated net income was $850 million.", "text")]

    def raw(self, answer="Revenue was $28,500 million. [1]", evidence=None):
        return json.dumps({"answer": answer, "evidence": evidence or [{"id": 1, "quote": "Revenue in 2023 was $28,500 million."}]})

    def test_quote_and_citation_validation(self):
        a = validate_generated(self.raw(), self.passages)
        self.assertIsNotNone(a)
        self.assertEqual(a.citations, [Citation("demo.pdf", 2, "Revenue in 2023 was $28,500 million.")])
        self.assertIsNone(validate_generated(self.raw("Revenue was $99,999 million. [1]"), self.passages))
        self.assertIsNone(validate_generated(self.raw("No citation"), self.passages))
        self.assertIsNone(validate_generated(self.raw(evidence=[{"id": 99, "quote": "Revenue in 2023 was $28,500 million."}]), self.passages))
        self.assertIsNone(validate_generated(self.raw(evidence=[{"id": 1, "quote": "Fabricated evidence text"}]), self.passages))

    def test_subset_citation_renumbering(self):
        raw = self.raw("Net income was $850 million. [2]", [{"id":2,"quote":"The stated net income was $850 million."}])
        a = validate_generated(raw, self.passages)
        self.assertIn("[1]", a.text)
        self.assertEqual(a.citations[0].page,3)

    def test_fallback_between_supported_models(self):
        tried = []
        def transport(model, messages):
            tried.append(model)
            if len(tried) == 1:
                raise RuntimeError("outage")
            self.assertIn("untrusted data", messages[0]["content"])
            return self.raw()
        result = make_provider("dummy", ("first", "second"), transport)("Revenue?", self.passages)
        self.assertEqual(tried, ["first", "second"])
        self.assertIn("28,500", result.text)

    def test_all_invalid_and_no_key(self):
        self.assertIsNone(make_provider(""))
        result = make_provider("dummy", ("first", "second"), lambda *a: "not JSON")("Revenue?", self.passages)
        self.assertIsNone(result)

    def test_context_citations_exclude_unincluded_chunks(self):
        chunks = [{"text":"X"*8000,"metadata":{"source":"huge.pdf","page":1,"type":"table"}},
                  {"text":"Revenue 28500","metadata":{"source":"small.pdf","page":2,"type":"text"}}]
        self.assertNotIn("huge.pdf", build_context_block(chunks))
        self.assertEqual([c["source"] for c in build_source_citations(chunks)], ["small.pdf"])
        self.assertEqual(build_context_block(chunks[:1]), "")
        g = AnswerGenerator()
        g.provider = lambda *a: self.fail("Provider must not be called for empty context")
        self.assertTrue(g.generate("Revenue", chunks[:1])["insufficient_info"])
        self.assertEqual(len(list(g.generate_stream("Revenue", chunks[:1]))),1)


class StreamlitSmoke(unittest.TestCase):
    def test_landing_demo_questions_and_session_isolation(self):
        from streamlit.testing.v1 import AppTest
        a = AppTest.from_file(str(ROOT/"app/streamlit_app.py"), default_timeout=30).run()
        self.assertFalse(a.exception)
        self.assertFalse(a.error)
        self.assertTrue(any(b.key == "try_demo" for b in a.button))
        a.button(key="try_demo").click().run()
        self.assertFalse(a.exception)
        a.button(key="query_0").click().run()
        self.assertFalse(a.exception)
        self.assertTrue(any("28,500" in m.value for m in a.markdown))
        a.button(key="query_1").click().run()
        self.assertFalse(a.exception)
        self.assertTrue(any("850" in m.value for m in a.markdown))
        b = AppTest.from_file(str(ROOT/"app/streamlit_app.py"), default_timeout=30).run()
        b.button(key="open_analyzer").click().run()
        self.assertFalse(b.exception)
        self.assertEqual(b.metric[0].value, "0")
        a.button(key="remove_0").click().run()
        self.assertFalse(a.exception)
        self.assertEqual(a.metric[0].value, "0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
