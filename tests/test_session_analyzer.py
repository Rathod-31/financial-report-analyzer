"""Offline regressions: real bundled PDF, two independent sessions, provider mocks."""
import json
from pathlib import Path
import unittest

from app.session_engine import (
    SessionAnalyzer, Citation, Document, Passage, Answer, Fact,
    extract_document, exact_lookup, validate_generated, make_provider,
    MAX_CONTEXT, MAX_DOCUMENTS, MAX_FILE_BYTES, make_general_provider,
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

    def test_multiple_reports_with_missing_cells(self):
        self.session.documents["another.pdf"] = Document("another.pdf", "x", [], [], 1, {"another"})
        multi=self.session.ask("Revenue in 2023")
        self.assertEqual(multi.mode,"Exact table lookup")
        self.assertIn("another.pdf",multi.text)
        self.assertIn("not found",multi.text)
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


class RealMultiReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session=SessionAnalyzer()
        for name in ("retailplus_2023.pdf","techcorp_2023.pdf","pharma_inc_2023.pdf"):
            p=ROOT/"data"/name
            cls.session.add(name,p.read_bytes())
    def test_multi_company_multi_metric(self):
        a=self.session.ask("Compare revenue and net income for TechCorp and RetailPlus in 2023")
        self.assertEqual(a.mode,"Exact table lookup")
        for value in ("28,500","12,500","2,450","850"):
            self.assertIn(value,a.text)
        self.assertEqual({c.source for c in a.citations},{"retailplus_2023.pdf","techcorp_2023.pdf"})
        self.assertIn("Absolute gap",a.text)
    def test_highest_company(self):
        a=self.session.ask("Which company had highest revenue in 2023?")
        self.assertIn("descending",a.text)
        self.assertIn("28,500",a.text)
        self.assertEqual(len({c.source for c in a.citations}),3)
    def test_company_possessive_and_derived_ratio(self):
        a=self.session.ask("What was TechCorp's operating income in 2023?")
        self.assertIn("3,562",a.text)
        self.assertEqual({c.source for c in a.citations},{"techcorp_2023.pdf"})
        a=self.session.ask("Calculate working capital and current ratio for TechCorp in 2023")
        self.assertIn("4,160.00",a.text)
        self.assertIn("2.28",a.text)
        self.assertEqual({c.page for c in a.citations},{4})
    def test_general_no_documents_and_isolation(self):
        e=SessionAnalyzer()
        called=[]
        def general(q):
            called.append(q)
            return Answer("General answer","General AI",scope="General")
        for engine in (e,self.session):
            a=engine.ask("Explain working capital in simple words", general_provider=general,
                        provider=lambda *a:self.fail("General question leaked to PDF provider"))
            self.assertEqual(a.scope,"General")
            self.assertFalse(a.citations)
        self.assertEqual(len(called),2)
        self.assertIn("current assets minus current liabilities",e.ask("Explain working capital").text)
    def test_explicit_report_scope_and_general_override(self):
        a=self.session.ask("What was the revenue in 2023?",scope="General",
                           general_provider=lambda q:Answer("General only","General AI",scope="General"))
        self.assertEqual(a.scope,"General")
        self.assertEqual(self.session.ask("What was revenue in 2023?",[],scope="Reports").mode,"No documents")
    def test_multi_report_narrative_context_balanced(self):
        seen=[]
        def provider(q,passages):
            seen.extend(passages)
            return Answer("Mock answer","AI-assisted • evidence checked",[Citation(passages[0].source,passages[0].page,passages[0].text)])
        a=self.session.ask("Summarize each report",provider=provider)
        self.assertEqual(a.mode,"AI-assisted • evidence checked")
        self.assertEqual(len({p.source for p in seen}),3)
        self.assertLessEqual(sum(len(p.source)+len(p.text)+80 for p in seen),MAX_CONTEXT)
        a=self.session.ask("What were the major business challenges and future plans?",scope="Reports")
        self.assertEqual(a.mode,"Evidence retrieval")
        self.assertEqual(len({p.source for p in a.citations}),3)
    def test_follow_up_inherits_year_metric_and_company(self):
        a=self.session.ask("What was TechCorp revenue in 2023?")
        self.assertIn("12,500",a.text)
        h=[{"question":"What was TechCorp revenue in 2023?","scope":a.scope,"resolved_question":a.resolved_question}]
        b=self.session.ask("And 2022?",history=h)
        self.assertIn("10,800",b.text)
        self.assertEqual({c.source for c in b.citations},{"techcorp_2023.pdf"})
    def test_general_provider_never_receives_document_history(self):
        seen=[]
        def transport(model,messages):
            seen.extend(messages)
            return "EBITDA is a financial measure."
        g=make_general_provider("dummy",("mock",),transport)
        a=g("What is EBITDA?",[{"scope":"Reports","question":"SECRET DOCUMENT","answer_text":"PRIVATE"}])
        self.assertEqual(a.scope,"General")
        self.assertNotIn("SECRET DOCUMENT",str(seen))
        self.assertNotIn("PRIVATE",str(seen))
    def test_unsupported_company_still_declines(self):
        a=self.session.ask("What was Apple's revenue in 2023?")
        self.assertEqual(a.mode,"Insufficient evidence")
        self.assertFalse(a.citations)


class NovelPDFTests(unittest.TestCase):
    def test_unseen_pdf_pair_with_custom_values_and_narrative(self):
        from io import BytesIO
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib import colors
        def pdf(company, revenue, debt, narrative):
            buf=BytesIO()
            styles=getSampleStyleSheet()
            t=Table([["Metric (USD million)","FY 2024","FY 2023"],
                     ["Total Revenue",str(revenue),str(revenue-20)],
                     ["Long-term Debt",str(debt),str(debt+10)]])
            t.setStyle(TableStyle([("GRID",(0,0),(-1,-1),1,colors.black)]))
            SimpleDocTemplate(buf).build([Paragraph(company,styles["Title"]),t,Paragraph(narrative,styles["BodyText"])])
            return buf.getvalue()
        e=SessionAnalyzer()
        e.add("Orchid_2024.pdf",pdf("Orchid Manufacturing",310,25,"Orchid prioritizes battery recycling and supplier diversification to mitigate raw material scarcity."))
        e.add("Juniper_2024.pdf",pdf("Juniper Distribution",470,55,"Juniper is expanding warehouse automation to reduce delivery lead times."))
        a=e.ask("Compare revenue and long term debt in 2024 for Orchid and Juniper")
        self.assertEqual(a.mode,"Exact table lookup")
        for n in ("310","470","25","55"):
            self.assertIn(n,a.text)
        self.assertEqual({c.source for c in a.citations},{"Orchid_2024.pdf","Juniper_2024.pdf"})
        b=e.ask("How does Orchid address raw material scarcity?",scope="Reports")
        self.assertTrue(any("battery recycling" in c.excerpt for c in b.citations))
        self.assertTrue(all(c.source=="Orchid_2024.pdf" for c in b.citations))
        c=e.ask("What is the company's strategy?",scope="Auto")
        self.assertNotIn("General",c.mode)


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

    def test_id_only_protocol_uses_actual_evidence_and_validates_numbers(self):
        raw=json.dumps({"answer":"Revenue and income were $28,500 and $850 million. [1, 2]","evidence":[1,2]})
        result=validate_generated(raw,self.passages)
        self.assertIsNotNone(result)
        self.assertEqual(result.citations[0].excerpt,self.passages[0].text)
        wrong=json.dumps({"answer":"Revenue was $99,999 million. [1]","evidence":[1]})
        self.assertIsNone(validate_generated(wrong,self.passages))
        wrong=json.dumps({"answer":"Revenue was $28,500 million. [2]","evidence":[2]})
        self.assertIsNone(validate_generated(wrong,self.passages))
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


class DocumentChatTests(unittest.TestCase):
    def setUp(self):
        self.engine = SessionAnalyzer()
        self.add("alex_resume.pdf", "Alex Doe | +91 98765 43210 | alex@example.org",
                 "Skills: Python and SQL", "Education: BEng")

    def add(self, name, *lines):
        from reportlab.pdfgen.canvas import Canvas
        from io import BytesIO
        buf = BytesIO()
        canvas = Canvas(buf)
        for i, line in enumerate(lines):
            canvas.drawString(55, 700 - i * 22, line)
        canvas.save()
        self.engine.add(name, buf.getvalue())

    def test_direct_contact_requests_stay_local(self):
        from unittest.mock import Mock
        cloud = Mock()
        for q in ["phone number", "What is my mobile number?", "contact no batao", "resume ka phone number kya hai?"]:
            a = self.engine.ask(q, provider=cloud, general_provider=cloud)
            self.assertIn("+91 98765 43210", a.text)
            self.assertEqual(a.citations, [Citation("alex_resume.pdf", 1, "+91 98765 43210")])
            self.assertNotIn("alex@", a.text)
        cloud.assert_not_called()

    def test_contact_details_and_pdf_selection(self):
        self.add("jane.pdf", "Jane Roe", "Phone: (202) 555-0142", "Email: jane@example.org")
        a = self.engine.ask("contact details", ["jane.pdf"])
        self.assertIn("(202) 555-0142", a.text)
        self.assertIn("jane@example.org", a.text)
        self.assertNotIn("alex", a.text)
        self.assertEqual(self.engine.ask("What is Alex's email?").citations[0].excerpt, "alex@example.org")
        self.assertEqual(len(self.engine.ask("phone numbers").citations), 2)

    def test_missing_phone(self):
        self.add("invoice.pdf", "Invoice: 9876543210", "Date: 2025-01-02", "billing@example.org")
        a = self.engine.ask("phone number", ["invoice.pdf"])
        self.assertFalse(a.citations)
        self.assertIn("not found", a.text)

    def test_nonfinancial_pdf(self):
        self.add("lease.pdf", "Notice period: thirty days", "Rent is due on Monday.")
        for q, expected in [("What is the notice period?", "thirty days"),
                            ("What are my skills?", "Python"), ("Summarize this resume", "BEng"),
                            ("What are the key points?", "Monday")]:
            a = self.engine.ask(q)
            self.assertEqual(a.scope, "Reports")
            self.assertIn(expected, a.text)

    def test_resume_chat_ui(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT/"app/streamlit_app.py"), default_timeout=30).run()
        app.session_state["analyzer"] = self.engine
        app.session_state["selection"] = ["alex_resume.pdf"]
        app.button(key="open_analyzer").click().run()
        app.chat_input[0].set_value("What is my phone number?").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("+91 98765 43210" in t.value for t in app.text))
        self.assertTrue(any("alex_resume.pdf · PDF page 1" in t.value for t in app.text))

    def test_general_remains_independent(self):
        for q, scope in [("phone number", "General"), ("What is a mobile phone?", "Auto"),
                         ("Explain Python", "Auto")]:
            a = self.engine.ask(q, scope=scope)
            self.assertEqual(a.scope, "General")
            self.assertFalse(a.citations)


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
        self.assertTrue(b.chat_input)
        b.chat_input[0].set_value("Explain working capital").run()
        self.assertFalse(b.exception)
        self.assertTrue(any("current assets minus current liabilities" in t.value for t in b.text))
        a.button(key="remove_0").click().run()
        self.assertFalse(a.exception)
        self.assertEqual(a.metric[0].value, "0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
