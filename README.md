<div align="center">

# Financial Report Analyzer

**From long financial PDFs to answers you can trace back to the source.**

An interactive financial analysis chatbot with automatic general/document question routing, multi-report comparison, retrieval-augmented generation (RAG), deterministic calculations and page-level citations.

[![Open live application](https://img.shields.io/badge/OPEN%20LIVE%20APPLICATION-Streamlit-6D4AD6?style=for-the-badge&logo=streamlit&logoColor=white)](https://financial-report-analyzer-cuwt4zgmy7gm8zdpw7h5xn.streamlit.app/)

[![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CI](https://github.com/Rathod-31/financial-report-analyzer/actions/workflows/financial-analyzer-ci.yml/badge.svg)](https://github.com/Rathod-31/financial-report-analyzer/actions/workflows/financial-analyzer-ci.yml)
[![License MIT](https://img.shields.io/badge/License-MIT-8B5CF6)](LICENSE)

[**Launch the demo**](https://financial-report-analyzer-cuwt4zgmy7gm8zdpw7h5xn.streamlit.app/) · [Features](#key-capabilities) · [Architecture](#architecture) · [Local setup](#local-setup) · [Validation](#validation)

[![Financial Report Analyzer — two-company revenue and net income comparison](docs/screenshots/multi-report-comparison.jpg)](https://financial-report-analyzer-cuwt4zgmy7gm8zdpw7h5xn.streamlit.app/)

*Current multi-report workspace captured from the tested local build. Click the screenshot or the Live Application button to open the deployment.*

</div>

## Project overview

Financial analysts often spend hours searching annual reports for revenue, profit, risk disclosures and year-over-year changes. A general-purpose AI chatbot may return plausible but unsupported numbers. This project tackles both problems by making financial PDFs searchable and returning answers with document names, page numbers and supporting excerpts.

| Business problem | Engineering solution |
|---|---|
| Finding the right figure in a long report | Structured table extraction with fiscal-year-aware lookup |
| Comparing metrics across years | Exact cell matching and decimal arithmetic |
| Finding explanatory passages | Hybrid keyword and vector retrieval with rank fusion |
| Unsupported or ungrounded AI responses | Citation and number checks, plus a labelled evidence fallback |

## Try the live demo

**[Open Financial Report Analyzer](https://financial-report-analyzer-cuwt4zgmy7gm8zdpw7h5xn.streamlit.app/)** — no user API key required. Start with general chat or analyze the bundled sample or your own reports.

1. Select **Try sample report** on the overview screen.
2. Ask **Compare revenue in 2022 vs 2023** or choose one of the quick questions.
3. Expand **Source evidence** to inspect the PDF page and original table row.

[![Live application overview with the included sample report and document-analysis entry point](docs/screenshots/current-landing.jpg)](https://financial-report-analyzer-cuwt4zgmy7gm8zdpw7h5xn.streamlit.app/)

*Live app overview — click the image to launch the application. Screenshot captured on the updated live Streamlit application, not a mockup.*

### General and multi-report chat

- **Auto** routes general explanations separately from report-specific questions.
- **Reports** restricts analysis to selected PDFs; upload up to five reports and compare companies, years, metrics and supported ratios.
- **General** answers without reading uploaded PDFs. The cloud model has no live market-data or web access.
- Ask a follow-up such as “And 2022?” after a company/metric/year question. Explicit source controls are available when automatic routing is ambiguous.
- AI assistant is selected when a server key is configured. Submitted questions and relevant excerpts (in report mode) are sent to Groq; use **Local only** to disable remote inference before asking. Local calculations and evidence retrieval remain available.

### Example results

Verified with the included [synthetic RetailPlus FY2023 report](data/retailplus_2023.pdf). These figures are demonstration data, not real-company financial disclosures.

| Question | Result |
|---|---|
| What was total revenue in 2023? | **$28,500 million** · PDF page 2 |
| What was net income in 2023? | **$850 million** · PDF page 2 |
| Compare revenue in 2022 vs 2023 | $27,200m → $28,500m · **+4.78%** · PDF page 2 |
| What are the major risk factors? | Evidence-checked AI synthesis or labelled relevant excerpts |
| Compare revenue and net income for TechCorp and RetailPlus in 2023 | Separately cited values for both companies (upload both included PDFs) |
| Explain working capital | General explanation, independent of report content |
| What was Apple's revenue in 2023? | Insufficient evidence; no unsupported figure is returned |

## Key capabilities

- **PDF ingestion:** PDFPlumber text and table extraction, PyPDF text fallback, size and page limits, clear errors for unextractable files.
- **Hybrid retrieval:** BM25 keyword ranking and local TF-IDF vector similarity with reciprocal rank fusion; balanced per-document ranking, query expansion, optional BGE embeddings and BGE cross-encoder reranking.
- **Financial table intelligence:** Keep each row with its column headers, find exact year-specific values for multiple metrics and reports, preserve source units, compare and rank like-for-like figures, and calculate supported ratios, working capital and year-over-year changes using decimal arithmetic.
- **Grounded AI:** Optional Groq models with failover, source-ID and numeric-token checks against original passages, and explicitly labelled retrieved-evidence fallback when cloud inference is disabled or unavailable.
- **Session isolation:** Each visitor has a separate document store and chat; uploaded report bytes are parsed in memory, not a global shared disk index. No application file logs containing report content or query previews.
- **Professional UI:** Overview and chat views, general chat without PDF upload, Auto/Reports/General source controls, multi-report selection, suggestions, source excerpts and session reset.

## Architecture

```mermaid
flowchart TD
    Q["Question + bounded follow-up context"] --> R{"Auto / Reports / General"}
    R -->|General| G["General AI · no report content"]
    R -->|Reports| S["Selected session-local PDFs"]
    S --> E{"Supported exact table lookup or calculation?"}
    E -->|Yes| T["Multi-report & multi-metric analysis"]
    E -->|No| H["BM25 + TF-IDF · per-report rank fusion"]
    H --> L{"AI available?"}
    L -->|Yes| A["Groq synthesis · citation/quote/number checks"]
    L -->|No or failure| F["Labelled local source excerpts"]
    A -->|Invalid response| F
    A -->|Validated| C["Document answer with page evidence"]
    T --> C
    F --> C
    G --> B["General answer · no PDF citations"]
```

Cloud AI is available in **AI assistant** mode when the server key is configured; the UI discloses that asking a question sends that question and relevant report excerpts to Groq. General AI receives no document context. Uploading by itself does not call Groq. Choose **Local only** before asking to keep analysis local to the app server.

## Technology stack

| Layer | Technology |
|---|---|
| Interface | Streamlit, custom dark theme |
| Document parsing | PDFPlumber, PyPDF |
| Local retrieval | BM25 (rank-bm25), scikit-learn TF-IDF cosine similarity, reciprocal rank fusion |
| Optional semantic retrieval | BAAI/bge-small-en-v1.5, in-process cosine similarity, BAAI/bge-reranker-base |
| Optional LLM | Groq GPT-OSS 120B / GPT-OSS 20B; configurable model IDs |
| Verification | Exact table cells, original source passages, citation IDs, numerical-token validation |
| Testing | Python unittest, Streamlit AppTest, GitHub Actions workflow |

## Local setup

Prerequisite: Python 3.11 or 3.12.

```bash
git clone https://github.com/Rathod-31/financial-report-analyzer.git
cd financial-report-analyzer
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Optional cloud synthesis: set `GROQ_API_KEY` as an environment variable or in **your private** `.streamlit/secrets.toml`. Set `GROQ_MODELS` to a comma-separated list of supported models if needed. Never commit secret files or keys. On Streamlit Community Cloud, use the app's Settings → Secrets interface. The demo and local evidence retrieval work without credentials.

Optional semantic retrieval:

```bash
python -m pip install -r requirements-semantic.txt
# Set ENABLE_SEMANTIC=true in the environment or Streamlit secrets
streamlit run app/streamlit_app.py
```

Enable the BGE option in the sidebar. The first run downloads embedding/reranking models; this can be resource-intensive on free hosting. The default lightweight path avoids that dependency.

## Validation

Run the assertion-based regression and Streamlit smoke tests:

```bash
python -m unittest discover -s tests -p test_session_analyzer.py -v
```

**Regression suite:** [GitHub Actions](https://github.com/Rathod-31/financial-report-analyzer/actions/workflows/financial-analyzer-ci.yml) runs the tests on Python 3.11 and 3.12. It covers independent sessions, two- and three-document comparison, previously unseen synthetic PDFs, multiple metrics, contextual follow-ups, general/document routing, provider isolation, and source evidence. The suite uses the actual bundled synthetic PDF, independent document sessions, and mock provider responses. It tests exact revenue and net income, year comparisons, unsupported company/year/qualifier, conflicting cells, duplicate and invalid uploads, document limits, retrieval budget, actual quote/citation matching, unsupported generated numbers, fallback and Streamlit navigation/session isolation. Mock provider tests are not evidence that a deployed API key is valid.

## Repository structure

```
app/
  streamlit_app.py     # Public web interface
  session_engine.py    # Session-scoped ingestion, retrieval and generation
data/                 # Synthetic demonstration PDFs
generation/           # Compatibility adapter for legacy local experiments
ingestion/            # Original experimental document processing modules
indexing/             # Original experimental persistent vector / BM25 modules
retrieval/            # Original experimental retrieval and reranking
tests/                # Regression suite and original experimental scripts
docs/screenshots/     # Live and local application captures
.streamlit/           # Theme and upload configuration
.github/workflows/    # Automated regression checks
```

The original persistent experimental modules are retained for local study; they are **not** used by the public deployment. Do not expose the legacy persistent pipeline as a shared service.

## Limitations

- Text-based PDFs only; image-only scans require OCR before upload. Reports with unusual table layouts, conflicting cells or missing units may require manual inspection.
- Exact lookups support common financial metrics and explicitly year-labelled tables. Figures with conflicting units, absent periods, non-standard tables, or unsupported computations may be incomplete. Use Reports mode and select specific sources when intent is ambiguous. General AI is not a live market-data service.
- Source-ID and numerical checks reduce unsupported output but cannot establish that every generated claim is correct. No zero-hallucination, accuracy or latency guarantee is made. Check the original report before using any figure.
- Session-local storage is suitable for a portfolio demo, not a substitute for authentication or a regulated financial data platform. Avoid confidential documents, particularly when AI assistant mode is selected. Hosting and inference providers have their own data-handling policies.
- This is document analysis software, not investment advice.

## License and attribution

MIT — see [LICENSE](LICENSE). Original README author credit: **Vijay**.

