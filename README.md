<div align="center">

# Financial Report Analyzer

**From long financial PDFs to answers you can trace back to the source.**

An interactive financial document intelligence application combining retrieval-augmented generation (RAG), deterministic financial table analysis and page-level citations.

[![Open live application](https://img.shields.io/badge/OPEN%20LIVE%20APPLICATION-Streamlit-6D4AD6?style=for-the-badge&logo=streamlit&logoColor=white)](https://financial-report-analyzer-cuwt4zgmy7gm8zdpw7h5xn.streamlit.app/)

[![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CI](https://github.com/Rathod-31/financial-report-analyzer/actions/workflows/financial-analyzer-ci.yml/badge.svg)](https://github.com/Rathod-31/financial-report-analyzer/actions/workflows/financial-analyzer-ci.yml)
[![License MIT](https://img.shields.io/badge/License-MIT-8B5CF6)](LICENSE)

[**Launch the demo**](https://financial-report-analyzer-cuwt4zgmy7gm8zdpw7h5xn.streamlit.app/) · [Features](#key-capabilities) · [Architecture](#architecture) · [Local setup](#local-setup) · [Validation](#validation)

[![Live Financial Report Analyzer — revenue comparison with source evidence from PDF page 2](docs/screenshots/live-comparison.jpg)](https://financial-report-analyzer-cuwt4zgmy7gm8zdpw7h5xn.streamlit.app/)

*Actual deployed application. Click the screenshot or the Live Application button to open it.*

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

**[Open Financial Report Analyzer](https://financial-report-analyzer-cuwt4zgmy7gm8zdpw7h5xn.streamlit.app/)** — no API key or sample upload needed.

1. Select **Try sample report** on the overview screen.
2. Ask **Compare revenue in 2022 vs 2023** or choose one of the quick questions.
3. Expand **Source evidence** to inspect the PDF page and original table row.

[![Live application overview with the included sample report and document-analysis entry point](docs/screenshots/live-landing.jpg)](https://financial-report-analyzer-cuwt4zgmy7gm8zdpw7h5xn.streamlit.app/)

*Live app overview — click the image to launch the application. Screenshots show the deployed Streamlit app, not mockups.*

### Example results

Verified with the included [synthetic RetailPlus FY2023 report](data/retailplus_2023.pdf). These figures are demonstration data, not real-company financial disclosures.

| Question | Result |
|---|---|
| What was total revenue in 2023? | **$28,500 million** · PDF page 2 |
| What was net income in 2023? | **$850 million** · PDF page 2 |
| Compare revenue in 2022 vs 2023 | $27,200m → $28,500m · **+4.78%** · PDF page 2 |
| What are the major risk factors? | Relevant report evidence; optional evidence-checked AI synthesis |
| What was Apple's revenue in 2023? | Insufficient evidence; no unsupported figure is returned |

## Key capabilities

- **PDF ingestion:** PDFPlumber text and table extraction, PyPDF text fallback, size and page limits, clear errors for unextractable files.
- **Hybrid retrieval:** BM25 keyword ranking and local TF-IDF vector similarity with reciprocal rank fusion; optional BGE embeddings, Qdrant in-memory vector retrieval and BGE cross-encoder reranking.
- **Financial table intelligence:** Keep each row with its column headers, find exact year-specific values, preserve source units, and calculate supported year-over-year changes using decimal arithmetic.
- **Grounded AI:** Optional Groq models with failover, literal source-quote and numeric-token checks, and explicitly labelled retrieved-evidence fallback when cloud inference is disabled or unavailable.
- **Session isolation:** Each visitor has a separate document store and chat; uploaded report bytes are parsed in memory, not a global shared disk index. No application file logs containing report content or query previews.
- **Professional UI:** Two views for project overview and document analysis, sample report, multi-report selection, quick questions, source excerpts and session reset.

## Architecture

```mermaid
flowchart TD
    A["PDF upload / bundled synthetic demo"] --> B["PDFPlumber · PyPDF fallback"]
    B --> C["Page text + structured table rows"]
    C --> D["Session-local document store"]
    Q["Natural-language question"] --> E{"Explicit metric and year?"}
    D --> E
    E -->|"Unambiguous table cells"| F["Deterministic lookup / comparison"]
    E -->|"General question"| G["BM25 + vector similarity"]
    D --> G
    G --> H["Reciprocal rank fusion"]
    H --> I["Optional BGE reranker"]
    I --> J{"Cloud AI enabled?"}
    J -->|"Yes"| K["Groq model failover"]
    K --> L["Quote, citation ID and number checks"]
    K -->|"Failure"| M["Labelled local evidence"]
    L -->|"Invalid"| M
    J -->|"No"| M
    F --> O["Answer with document and PDF page"]
    L -->|"Valid"| O
    M --> O
```

Cloud AI is **opt-in**. The default experience runs locally on the server with no API call. If a visitor enables cloud synthesis, the selected relevant excerpts and question may be transmitted to Groq.

## Technology stack

| Layer | Technology |
|---|---|
| Interface | Streamlit, custom dark theme |
| Document parsing | PDFPlumber, PyPDF |
| Local retrieval | BM25 (rank-bm25), scikit-learn TF-IDF cosine similarity, reciprocal rank fusion |
| Optional semantic retrieval | BAAI/bge-small-en-v1.5, in-memory Qdrant / cosine fallback, BAAI/bge-reranker-base |
| Optional LLM | Groq GPT-OSS 120B / GPT-OSS 20B; configurable model IDs |
| Verification | Exact table cells, source quotes, citation IDs, numerical-token validation |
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

**Verified baseline:** 19 regression and Streamlit smoke tests passed on Python 3.11 and 3.12 in [GitHub Actions](https://github.com/Rathod-31/financial-report-analyzer/actions/workflows/financial-analyzer-ci.yml). A separate browser smoke test also verified PDF upload, chat, document reset, and independent sessions. The suite uses the actual bundled synthetic PDF, independent document sessions, and mock provider responses. It tests exact revenue and net income, year comparisons, unsupported company/year/qualifier, conflicting cells, duplicate and invalid uploads, document limits, retrieval budget, actual quote/citation matching, unsupported generated numbers, fallback and Streamlit navigation/session isolation. Mock provider tests are not evidence that a deployed API key is valid.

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
- Exact lookups support common financial metrics and explicit fiscal-year table headers. For ambiguous multi-report questions select a specific report. More complex questions may yield retrieved evidence rather than a calculated or synthesized answer.
- Quote and numerical checks reduce unsupported output but cannot establish that every generated claim is correct. No zero-hallucination, accuracy or latency guarantee is made. Check the original report before using any figure.
- Session-local storage is suitable for a portfolio demo, not a substitute for authentication or a regulated financial data platform. Avoid confidential documents, particularly when cloud AI is enabled. Hosting and inference providers have their own data-handling policies.
- This is document analysis software, not investment advice.

## License and attribution

MIT — see [LICENSE](LICENSE). Original README author credit: **Vijay**.

