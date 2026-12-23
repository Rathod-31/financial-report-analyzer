<div align="center">

# Financial Report Analyzer

**Evidence-first financial document intelligence**

Analyze annual reports and earnings statements with retrieval-augmented generation, structured financial table lookup and page-level source evidence.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://financial-report-analyzer-cuwt4zgmy7gm8zdpw7h5xn.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Regression tests](https://github.com/Rathod-31/financial-report-analyzer/actions/workflows/financial-analyzer-ci.yml/badge.svg)](https://github.com/Rathod-31/financial-report-analyzer/actions/workflows/financial-analyzer-ci.yml)
[![License](https://img.shields.io/badge/License-MIT-8B5CF6?style=for-the-badge)](LICENSE)

[Live application](https://financial-report-analyzer-cuwt4zgmy7gm8zdpw7h5xn.streamlit.app/) · [How it works](#architecture) · [Run locally](#local-setup) · [Tests](#validation) · [Limitations](#limitations)

</div>

## Project overview

Reading long financial PDFs is time-consuming and generic AI chatbots can produce unsupported figures. This project turns report content into searchable evidence, retrieves relevant passages and directly extracts numerical values from explicitly year-labelled financial tables. It can optionally synthesize answers with Groq and checks evidence citations before displaying them.

**Try it without an API key:** open the live app, click **Try sample report**, then ask “What was total revenue in 2023?” The bundled RetailPlus report is synthetic, not a real listed company's financial data.

## Demo

**Landing page**

![Financial Report Analyzer overview showing the demo and document analysis controls](docs/screenshots/landing.jpg)

**Analyzer workspace — exact revenue lookup with source evidence**

![Analyzer displaying the synthetic RetailPlus report and FY2023 revenue from PDF page 2](docs/screenshots/analyzer.jpg)

*Screenshots captured from the tested branch running locally with the actual bundled synthetic PDF.*

| Try asking | Expected result from the synthetic RetailPlus report |
|---|---|
| What was total revenue in 2023? | $28,500 million, with the source page |
| What was net income in 2023? | $850 million, with the source page |
| Compare revenue in 2022 vs 2023 | $27,200m → $28,500m; +$1,300m (+4.78%) |
| What was Apple's revenue in 2023? | Insufficient evidence; no answer invented |
| What are the main risk factors? | Relevant report excerpts, or optional evidence-checked AI synthesis |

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

The local suite passed 19 tests; a separate local browser smoke test also verified PDF upload, chat, document reset, and independent sessions. The suite uses the actual bundled synthetic PDF, independent document sessions, and mock provider responses. It tests exact revenue and net income, year comparisons, unsupported company/year/qualifier, conflicting cells, duplicate and invalid uploads, document limits, retrieval budget, actual quote/citation matching, unsupported generated numbers, fallback and Streamlit navigation/session isolation. Mock provider tests are not evidence that a deployed API key is valid.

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
docs/screenshots/     # Actual interface screenshots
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

