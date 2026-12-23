"""Financial Report Analyzer — public, session-isolated Streamlit UI."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time
import tomllib
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.session_engine import MAX_DOCUMENTS, MAX_FILE_BYTES, MODELS, SessionAnalyzer, make_provider

REPO = "https://github.com/Rathod-31/financial-report-analyzer"
DEMO = ROOT / "data" / "retailplus_2023.pdf"

st.set_page_config(page_title="Financial Report Analyzer", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
  .stApp { background: radial-gradient(ellipse at 10% 0%, #21183d 0%, #101326 48%, #0b1120 95%); color:#ecf0fc; }
  [data-testid="stHeader"] { background: transparent; }
  [data-testid="stSidebar"] { background:#111827; border-right:1px solid #293346; }
  .block-container { padding-top:2.5rem; max-width:1200px; }
  .hero { padding: 3rem 2.2rem; border: 1px solid #444073; border-radius: 22px;
    background:linear-gradient(125deg,#201a3d,#121d32); margin: 1.4rem 0; }
  .hero h1 { font-size:clamp(2.4rem,5vw,4rem); line-height:1.13; letter-spacing:-0.045em; margin:0.4em 0;
    color:#f7f5ff; }
  .hero p { max-width:44rem;font-size:1.1rem;color:#b9c6df;line-height:1.65;margin:0; }
  .kicker { color:#bca7ff; font-weight:700; letter-spacing:.08em; font-size:.76rem; }
  .feature { height:100%; min-height:145px; background:#151e33; border:1px solid #33415b;
    border-radius:14px; padding:1.15rem 1.2rem; }
  .feature h3 { color:#eceaff; font-size:1rem; margin:0 0 .5rem; padding:0; }
  .feature p { color:#b8c5dd; font-size:.92rem; margin:0;line-height:1.5; }
  [data-testid="stMetric"] { background:#151e33; border:1px solid #33415b; padding:1rem; border-radius:14px; }
  [data-testid="stChatMessage"] { background:#151e33; border:1px solid #2e3a53; border-radius:16px; margin:0.5rem 0; }
  .stButton button[kind="primary"] { background:#7951df; color:white; border:1px solid #9474f1; font-weight:650; }
  .stButton button, [data-testid="stLinkButton"] a { border-radius:10px; }
  .subtle { color:#a8b6d0; font-size:.88rem; }
</style>
""", unsafe_allow_html=True)

# Only immutable model objects may be process-cached; the document store,
# uploaded file bytes, retrieved passages and chat state are never cached.
def setting(name, default=""):
    value = os.getenv(name)
    if value:
        return value
    # Reading st.secrets when no file exists can emit a red error element in
    # Streamlit 1.40 even when caught. Read only configured local TOML files.
    for path in (ROOT / ".streamlit" / "secrets.toml", Path.home() / ".streamlit" / "secrets.toml"):
        try:
            with path.open("rb") as handle:
                value = tomllib.load(handle).get(name)
            if isinstance(value, (str, bool, int, float)):
                return str(value)
        except (OSError, ValueError):
            continue
    return default


@st.cache_resource(show_spinner=False)
def load_semantic_models():
    from sentence_transformers import SentenceTransformer, CrossEncoder
    # Model artifacts contain no uploaded data.
    return SentenceTransformer("BAAI/bge-small-en-v1.5"), CrossEncoder("BAAI/bge-reranker-base")


if "analyzer" not in st.session_state:
    st.session_state.analyzer = SessionAnalyzer()
    st.session_state.messages = []
    st.session_state.page = "landing"
    st.session_state.upload_epoch = 0
    st.session_state.flash = []
    st.session_state.selection = []

engine = st.session_state.analyzer
api_key = setting("GROQ_API_KEY")
models = tuple(m.strip() for m in setting("GROQ_MODELS", ",".join(MODELS)).split(",") if m.strip())
semantic_enabled = setting("ENABLE_SEMANTIC", "false").lower() in {"true", "1", "yes"}


def go_analysis():
    st.session_state.page = "analyzer"


def load_demo():
    try:
        doc = engine.add(DEMO.name, DEMO.read_bytes())
        st.session_state.selection = list(engine.documents)
        st.session_state.messages = []
        st.session_state.flash = [("success", "Synthetic RetailPlus report loaded. Try a revenue or net income question.")]
    except Exception:
        st.session_state.flash = [("error", "The bundled example report could not be loaded.")]
    go_analysis()


def landing():
    brand, github = st.columns([4, 1])
    with brand:
        st.markdown("**FINANCIAL REPORT ANALYZER**")
    with github:
        st.link_button("View on GitHub ↗", REPO, use_container_width=True)
    st.markdown("""
    <div class="hero"><div class="kicker">DOCUMENT INTELLIGENCE · RETRIEVAL-AUGMENTED GENERATION</div>
      <h1>Turn financial reports<br>into meaningful insights.</h1>
      <p>Upload annual reports, retrieve their evidence, and ask natural-language questions.
      Explore revenue, profitability and year-over-year performance with page-level citations.</p>
    </div>
    """, unsafe_allow_html=True)
    demo, own, detail = st.columns([1.35, 1.2, 2])
    with demo:
        st.button("Try sample report", key="try_demo", type="primary", use_container_width=True, on_click=load_demo)
    with own:
        st.button("Analyze your PDFs", key="open_analyzer", use_container_width=True, on_click=go_analysis)
    with detail:
        st.caption("No API key needed for the sample's exact table lookups and local evidence retrieval.")
    st.subheader("Built for explainable analysis")
    cols = st.columns(3)
    features = [
        ("01 · Hybrid search", "BM25 + vector similarity, fused to retrieve useful text and financial table rows."),
        ("02 · Grounded figures", "Exact year-labelled table cells, deterministic comparisons and visible source pages."),
        ("03 · Graceful fallback", "Optional Groq synthesis; transparent local evidence when AI is unavailable."),
    ]
    for col, (title, body) in zip(cols, features):
        with col:
            st.markdown(f'<div class="feature"><h3>{title}</h3><p>{body}</p></div>', unsafe_allow_html=True)
    st.divider()
    one, two = st.columns([1.2, 1])
    with one:
        st.subheader("Try these questions")
        st.markdown("- What was total revenue in 2023?\n- Compare net income in 2022 vs 2023.\n- What was the gross margin in 2023?\n- What are the main risk factors?")
    with two:
        st.subheader("How it works")
        st.markdown("1. Load a synthetic demo or upload a text-based PDF.\n2. Search page-local text and structured table rows.\n3. Review exact values or relevant excerpts, including source pages.")
    st.caption("Portfolio demo · Not investment advice · AI answers may be wrong; verify against original financial reports.")


def sidebar():
    with st.sidebar:
        st.markdown("### Financial Analyzer")
        if st.button("← Overview", use_container_width=True):
            st.session_state.page = "landing"
            st.rerun()
        st.divider()
        st.markdown("#### Source documents")
        st.caption("Session only · up to 5 PDFs · 10 MB each · 150 pages per file")
        files = st.file_uploader("Upload text-based PDF reports", type=["pdf"], accept_multiple_files=True, key=f"upload_{st.session_state.upload_epoch}")
        if st.button("Index selected PDFs", type="primary", disabled=not files, use_container_width=True):
            notices = []
            for f in files[:MAX_DOCUMENTS]:
                try:
                    if f.size > MAX_FILE_BYTES:
                        raise ValueError("PDF exceeds the 10 MB limit.")
                    doc = engine.add(f.name, f.getvalue())
                    notices.append(("success", f"Indexed {doc.name} · {doc.pages} pages"))
                    notices.extend(("warning", w) for w in doc.warnings[:3])
                except ValueError as exc:
                    notices.append(("error", f"Upload could not be indexed: {exc}"))
                except Exception:
                    notices.append(("error", "Upload failed. Check the PDF and try again."))
            if len(files) > MAX_DOCUMENTS:
                notices.append(("warning", "Only the first 5 selected files were processed."))
            st.session_state.selection = list(engine.documents)
            st.session_state.messages = []
            st.session_state.flash = notices
            st.session_state.upload_epoch += 1
            st.rerun()
        if st.button("Load synthetic demo", use_container_width=True, disabled=DEMO.name in engine.documents):
            load_demo()
            st.rerun()
        if engine.documents:
            for i, (name, doc) in enumerate(list(engine.documents.items())):
                c1, c2 = st.columns([4, 1])
                c1.text(name)
                c1.caption(f"{doc.pages} pages · {len(doc.passages)} indexed passages")
                if c2.button("×", key=f"remove_{i}", help="Remove this report from the session"):
                    engine.remove(name)
                    st.session_state.selection = [v for v in st.session_state.selection if v != name]
                    st.session_state.messages = []
                    st.session_state.upload_epoch += 1
                    st.rerun()
            if st.button("Clear session documents & chat", use_container_width=True):
                engine.clear()
                st.session_state.messages = []
                st.session_state.selection = []
                st.session_state.upload_epoch += 1
                st.rerun()
        st.divider()
        st.markdown("#### Answer settings")
        st.caption("Exact lookups and local retrieval work without an API key.")
        allow_ai = st.checkbox("Allow optional cloud AI synthesis", value=False, disabled=not bool(api_key),
            help="If enabled, your question and relevant excerpts may be sent to Groq. Do not enable for confidential reports.")
        if not api_key:
            st.info("Cloud AI not configured. Local evidence mode is ready.")
        else:
            st.caption("Cloud AI configured; provider availability is checked when a request is made.")
        use_semantic = st.checkbox("BGE semantic search + reranking", value=False, disabled=not semantic_enabled,
            help="Optional local embedding models can increase startup time and memory use.")
        st.caption("Documents and chat are held in this browser's server session, not a shared disk index. Closing/restarting the session removes access; service operators and optional providers may have their own policies.")
        return allow_ai, use_semantic


def render_answer(answer, elapsed=None):
    st.caption(answer.mode + (f" · {elapsed:.2f}s" if elapsed is not None else ""))
    if answer.mode == "Exact table lookup":
        st.markdown(answer.text.replace("$", r"\$"))
    else:
        # Treat arbitrary retrieved/model text as text, not embedded media or HTML.
        st.text(answer.text)
    if answer.citations:
        with st.expander(f"Source evidence ({len(answer.citations)})", expanded=answer.mode == "Exact table lookup"):
            for i, c in enumerate(answer.citations, 1):
                st.text(f"[{i}] {c.source} · PDF page {c.page}")
                st.text(c.excerpt)


def analyzer():
    allow_ai, use_semantic = sidebar()
    st.title("Financial Report Analyzer")
    st.caption("Research workspace / ask questions with traceable evidence")
    for level, message in st.session_state.flash:
        getattr(st, level)(message)
    st.session_state.flash = []
    docs = list(engine.documents.values())
    metrics = st.columns(3)
    metrics[0].metric("Reports", len(docs))
    metrics[1].metric("PDF pages", sum(d.pages for d in docs))
    metrics[2].metric("Indexed passages", sum(len(d.passages) for d in docs))
    if not docs:
        st.info("Load the sample report or upload a PDF from the sidebar to get started.")
        st.button("Load RetailPlus sample", type="primary", on_click=load_demo)
        return
    selection = st.multiselect("Search within", list(engine.documents), key="selection")
    if not selection:
        st.warning("Select at least one report.")
        return
    st.markdown("#### Quick questions")
    columns = st.columns(3)
    examples = ["What was total revenue in 2023?", "What was net income in 2023?", "Compare revenue in 2022 vs 2023"]
    question = None
    for i, q in enumerate(examples):
        with columns[i]:
            if st.button(q, key=f"query_{i}", use_container_width=True):
                question = q
    if st.session_state.messages:
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()
    for msg in st.session_state.messages:
        with st.chat_message("user"):
            st.write(msg["question"])
        with st.chat_message("assistant"):
            render_answer(msg["answer"], msg["elapsed"])
    entered = st.chat_input("Ask about your selected financial reports", max_chars=500)
    question = entered or question
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            start = time.monotonic()
            with st.spinner("Searching report evidence…"):
                embedder = reranker = None
                if use_semantic:
                    try:
                        embedder, reranker = load_semantic_models()
                    except Exception:
                        st.warning("Semantic models unavailable. Using local lexical + vector retrieval.")
                provider = make_provider(api_key, models) if allow_ai else None
                answer = engine.ask(question, selection, provider=provider, embedder=embedder, reranker=reranker)
            elapsed = time.monotonic() - start
            render_answer(answer, elapsed)
        st.session_state.messages.append({"question": question, "answer": answer, "elapsed": elapsed})


if st.session_state.page == "landing":
    landing()
else:
    analyzer()
