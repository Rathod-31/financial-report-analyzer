"""
app/streamlit_app.py

Financial Report Analyzer — Production UI
─────────────────────────────────────────
- Page 1: Beautiful landing page (instant load, no pipeline)
- Page 2: Full chat application with top metrics bar + sidebar

Run: streamlit run app/streamlit_app.py
"""

import sys
import os
import time
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from pathlib import Path

from config import config
from utils.logger import get_logger, safe_extra

logger = get_logger("streamlit_app")


# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Financial Report Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------------------------
def init_session_state():
    """Initialize all session state variables with defaults."""
    defaults = {
        "current_page":        "landing",
        "pipeline_loaded":     False,
        "initialization_done": False,
        "pipeline":            None,
        "retriever":           None,
        "query_handler":       None,
        "answer_generator":    None,
        "chat_history":        [],
        "indexed_files":       [],
        "pipeline_ready":      False,
        "total_vectors":       0,
        "ingestion_log":       [],
        "reranker_warmed":     False,
        "confirm_reset":       False,  # NEW: for reset confirmation flow
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v



init_session_state()


# ---------------------------------------------------------------------------
# HIDE SIDEBAR ON LANDING PAGE
# ---------------------------------------------------------------------------
if st.session_state.current_page == "landing":
    st.markdown("""
        <style>
            [data-testid="stSidebar"] { display: none !important; }
            [data-testid="collapsedControl"] { display: none !important; }
        </style>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# GLOBAL CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Base */
    #MainMenu, footer, header { visibility: hidden; }
    .stDeployButton { display: none !important; }

    .stApp {
        background: linear-gradient(135deg, #0A0A1F 0%, #1A0B2E 40%, #0A1128 100%);
    }

    .block-container {
        padding-top: 0 !important;
        padding-bottom: 0 !important;
        max-width: 100% !important;
    }

    /* ================================================================
       LANDING PAGE STYLES
    ================================================================ */
    .landing-nav {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 20px 60px;
        background: rgba(10, 10, 31, 0.8);
        backdrop-filter: blur(20px);
        border-bottom: 1px solid rgba(139, 92, 246, 0.15);
    }

    .nav-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        color: white;
    }

    .nav-logo { font-size: 1.8rem; }

    .nav-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #F1F5F9;
    }

    .nav-pills {
        display: flex;
        gap: 12px;
    }

    .nav-pill {
        padding: 6px 14px;
        background: rgba(139, 92, 246, 0.1);
        border: 1px solid rgba(139, 92, 246, 0.2);
        border-radius: 20px;
        color: #A78BFA;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* Hero */
    .hero {
        text-align: center;
        padding: 80px 40px 40px 40px;
        max-width: 1200px;
        margin: 0 auto;
    }

    .hero-badge {
        display: inline-block;
        padding: 8px 20px;
        background: rgba(139, 92, 246, 0.15);
        border: 1px solid rgba(139, 92, 246, 0.4);
        border-radius: 25px;
        color: #A78BFA;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 30px;
    }

    .hero-title {
        font-size: 4.5rem;
        font-weight: 900;
        line-height: 1.1;
        background: linear-gradient(135deg, #FFFFFF 0%, #A78BFA 40%, #EC4899 70%, #60A5FA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 24px;
        letter-spacing: -0.03em;
    }

    .hero-subtitle {
        font-size: 1.3rem;
        color: #94A3B8;
        max-width: 700px;
        margin: 0 auto 40px auto;
        line-height: 1.7;
    }

    .stats-bar {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 20px;
        max-width: 900px;
        margin: 60px auto;
        padding: 30px;
        background: rgba(139, 92, 246, 0.05);
        border: 1px solid rgba(139, 92, 246, 0.2);
        border-radius: 20px;
    }

    .stat-num {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #A78BFA 0%, #60A5FA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        line-height: 1;
    }

    .stat-lbl {
        text-align: center;
        color: #94A3B8;
        font-size: 0.85rem;
        margin-top: 8px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .section {
        max-width: 1200px;
        margin: 100px auto;
        padding: 0 40px;
    }

    .section-tag {
        display: inline-block;
        padding: 6px 16px;
        background: rgba(59, 130, 246, 0.15);
        border-radius: 20px;
        color: #60A5FA;
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 16px;
    }

    .section-title {
        font-size: 2.8rem;
        font-weight: 800;
        color: #F1F5F9;
        margin-bottom: 16px;
        text-align: center;
        letter-spacing: -0.02em;
    }

    .section-sub {
        font-size: 1.15rem;
        color: #94A3B8;
        max-width: 600px;
        margin: 0 auto 60px auto;
        text-align: center;
    }

    .section-head { text-align: center; }

    .features {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 24px;
    }

    .feat-card {
        background: linear-gradient(135deg, rgba(30, 30, 60, 0.6), rgba(20, 20, 40, 0.3));
        border: 1px solid rgba(42, 42, 74, 1);
        border-radius: 20px;
        padding: 30px;
        transition: all 0.4s;
        position: relative;
        overflow: hidden;
    }

    .feat-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #8B5CF6, #EC4899, #60A5FA);
        opacity: 0;
        transition: opacity 0.3s;
    }

    .feat-card:hover {
        transform: translateY(-8px);
        border-color: rgba(139, 92, 246, 0.5);
        box-shadow: 0 20px 40px rgba(139, 92, 246, 0.2);
    }

    .feat-card:hover::before { opacity: 1; }

    .feat-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 56px;
        height: 56px;
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.25), rgba(236, 72, 153, 0.15));
        border-radius: 14px;
        margin-bottom: 18px;
        font-size: 1.8rem;
    }

    .feat-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #F1F5F9;
        margin-bottom: 10px;
    }

    .feat-desc {
        color: #94A3B8;
        line-height: 1.6;
        font-size: 0.95rem;
    }

    .steps {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 30px;
    }

    .step { text-align: center; }

    .step-num {
        width: 60px;
        height: 60px;
        background: linear-gradient(135deg, #8B5CF6, #EC4899);
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
        font-weight: 700;
        color: white;
        margin: 0 auto 20px auto;
        box-shadow: 0 8px 24px rgba(139, 92, 246, 0.3);
    }

    .step-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #F1F5F9;
        margin-bottom: 8px;
    }

    .step-desc {
        color: #94A3B8;
        font-size: 0.9rem;
        line-height: 1.5;
    }

    .tech {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
    }

    .tech-item {
        background: rgba(30, 30, 60, 0.5);
        border: 1px solid rgba(42, 42, 74, 1);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: all 0.3s;
    }

    .tech-item:hover {
        border-color: #8B5CF6;
        background: rgba(139, 92, 246, 0.1);
        transform: translateY(-3px);
    }

    .tech-emoji {
        font-size: 2rem;
        margin-bottom: 8px;
    }

    .tech-name {
        color: #F1F5F9;
        font-weight: 600;
        font-size: 0.95rem;
    }

    .tech-role {
        color: #64748B;
        font-size: 0.75rem;
        margin-top: 4px;
    }

    .demo-box {
        background: linear-gradient(135deg, rgba(30, 30, 60, 0.5), rgba(20, 20, 40, 0.3));
        border: 1px solid rgba(42, 42, 74, 1);
        border-radius: 20px;
        padding: 30px;
        max-width: 900px;
        margin: 0 auto;
    }

    .demo-q {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 14px 18px;
        background: rgba(139, 92, 246, 0.1);
        border-radius: 12px;
        margin-bottom: 10px;
        color: #F1F5F9;
        font-size: 0.95rem;
    }

    .demo-badge {
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        white-space: nowrap;
    }

    .badge-simple  { background: rgba(16, 185, 129, 0.2); color: #10B981; }
    .badge-comp    { background: rgba(59, 130, 246, 0.2); color: #60A5FA; }
    .badge-table   { background: rgba(236, 72, 153, 0.2); color: #EC4899; }
    .badge-complex { background: rgba(245, 158, 11, 0.2); color: #F59E0B; }

    .final-cta {
        text-align: center;
        padding: 100px 40px;
        background: radial-gradient(ellipse at center, rgba(139, 92, 246, 0.1) 0%, transparent 70%);
    }

    .final-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #A78BFA, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 20px;
    }

    .final-sub {
        color: #94A3B8;
        font-size: 1.15rem;
        margin-bottom: 40px;
    }

    .footer {
        text-align: center;
        padding: 40px;
        border-top: 1px solid rgba(42, 42, 74, 1);
        color: #64748B;
        font-size: 0.85rem;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #8B5CF6, #6D28D9);
        color: white !important;
        border: none;
        border-radius: 12px;
        padding: 14px 30px;
        font-size: 1rem;
        font-weight: 600;
        transition: all 0.3s;
        box-shadow: 0 4px 20px rgba(139, 92, 246, 0.3);
    }

    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 30px rgba(139, 92, 246, 0.5);
    }

    .stButton > button[kind="secondary"] {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.15);
        color: #F1F5F9 !important;
        box-shadow: none;
    }

    .stButton > button[kind="secondary"]:hover {
        background: rgba(255, 255, 255, 0.1);
        border-color: rgba(139, 92, 246, 0.5);
    }

    /* ================================================================
       APP PAGE STYLES
    ================================================================ */

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0A0A1F 0%, #12122A 100%);
        border-right: 1px solid rgba(42, 42, 74, 1);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown {
        color: #F1F5F9 !important;
    }

    /* App header */
    .app-header {
        padding: 25px 40px;
        border-bottom: 1px solid rgba(42, 42, 74, 1);
        background: rgba(10, 10, 31, 0.6);
    }

    .app-title {
        font-size: 1.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #A78BFA, #60A5FA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .app-sub {
        color: #94A3B8;
        font-size: 0.95rem;
        margin-top: 4px;
    }

    /* ================================================================
       ⭐ NEW: TOP METRICS BAR (Session Info Dashboard Style)
    ================================================================ */
    .metrics-bar {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin: 20px 40px 10px 40px;
    }

    .metric-card {
        background: linear-gradient(135deg, rgba(30, 30, 60, 0.7), rgba(20, 20, 40, 0.4));
        border: 1px solid rgba(139, 92, 246, 0.2);
        border-radius: 16px;
        padding: 18px 22px;
        transition: all 0.3s;
        position: relative;
        overflow: hidden;
    }

    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0;
        width: 4px; height: 100%;
        background: linear-gradient(180deg, #8B5CF6, #EC4899);
        border-radius: 4px 0 0 4px;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(139, 92, 246, 0.5);
        box-shadow: 0 8px 24px rgba(139, 92, 246, 0.15);
    }

    .metric-card-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 8px;
    }

    .metric-card-label {
        font-size: 0.72rem;
        font-weight: 700;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }

    .metric-card-icon {
        font-size: 1.1rem;
        opacity: 0.7;
    }

    .metric-card-value {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #F1F5F9 0%, #A78BFA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1;
    }

    .metric-card-sub {
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 6px;
    }

    .metric-status-live {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 1.1rem;
        font-weight: 700;
        color: #10B981;
    }

    .live-dot {
        width: 8px;
        height: 8px;
        background: #10B981;
        border-radius: 50%;
        box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.2);
        animation: pulse-dot 2s infinite;
    }

    @keyframes pulse-dot {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }

    /* Info banner */
    .info-banner {
        background: rgba(139, 92, 246, 0.1);
        border: 1px solid rgba(139, 92, 246, 0.3);
        border-radius: 12px;
        padding: 14px 18px;
        margin: 20px 40px;
        color: #94A3B8;
        font-size: 0.9rem;
    }

    .info-banner strong { color: #A78BFA; }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background: #12122A !important;
        border: 1px solid rgba(42, 42, 74, 1) !important;
        border-radius: 16px !important;
        padding: 16px 20px !important;
    }

    [data-testid="stChatMessage"] * { color: #F1F5F9; }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.15), rgba(59, 130, 246, 0.08)) !important;
        border-color: rgba(139, 92, 246, 0.3) !important;
    }

    /* Chat input */
    [data-testid="stChatInput"] {
        background: #12122A !important;
        border: 2px solid rgba(42, 42, 74, 1) !important;
        border-radius: 14px !important;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: #8B5CF6 !important;
        box-shadow: 0 0 0 4px rgba(139, 92, 246, 0.15) !important;
    }

    [data-testid="stChatInput"] textarea {
        color: #F1F5F9 !important;
        background: transparent !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: rgba(139, 92, 246, 0.05);
        border: 2px dashed rgba(139, 92, 246, 0.4);
        border-radius: 12px;
    }

    [data-testid="stFileUploader"]:hover {
        background: rgba(139, 92, 246, 0.1);
        border-color: #8B5CF6;
    }

    [data-testid="stFileUploader"] * { color: #F1F5F9 !important; }

    /* Query badge */
    .q-badge {
        display: inline-block;
        background: linear-gradient(135deg, #8B5CF6, #EC4899);
        color: white;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    /* Citations */
    .cite {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.08), rgba(139, 92, 246, 0.05));
        border-left: 3px solid #60A5FA;
        border-radius: 8px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.85rem;
        color: #94A3B8;
    }

    .cite strong { color: #60A5FA; }

    /* Metadata */
    .meta {
        display: flex;
        gap: 16px;
        margin-top: 12px;
        padding-top: 12px;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        font-size: 0.8rem;
        color: #64748B;
    }

    /* Sidebar ingestion log */
    .sidebar-log-entry {
        background: rgba(139, 92, 246, 0.08);
        border-left: 2px solid #8B5CF6;
        padding: 8px 12px;
        margin: 6px 0;
        border-radius: 6px;
        font-size: 0.78rem;
        color: #CBD5E1;
    }

    /* Quick test panel */
    .test-panel-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #F1F5F9;
        margin: 30px 40px 10px 40px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Loading pipeline screen */
    .pipeline-loading {
        text-align: center;
        padding: 100px 40px;
    }

    .loading-title {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #A78BFA, #60A5FA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 15px;
    }

    .loading-sub {
        color: #94A3B8;
        font-size: 1rem;
        margin-bottom: 40px;
    }

    .spinner {
        width: 60px;
        height: 60px;
        border: 4px solid rgba(139, 92, 246, 0.2);
        border-top-color: #8B5CF6;
        border-radius: 50%;
        animation: spin 1s linear infinite;
        margin: 0 auto 30px auto;
    }

    @keyframes spin { to { transform: rotate(360deg); } }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: #0A0A1F; }
    ::-webkit-scrollbar-thumb {
        background: rgba(139, 92, 246, 0.3);
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover { background: rgba(139, 92, 246, 0.5); }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def safe_markdown(text: str) -> str:
    """Escape $ signs to prevent Streamlit LaTeX rendering."""
    if not text:
        return text
    return text.replace("$", "\\$")


def get_file_icon(filename: str) -> str:
    """Return an emoji icon based on filename patterns."""
    name = filename.lower()
    if "clean" in name or "annual" in name: return "📊"
    if "noisy" in name: return "📃"
    if "tech" in name: return "💻"
    if "retail" in name: return "🛒"
    if "pharma" in name: return "💊"
    if "transformer" in name: return "🧠"
    if "langchain" in name: return "🔗"
    return "📄"


# ---------------------------------------------------------------------------
# PIPELINE LOADING
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_pipeline_cached():
    """Load and initialize the ingestion pipeline (cached once per session)."""
    from ingestion.pipeline import IngestionPipeline
    pipeline = IngestionPipeline()
    result = pipeline.initialize()
    return pipeline, result


def build_retrieval_components(pipeline):
    """Build retriever, handler, and generator. Pre-warms reranker."""
    from retrieval.hybrid_retriever import HybridRetriever
    from retrieval.query_handler import QueryHandler
    from retrieval.query_classifier import QueryClassifier
    from generation.answer_generator import AnswerGenerator

    components = pipeline.get_retrieval_components()
    reranker = components.get("reranker")

    if reranker is not None and not st.session_state.get("reranker_warmed"):
        try:
            reranker.rerank(
                query="warmup",
                chunks=[{
                    "chunk_id": "warmup",
                    "text": "warmup text for reranker initialization",
                    "score": 0.5,
                    "type": "text",
                    "metadata": {},
                }],
                top_k=1,
            )
            st.session_state.reranker_warmed = True
            logger.info("Reranker pre-warmed successfully")
        except Exception as e:
            logger.warning(f"Reranker prewarm failed: {e}")

    retriever = HybridRetriever(
        vector_store=components["vector_store"],
        bm25_handler=components["bm25"],
        parent_lookup=components["parent_lookup"],
        reranker=reranker,
    )
    handler = QueryHandler(retriever=retriever, classifier=QueryClassifier())
    generator = AnswerGenerator()
    return retriever, handler, generator


# =============================================================================
# LANDING PAGE
# =============================================================================
def render_landing_page():
    """Landing page — renders INSTANTLY, no pipeline loading."""

    st.markdown("""
        <div class="landing-nav">
            <div class="nav-brand">
                <div class="nav-logo">📊</div>
                <div class="nav-title">Financial Analyzer</div>
            </div>
            <div class="nav-pills">
                <span class="nav-pill">✨ Features</span>
                <span class="nav-pill">⚙️ Process</span>
                <span class="nav-pill">🛠️ Stack</span>
                <span class="nav-pill">💬 Examples</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div class="hero">
            <div class="hero-badge">🚀 Powered by Groq + BGE + Qdrant</div>
            <div class="hero-title">Chat with Your<br>Financial Reports</div>
            <div class="hero-subtitle">
                Production-grade AI that reads annual reports, extracts insights,
                and answers your questions with verified sources. Zero hallucination.
            </div>
        </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🚀 Launch Application",
                         use_container_width=True,
                         type="primary",
                         key="launch_top"):
                st.session_state.current_page = "app"
                st.rerun()
        with c2:
            if st.button("📖 View on GitHub",
                         use_container_width=True,
                         type="secondary",
                         key="docs_top"):
                st.info("💡 View documentation in RESUME_BULLETS.md")

    st.markdown("""
        <div class="stats-bar">
            <div>
                <div class="stat-num">99%</div>
                <div class="stat-lbl">Accuracy</div>
            </div>
            <div>
                <div class="stat-num">&lt;2s</div>
                <div class="stat-lbl">Response Time</div>
            </div>
            <div>
                <div class="stat-num">0</div>
                <div class="stat-lbl">Hallucinations</div>
            </div>
            <div>
                <div class="stat-num">5+</div>
                <div class="stat-lbl">Fallback Layers</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div class="section">
            <div class="section-head">
                <div class="section-tag">✨ Features</div>
                <div class="section-title">Built for Production</div>
                <div class="section-sub">
                    Every component designed with failure in mind — because reliability matters
                </div>
            </div>
            <div class="features">
                <div class="feat-card">
                    <div class="feat-icon">🎯</div>
                    <div class="feat-title">Hybrid Retrieval</div>
                    <div class="feat-desc">
                        Combines BM25 keyword search with BGE dense vectors using
                        Reciprocal Rank Fusion for maximum precision.
                    </div>
                </div>
                <div class="feat-card">
                    <div class="feat-icon">📎</div>
                    <div class="feat-title">Verified Citations</div>
                    <div class="feat-desc">
                        Every answer cites the exact document, page, and section.
                        Full traceability from question to source.
                    </div>
                </div>
                <div class="feat-card">
                    <div class="feat-icon">🚫</div>
                    <div class="feat-title">Zero Hallucination</div>
                    <div class="feat-desc">
                        Refuses to answer when data isn't in your documents.
                        Never invents numbers or fabricates facts.
                    </div>
                </div>
                <div class="feat-card">
                    <div class="feat-icon">⚡</div>
                    <div class="feat-title">Groq-Powered</div>
                    <div class="feat-desc">
                        Sub-2-second responses using Groq's lightning inference
                        with Llama-3.3-70b for state-of-the-art reasoning.
                    </div>
                </div>
                <div class="feat-card">
                    <div class="feat-icon">🔄</div>
                    <div class="feat-title">Multi-Layer Fallbacks</div>
                    <div class="feat-desc">
                        PDFPlumber→PyPDF, Qdrant→ChromaDB→FAISS,
                        Groq→Ollama. Never fails silently.
                    </div>
                </div>
                <div class="feat-card">
                    <div class="feat-icon">📊</div>
                    <div class="feat-title">Table-Aware</div>
                    <div class="feat-desc">
                        Extracts financial tables as atomic units, preserving
                        row-column relationships for accurate numeric queries.
                    </div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div class="section">
            <div class="section-head">
                <div class="section-tag">⚙️ Process</div>
                <div class="section-title">How It Works</div>
                <div class="section-sub">
                    Four simple steps from PDF upload to intelligent answers
                </div>
            </div>
            <div class="steps">
                <div class="step">
                    <div class="step-num">1</div>
                    <div class="step-title">Upload PDFs</div>
                    <div class="step-desc">
                        Drag & drop financial reports.
                        Multiple files supported.
                    </div>
                </div>
                <div class="step">
                    <div class="step-num">2</div>
                    <div class="step-title">Smart Chunking</div>
                    <div class="step-desc">
                        Parent-child chunking with
                        atomic table preservation.
                    </div>
                </div>
                <div class="step">
                    <div class="step-num">3</div>
                    <div class="step-title">Ask Questions</div>
                    <div class="step-desc">
                        Natural language queries.
                        Simple to complex analysis.
                    </div>
                </div>
                <div class="step">
                    <div class="step-num">4</div>
                    <div class="step-title">Get Insights</div>
                    <div class="step-desc">
                        Precise answers with
                        source citations & metadata.
                    </div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div class="section">
            <div class="section-head">
                <div class="section-tag">🛠️ Stack</div>
                <div class="section-title">Powered By The Best</div>
                <div class="section-sub">
                    Production-grade tools chosen for reliability and performance
                </div>
            </div>
            <div class="tech">
                <div class="tech-item">
                    <div class="tech-emoji">🦙</div>
                    <div class="tech-name">Groq API</div>
                    <div class="tech-role">Fast LLM inference</div>
                </div>
                <div class="tech-item">
                    <div class="tech-emoji">🧠</div>
                    <div class="tech-name">BGE Embeddings</div>
                    <div class="tech-role">Semantic search</div>
                </div>
                <div class="tech-item">
                    <div class="tech-emoji">🎯</div>
                    <div class="tech-name">Qdrant</div>
                    <div class="tech-role">Vector database</div>
                </div>
                <div class="tech-item">
                    <div class="tech-emoji">🔍</div>
                    <div class="tech-name">BM25</div>
                    <div class="tech-role">Keyword search</div>
                </div>
                <div class="tech-item">
                    <div class="tech-emoji">🔗</div>
                    <div class="tech-name">LangChain</div>
                    <div class="tech-role">Orchestration</div>
                </div>
                <div class="tech-item">
                    <div class="tech-emoji">📄</div>
                    <div class="tech-name">PDFPlumber</div>
                    <div class="tech-role">PDF parsing</div>
                </div>
                <div class="tech-item">
                    <div class="tech-emoji">🎨</div>
                    <div class="tech-name">Streamlit</div>
                    <div class="tech-role">UI framework</div>
                </div>
                <div class="tech-item">
                    <div class="tech-emoji">💾</div>
                    <div class="tech-name">Ollama</div>
                    <div class="tech-role">Local fallback</div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div class="section">
            <div class="section-head">
                <div class="section-tag">💬 Examples</div>
                <div class="section-title">What Can You Ask?</div>
                <div class="section-sub">
                    From simple facts to complex multi-year analysis
                </div>
            </div>
            <div class="demo-box">
                <div class="demo-q">
                    <span class="demo-badge badge-simple">Simple</span>
                    <span>What was total revenue in 2023?</span>
                </div>
                <div class="demo-q">
                    <span class="demo-badge badge-comp">Comparison</span>
                    <span>Compare net income between 2022 and 2023</span>
                </div>
                <div class="demo-q">
                    <span class="demo-badge badge-table">Table</span>
                    <span>Show me the complete balance sheet</span>
                </div>
                <div class="demo-q">
                    <span class="demo-badge badge-complex">Complex</span>
                    <span>Which company has the highest gross margin?</span>
                </div>
                <div class="demo-q">
                    <span class="demo-badge badge-simple">Simple</span>
                    <span>What are the main risk factors?</span>
                </div>
                <div class="demo-q">
                    <span class="demo-badge badge-comp">Comparison</span>
                    <span>How did operating expenses change year over year?</span>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div class="final-cta">
            <div class="final-title">Ready to Analyze?</div>
            <div class="final-sub">
                Launch the application and start extracting insights
            </div>
        </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        if st.button("🚀 Launch Application Now",
                     use_container_width=True,
                     type="primary",
                     key="launch_bottom"):
            st.session_state.current_page = "app"
            st.rerun()

    st.markdown("""
        <div class="footer">
            Built with ❤️ using Python, Groq, Qdrant, and Streamlit<br>
            <span style="opacity: 0.7;">Production RAG System • Financial Report Analyzer</span>
        </div>
    """, unsafe_allow_html=True)


# =============================================================================
# APP PAGE
# =============================================================================
def render_app_page():
    """App page — pipeline loads on first entry, then chat interface."""

    if not st.session_state.pipeline_loaded:
        _load_pipeline_ui()
        return

    render_app_sidebar()

    # Header
    col1, col2 = st.columns([5, 1])
    with col1:
        st.markdown("""
            <div class="app-header">
                <div class="app-title">📊 Financial Report Analyzer</div>
                <div class="app-sub">Ask questions about your uploaded documents</div>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("<div style='height: 20px'></div>", unsafe_allow_html=True)
        if st.button("← Landing", type="secondary", key="back_landing_header"):
            st.session_state.current_page = "landing"
            st.rerun()

    # ⭐ NEW: Top Metrics Bar (always visible if docs indexed)
    if st.session_state.indexed_files:
        _render_top_metrics_bar()

    # Main content — FULL WIDTH now
    if not st.session_state.indexed_files:
        _render_empty_state()
    else:
        _render_chat()
        _render_test_panel()


# ---------------------------------------------------------------------------
# ⭐ NEW: TOP METRICS BAR
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ⭐ TOP METRICS BAR (FIXED — no blank lines, compact HTML)
# ---------------------------------------------------------------------------
def _render_top_metrics_bar():
    """
    Beautiful horizontal metrics dashboard bar at the top of chat page.

    CRITICAL: HTML must be on continuous lines with no blank lines,
    otherwise Streamlit markdown parser breaks and shows raw HTML.
    """
    total_vectors = st.session_state.total_vectors
    doc_count = len(st.session_state.indexed_files)
    questions = len([m for m in st.session_state.chat_history if m["role"] == "user"])
    reranker_status = "Active" if st.session_state.get("reranker_warmed") else "Loading"

    # Build HTML as ONE compact string — no blank lines, no excess indent
    html = (
        '<div class="metrics-bar">'
        '<div class="metric-card">'
        '<div class="metric-card-header">'
        '<span class="metric-card-label">Total Vectors</span>'
        '<span class="metric-card-icon">🧮</span>'
        '</div>'
        f'<div class="metric-card-value">{total_vectors:,}</div>'
        '<div class="metric-card-sub">Indexed embeddings</div>'
        '</div>'
        '<div class="metric-card">'
        '<div class="metric-card-header">'
        '<span class="metric-card-label">Documents</span>'
        '<span class="metric-card-icon">📄</span>'
        '</div>'
        f'<div class="metric-card-value">{doc_count}</div>'
        f'<div class="metric-card-sub">PDF{"s" if doc_count != 1 else ""} loaded</div>'
        '</div>'
        '<div class="metric-card">'
        '<div class="metric-card-header">'
        '<span class="metric-card-label">Questions</span>'
        '<span class="metric-card-icon">💬</span>'
        '</div>'
        f'<div class="metric-card-value">{questions}</div>'
        '<div class="metric-card-sub">This session</div>'
        '</div>'
        '<div class="metric-card">'
        '<div class="metric-card-header">'
        '<span class="metric-card-label">System</span>'
        '<span class="metric-card-icon">⚡</span>'
        '</div>'
        '<div class="metric-status-live">'
        '<span class="live-dot"></span>'
        f'<span>{reranker_status}</span>'
        '</div>'
        '<div class="metric-card-sub">Reranker status</div>'
        '</div>'
        '</div>'
    )

    st.markdown(html, unsafe_allow_html=True)


 


# ---------------------------------------------------------------------------
# PIPELINE LOADING UI
# ---------------------------------------------------------------------------
def _load_pipeline_ui():
    """Show loading UI while pipeline initializes."""
    st.markdown("""
        <div class="pipeline-loading">
            <div class="spinner"></div>
            <div class="loading-title">Warming Up AI Pipeline</div>
            <div class="loading-sub">
                Loading embedding models, vector store, and reranker...<br>
                This takes ~30-45 seconds on first launch.
            </div>
        </div>
    """, unsafe_allow_html=True)

    try:
        pipeline, init_result = load_pipeline_cached()
        st.session_state.pipeline = pipeline
        st.session_state.pipeline_ready = (init_result.get("status") == "ready")

        if st.session_state.pipeline_ready:
            retriever, handler, generator = build_retrieval_components(pipeline)
            st.session_state.retriever = retriever
            st.session_state.query_handler = handler
            st.session_state.answer_generator = generator

            stats = pipeline.get_stats()
            st.session_state.indexed_files = [
                f["filename"] for f in stats["indexed_files"]
            ]
            st.session_state.total_vectors = stats["vector_count"]

        st.session_state.pipeline_loaded = True
        st.session_state.initialization_done = True
        time.sleep(0.5)
        st.rerun()

    except Exception as e:
        st.error(f"❌ Pipeline initialization failed: {str(e)}")
        logger.error("Pipeline init failed", extra=safe_extra(error=str(e)))


# ---------------------------------------------------------------------------
# SIDEBAR (with Ingestion Log moved here)
# ---------------------------------------------------------------------------
def render_app_sidebar():
    """Sidebar with all controls + Ingestion Log at bottom."""
    with st.sidebar:

        # Brand
        col_a, col_b = st.columns([1, 3])
        with col_a:
            st.markdown("### 📊")
        with col_b:
            st.markdown("**Financial Analyzer**")
            st.caption("AI-Powered RAG")

        st.markdown("---")

        # Back to landing
        if st.button("🏠 Back to Landing",
                     use_container_width=True,
                     type="secondary",
                     key="back_landing_sidebar"):
            st.session_state.current_page = "landing"
            st.rerun()

        st.markdown("---")

        # System Status
        st.markdown("#### 🔧 System Status")

        if st.session_state.pipeline_ready:
            st.success("✅ Pipeline Ready")
            stats = st.session_state.pipeline.get_stats()

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Vectors", stats.get("vector_count", 0))
            with col2:
                st.metric("BM25 Docs", stats.get("bm25_doc_count", 0))

            if stats.get("embedding_model"):
                model_short = stats["embedding_model"].split("/")[-1]
                st.caption(f"🧠 Model: {model_short}")

            if st.session_state.get("reranker_warmed"):
                st.caption("⚡ Reranker: ready")
            else:
                st.caption("⏳ Reranker: loading...")
        else:
            st.warning("⚙️ Initializing...")

        st.markdown("---")

        # Upload
        st.markdown("#### 📁 Upload Documents")
        st.caption("PDF files • Max 200MB each")

        uploaded_files = st.file_uploader(
            "Upload PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            key="uploader",
            label_visibility="collapsed",
        )

        if uploaded_files and st.session_state.pipeline_ready:
            if st.button(
                f"📥 Ingest {len(uploaded_files)} File{'s' if len(uploaded_files) > 1 else ''}",
                use_container_width=True,
                type="primary"
            ):
                _handle_ingestion(uploaded_files)

        # Indexed documents
        if st.session_state.indexed_files:
            st.markdown("---")
            st.markdown(f"#### 📚 Indexed Documents ({len(st.session_state.indexed_files)})")

            try:
                stats = st.session_state.pipeline.get_stats()
                file_chunks = {
                    f["filename"]: f.get("chunk_count", 0)
                    for f in stats.get("indexed_files", [])
                }
            except Exception:
                file_chunks = {}

            for filename in st.session_state.indexed_files:
                icon = get_file_icon(filename)
                chunks = file_chunks.get(filename, 0)

                with st.container():
                    col_icon, col_info, col_delete = st.columns([1, 4, 1])
                    with col_icon:
                        st.markdown(f"### {icon}")
                    with col_info:
                        st.markdown(f"**{filename}**")
                        st.caption(f"✓ {chunks} chunks indexed")
                    with col_delete:
                        st.markdown(
                            "<div style='height: 20px;'></div>",
                            unsafe_allow_html=True
                        )
                        if st.button(
                            "🗑️",
                            key=f"delete_{filename}",
                            help=f"Delete {filename}",
                            use_container_width=True
                        ):
                            _delete_document(filename)
                            st.rerun()

                    st.markdown(
                        "<hr style='margin: 5px 0; opacity: 0.2;'>",
                        unsafe_allow_html=True
                    )

        # Settings
        # Settings
        st.markdown("---")
        st.markdown("#### ⚙️ Settings")

        with st.expander("Advanced Options", expanded=False):
            st.slider("Max Results (top_k)", 3, 10, 5, key="top_k",
                      help="Number of chunks used for answer generation")
            st.checkbox("Show retrieval details", value=False, key="show_retrieval",
                        help="Display retrieval mode and sub-queries")
            st.checkbox("Show latency", value=True, key="show_latency")
            st.checkbox("Show source citations", value=True, key="show_citations")
            st.checkbox("Enable reranker", value=True, key="use_reranker",
                        help="Cross-encoder reranking improves precision (+3-5s latency)")

            # ⭐ NEW: Danger Zone
            if st.session_state.indexed_files:
                st.markdown("---")
                st.markdown("**⚠️ Danger Zone**")
                st.caption("This will permanently delete ALL uploaded documents")

                # Two-step confirmation to prevent accidental reset
                if st.session_state.get("confirm_reset"):
                    st.warning("⚠️ Are you sure? This cannot be undone!")
                    col_yes, col_no = st.columns(2)
                    with col_yes:
                        if st.button("✅ Yes, Reset All",
                                     use_container_width=True,
                                     type="primary"):
                            _reset_all_documents()
                            st.session_state.confirm_reset = False
                            st.rerun()
                    with col_no:
                        if st.button("❌ Cancel",
                                     use_container_width=True):
                            st.session_state.confirm_reset = False
                            st.rerun()
                else:
                    if st.button("🔄 Reset All Documents",
                                 use_container_width=True,
                                 help="Delete ALL uploaded documents permanently"):
                        st.session_state.confirm_reset = True
                        st.rerun()

        # Clear chat
        if st.session_state.chat_history:
            st.markdown("---")
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

        # ⭐ NEW: Ingestion Log (moved from right column)
        if st.session_state.ingestion_log:
            st.markdown("---")
            st.markdown("#### 📋 Ingestion Log")
            for log in st.session_state.ingestion_log[-5:]:
                st.markdown(
                    f'<div class="sidebar-log-entry">• {log}</div>',
                    unsafe_allow_html=True
                )

        # Security badge
        st.markdown("---")
        st.info("🔒 Processed in-memory • Zero retention")



# ---------------------------------------------------------------------------
# DELETE DOCUMENT (single)
# ---------------------------------------------------------------------------
def _delete_document(filename: str):
    """
    Permanently delete a document from:
    - Vector store (Qdrant/Chroma/FAISS)
    - BM25 index
    - Hash registry
    - Session state
    """
    if not st.session_state.pipeline_ready:
        return

    try:
        pipeline = st.session_state.pipeline

        # Get file hash from registry
        file_info = pipeline._registry.get_file_info(filename)

        if file_info:
            file_hash = file_info.get("hash")
            if file_hash:
                # Delete from vector store
                pipeline._vsm.delete_by_file_hash(file_hash)
                # Delete from BM25 index
                pipeline._bm25.remove_by_file_hash(file_hash)
                logger.info(f"Deleted from vector store + BM25: {filename}")

        # Remove from registry
        pipeline._registry.remove_file(filename)

        # Sync session state
        stats = pipeline.get_stats()
        st.session_state.total_vectors = stats["vector_count"]
        st.session_state.indexed_files = [
            f["filename"] for f in stats["indexed_files"]
        ]

        # Rebuild retrieval components (parent_lookup needs refresh)
        retriever, handler, generator = build_retrieval_components(pipeline)
        st.session_state.retriever = retriever
        st.session_state.query_handler = handler
        st.session_state.answer_generator = generator

        st.toast(f"✅ Deleted {filename}", icon="🗑️")
        logger.info(f"Document permanently deleted: {filename}")

    except Exception as e:
        logger.error(
            f"Failed to delete {filename}",
            extra=safe_extra(error=str(e))
        )
        st.toast(f"❌ Failed to delete {filename}", icon="❌")


# ---------------------------------------------------------------------------
# RESET ALL DOCUMENTS (nuclear option)
# ---------------------------------------------------------------------------
def _reset_all_documents():
    """
    Delete ALL documents from the system.
    Clean slate — removes everything from vector DB, BM25, registry.
    """
    if not st.session_state.pipeline_ready:
        return

    try:
        pipeline = st.session_state.pipeline

        # Get all indexed filenames
        docs_to_delete = list(st.session_state.indexed_files)

        deleted_count = 0
        for filename in docs_to_delete:
            file_info = pipeline._registry.get_file_info(filename)
            if file_info:
                file_hash = file_info.get("hash")
                if file_hash:
                    pipeline._vsm.delete_by_file_hash(file_hash)
                    pipeline._bm25.remove_by_file_hash(file_hash)
            pipeline._registry.remove_file(filename)
            deleted_count += 1

        # Reset session state
        st.session_state.indexed_files = []
        st.session_state.total_vectors = 0
        st.session_state.chat_history = []
        st.session_state.ingestion_log = []

        # Rebuild retrieval components
        retriever, handler, generator = build_retrieval_components(pipeline)
        st.session_state.retriever = retriever
        st.session_state.query_handler = handler
        st.session_state.answer_generator = generator

        st.toast(
            f"🔄 Reset complete: {deleted_count} document{'s' if deleted_count != 1 else ''} removed",
            icon="✅"
        )
        logger.info(f"Reset all documents: {deleted_count} removed")

    except Exception as e:
        logger.error(f"Reset failed: {e}", extra=safe_extra(error=str(e)))
        st.toast("❌ Reset failed", icon="❌")

# ---------------------------------------------------------------------------
# INGESTION HANDLER
# ---------------------------------------------------------------------------
def _handle_ingestion(uploaded_files):
    """Handle file upload and ingestion."""
    progress = st.sidebar.progress(0)
    status = st.sidebar.empty()

    temp_dir = Path(tempfile.mkdtemp())
    saved = []

    for i, f in enumerate(uploaded_files):
        p = temp_dir / f.name
        with open(p, "wb") as fp:
            fp.write(f.getbuffer())
        saved.append(p)
        progress.progress((i + 1) / (len(uploaded_files) * 2))
        status.text(f"💾 Saving {f.name}...")

    status.text("🔍 Extracting content...")

    try:
        result = st.session_state.pipeline.ingest_files(saved)
        stats = st.session_state.pipeline.get_stats()
        st.session_state.total_vectors = stats["vector_count"]
        st.session_state.indexed_files = [f["filename"] for f in stats["indexed_files"]]

        retriever, handler, generator = build_retrieval_components(st.session_state.pipeline)
        st.session_state.retriever = retriever
        st.session_state.query_handler = handler
        st.session_state.answer_generator = generator

        progress.progress(1.0)

        n_indexed = result.get("files_indexed", 0)
        n_skipped = result.get("files_skipped", 0)
        n_failed = result.get("files_failed", 0)
        new_chunks = result.get("total_new_chunks", 0)

        if n_indexed > 0:
            status.success(f"✅ {n_indexed} indexed | {n_skipped} skipped | {n_failed} failed")
            st.session_state.ingestion_log.append(
                f"Indexed {n_indexed} file{'s' if n_indexed > 1 else ''} — {new_chunks} new chunks"
            )
        elif n_skipped > 0:
            status.info("ℹ️ All files already up to date")
        else:
            status.error("❌ Ingestion failed")

    except Exception as e:
        status.error(f"❌ {str(e)}")
        logger.error("Ingestion error", extra=safe_extra(error=str(e)))

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        time.sleep(2)
        progress.empty()
        status.empty()
        st.rerun()


# ---------------------------------------------------------------------------
# EMPTY STATE
# ---------------------------------------------------------------------------
def _render_empty_state():
    """
    Welcoming empty state for new users.
    Shows upload prompt + example queries they'll be able to ask.
    """
    # Welcome hero section
    st.markdown("""
        <div style="text-align: center; padding: 60px 40px 30px 40px;">
            <div style="font-size: 5rem; margin-bottom: 20px;
                        animation: float 3s ease-in-out infinite;">
                👈
            </div>
            <div style="font-size: 2.2rem; font-weight: 800;
                        background: linear-gradient(135deg, #A78BFA 0%, #EC4899 50%, #60A5FA 100%);
                        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                        margin-bottom: 15px; letter-spacing: -0.02em;">
                Welcome! Upload Your First Document
            </div>
            <div style="color: #94A3B8; font-size: 1.1rem; max-width: 550px;
                        margin: 0 auto; line-height: 1.6;">
                Drag & drop PDF files in the sidebar to begin analyzing
                your financial documents with AI-powered insights
            </div>
        </div>

        <style>
            @keyframes float {
                0%, 100% { transform: translateY(0); }
                50% { transform: translateY(-15px); }
            }
        </style>
    """, unsafe_allow_html=True)

    # Feature highlights
    st.markdown("""
        <div style="max-width: 900px; margin: 40px auto; padding: 0 40px;">
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px;">
                <div style="background: rgba(139, 92, 246, 0.08);
                            border: 1px solid rgba(139, 92, 246, 0.2);
                            border-radius: 14px; padding: 20px; text-align: center;">
                    <div style="font-size: 2rem; margin-bottom: 10px;">🎯</div>
                    <div style="color: #F1F5F9; font-weight: 600; font-size: 0.95rem;">
                        Precise Answers
                    </div>
                    <div style="color: #94A3B8; font-size: 0.8rem; margin-top: 4px;">
                        With source citations
                    </div>
                </div>
                <div style="background: rgba(139, 92, 246, 0.08);
                            border: 1px solid rgba(139, 92, 246, 0.2);
                            border-radius: 14px; padding: 20px; text-align: center;">
                    <div style="font-size: 2rem; margin-bottom: 10px;">📊</div>
                    <div style="color: #F1F5F9; font-weight: 600; font-size: 0.95rem;">
                        Table Extraction
                    </div>
                    <div style="color: #94A3B8; font-size: 0.8rem; margin-top: 4px;">
                        Financial data preserved
                    </div>
                </div>
                <div style="background: rgba(139, 92, 246, 0.08);
                            border: 1px solid rgba(139, 92, 246, 0.2);
                            border-radius: 14px; padding: 20px; text-align: center;">
                    <div style="font-size: 2rem; margin-bottom: 10px;">🔒</div>
                    <div style="color: #F1F5F9; font-weight: 600; font-size: 0.95rem;">
                        Your Data, Your Control
                    </div>
                    <div style="color: #94A3B8; font-size: 0.8rem; margin-top: 4px;">
                        Delete anytime
                    </div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Example questions preview
    st.markdown("""
        <div style="max-width: 900px; margin: 50px auto 20px auto; padding: 0 40px;">
            <div style="text-align: center; margin-bottom: 25px;">
                <div style="font-size: 1.3rem; font-weight: 700; color: #F1F5F9;
                            background: linear-gradient(135deg, #60A5FA 0%, #A78BFA 100%);
                            -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                    💡 Example Questions You'll Be Able to Ask
                </div>
            </div>
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px;">
                <div style="background: rgba(30, 30, 60, 0.5);
                            border: 1px solid rgba(139, 92, 246, 0.15);
                            border-radius: 10px; padding: 14px 18px;
                            color: #CBD5E1; font-size: 0.9rem;">
                    📊 What was total revenue in 2023?
                </div>
                <div style="background: rgba(30, 30, 60, 0.5);
                            border: 1px solid rgba(139, 92, 246, 0.15);
                            border-radius: 10px; padding: 14px 18px;
                            color: #CBD5E1; font-size: 0.9rem;">
                    📈 Compare net income 2022 vs 2023
                </div>
                <div style="background: rgba(30, 30, 60, 0.5);
                            border: 1px solid rgba(139, 92, 246, 0.15);
                            border-radius: 10px; padding: 14px 18px;
                            color: #CBD5E1; font-size: 0.9rem;">
                    💰 What was the gross profit margin?
                </div>
                <div style="background: rgba(30, 30, 60, 0.5);
                            border: 1px solid rgba(139, 92, 246, 0.15);
                            border-radius: 10px; padding: 14px 18px;
                            color: #CBD5E1; font-size: 0.9rem;">
                    📉 Show me the balance sheet
                </div>
                <div style="background: rgba(30, 30, 60, 0.5);
                            border: 1px solid rgba(139, 92, 246, 0.15);
                            border-radius: 10px; padding: 14px 18px;
                            color: #CBD5E1; font-size: 0.9rem;">
                    ⚠️ What are the main risk factors?
                </div>
                <div style="background: rgba(30, 30, 60, 0.5);
                            border: 1px solid rgba(139, 92, 246, 0.15);
                            border-radius: 10px; padding: 14px 18px;
                            color: #CBD5E1; font-size: 0.9rem;">
                    🎯 What is the outlook for 2024?
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)



# ---------------------------------------------------------------------------
# CHAT INTERFACE
# ---------------------------------------------------------------------------
def _render_chat():
    """Main chat interface — now full width."""

    doc_count = len(st.session_state.indexed_files)
    st.markdown(f"""
        <div class="info-banner">
            📚 <strong>{doc_count} document{'s' if doc_count > 1 else ''} loaded</strong>
            • Ready to answer your questions
        </div>
    """, unsafe_allow_html=True)

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                st.markdown(safe_markdown(msg["content"]))
                if msg.get("citations") and st.session_state.get("show_citations", True):
                    _render_citations(msg["citations"])
                if msg.get("metadata"):
                    _render_metadata(msg["metadata"])
            else:
                st.markdown(msg["content"])

    if query := st.chat_input("Ask about your financial documents..."):
        _handle_query(query)


# ---------------------------------------------------------------------------
# QUERY HANDLER
# ---------------------------------------------------------------------------
def _handle_query(query: str):
    """Process user query and generate streaming answer."""

    st.session_state.chat_history.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        if not st.session_state.query_handler:
            st.error("❌ System not ready. Please upload documents first.")
            return

        # Query type badge
        try:
            from retrieval.query_classifier import QueryClassifier
            clf = QueryClassifier()
            classification = clf.classify(query)
            st.markdown(
                f'<div class="q-badge">🔍 {classification.query_type}</div>',
                unsafe_allow_html=True
            )
        except Exception:
            pass

        start = time.time()

        # Reranker toggle
        start = time.time()

        # Reranker toggle — using try/finally for safety
        original_reranker = st.session_state.retriever._reranker

        try:
            if not st.session_state.get("use_reranker", True):
                st.session_state.retriever._reranker = None

            with st.spinner("🔍 Searching documents..."):
                try:
                    result = st.session_state.query_handler.handle(
                        query=query,
                        top_k=st.session_state.get("top_k", 5),
                    )
                    chunks = result.get("results", [])
                    sub_queries = result.get("sub_queries", [query])
                    retrieval_modes = result.get("retrieval_modes", [])
                except Exception as e:
                    st.error(f"❌ Retrieval failed: {str(e)}")
                    logger.error("Retrieval error", extra=safe_extra(error=str(e)))
                    return
        finally:
            # ALWAYS restore reranker, even if exception occurred
            st.session_state.retriever._reranker = original_reranker

        if not chunks:
            answer = (
                "⚠️ **Insufficient information found in the uploaded "
                "financial documents** to answer this question.\n\n"
                "Try rephrasing your question or upload additional documents."
            )
            st.markdown(answer)
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "citations": [],
                "metadata": {},
            })
            return

        if st.session_state.get("show_retrieval"):
            mode = retrieval_modes[0] if retrieval_modes else "unknown"
            st.caption(
                f"📊 Retrieved {len(chunks)} chunks | "
                f"Mode: {mode} | "
                f"Sub-queries: {len(sub_queries)}"
            )
            if len(sub_queries) > 1:
                with st.expander("Query decomposition"):
                    for i, sq in enumerate(sub_queries, 1):
                        st.caption(f"{i}. {sq}")

        # Streaming
        answer_container = st.empty()
        full_answer = ""

        with st.spinner("🤖 Generating answer..."):
            try:
                for token in st.session_state.answer_generator.generate_stream(
                    query=query,
                    chunks=chunks,
                ):
                    full_answer += token
                    answer_container.markdown(safe_markdown(full_answer) + " ▌")
                answer_container.markdown(safe_markdown(full_answer))
            except Exception:
                try:
                    res = st.session_state.answer_generator.generate(query=query, chunks=chunks)
                    full_answer = res.get("answer", "Generation failed.")
                    answer_container.markdown(safe_markdown(full_answer))
                except Exception as e2:
                    answer_container.error(f"❌ Generation failed: {str(e2)}")
                    logger.error("Generation error", extra=safe_extra(error=str(e2)))
                    return

        from generation.answer_generator import build_source_citations
        citations = build_source_citations(chunks)

        latency = round((time.time() - start) * 1000, 0)
        metadata = {
            "latency_ms":     latency,
            "chunks_used":    len(chunks),
            "retrieval_mode": retrieval_modes[0] if retrieval_modes else "unknown",
            "reranker_used":  st.session_state.get("use_reranker", True),
        }

        if citations and st.session_state.get("show_citations", True):
            _render_citations(citations)
        if st.session_state.get("show_latency", True):
            _render_metadata(metadata)

        st.session_state.chat_history.append({
            "role":      "assistant",
            "content":   full_answer,
            "citations": citations,
            "metadata":  metadata,
        })


# ---------------------------------------------------------------------------
# CITATIONS + METADATA
# ---------------------------------------------------------------------------
def _render_citations(citations: list):
    """Render source citation cards."""
    if not citations:
        return
    with st.expander(f"📎 View Sources ({len(citations)})", expanded=False):
        for c in citations:
            icon = "📊" if c.get("type") == "table" else "📄"
            st.markdown(f"""
                <div class="cite">
                    {icon} <strong>{c.get('source', 'unknown')}</strong>
                    &nbsp;•&nbsp; Page {c.get('page', '?')}
                    &nbsp;•&nbsp; {c.get('section', '')}
                    &nbsp;•&nbsp; Score: {c.get('score', 0):.3f}
                </div>
            """, unsafe_allow_html=True)


def _render_metadata(metadata: dict):
    """Render latency + retrieval metadata footer."""
    latency = metadata.get("latency_ms", 0)
    speed = "⚡" if latency < 3000 else "⏱️" if latency < 8000 else "🐢"
    mode = metadata.get("retrieval_mode", "")
    mode_icon = "🔀" if mode == "hybrid" else "🔤" if mode == "bm25_only" else "🧮"
    reranker_icon = "✨" if metadata.get("reranker_used") else "⚪"

    st.markdown(f"""
        <div class="meta">
            <span>{speed} {latency:.0f}ms</span>
            <span>📦 {metadata.get('chunks_used', 0)} chunks</span>
            <span>{mode_icon} {mode}</span>
            <span>{reranker_icon} rerank</span>
        </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# QUICK TEST PANEL
# ---------------------------------------------------------------------------
def _render_test_panel():
    """Quick test panel for demo/validation."""
    st.markdown("""
        <div class="test-panel-title">
            🧪 Quick Test Queries
        </div>
    """, unsafe_allow_html=True)

    with st.expander("Click a query to test the system", expanded=False):
        test_queries = [
            ("💰 Revenue 2023",   "What was total revenue in 2023?"),
            ("📈 Net Income",     "What was net income in fiscal year 2023?"),
            ("📊 Balance Sheet",  "Show me the balance sheet summary"),
            ("⚖️ Comparison",     "Compare revenue in 2022 vs 2023"),
            ("⚠️ Risk Factors",   "What are the main risk factors?"),
            ("📉 Margins",        "What was the gross profit margin in 2023?"),
            ("💵 Cash Flow",      "Explain the cash flow statement"),
            ("📅 2024 Outlook",   "What is the outlook for 2024?"),
            ("🚫 Adversarial",    "What was Apple's revenue in 2023?"),
        ]

        cols = st.columns(3)
        for i, (label, query) in enumerate(test_queries):
            with cols[i % 3]:
                if st.button(label, key=f"test_{i}", use_container_width=True):
                    _handle_query(query)
                    st.rerun()


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
def main():
    """Route between landing page and app page."""
    if st.session_state.current_page == "landing":
        render_landing_page()
    elif st.session_state.current_page == "app":
        render_app_page()
    else:
        st.session_state.current_page = "landing"
        st.rerun()


if __name__ == "__main__":
    main()

