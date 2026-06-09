import streamlit as st
import json
import httpx
import pandas as pd
import os
import sys

# Add parent directory to path so we can import app modules directly if needed
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import local modules for local fallback mode
try:
    from app.db import init_db, save_judgment, get_all_judgments, get_judgment_by_id, delete_judgment, search_judgments
    from app.utils import extract_text_from_pdf, clean_text, extract_case_title
    from app.summarizer import summarize_judgment
    from app.ner import extract_all_entities
    LOCAL_FALLBACK_AVAILABLE = True
except ImportError:
    LOCAL_FALLBACK_AVAILABLE = False

# Setup FastAPI Base URL
API_URL = "http://localhost:8000/api"

# Page configuration
st.set_page_config(
    page_title="Indian Court Judgment Summarizer",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling Injections
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap" rel="stylesheet">

<style>
    /* Base configuration */
    * {
        font-family: 'Outfit', sans-serif !important;
    }
    
    /* Header Gradient & Animation */
    .premium-header {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        animation: fadeIn 1.2s ease-in-out;
    }
    .premium-subtitle {
        color: #9ca3af;
        font-size: 1.1rem;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    
    /* Glassmorphic Case Card */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .glass-card:hover {
        transform: translateY(-4px);
        border-color: rgba(99, 102, 241, 0.4);
        box-shadow: 0 15px 35px rgba(99, 102, 241, 0.15);
    }
    
    /* Badge styling */
    .badge-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 10px;
    }
    .badge {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 30px;
        font-size: 0.85rem;
        font-weight: 600;
        color: #ffffff;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease;
    }
    .badge:hover {
        transform: scale(1.05);
        cursor: default;
    }
    
    /* Color codings for badges */
    .badge-section { background: linear-gradient(135deg, #f97316 0%, #ea580c 100%); } /* Orange */
    .badge-citation { background: linear-gradient(135deg, #a855f7 0%, #7c3aed 100%); } /* Purple */
    .badge-judge { background: linear-gradient(135deg, #14b8a6 0%, #0f766e 100%); } /* Teal */
    .badge-party { background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%); } /* Blue */
    .badge-verdict { background: linear-gradient(135deg, #eab308 0%, #ca8a04 100%); } /* Gold */
    
    /* Highlight Title */
    .case-title-display {
        font-size: 1.5rem;
        font-weight: 600;
        color: #f3f4f6;
        border-bottom: 2px solid rgba(99, 102, 241, 0.3);
        padding-bottom: 8px;
        margin-bottom: 15px;
    }
    
    /* Micro Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(15px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Custom button enhancements */
    div.stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%) !important;
        color: white !important;
        border: none !important;
        padding: 10px 24px !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3) !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.5) !important;
        opacity: 0.95;
    }
</style>
""", unsafe_allow_html=True)

# Connection utility functions
def check_backend_alive() -> bool:
    """Checks if the FastAPI backend is running."""
    try:
        response = httpx.get(f"{API_URL}/health", timeout=1.0)
        return response.status_code == 200
    except Exception:
        return False

# Initialize local DB on load if fallback is needed
if LOCAL_FALLBACK_AVAILABLE:
    init_db()

backend_online = check_backend_alive()

# Sidebar Setup
with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #6366f1;'>⚖️ Summarizer Panel</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Navigation
    app_mode = st.radio(
        "Navigation",
        ["Upload & Process", "Browse Database", "Search Precedents", "Analytics & Insights"]
    )
    
    st.markdown("---")
    # Backend status card
    if backend_online:
        st.success("🟢 REST Backend API: Online")
    else:
        if LOCAL_FALLBACK_AVAILABLE:
            st.warning("🟡 REST Backend API: Offline\nRunning in Local Fallback Mode")
        else:
            st.error("🔴 System Error: Backend Offline & Local modules missing.")

# Main title
st.markdown("<div class='premium-header'>Indian Court Judgment Summarizer</div>", unsafe_allow_html=True)
st.markdown("<div class='premium-subtitle'>Transform lengthy judgments into clear, actionable summaries and extract essential legal entities automatically.</div>", unsafe_allow_html=True)

# Helper function to invoke backend operations
def run_pipeline(text: str, title: str, summary_type: str) -> dict:
    """Invokes summarization & NER via API or direct local execution."""
    if backend_online:
        try:
            # Call API
            data = {
                "text": text,
                "case_title": title,
                "summary_type": summary_type
            }
            res = httpx.post(f"{API_URL}/summarize", data=data, timeout=120.0)
            if res.status_code == 200:
                return res.json()
            else:
                st.error(f"API Error: {res.text}")
                return None
        except Exception as e:
            st.error(f"Error connecting to backend API: {e}")
            return None
    else:
        # Local execution
        if LOCAL_FALLBACK_AVAILABLE:
            # 1. Clean Text
            cleaned = clean_text(text)
            # 2. Get Title
            final_title = title or extract_case_title(cleaned)
            # 3. Summarize
            summary = summarize_judgment(cleaned, summary_type=summary_type)
            # 4. NER
            entities = extract_all_entities(cleaned, case_title=final_title)
            # 5. Save
            try:
                db_id = save_judgment(final_title, cleaned, summary, entities)
            except Exception as e:
                db_id = -1
                print(f"DB save error: {e}")
                
            return {
                "id": db_id,
                "case_title": final_title,
                "summary": summary,
                "entities": entities
            }
        else:
            st.error("Critical: Summarizer engines not available.")
            return None

def fetch_cases():
    """Fetches all cases."""
    if backend_online:
        try:
            res = httpx.get(f"{API_URL}/cases")
            return res.json()
        except Exception:
            return []
    else:
        return get_all_judgments() if LOCAL_FALLBACK_AVAILABLE else []

def remove_case(case_id: int):
    """Deletes a case."""
    if backend_online:
        try:
            httpx.delete(f"{API_URL}/cases/{case_id}")
        except Exception:
            pass
    else:
        if LOCAL_FALLBACK_AVAILABLE:
            delete_judgment(case_id)

def search_cases_query(query: str):
    """Searches cases."""
    if backend_online:
        try:
            res = httpx.get(f"{API_URL}/search", params={"q": query})
            return res.json()
        except Exception:
            return []
    else:
        return search_judgments(query) if LOCAL_FALLBACK_AVAILABLE else []

# ----------------- Navigation Mode 1: Upload & Process -----------------
if app_mode == "Upload & Process":
    st.markdown("### 📥 Document Processing Hub")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Configure & Load Judgment")
        
        # Options
        sum_mode = st.selectbox(
            "Summarization Model Pipeline",
            ["hybrid", "extractive", "abstractive"],
            format_func=lambda x: {
                "hybrid": "Hybrid Pipeline (TF-IDF + BART Neural)",
                "extractive": "Extractive Pipeline (TF-IDF Sentence Ranking)",
                "abstractive": "Abstractive Pipeline (BART Transformer Only)"
            }[x]
        )
        
        # File upload
        uploaded_file = st.file_uploader("Upload Judgment PDF or Text file", type=["pdf", "txt"])
        
        # Text input fallback
        raw_text_input = st.text_area("Or, copy and paste judgment text directly here", height=250)
        
        case_title_input = st.text_input("Case Title (Optional - will auto-extract if left blank)")
        
        process_btn = st.button("Generate Summary & Extract Entities")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        if process_btn:
            # Validate input
            document_bytes = None
            document_text = ""
            
            if uploaded_file:
                # Process file
                filename = uploaded_file.name
                file_bytes = uploaded_file.read()
                if filename.endswith(".pdf"):
                    try:
                        document_text = extract_text_from_pdf(file_bytes) if LOCAL_FALLBACK_AVAILABLE else ""
                        if not LOCAL_FALLBACK_AVAILABLE:
                            # If backend online, we upload it as file bytes
                            document_bytes = file_bytes
                    except Exception as e:
                        st.error(f"Failed to parse PDF: {e}")
                else:
                    document_text = file_bytes.decode("utf-8", errors="ignore")
            else:
                document_text = raw_text_input
                
            if not document_bytes and not document_text:
                st.warning("Please supply a valid PDF/TXT file or paste case text.")
            else:
                with st.spinner("Analyzing document structure, running TF-IDF sentence weights, executing deep learning transformers, and processing custom spaCy NER layers..."):
                    # Process
                    if document_bytes and backend_online:
                        # Upload file via multi-part form
                        try:
                            files = {"file": (uploaded_file.name, document_bytes, "application/pdf")}
                            data = {"summary_type": sum_mode, "case_title": case_title_input}
                            res = httpx.post(f"{API_URL}/summarize", files=files, data=data, timeout=120.0)
                            result = res.json() if res.status_code == 200 else None
                        except Exception as e:
                            st.error(f"API file upload failure: {e}")
                            result = None
                    else:
                        result = run_pipeline(document_text, case_title_input, sum_mode)
                
                if result:
                    st.success("Analysis Completed!")
                    
                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.markdown(f"<div class='case-title-display'>⚖️ {result['case_title']}</div>", unsafe_allow_html=True)
                    
                    # Columns inside results card
                    res_col1, res_col2 = st.columns([3, 2])
                    
                    with res_col1:
                        st.markdown("#### 📝 Plain-Language Summary")
                        st.write(result['summary'])
                        
                    with res_col2:
                        st.markdown("#### 🏷️ Extracted Legal Entities")
                        
                        entities = result['entities']
                        
                        # Sections
                        st.markdown("**Statutory Sections & Articles**")
                        if entities.get("sections"):
                            st.markdown("<div class='badge-container'>" + "".join(
                                f"<span class='badge badge-section'>{s}</span>" for s in entities["sections"]
                            ) + "</div>", unsafe_allow_html=True)
                        else:
                            st.info("No specific legal sections identified.")
                            
                        # Citations
                        st.markdown("**Case Citations**")
                        if entities.get("citations"):
                            st.markdown("<div class='badge-container'>" + "".join(
                                f"<span class='badge badge-citation'>{c}</span>" for c in entities["citations"]
                            ) + "</div>", unsafe_allow_html=True)
                        else:
                            st.info("No citation reference patterns found.")
                            
                        # Judges
                        st.markdown("**Bench / Judges**")
                        if entities.get("judges"):
                            st.markdown("<div class='badge-container'>" + "".join(
                                f"<span class='badge badge-judge'>{j}</span>" for j in entities["judges"]
                            ) + "</div>", unsafe_allow_html=True)
                        else:
                            st.info("Could not extract judge names.")
                            
                        # Parties
                        st.markdown("**Litigating Parties**")
                        if entities.get("parties"):
                            st.markdown("<div class='badge-container'>" + "".join(
                                f"<span class='badge badge-party'>{p}</span>" for p in entities["parties"]
                            ) + "</div>", unsafe_allow_html=True)
                        else:
                            st.info("No litigant patterns identified.")
                            
                        # Verdicts
                        st.markdown("**Verdict / Outcome**")
                        if entities.get("verdicts"):
                            st.markdown("<div class='badge-container'>" + "".join(
                                f"<span class='badge badge-verdict'>{v}</span>" for v in entities["verdicts"]
                            ) + "</div>", unsafe_allow_html=True)
                        else:
                            st.info("No verdict indicator phrases parsed.")
                            
                    st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("Awaiting input judgment. Configure loading options on the left and click 'Generate Summary'.")

# ----------------- Navigation Mode 2: Browse Database -----------------
elif app_mode == "Browse Database":
    st.markdown("### 🗃️ Summarized Case Repository")
    cases = fetch_cases()
    
    if not cases:
        st.info("The database is currently empty. Go to the 'Upload & Process' tab to summarize your first legal document.")
    else:
        for case in cases:
            # Display each case as a card
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            col_left, col_right = st.columns([4, 1])
            
            with col_left:
                st.markdown(f"<div class='case-title-display'>⚖️ {case['case_title']}</div>", unsafe_allow_html=True)
                st.write(case['summary'])
                
                # Show minor badge previews
                st.markdown("**Key Tags:**")
                entities = case.get("entities", {})
                
                tags_html = ""
                # Add up to 3 of each tag category as a preview
                if entities.get("sections"):
                    tags_html += "".join(f"<span class='badge badge-section'>{s}</span>" for s in entities["sections"][:3])
                if entities.get("verdicts"):
                    tags_html += "".join(f"<span class='badge badge-verdict'>{v}</span>" for v in entities["verdicts"][:3])
                if entities.get("judges"):
                    tags_html += "".join(f"<span class='badge badge-judge'>{j}</span>" for j in entities["judges"][:3])
                if entities.get("citations"):
                    tags_html += "".join(f"<span class='badge badge-citation'>{c}</span>" for c in entities["citations"][:3])
                    
                if tags_html:
                    st.markdown(f"<div class='badge-container'>{tags_html}</div>", unsafe_allow_html=True)
                else:
                    st.caption("No entities extracted for this record.")
            
            with col_right:
                # Add a detail view and delete button
                st.write(f"Processed: {case['created_at'][:10]}")
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Action buttons using streamlit unique keys
                if st.button("Delete Case", key=f"del_{case['id']}"):
                    remove_case(case['id'])
                    st.success("Case deleted. Refreshing...")
                    st.rerun()
                    
            st.markdown("</div>", unsafe_allow_html=True)

# ----------------- Navigation Mode 3: Search Precedents -----------------
elif app_mode == "Search Precedents":
    st.markdown("### 🔍 Search Engine & Precedent Finder")
    st.write("Search cases in the system database using keywords, judge names, sections (e.g. 'IPC 302'), or outcomes.")
    
    search_q = st.text_input("Enter search query (e.g., 'bail', 'Section 302', 'dismissed')", "")
    
    if search_q:
        results = search_cases_query(search_q)
        if not results:
            st.warning(f"No cases found matching '{search_q}'.")
        else:
            st.success(f"Found {len(results)} cases matching '{search_q}':")
            for case in results:
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.markdown(f"<div class='case-title-display'>⚖️ {case['case_title']}</div>", unsafe_allow_html=True)
                
                col_s_left, col_s_right = st.columns([3, 2])
                with col_s_left:
                    st.write(case['summary'])
                with col_s_right:
                    entities = case.get("entities", {})
                    # Display entity badges
                    for cat, name, badge_cls in [
                        ("sections", "Statutes", "badge-section"),
                        ("citations", "Citations", "badge-citation"),
                        ("judges", "Bench", "badge-judge"),
                        ("verdicts", "Verdict", "badge-verdict")
                    ]:
                        if entities.get(cat):
                            st.write(f"**{name}:**")
                            badges = "".join(f"<span class='badge {badge_cls}'>{item}</span>" for item in entities[cat])
                            st.markdown(f"<div class='badge-container'>{badges}</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Enter a query in the search bar above to query precedents.")

# ----------------- Navigation Mode 4: Analytics & Insights -----------------
elif app_mode == "Analytics & Insights":
    st.markdown("### 📊 Legal Database Insights & Analytics")
    cases = fetch_cases()
    
    if not cases:
        st.info("No data available for analysis. Process court judgments first to build stats.")
    else:
        # Collect entity counts for reporting
        section_counts = {}
        verdict_counts = {}
        judge_counts = {}
        
        for case in cases:
            entities = case.get("entities", {})
            
            # Count sections
            for s in entities.get("sections", []):
                section_counts[s] = section_counts.get(s, 0) + 1
            # Count verdicts
            for v in entities.get("verdicts", []):
                verdict_counts[v] = verdict_counts.get(v, 0) + 1
            # Count judges
            for j in entities.get("judges", []):
                judge_counts[j] = judge_counts.get(j, 0) + 1
                
        col_metrics1, col_metrics2 = st.columns(2)
        
        with col_metrics1:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.subheader("Top Cited Sections")
            if section_counts:
                df_sec = pd.DataFrame(list(section_counts.items()), columns=["Section", "Mentions"]).sort_values(by="Mentions", ascending=False).head(10)
                st.bar_chart(data=df_sec.set_index("Section"), color="#6366f1")
                st.dataframe(df_sec, hide_index=True, use_container_width=True)
            else:
                st.info("No section mentions found in database.")
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_metrics2:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.subheader("Verdict Distribution")
            if verdict_counts:
                df_verd = pd.DataFrame(list(verdict_counts.items()), columns=["Outcome", "Count"]).sort_values(by="Count", ascending=False)
                st.bar_chart(data=df_verd.set_index("Outcome"), color="#a855f7")
                st.dataframe(df_verd, hide_index=True, use_container_width=True)
            else:
                st.info("No verdicts found in database.")
            st.markdown("</div>", unsafe_allow_html=True)
            
        # Judges Caseload Analytics
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Bench Caseload Distribution")
        if judge_counts:
            df_judge = pd.DataFrame(list(judge_counts.items()), columns=["Judge", "Cases Handled"]).sort_values(by="Cases Handled", ascending=False).head(10)
            st.bar_chart(data=df_judge.set_index("Judge"), color="#14b8a6")
            st.dataframe(df_judge, hide_index=True, use_container_width=True)
        else:
            st.info("No judge data found in database.")
        st.markdown("</div>", unsafe_allow_html=True)
