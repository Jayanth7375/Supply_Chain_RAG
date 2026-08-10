"""
Streamlit application for Supply Chain RAG Assistant.

Can operate in two modes:
1. With FastAPI backend (recommended for bonus points)
2. Direct RAG mode (fallback)
"""

import os
import streamlit as st
from dotenv import load_dotenv
import requests
from typing import Dict, Any, Optional

# Import RAG modules for fallback mode
from ingest import ingest_documents
from rag import answer_question, check_collection_exists, get_collection_info

load_dotenv()

# ============================================================
# API Configuration
# ============================================================

FASTAPI_BASE_URL = os.getenv("FASTAPI_BASE_URL", "http://localhost:8000")
USE_API = True  # Set to False to use direct RAG mode

# ============================================================
# API Helper Functions
# ============================================================

def api_available() -> bool:
    """Check if FastAPI backend is running."""
    try:
        response = requests.get(f"{FASTAPI_BASE_URL}/", timeout=2)
        return response.status_code == 200
    except:
        return False


def call_api_ingest(uploaded_files: list) -> Optional[Dict[str, Any]]:
    """Call /ingest endpoint with multipart file upload."""
    if not uploaded_files:
        return None

    try:
        # Construct multipart payload for file upload
        files_payload = [
            (
                "files",
                (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "application/pdf"
                )
            )
            for uploaded_file in uploaded_files
        ]

        response = requests.post(
            f"{FASTAPI_BASE_URL}/ingest",
            files=files_payload,
            timeout=30
        )

        if response.status_code == 200:
            return response.json()
        elif response.status_code == 422:
            # Validation error - show details
            error_detail = response.json().get("detail", "Validation error")
            st.error(f"❌ Upload validation error: {error_detail}")
            return None
        elif response.status_code == 400:
            st.error("❌ Invalid file format (only PDFs allowed)")
            return None
        else:
            st.error(f"❌ API Error: {response.status_code}")
            return None
    except requests.exceptions.ConnectionError:
        return None
    except requests.exceptions.Timeout:
        st.error("❌ Upload request timed out")
        return None
    except Exception as e:
        st.error(f"❌ Upload error: {str(e)}")
        return None


def call_api_ask(question: str, top_k: int = 8) -> Optional[Dict[str, Any]]:
    """Call /ask endpoint."""
    try:
        payload = {"question": question, "top_k": top_k}
        response = requests.post(
            f"{FASTAPI_BASE_URL}/ask",
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            return response.json()
        elif response.status_code == 401:
            st.error("❌ OpenRouter API key not configured")
            return None
        elif response.status_code == 402:
            st.error("❌ Insufficient credits on OpenRouter")
            return None
        elif response.status_code == 404:
            st.error("❌ No documents indexed")
            return None
        else:
            st.error(f"❌ API Error: {response.status_code}")
            return None
    except requests.exceptions.ConnectionError:
        return None
    except requests.exceptions.Timeout:
        st.error("❌ API request timed out")
        return None
    except Exception as e:
        st.error(f"❌ API Error: {str(e)}")
        return None


def call_api_stats() -> Optional[Dict[str, Any]]:
    """Call /stats endpoint."""
    try:
        response = requests.get(f"{FASTAPI_BASE_URL}/stats", timeout=5)
        if response.status_code == 200:
            return response.json()
        else:
            return None
    except:
        return None

st.set_page_config(
    page_title="Supply Chain RAG Assistant",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.1rem;
    }
    .source-box {
        background-color: #f0f2f6;
        color: #000000;
        padding: 12px;
        border-radius: 6px;
        margin: 8px 0;
        border-left: 4px solid #0066cc;
    }
    .answer-box {
        background-color: #ffffff;
        color: #000000;
        padding: 16px;
        border-radius: 8px;
        border: 1px solid #e0e0e0;
        margin: 12px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title and description
st.title("📦 Supply Chain RAG Assistant")
st.markdown("""
Retrieve information from Meridian Components' supply chain documents.
Ask questions about supplier performance, procurement policies, and business rules.
""")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")

    # Check API availability
    api_is_running = api_available() if USE_API else False

    if USE_API:
        if api_is_running:
            st.success("✅ FastAPI Backend Connected")
            st.caption(f"Endpoint: {FASTAPI_BASE_URL}")
        else:
            st.warning("⚠️ FastAPI Backend Not Available")
            st.caption("Run: `uvicorn api.main:app --reload`")

    # API Key check
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        st.error("❌ OpenRouter API key not found. Create a .env file with OPENROUTER_API_KEY=...")
    else:
        st.success("✅ OpenRouter API key loaded")

    st.divider()

    # Collection status
    st.subheader("📊 Collection Status")

    if USE_API and api_is_running:
        # Get stats from API
        stats = call_api_stats()
        if stats:
            st.success(f"✅ Collection Ready")
            st.metric("Total Chunks", stats.get("total_chunks", 0))
            st.markdown("**Models:**")
            st.caption(f"Embedding: {stats.get('embedding_model', 'N/A')}")
            st.caption(f"LLM: {stats.get('llm_model', 'N/A')}")
        else:
            st.warning("⚠️ Unable to fetch collection stats")
    else:
        # Fallback to direct mode
        info = get_collection_info()
        if info.get("exists"):
            st.success(f"✅ Collection Ready")
            st.metric("Total Chunks", info.get("chunks", 0))
            st.markdown("**Indexed Documents:**")
            for doc in info.get("documents", []):
                st.text(f"  • {doc}")
        else:
            st.warning("⚠️ No indexed documents. Use the Index tab to process PDFs.")

    st.divider()

    # Information
    st.subheader("ℹ️ About")
    st.markdown("""
**Meridian Components Pvt. Ltd**
- Automotive electronics manufacturer
- Supply chain documents indexed:
  - Q1 FY2025-26 Performance Review
  - Procurement Policy Handbook v4.2
    """)


# Main content - tabs
tab1, tab2, tab3 = st.tabs(["📤 Index Documents", "❓ Ask Question", "ℹ️ Help"])

# TAB 1: INDEX DOCUMENTS
with tab1:
    st.header("Index Supply Chain Documents")

    st.markdown("""
**How it works:**
1. Upload one or more PDF files
2. Click "Index Documents" to process
3. Documents are chunked, embedded, and stored in ChromaDB
4. Use the "Ask Question" tab to query

**Note:** The two provided Meridian PDFs are already included in the data folder.
    """)

    # File uploader
    uploaded_files = st.file_uploader(
        "Upload PDF files (optional)",
        type=["pdf"],
        accept_multiple_files=True
    )

    # Indexing button
    if st.button("📑 Index Documents", use_container_width=True):
        with st.spinner("Processing documents..."):
            try:
                if USE_API and api_is_running:
                    # Use API
                    result = call_api_ingest(uploaded_files)
                    if result:
                        st.success(f"""
**Indexing Complete!**
- Files processed: {result.get('files', 0)}
- Total chunks in collection: {result.get('chunks', 0)}
- {result.get('message', '')}
                        """)
                    else:
                        st.error("Failed to ingest documents via API")
                else:
                    # Fallback to direct mode
                    new_added, total = ingest_documents()
                    st.success(f"""
**Indexing Complete!**
- New chunks added: {new_added}
- Total chunks in collection: {total}
                    """)

                # Refresh collection info
                st.rerun()

            except Exception as e:
                st.error(f"Error during indexing: {str(e)}")

    st.divider()

    # Show current status
    info = get_collection_info()
    if info.get("exists"):
        st.info(f"""
**Current Collection Status**
- Chunks indexed: {info.get("chunks", 0)}
- Documents: {', '.join(info.get("documents", []))}
        """)


# TAB 2: ASK QUESTION
with tab2:
    st.header("Ask a Question")

    # Check if collection exists
    if not check_collection_exists():
        st.warning("⚠️ No documents indexed yet. Please use the 'Index Documents' tab first.")
    else:
        # Question input
        question = st.text_area(
            "Enter your question:",
            placeholder="Example: Which supplier had the highest spend in Q1?",
            height=100
        )

        # Ask button
        if st.button("🔍 Get Answer", use_container_width=True):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Searching documents..."):
                    try:
                        if USE_API and api_is_running:
                            # Use API
                            result = call_api_ask(question, top_k=8)
                            if result:
                                # Display answer
                                st.markdown("### Answer")
                                st.markdown(f'<div class="answer-box">{result["answer"]}</div>', unsafe_allow_html=True)

                                # Display sources
                                if result.get("sources"):
                                    st.markdown("### Sources")
                                    for source in result["sources"]:
                                        file = source.get("file", "Unknown")
                                        page = source.get("page", "?")
                                        st.markdown(f'<div class="source-box"><strong>{file}</strong> — Page {page}</div>', unsafe_allow_html=True)
                                else:
                                    st.info("No specific sources (answer from general context)")
                        else:
                            # Fallback to direct mode
                            result = answer_question(question)

                            # Display answer
                            st.markdown("### Answer")
                            st.markdown(f'<div class="answer-box">{result["answer"]}</div>', unsafe_allow_html=True)

                            # Display sources
                            if result.get("sources"):
                                st.markdown("### Sources")
                                for source in result["sources"]:
                                    file = source.get("file", "Unknown")
                                    page = source.get("page", "?")
                                    st.markdown(f'<div class="source-box"><strong>{file}</strong> — Page {page}</div>', unsafe_allow_html=True)
                            else:
                                st.info("No specific sources (answer from general context)")

                            # Optional: Show retrieved chunks
                            with st.expander("🔍 Retrieved Context (Debug)"):
                                if result.get("retrieved_chunks"):
                                    for i, chunk in enumerate(result["retrieved_chunks"], 1):
                                        st.markdown(f"**Chunk {i}** (Page {chunk.get('page')} - {chunk.get('filename')})")
                                        st.text(chunk.get("content", "")[:500] + "...")
                                        st.divider()
                                else:
                                    st.text("No chunks retrieved")

                    except Exception as e:
                        st.error(f"Error: {str(e)}")


# TAB 3: HELP
with tab3:
    st.header("Help & Example Questions")

    st.markdown("""
### How the RAG System Works

1. **Retrieval**: Your question is converted to a vector and the most similar chunks from ChromaDB are found
2. **Context Building**: Those chunks are combined to form a context
3. **Generation**: GPT-4o reads the question + context and generates an answer
4. **Citation**: Sources (file + page) are extracted from the retrieved chunks

### Example Questions

**Single-Document Questions:**
- Which supplier had the highest spend in Q1, and what was its on-time delivery percentage?
- How many line stoppages happened in Q1, what was the total downtime, and what caused them?
- What is the approval authority for a purchase order worth ₹1.4 crore?

**Cross-Document Questions (Policy + Performance):**
- Kaveri Metals recorded 88.1% on-time delivery and 1,150 defects per million in Q1. Which policy clauses does this trigger, and what exactly must the buyer do?
- Microcontrollers are imported with a 46-day lead time. Using the safety-stock policy, how many days of stock should be held for this part?
- The microcontroller supplier is single-source. What does the sourcing policy require in this situation, and what is the company already doing about it?

**Trap Question (Should Refuse):**
- What is the annual salary of the Head of Procurement?

### Tips

- **Be specific**: Include metrics, supplier names, or policy section numbers when possible
- **Check sources**: Always verify retrieved sources match the answer
- **Cross-document questions**: These usually need slightly higher retrieval depth to pull from both PDFs
    """)

    st.divider()

    st.markdown("""
### Technical Details

- **Embeddings**: OpenAI text-embedding-3-small
- **LLM**: GPT-4o
- **Vector DB**: ChromaDB (persistent local storage)
- **Chunk Size**: 1200 characters with 150 character overlap
- **Top-K Retrieval**: 6 chunks
- **Temperature**: 0.1 (deterministic answers)
    """)
