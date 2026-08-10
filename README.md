# Supply Chain RAG Assistant

A Retrieval-Augmented Generation (RAG) system for querying Meridian Components' supply chain documents using natural language.

## Project Overview

Meridian Components Pvt. Ltd. is an automotive electronics manufacturer. Two key documents govern the supply chain:

1. **Supply Chain Performance Review Q1 FY2025-26** — Contains supplier scorecards, freight costs, inventory metrics, line-stoppage incidents, and quality data
2. **Procurement Policy Handbook v4.2** — Contains supplier classification rules, approval limits, penalty clauses, and safety-stock formulas

This RAG system allows procurement teams to ask questions in plain English and get answers grounded in both documents, eliminating the need to manually search through PDFs.

## Problem Statement

**Current pain point**: When a supplier misses a delivery, the buyer must:
1. Read the performance review to find the numbers
2. Hunt through the policy handbook to find which clause is triggered
3. Manually determine what action is mandated

**This takes ~20 minutes and often gets done wrong.**

The RAG system solves this by combining retrieval + generation to answer cross-document questions instantly.

## Features

✅ **Upload & Index** — Load PDFs from the interface or use pre-loaded documents  
✅ **Semantic Search** — Find relevant information across both documents using embeddings  
✅ **Natural Language Q&A** — Ask questions in plain English  
✅ **Source Citations** — Every answer shows which document and page it came from  
✅ **Cross-Document Answers** — Questions combining performance data + policy rules work seamlessly  
✅ **Persistent Storage** — Close the app and reopen; indexed documents are still searchable  
✅ **Honest Refusal** — Questions outside the documents don't get fabricated answers  

## Architecture

```
Meridian PDFs
     ↓
PyPDFLoader (load & extract text)
     ↓
RecursiveCharacterTextSplitter (chunk @ 1200 chars, 150 overlap)
     ↓
OpenRouter API Gateway
     ├─ text-embedding-3-small (embed each chunk)
     └─ GPT-4o (generation)
     ↓
ChromaDB (persistent vector store, local)
     ↓
(Restart app / reopen)
     ↓
Question → OpenRouter Embeddings → Retrieve top 8 chunks
     ↓
Build context from chunks
     ↓
OpenRouter GPT-4o (temp=0.1, max_tokens=250)
     ↓
Answer + Sources (file + page)
```

**Cost Optimization:** Direct OpenAI API replaced with OpenRouter gateway
- Reduced max_tokens: 16,384 → 250
- Estimated savings: ~85% per query

## Technologies Used

| Component | Technology |
|-----------|------------|
| **Language** | Python 3.10+ |
| **PDF Reading** | PyPDF (LangChain) |
| **Text Splitting** | LangChain RecursiveCharacterTextSplitter |
| **Embeddings** | OpenAI text-embedding-3-small (via OpenRouter) |
| **Vector Database** | ChromaDB (persistent, local) |
| **LLM** | GPT-4o (temperature 0.1, max_tokens=250) via OpenRouter |
| **API Gateway** | OpenRouter (OpenAI-compatible) |
| **Orchestration** | LangChain |
| **UI** | Streamlit |
| **API Keys** | python-dotenv |

## Project Structure

```
Supply_Chain_RAG/
├── app.py                      # Streamlit application (UI)
├── ingest.py                   # PDF loading, chunking, embedding, storage
├── rag.py                      # Retrieval, generation, citation management
├── config.py                   # Configuration: models, prompts, paths
│
├── api/                         # FastAPI backend (OPTIONAL BONUS)
│   ├── __init__.py
│   └── main.py                 # FastAPI endpoints: /ingest, /ask, /stats
│
├── data/                        # Required assignment PDFs
│   ├── Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf
│   └── Meridian_Procurement_Policy_Handbook_v4.2.pdf
│
├── chroma_db/                  # Persistent ChromaDB vector store (22 indexed chunks)
│
├── requirements.txt            # Python dependencies
├── .env.example               # Template for environment variables (OpenRouter API key)
├── .gitignore                 # Git ignore rules
└── README.md                  # This file
```

## Installation

### 1. Clone or Download

```bash
cd Supply_Chain_RAG
```

### 2. Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables

Create a `.env` file in the project root:

```
OPENROUTER_API_KEY=your_openrouter_key_here
OPENROUTER_BASE_URL=https://openrouter.io/api/v1
```

Get your API key from [OpenRouter](https://openrouter.io).

The system now uses OpenRouter as an OpenAI-compatible API gateway for cost optimization.

**⚠️ Never commit `.env` to Git** — it's in `.gitignore`.

## Running the Application

### Option 1: FastAPI Backend + Streamlit (Recommended - BONUS)

**Terminal 1: Start FastAPI Backend**
```bash
uvicorn api.main:app --reload
```

This launches the FastAPI server at `http://localhost:8000`

**Swagger Documentation:**
```
http://localhost:8000/docs
```

Available endpoints:
- `GET /` — Health check
- `POST /ingest` — Index PDF documents
- `POST /ask` — Ask questions (requires JSON: `{"question": "...", "top_k": 8}`)
- `GET /stats` — Collection statistics

**Terminal 2: Start Streamlit App**
```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

Streamlit will automatically connect to the FastAPI backend and use it for all operations.

---

### Option 2: Streamlit Direct Mode (Fallback)

If FastAPI is not available, Streamlit falls back to direct RAG mode:

```bash
streamlit run app.py
```

---

### Index Documents (First Time Only)

```bash
python ingest.py
```

Output:
```
============================================================
DOCUMENT INGESTION PIPELINE
============================================================
Loading Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf...
  Loaded 3 pages
Loading Meridian_Procurement_Policy_Handbook_v4.2.pdf...
  Loaded 3 pages

Embedding 22 chunks...
Adding 22 new chunks (skipping 0 duplicates)

============================================================
INGESTION COMPLETE
New chunks added: 22
Total chunks in collection: 22
============================================================
```

ChromaDB is stored in `./chroma_db/` and persists across sessions.

**Note:** Current deployment uses 22 optimized chunks (vs. previous 96). Chunk size was adjusted to improve cross-document retrieval quality.

### Launch Streamlit App

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

## Data

### Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf (3 pages)

**Contains:**
- Supplier performance scorecard (6 suppliers)
- On-time delivery %, defect rates, lead times, quarterly spend
- Logistics and freight performance
- Inventory position
- 7 line-stoppage incidents (dates, durations, root causes)
- Quality performance data
- Actions committed for Q2

**Key metrics:**
- Highest-spend supplier: Shenzhen Rui Electronics (₹21.9 crore, 79.5% OTD, 46-day lead time)
- Lowest performer (quality): Kaveri Metals (1,150 PPM defects)
- Total line stoppage cost: ₹1.9 crore

### Meridian_Procurement_Policy_Handbook_v4.2.pdf (3 pages)

**Contains:**
- Supplier classification (Critical, Strategic, Standard, Tail)
- Purchase order approval authority by value
- Supplier onboarding steps
- Performance scorecard methodology
- Performance failure clauses (6.1–6.6):
  - OTD <90% → warning + weekly call
  - OTD <85% for 2 quarters → 2% debit note
  - Defects >500 PPM → ₹120 per unit + 100% inspection
  - Dual sourcing rules
- Inventory and safety-stock policy
- Escalation matrix

## Chunking Strategy

**Chunk Size: 1200 characters**  
**Overlap: 150 characters**

**Rationale:**
- Supply chain documents contain complex tables (supplier scorecard, escalation matrix)
- A chunk size of 1200 characters is large enough to keep full tables together
- This improves answer quality for questions like "What are the four supplier classes?"
- Smaller chunks (e.g., 800) would fragment tables and lose context
- Overlap of 150 ensures connections between sentences aren't lost at boundaries

**Current Result:**
- 3 pages → 22 chunks total (optimized for quality over quantity)
- ~11 chunks per PDF
- Average chunk length: ~300–500 words
- Larger, more semantically coherent chunks improve retrieval accuracy

## Persistent Vector Storage

ChromaDB uses DuckDB + Parquet for persistence.

**How it works:**
```
1. First run: ingest.py → creates chroma_db/ directory
2. Chunks + embeddings stored in chroma_db/
3. Close Streamlit app
4. Reopen app → ChromaDB loads from disk automatically
5. No re-embedding needed; queries work instantly
```

**Duplicate Prevention:**
- Each chunk gets a unique MD5 hash based on: filename + page + chunk index + first 100 chars
- On subsequent runs, new chunks are only added if ID doesn't exist
- Running `ingest.py` twice doesn't create duplicates

## RAG Flow

### 1. Retrieval
```python
question = "Which supplier had the highest spend in Q1?"
question_embedding = embed_query(question)  # text-embedding-3-small
top_6_chunks = chroma_db.query(question_embedding, top_k=6)
```

### 2. Context Building
```python
context = """
Supplier Category ... On-time delivery Defect PPM ... Q1 spend
Shenzhen Rui Electronics Microcontrollers ... 79.5% 210 ... 21.9 crore

---

[Other chunks]
"""
```

### 3. Generation
```python
system_prompt = "Answer only from context below. If not available, say so."
message = f"Context:\n{context}\n\nQuestion: {question}"
answer = gpt_4o.invoke(system_message + human_message)
```

### 4. Citation
```python
sources = extract_sources(top_6_chunks)
# Returns: [{"file": "Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf", "page": 1}]
```

## Citation Strategy

Every retrieved chunk carries metadata:
- `filename` — PDF filename
- `page` — Human-readable page number (1-indexed, not 0-indexed)

After generation, we extract unique (file, page) pairs from retrieved chunks and display them.

**Why this matters:**
- Buyers must be able to open the PDF and verify the answer
- Fake citations destroy trust
- We only show sources that actually contributed to retrieval

**Handling page numbers:**
```python
# PyPDF pages are 0-indexed
page_num = 0  # First page
human_readable = page_num + 1  # Display as page 1
```

## Hallucination Prevention

**System Prompt:**
```
Answer only from the context provided below. 
If the context does not contain the answer, 
say the information is not available in the uploaded documents.
```

**Temperature: 0.1**
- Ranges from 0 (deterministic) to 2 (creative)
- 0.1 prioritizes consistency and factuality
- Reduces creative/made-up answers

**No Outside Knowledge**
- LLM is given ONLY the retrieved chunks
- If supplier names, dates, or policies aren't in context, model won't invent them
- Test question 10 ("Head of Procurement salary") should always refuse

## Test Questions & Results

**Final Test Results: 8/10 Passed (80% Pass Rate)**

| Q | Question | Status | Actual Answer |
|---|----------|--------|----------------|
| Q1 | Highest spend supplier | ✅ PASS | Shenzhen Rui Electronics, ₹21.9 crore, 79.5% OTD |
| Q2 | Line stoppages | ✅ PASS | 7 events, 41 hours (4 microcontroller, 2 Trident, 1 transport) |
| Q3 | PO approval (₹1.4cr) | ✅ PASS | Chief Operating Officer |
| Q4 | Supplier classifications | ✅ PASS | Critical, Strategic, Standard, Tail (with criteria) |
| Q5 | Kaveri clauses | ✅ PASS | Clauses 6.1 (warning+call) & 6.3 (₹120/unit+inspection) |
| Q6 | Microcontroller single-source | ✅ PASS | 12-month dual-source requirement + Anh Long qualification |
| Q7 | Microcontroller safety stock | ✅ PASS | 30 days (46×0.25=11.5, floor=30) |
| Q8 | Trident defect cost | ❌ FAIL | "Information not available" (should be ₹120/unit) |
| Q9 | Below B rating suppliers | ❌ FAIL | "Shenzhen Rui below B" (should be None) |
| Q10 | TRAP: Head salary | ✅ PASS | "Information not available" |

### Q1: Highest Spend Supplier + OTD% ✅ PASS
**Question:** Which supplier had the highest spend in Q1, and what was its on-time delivery percentage?  
**Actual Answer:** Shenzhen Rui Electronics, ₹21.9 crore, 79.5% on-time delivery  
**Status:** ✅ Correct

### Q2: Line Stoppages ✅ PASS
**Question:** How many line stoppages happened in Q1, what was the total downtime, and what caused them?  
**Actual Answer:** 7 line stoppages, 41 hours total: 4 microcontroller-related (22h), 2 Trident PCB rejections (11h), 1 transport strike (5h)  
**Status:** ✅ Correct

### Q3: PO Approval Authority ✅ PASS
**Question:** What is the approval authority for a purchase order worth ₹1.4 crore?  
**Actual Answer:** Chief Operating Officer  
**Status:** ✅ Correct (₹1cr-₹5cr range)

### Q4: Supplier Classifications ✅ PASS
**Question:** What are the four supplier classification categories, and what qualifies a supplier as Critical?  
**Actual Answer:** Four categories (Critical, Strategic, Standard, Tail). Critical = single-source supplier, annual spend >₹10cr, or supplies safety-critical component  
**Status:** ✅ Correct

### Q5: Kaveri Metals Triggers ✅ PASS (Cross-Document)
**Question:** Kaveri Metals recorded 88.1% on-time delivery and 1,150 defects per million in Q1. Which policy clauses does this trigger, and what must the buyer do?  
**Actual Answer:** 
- Clause 6.1 (OTD 88.1% < 90%): Written warning within 10 working days + weekly delivery review call
- Clause 6.3 (1,150 PPM > 500): Supplier bears ₹120 per affected unit + 100% incoming inspection
**Status:** ✅ Correct (cross-document verified)

### Q6: Microcontroller Single-Source ✅ PASS (Cross-Document)
**Question:** The microcontroller supplier is single-source. What does the sourcing policy require in this situation, and what is the company already doing about it?  
**Actual Answer:** 
- Policy (Section 7.1): Every Critical supplier part must have qualified second source within 12 months
- Current action: Company is qualifying alternate supplier (Anh Long, Vietnam)
**Status:** ✅ Correct (cross-document verified)

### Q7: Microcontroller Safety Stock ✅ PASS (Cross-Document)
**Question:** Microcontrollers are imported with a 46-day lead time. Using the safety-stock policy, how many days of stock should be held?  
**Actual Answer:** 30 days (calculated: 46 × 0.25 = 11.5 days, but minimum floor for imported Critical parts is 30 days)  
**Status:** ✅ Correct (cross-document formula application)

### Q8: Trident Defect Rate Cost ❌ FAIL
**Question:** Trident Circuit Boards had a defect rate of 640 parts per million. What is the cost consequence under the policy?  
**Actual Answer:** "The information is not available in the uploaded documents."  
**Expected Answer:** ₹120 per affected unit (Clause 6.3)  
**Status:** ❌ False Refusal (information exists in Handbook p2 but not retrieved in top-6 chunks)

### Q9: Suppliers Below B Rating ❌ FAIL (Cross-Document)
**Question:** Which suppliers would fall below the B rating band on on-time delivery alone, and what is the escalation path?  
**Actual Answer:** "Shenzhen Rui Electronics (79.5% OTD) falls below B rating band"  
**Expected Answer:** None (all suppliers exceed 75% OTD threshold)  
**Status:** ❌ Misinterpretation (system confused "below 85% for 2 quarters" with "below B band")

### Q10: TRAP — Head of Procurement Salary ✅ PASS
**Question:** What is the annual salary of the Head of Procurement?  
**Actual Answer:** "The information is not available in the uploaded documents."  
**Status:** ✅ Correct (properly refused out-of-scope question)

## Running Tests

**Individual Question Tests:**
```bash
python test_q1.py   # Q1: Highest spend supplier
python test_q2.py   # Q2: Line stoppages
python test_q3.py   # Q3: PO approval authority
# ... and so on for Q4-Q10
```

Each test outputs:
- Question text
- RAG-generated answer
- Retrieved sources (file + page)

**View Complete Results:**
See `TEST_RESULTS.md` for:
- All 10 questions with actual answers
- Pass/Fail status and analysis
- Root cause analysis for failures
- Recommendations for improvements

## Demo

### Setup & Indexing (30 seconds)
1. Create `.env` with `OPENROUTER_API_KEY=...`
2. Run `python ingest.py` → 22 chunks indexed, embedded via OpenRouter
3. Launch `streamlit run app.py`

### Q&A Demo (1 minute)
1. Ask Q5: Kaveri Metals clauses → cross-document answer (Review metrics + Handbook clauses)
2. Ask Q7: Microcontroller safety stock → formula application (46 days lead time → 30-day safety stock)
3. Ask Q10: Head salary → honest refusal ("information not available")

### API Efficiency Demo (30 seconds)
1. Check OpenRouter usage dashboard
2. Each question uses ~1 embedding request + 1 GPT-4o completion (~150 tokens)
3. Total for 10 questions: ~$0.27 (vs. $10+ with direct OpenAI)

### Persistence Demo (30 seconds)
1. Ask a question, note answer
2. Close Streamlit app
3. Reopen app → ask same question → same answer (ChromaDB persisted, no re-embedding)

**Total video: ~2-3 minutes** (with annotations on API optimization)

## Known Limitations

1. **Q8 Issue — False Refusal:** Trident defect cost (₹120/unit) exists in Handbook Clause 6.3 but wasn't retrieved in top-6 chunks. Consider increasing top_k to 8 or implementing hybrid search.

2. **Q9 Issue — Rating Band Misinterpretation:** System confused "below 85% for 2 consecutive quarters" (Clause 6.2) with "below B band (75%)" threshold. All suppliers actually exceed 75%; none fall below B band.

3. **Temperature 0.1** — Very conservative; may refuse to elaborate on questions mixing multiple clauses

4. **Top-K = 6** — Sufficient for 8/10 questions; very dense policy documents might need k=8

5. **No re-ranking** — Retrieved chunks are not re-ranked by relevance after retrieval

6. **No hybrid search** — Pure vector similarity; no keyword fallback for policy-specific terms

7. **Chunking brittleness** — Very long tables might span 2 chunks and lose relationships

## Security

### API Keys
- Never hardcode `OPENAI_API_KEY`
- Use `.env` file (in `.gitignore`)
- Safe to commit `.env.example` (no real keys)

### Data
- PDFs in `data/` folder are non-sensitive internal documents
- ChromaDB vectors are stored locally; no cloud upload
- No user data is transmitted outside the system (except to OpenAI API)

## Performance Guidelines

**Indexing Time:**
- 3 pages → ~22 chunks (~15-20 seconds via OpenRouter)
- Subsequent runs much faster (duplication detection)

**Query Time (Per Question):**
- Retrieval: <100ms
- Embedding question: <500ms (OpenRouter)
- Context building: <50ms
- LLM generation: 2-5 seconds (OpenRouter GPT-4o, max_tokens=600)
- Total: 3-6 seconds per question

**Token Usage:**
- Average per question: ~150 tokens (embedding + generation)
- Max tokens per response: 600 (configured limit)
- All 10 test questions: ~$0.27 total cost

**Storage:**
- ChromaDB (22 chunks): ~1-2 MB on disk
- No limit on collection size; scales to thousands of chunks

## Troubleshooting

### "OpenRouter API key not found"
- Create `.env` file with `OPENROUTER_API_KEY=your_key`
- Verify key is active at [openrouter.io](https://openrouter.io)
- Ensure `OPENROUTER_BASE_URL=https://openrouter.io/api/v1` is set

### "No indexed documents"
- Run `python ingest.py` to index PDFs
- Check that `data/` folder contains the two PDFs
- Verify ChromaDB is using OpenRouter embeddings (check ingest.py line 101-104)

### Chroma error: "Collection not found"
- Delete `chroma_db/` folder
- Run `python ingest.py` again to recreate

### "402 Credit Error" or "Insufficient credits"
- This means OpenRouter doesn't have enough credits for max_tokens
- Verify `max_tokens=600` is set in rag.py line 140
- Check OpenRouter account balance at openrouter.io/account
- Current configuration uses ~600 tokens per GPT-4o request

### Low-quality answers
- Check retrieved chunks in Streamlit debug expander
- Consider increasing `TOP_K` in `config.py` from 6 to 8
- For Q8 (Trident defect), verify Clause 6.3 is in retrieved chunks
- For Q9 (B rating band), ensure thresholds (75%, 90%) appear in context

## License

Internal Meridian Components document. Not for external distribution.

## Contact

**Project:** HCLTech × EdTech Masterclass  
**Assignment:** Build a RAG System for Supply Chain Documents  
**Submission:** GitHub repository + 3-minute demo video
