# Kathuskan Thavarajah — AI/ML & Data Science Portfolio (+ VoxFolio Voice Agent)

Live interactive portfolio showcasing end-to-end Machine Learning applications, NLP pipelines, PySpark/Databricks forecasting, Power BI analytics, and Full-Stack MERN apps — with a built-in agentic voice assistant that lets recruiters query any project hands-free.

---

## 🎙️ Featured Architecture: VoxFolio MCP (Voice & RAG Assistant)

### How it Works

```
Browser Mic (Web Speech API)
        │  STT transcript
        ▼
  score_chunks()  ←── TF-IDF + keyword boost
        │  top-2 chunks + score
        ▼
  Route Decision (threshold ≥ 0.22)
     ┌──────────────┬──────────────────┐
     │ Portfolio hit │  Off-topic / chat │
     ▼               ▼
  Groq LLM        Deterministic
  (8B-Instant)    fallback + Groq
     └──────┬───────┘
            │ spoken_reply
            ▼
   edge-tts (en-US-ChristopherNeural)
            │ Base64 MP3
            ▼
   Browser Audio + UI Tool-Call
   (OPEN_MODAL / SCROLL / DOWNLOAD_CV)
```

### Pipeline Components

| Layer | Technology | Detail |
|---|---|---|
| **STT** | Browser `Web Speech API` | Zero-latency, runs entirely client-side |
| **Retrieval (RAG)** | `Scikit-learn` TF-IDF `ngram_range=(1,2)` + cosine similarity | `< 15 ms` retrieval; keyword-boosted scoring picks **top-2 chunks** for context |
| **LLM Synthesis** | Groq `llama-3.1-8b-instant` | ~3× faster than the 70B model; 120-token cap prevents mid-sentence truncation |
| **Guardrails / Fallback** | Deterministic Python handler | Handles greetings, chitchat, and off-topic queries without an LLM call |
| **TTS** | Microsoft Neural `edge-tts` (`en-US-ChristopherNeural`, `+5%` rate) | Streamed → Base64 MP3 sent in the same response payload |
| **DOM Tool-Calling** | Custom JSON `ui_tool_call` field | Executes `OPEN_MODAL`, `SCROLL`, `DOWNLOAD_CV`, `TOGGLE_THEME` |
| **Transport** | `FastAPI` + `uvicorn[standard]` | Single persistent `httpx.AsyncClient` with HTTP/2 reuse |

---

## ⚡ Performance Optimisations (v2 → v3)

The following changes were applied to `backend/app.py` to reduce end-to-end latency and improve answer relevance:

### Speed

| Change | Before | After | Saving |
|---|---|---|---|
| HTTP client lifecycle | New `AsyncClient` per request (TCP + TLS handshake every call) | Single module-level `AsyncClient` created at startup via FastAPI `lifespan`, reused across all requests | **~30–80 ms/call** |
| Groq model | `llama-3.3-70b-versatile` | `llama-3.1-8b-instant` | **~60–70 % lower LLM latency** |
| HTTP version | HTTP/1.1 | HTTP/2 (`httpx[http2]`) — multiplexes requests over one connection | Reduced head-of-line blocking |
| uvicorn | `uvicorn` (single worker) | `uvicorn[standard]` (enables `uvloop` + `httptools` on Linux) | Lower async event-loop overhead |

### Relevance

| Change | Before | After | Why |
|---|---|---|---|
| Retrieval context | Single top-1 chunk injected into LLM | **Top-2 chunks** injected as _Primary fact_ + _Supporting fact_ | Richer context for queries that sit between two topics |
| Match threshold | `>= 0.18` (too permissive — noise chunks hit the LLM) | `>= 0.22` | Noisy low-score queries now route to the deterministic fallback which handles them more naturally |
| `max_tokens` | `95` (caused mid-sentence cut-offs) | `120` | Two clean spoken sentences always fit |
| Score vectorisation | Python `for` loop over all chunks | NumPy array ops + `np.argsort` | Consistent `< 2 ms` scoring even as the KB grows |

---

## 🚀 Projects Highlighted

1. **AutoValue LK** — Random Forest Vehicle Valuation Engine (`FastAPI`, `Scikit-learn`, `React`, $R^2 = 0.739$ across 11,750 listings)
2. **Shelv** — Full-Stack Book Marketplace (`MongoDB`, `Express`, `React`, `Node.js`, `Stripe`, 3-Role RBAC)
3. **IBM Stock Forecasting** — Time-Series Pipeline (`Azure Databricks`, `PySpark`, `ARIMA`, 16,272 records)
4. **LitPredict** — NLP Book Rating Predictor (`TF-IDF`, `VADER`, `Random Forest`, 0.17 Star MAE)
5. **SL Automotive Market BI** — 3-Page Interactive Report (`Power BI`, `DAX`, `Power Query`)
6. **Pocket Manager** — Full-Stack Personal Finance Tracker (`React`, `Node.js`, `MySQL`)

---

## 🗂️ Repo Structure

```
portfolio-voice-agent/
├── index.html              # Single-file portfolio (Tailwind CSS, Vanilla JS)
└── backend/
    ├── app.py              # FastAPI + RAG + Groq LLM + edge-tts agent
    ├── requirements.txt    # Python dependencies
    └── Dockerfile          # Hugging Face Spaces–compatible container
```

---

## 🛠️ Local Development

```bash
# 1. Create and activate a virtual environment
cd backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your Groq API key (optional — deterministic fallback works without it)
export GROQ_API_KEY="gsk_..."

# 4. Start the FastAPI server
uvicorn app:app --reload --port 8000

# 5. Open index.html in your browser and point the voice widget at http://localhost:8000
```

---

## 🐳 Docker / Hugging Face Spaces

```bash
docker build -t voxfolio-backend ./backend
docker run -p 7860:7860 -e GROQ_API_KEY="gsk_..." voxfolio-backend
```

The `Dockerfile` targets **port 7860** (Hugging Face Spaces default). Set `GROQ_API_KEY` as a Space secret for LLM-enhanced responses.

---

## 📬 Contact

| | |
|---|---|
| **Email** | TKathuskan@gmail.com |
| **Phone** | +94 75 811 4531 |
| **Location** | Sri Lanka |
