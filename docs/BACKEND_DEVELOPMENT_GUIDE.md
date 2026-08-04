# Q-AI Stakeholder Voice — Backend Development Guide

This document is the complete reference manual for backend developers working on the **Q-AI Stakeholder Voice System**. It covers the system architecture, REST API endpoints, RAG document ingestion, ephemeral Mem0 session memory, environment configuration, and deployment instructions.

---

## 1. System Architecture

The backend consists of five interconnected layers designed for speed (~30ms pre-classification) and high-fidelity stakeholder voice generation:

```
                       Client Application (Web / Mobile)
                                       │
                                       ▼ HTTP REST / JSON
                       ┌───────────────────────────────┐
                       │   FastAPI Web Server (api.py) │
                       └───────────────┬───────────────┘
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │  Pre-ML Orchestrator (~30ms)  │
                       │  • Scikit-Learn Classifiers   │
                       └───────┬───────────────┬───────┘
                               │               │
      ┌────────────────────────┴──┐         ┌──┴────────────────────────┐
      │ Mem0 Ephemeral Session    │         │ Docling + ChromaDB RAG    │
      │ • Scoped by session_id    │         │ • Vector Search           │
      │ • Ephemeral RAM state     │         │ • Bounding Boxes & Tables │
      └────────────────────────┬──┘         └──┬────────────────────────┘
                               │               │
                               └───────┬───────┘
                                       ▼ Context Injection
                       ┌───────────────────────────────┐
                       │    CrewAI 3-Agent Pipeline    │
                       │    1. Context Analyst         │
                       │    2. Response Strategist     │
                       │    3. Voice Composer          │
                       └───────────────┬───────────────┘
                                       │ Draft Output
                                       ▼
                       ┌───────────────────────────────┐
                       │  Python Quality Gate          │
                       │  • Style & AI-tell validation │
                       └───────────────┬───────────────┘
                                       │ Approved TurnResult
                                       ▼
                       Client Application (Web / Mobile)
```

---

## 2. Environment Configuration (`.env`)

Create a `.env` file at the workspace root based on `.env.example`:

```env
# Groq API Key (Powers CrewAI LLM Agents)
GROQ_API_KEY=gsk_your_groq_api_key_here

# LLM Models
FAST_MODEL=groq/llama-3.1-8b-instant
QUALITY_MODEL=groq/llama-3.3-70b-versatile

# HuggingFace & ChromaDB Settings
HF_HUB_DISABLE_SYMLINKS=1
HF_HUB_DISABLE_SYMLINKS_WARNING=1
ANONYMIZED_TELEMETRY=False

# Vector Store Collection Name
VECTOR_COLLECTION_NAME=q_ai_knowledge_base
```

---

## 3. REST API Endpoints Reference

The FastAPI application is located in [`services/crew/api.py`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/services/crew/api.py).

### Endpoint Summary Table

| HTTP Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Root status and API documentation links |
| `GET` | `/health` | Server health check probe |
| `POST` | `/chat` | Main multi-turn conversation turn |
| `GET` | `/memory/{session_id}` | Retrieve active Mem0 session memory facts |
| `DELETE` | `/memory/{session_id}` | Wipe session memory on logout / termination |
| `POST` | `/rag/ingest` | Upload document file (PDF, DOCX, MD, TXT) to index into ChromaDB |
| `POST` | `/rag/query` | Direct RAG vector search with bounding boxes & metadata |
| `GET` | `/rag/stats` | Get ChromaDB vector collection statistics |
| `POST` | `/style/setup` | Compile text description into structured `StyleProfile` |

---

### Endpoint Details & JSON Schemas

#### 1. System Health
- **`GET /health`**
  - **Response:**
    ```json
    {
      "status": "healthy",
      "service": "Q-AI Stakeholder Voice API"
    }
    ```

---

#### 2. Chat Turn Endpoint
- **`POST /chat`**
  - **Headers:** `X-Session-ID` (Optional string, used for ephemeral memory isolation).
  - **Request Body:**
    ```json
    {
      "stakeholder_name": "Alex",
      "stakeholder_style_description": "Casual but professional, warm, direct...",
      "customer_message": "What is included in the Enterprise plan?",
      "conversation_history": "Customer: Hi\nAlex: Hey — how can I help?",
      "business_context": "Company size: 20 seats",
      "session_id": "session_a1b2c3d4"
    }
    ```
  - **Response (`TurnResult`):**
    ```json
    {
      "analysis": "ML signals: intent=pricing...",
      "customer_reply": "Hey — our Enterprise plan includes unlimited seats...",
      "ml_scores": {
        "style_similarity": 0.70,
        "style_fidelity_score": 0.79,
        "latency_ms": 2850.4
      },
      "style_fidelity_score": 0.79,
      "flags": ["approved", "ml_gate_pass"],
      "rag_attachments": [
        {
          "source": "sample_policy.md",
          "pages": "N/A",
          "element_types": "['table']",
          "bboxes": "N/A",
          "has_table": true,
          "has_picture": false,
          "table_snippet": "| Tier | Seats | SLA |\n| Enterprise | Unlimited | 99.9% |",
          "distance": 0.3542
        }
      ],
      "session_memories": [
        "I run a 20-person company and we're on the Pro plan right now"
      ]
    }
    ```

---

#### 3. Session Memory Endpoints
- **`GET /memory/{session_id}`**
  - **Response:**
    ```json
    {
      "session_id": "session_a1b2c3d4",
      "count": 2,
      "memories": [
        {"memory": "Customer runs a 20-person company"},
        {"memory": "Currently subscribed to Pro plan"}
      ]
    }
    ```

- **`DELETE /memory/{session_id}`**
  - **Response:**
    ```json
    {
      "status": "success",
      "session_id": "session_a1b2c3d4"
    }
    ```

---

#### 4. RAG Knowledge Base Endpoints
- **`POST /rag/ingest`**
  - **Form Data:** `file` (`UploadFile`)
  - **Response:**
    ```json
    {
      "filename": "Anna-Data_CII_Presentation.pdf",
      "chunks_ingested": 12,
      "status": "success"
    }
    ```

- **`POST /rag/query`**
  - **Request Body:**
    ```json
    {
      "query": "agri-advisory SMS",
      "top_k": 3
    }
    ```
  - **Response:**
    ```json
    {
      "query": "agri-advisory SMS",
      "count": 1,
      "matches": [
        {
          "text": "Annadata ke liye Anna-Data...",
          "source": "Anna-Data_CII_Presentation.pdf",
          "pages": "[1]",
          "element_types": "['text']",
          "bboxes": "['[59.04, 256.2, 285.8, 272.29]']",
          "has_table": false,
          "has_picture": false,
          "table_snippet": "",
          "distance": 0.8776
        }
      ]
    }
    ```

- **`GET /rag/stats`**
  - **Response:**
    ```json
    {
      "collection_name": "q_ai_knowledge_base",
      "total_chunks": 45
    }
    ```

---

#### 5. Style Setup Endpoint
- **`POST /style/setup`**
  - **Request Body:**
    ```json
    {
      "stakeholder_name": "Alex",
      "style_description": "Casual but professional, warm, direct..."
    }
    ```
  - **Response:** Returns structured [`StyleProfile`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/packages/shared/schemas.py#L10-L24).

---

## 4. Local Execution & Interactive Swagger Docs

Start the FastAPI server locally:

```powershell
uvicorn services.crew.api:app --reload --port 8000
```

Once running:
- **Interactive Swagger UI:** `http://localhost:8000/docs`
- **ReDoc Documentation:** `http://localhost:8000/redoc`

---

## 5. Cloud Deployment (Render / Docker)

### Build & Start Commands on Render
1. Environment: **Python 3.11 – 3.13**
2. Build Command:
   ```bash
   pip install -r requirements.txt
   ```
3. Start Command:
   ```bash
   uvicorn services.crew.api:app --host 0.0.0.0 --port $PORT
   ```

---

## 6. Sample cURL Verification Requests

Start the server locally first:
`uvicorn services.crew.api:app --port 8000`

### 1. Root & Health Checks
```bash
# GET /
curl -X GET "http://localhost:8000/"

# GET /health
curl -X GET "http://localhost:8000/health"
```

### 2. Multi-Turn Chat
```bash
# POST /chat
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -H "X-Session-ID: test_session_123" \
  -d '{
    "customer_message": "I run a 20-person company and we are on the Pro plan right now",
    "conversation_history": ""
  }'
```

### 3. Session Memory
```bash
# GET /memory/{session_id}
curl -X GET "http://localhost:8000/memory/test_session_123"

# DELETE /memory/{session_id}
curl -X DELETE "http://localhost:8000/memory/test_session_123"
```

### 4. RAG Knowledge Base
```bash
# POST /rag/ingest (Upload document)
curl -X POST "http://localhost:8000/rag/ingest" \
  -F "file=@data/sample_policy.md"

# POST /rag/query (Search vector store)
curl -X POST "http://localhost:8000/rag/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is included in the Enterprise plan?",
    "top_k": 3
  }'

# GET /rag/stats (Vector DB status)
curl -X GET "http://localhost:8000/rag/stats"
```

### 5. Style Profile Setup
```bash
# POST /style/setup
curl -X POST "http://localhost:8000/style/setup" \
  -H "Content-Type: application/json" \
  -d '{
    "stakeholder_name": "Alex",
    "style_description": "Casual, warm, direct small-business owner voice."
  }'
```
