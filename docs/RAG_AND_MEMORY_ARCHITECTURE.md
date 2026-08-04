# RAG Knowledge Base & Mem0 Ephemeral Session Memory Architecture

This document provides a guide to the **Docling + ChromaDB RAG Knowledge Base** and the **Mem0 Ephemeral Session Memory** modules built for the Q-AI Stakeholder Voice System.

---

## 1. Executive Summary & Architecture Overview

The system combines **Retrieval-Augmented Generation (RAG)** for factual knowledge lookups with **Ephemeral Multi-Turn Session Memory** for conversational context.

```
                   ┌─────────────────────────────────────────┐
                   │               User Query                │
                   └────────────────────┬────────────────────┘
                                        │
                                        ▼
                   ┌─────────────────────────────────────────┐
                   │    Pre-ML Orchestrator (~30ms)          │
                   │    • Intent & Emotion Classifiers       │
                   └─────────┬───────────────────┬───────────┘
                             │                   │
      ┌──────────────────────┴───┐           ┌───┴───────────────────────┐
      │ Mem0 Ephemeral Memory    │           │ Docling RAG Knowledge Base│
      │ • Filter: user_id=sess_id│           │ • ChromaDB Vector Index   │
      │ • Active turn facts      │           │ • Rich Docling Metadata   │
      └──────────────┬───────────┘           └───────────┬───────────────┘
                     │                                   │
                     └─────────────────┬─────────────────┘
                                       │ Context Injection
                                       ▼
                   ┌─────────────────────────────────────────┐
                   │    CrewAI 3-Agent Pipeline             │
                   │    1. Context Analyst                   │
                   │    2. Response Strategist               │
                   │    3. Stakeholder Voice Composer        │
                   └────────────────────┬────────────────────┘
                                        │ Draft Output
                                        ▼
                   ┌─────────────────────────────────────────┐
                   │   Python ML Quality Gate (Fast-Path)    │
                   │   • Style similarity & AI-tell check    │
                   └────────────────────┬────────────────────┘
                                        │ Approved Response
                                        ▼
                   ┌─────────────────────────────────────────┐
                   │        Dynamic Chat Output              │
                   │   • Voice Reply                         │
                   │   • Visual Reference Cards (Tables)     │
                   └─────────────────────────────────────────┘
```

---

## 2. RAG Knowledge Base (Docling + ChromaDB)

### Implementation
- **Source Module:** [`services/crew/rag_test.py`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/services/crew/rag_test.py)
- **Parser Engine:** `docling.document_converter.DocumentConverter` + `docling.chunking.HybridChunker`
- **Vector Database:** `chromadb.PersistentClient` (`data/chroma_db`)
- **Embedding Model:** Local `sentence-transformers/all-MiniLM-L6-v2` (100% free, offline)

### Key Capabilities
1. **Multi-Format Support:** Ingests `.pdf`, `.docx`, `.md`, `.txt`, and `.html` files.
2. **Rich Metadata Extraction:**
   - `page_numbers`: Exact page numbers where text/table originated.
   - `element_types`: Classification of document items (`text`, `table`, `picture`, `header`).
   - `bboxes`: Bounding box tuples `[left, top, right, bottom]` for front-end PDF highlighting.
   - `has_table` & `table_snippet`: Preserves formatted table layouts for visual display cards.
   - `has_picture`: Indicates presence of diagrams or images in chunk.

### How Frontend Developers Consume Bounding Boxes (`bboxes`)
Every conversation turn returns a structured [`TurnResult`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/packages/shared/schemas.py#L79-L90) object containing `rag_attachments`. Frontend UI components (Web/React/Mobile) access the exact chunk bounding boxes directly from `rag_attachments`:

```json
{
  "customer_reply": "Hey — the Pro plan includes 25 seats...",
  "rag_attachments": [
    {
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

#### Frontend PDF Highlighting Workflow:
1. **Source Document & Page:** Read `source` (e.g. `Anna-Data_CII_Presentation.pdf`) and `pages` (e.g. `[1]`).
2. **Bounding Box Coordinates:** Parse `bboxes` array containing `[left, top, right, bottom]` tuples normalized by Docling.
3. **UI Rendering:**
   - Render yellow highlight overlays on top of the PDF canvas viewer at the specified `[L, T, R, B]` coordinates.
   - For `has_table = true`, render the interactive table card using `table_snippet`.
   - For `has_picture = true`, trigger image overlay modal for that slide/page.

### Testing RAG via CLI
```powershell
# Interactive RAG CLI
python services/crew/rag_test.py

# Ingest custom document or folder
python services/crew/rag_test.py --ingest data/sample_policy.md

# Query RAG knowledge base directly
python services/crew/rag_test.py --query "What is included in the Enterprise plan?"
```

---

## 3. Ephemeral Per-Session Memory (Mem0)

### Implementation
- **Source Module:** [`services/crew/memory_test.py`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/services/crew/memory_test.py)
- **Memory Engine:** `mem0ai.Memory`
- **Embedding Model:** Local `sentence-transformers/all-MiniLM-L6-v2`
- **User Isolation:** All operations scoped with `filters={"user_id": session_id}`

### Multi-Tenant Protection on Render
To prevent User A's facts from mixing with User B's facts when deployed on cloud hosts like Render:
1. Every session generates a unique `session_id` (e.g. `session_a1b2c3d4`).
2. Search and retrieval operations are strictly scoped:
   ```python
   retrieved = memory.search(query, filters={"user_id": session_id})
   ```
3. **Automatic Ephemeral Cleanup:** When the CLI or user session terminates, `session_mgr.clear()` executes `memory.delete_all(user_id=session_id)`, erasing all session data from RAM/disk.

### Testing Mem0 via CLI
```powershell
# Standalone Mem0 test script
python services/crew/memory_test.py
```

---

## 4. Pre-ML Turn Orchestrator & Context Injection

### Implementation
- **Source Module:** [`services/crew/orchestrator.py`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/services/crew/orchestrator.py)

Before CrewAI agents execute, `prepare_turn_context()` runs in **~30ms**:
1. **Pre-ML Classifiers:** Predicts `intent`, `emotion`, `urgency`, and `escalation`.
2. **Mem0 Lookup:** Retrieves active facts relevant to current turn.
3. **Conditional RAG Query:** If `intent` requires domain knowledge (e.g., `pricing`, `support`, `inquiry`, `substantive`), executes ChromaDB similarity search.
4. **Context Assembly:** Injects both `rag_context` and `session_memory_context` into agent prompts (`services/crew/tasks/conversation_tasks.py`).

---

## 5. Dynamic Chat CLI Experience

### Source File
- [`services/crew/main.py`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/services/crew/main.py)

### Features
- **Clean Dialogue Prompt:** Conversational `You>` and `Alex>` interface.
- **Dynamic Status Indicator:** Displays `⏳ [Alex is processing turn...]` during pipeline execution.
- **In-Chat Commands:**
  - `/memory`: Inspect all facts stored in the active session memory.
  - `quit` / `exit`: Wipes ephemeral memory and exits cleanly.
- **Visual Reference Cards:** Renders `📊 Attached Reference Table` cards when table chunks are retrieved.
- **Debug Flag (`--debug`):** Displays raw ML scores, gate status, and RAG chunk metadata when needed.

### Running the Dynamic Chat CLI
```powershell
# Standard Dynamic Chat CLI
python -m services.crew.main

# Dynamic Chat CLI with Debug Scores & RAG Metadata
python -m services.crew.main --debug
```

---

## 6. Summary of Key Files

| Module / File | Description |
| :--- | :--- |
| [`services/crew/rag_test.py`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/services/crew/rag_test.py) | Docling parser + ChromaDB vector ingestion and retrieval |
| [`services/crew/memory_test.py`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/services/crew/memory_test.py) | Mem0 ephemeral session memory manager with user isolation |
| [`services/crew/orchestrator.py`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/services/crew/orchestrator.py) | Pre-ML orchestrator combining ML signals, Mem0, and RAG |
| [`services/crew/ml_gate.py`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/services/crew/ml_gate.py) | Python quality gate with fast-path approval for human-like voice |
| [`services/crew/review_loop.py`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/services/crew/review_loop.py) | Efficient turn reviewer with fallback protection and memory attachment |
| [`services/crew/main.py`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/services/crew/main.py) | Dynamic interactive chat CLI with visual cards and `/memory` command |
| [`docs/RAG_OUTPUT_SCHEMA.md`](file:///c:/Users/KIIT/Documents/GitHub/Q-AI-development/docs/RAG_OUTPUT_SCHEMA.md) | JSON schema guide for backend API and UI front-end developers |
