# RAG Output Schema & Usage Guide

This guide explains the structured metadata returned by the Docling + ChromaDB RAG system (`query_knowledge_base()`) and how to consume it in your backend API and frontend UI.

---

## 1. Function Return Signature

```python
from services.crew.rag_test import query_knowledge_base

matches: list[dict] = query_knowledge_base("What is the refund policy?", top_k=3)
```

Each dictionary in `matches` represents a retrieved document chunk with rich structural metadata.

---

## 2. Field Dictionary Schema

| Field Key | Data Type | Description | PDF Example | Markdown (.md) Example |
| :--- | :--- | :--- | :--- | :--- |
| `text` | `str` | Main text content of the chunk (fed to LLM). | `"Pro plan costs $99/mo..."` | `"Pro plan costs $99/mo..."` |
| `source` | `str` | Filename of origin document. | `"pricing_v2.pdf"` | `"sample_policy.md"` |
| `pages` | `str` | List of page numbers containing this chunk. | `"[1]"` or `"[2, 3]"` | `"N/A"` (MD has no pages) |
| `element_types` | `str` | List of layout element types detected by Docling. | `['section_header', 'table']` | `['list_item']` |
| `bboxes` | `str` | Bounding box coordinates `[left, top, right, bottom]` in points. | `"[[10.5, 120.0, 450.0, 300.0]]"` | `"N/A"` (MD has no coordinates) |
| `has_table` | `bool` | `True` if Docling parsed a table in this chunk. | `True` | `True` |
| `has_picture` | `bool` | `True` if Docling detected an image/figure in this chunk. | `True` | `False` |
| `table_snippet` | `str` | Extracted Markdown or HTML table content. | `"| Tier \| Price \|\n\|---\|---\|"` | `"| Tier \| Price \|\n\|---\|---\|"` |
| `distance` | `float` | Cosine distance score from ChromaDB (lower = closer match). | `0.3541` | `0.3541` |

---

## 3. How to Consume These Outputs in Backend & UI

### A. Feeding the LLM Agents (CrewAI)
Only send `text` (or `text` + `table_snippet`) to the LLM. 
* Do **NOT** send raw bounding box tuples `bboxes` or raw JSON coordinates to the LLM — it wastes prompt tokens and can confuse the model.

### B. PDF Bounding Boxes & Page Highlighting (`pages` + `bboxes`)
* `pages`: Tells your frontend PDF Viewer (e.g. PDF.js or React-PDF) which page to scroll to (e.g. Page `2`).
* `bboxes`: Provides `[left, top, right, bottom]` bounding box coordinates in PDF points. Your PDF Viewer draws a semi-transparent highlight box over that exact paragraph/table on the canvas.
* *Note:* Bounding box coordinates are extracted for **PDF and DOCX** files. Plain `.md` text files return `"N/A"`.

### C. Displaying Tables in UI (`has_table` + `table_snippet`)
* When `has_table == True`, `table_snippet` contains the Markdown table string (`| Col 1 | Col 2 |`).
* **UI Action:** Your frontend markdown renderer (e.g., `react-markdown` + `remark-gfm`) automatically renders `table_snippet` into a styled HTML `<table>` card underneath the conversational voice reply.

---

## 4. Quick Code Example (Backend Endpoint)

```python
from services.crew.rag_test import query_knowledge_base

def handle_user_query(user_message: str):
    rag_results = query_knowledge_base(user_message, top_k=3)
    
    # 1. Extract plain text context for CrewAI LLM
    context_for_llm = "\n\n".join(r["text"] for r in rag_results)
    
    # 2. Extract UI attachments (tables, image flags, PDF page links)
    ui_attachments = []
    for r in rag_results:
        if r["has_table"]:
            ui_attachments.append({
                "type": "table",
                "content": r["table_snippet"],
                "source": r["source"],
                "page": r["pages"]
            })
        if r["bboxes"] != "N/A":
            ui_attachments.append({
                "type": "pdf_highlight",
                "source": r["source"],
                "page": r["pages"],
                "bbox": r["bboxes"]
            })
            
    return {
        "context_for_llm": context_for_llm,
        "ui_attachments": ui_attachments
    }
```
