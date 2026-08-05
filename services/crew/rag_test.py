import argparse
import os
import sys
import shutil
from pathlib import Path
from typing import Any, List, Dict

# Fix Windows Hugging Face Hub symlink privilege error [WinError 1314] & Silence Telemetry & TF
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

try:
    import huggingface_hub.file_download
    _orig_symlink = huggingface_hub.file_download._create_symlink

    def _safe_create_symlink(src_rel_or_abs, abs_dst, new_blob=False):
        try:
            _orig_symlink(src_rel_or_abs, abs_dst, new_blob=new_blob)
        except OSError:
            # Fallback to copyfile on Windows when non-admin symlink creation fails
            try:
                src_path = Path(abs_dst).parent / src_rel_or_abs
                if src_path.exists():
                    shutil.copyfile(src_path, abs_dst)
            except Exception:
                pass

    huggingface_hub.file_download._create_symlink = _safe_create_symlink
except Exception:
    pass

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dotenv import load_dotenv
load_dotenv(_REPO / ".env")

import chromadb
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker

DB_DIR = _REPO / "data" / "chroma_db"
COLLECTION_NAME = "q_ai_knowledge_base"


def get_chroma_collection():
    DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def ingest_document(file_path: str | Path) -> int:
    """Parse a document (PDF, DOCX, MD) via Docling, chunk it, and store in ChromaDB."""
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    print(f"[Docling] Parsing document: {path.name}...")
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import PdfFormatOption

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = False
        pipeline_options.do_table_structure = True
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
    except Exception:
        converter = DocumentConverter()

    result = converter.convert(str(path))
    doc = result.document

    print(f"[Docling] Splitting document into structured chunks...")
    chunker = HybridChunker()
    chunk_iter = chunker.chunk(doc)

    collection = get_chroma_collection()

    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    ids: List[str] = []

    for i, chunk in enumerate(chunk_iter):
        chunk_text = chunk.text.strip()
        if not chunk_text:
            continue

        page_numbers = []
        element_types = []
        bboxes = []
        table_snippet = ""

        if hasattr(chunk, "meta") and hasattr(chunk.meta, "doc_items"):
            for item in chunk.meta.doc_items:
                # Extract label / element type
                if hasattr(item, "label"):
                    lbl = str(item.label.value) if hasattr(item.label, "value") else str(item.label)
                    element_types.append(lbl)

                # Extract table snippet if element is a table
                if "table" in str(getattr(item, "label", "")).lower() or "|---" in chunk_text:
                    table_snippet = chunk_text

                # Extract provenance (page number + bounding box coordinates)
                if hasattr(item, "prov") and item.prov:
                    for p in item.prov:
                        if hasattr(p, "page_no"):
                            page_numbers.append(p.page_no)
                        if hasattr(p, "bbox") and p.bbox:
                            # docling bbox object has l, t, r, b or as_tuple()
                            if hasattr(p.bbox, "as_tuple"):
                                bboxes.append(str([round(v, 2) for v in p.bbox.as_tuple()]))
                            elif hasattr(p.bbox, "l"):
                                bboxes.append(str([round(p.bbox.l, 2), round(p.bbox.t, 2), round(p.bbox.r, 2), round(p.bbox.b, 2)]))

        unique_pages = sorted(list(set(page_numbers)))
        unique_elements = sorted(list(set(element_types)))
        has_table = "table" in [e.lower() for e in unique_elements] or "|---" in chunk_text
        has_picture = "picture" in [e.lower() for e in unique_elements] or "figure" in [e.lower() for e in unique_elements]

        doc_id = f"{path.stem}_chunk_{i}"
        documents.append(chunk_text)
        ids.append(doc_id)
        metadatas.append({
            "source_file": path.name,
            "source_path": str(path),
            "chunk_index": i,
            "page_numbers": str(unique_pages) if unique_pages else "N/A",
            "element_types": str(unique_elements) if unique_elements else "text",
            "bboxes": str(bboxes[:5]) if bboxes else "N/A",  # top 5 bboxes
            "has_table": has_table,
            "has_picture": has_picture,
            "table_snippet": table_snippet[:500] if table_snippet else "",
        })

    if documents:
        # Delete prior embeddings for the same file to prevent duplicates
        try:
            existing = collection.get(where={"source_file": path.name})
            if existing and existing["ids"]:
                collection.delete(ids=existing["ids"])
        except Exception:
            pass

        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids,
        )
        print(f"[RAG] Successfully ingested {len(documents)} chunks from {path.name} into ChromaDB.")

    return len(documents)


def ingest_directory(dir_path: str | Path) -> int:
    """Ingest all PDFs, DOCX, and MD files in a directory."""
    directory = Path(dir_path).resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f"Directory not found: {directory}")

    valid_exts = {".pdf", ".docx", ".md", ".txt", ".html"}
    files = [f for f in directory.iterdir() if f.suffix.lower() in valid_exts]

    total_chunks = 0
    for f in files:
        try:
            total_chunks += ingest_document(f)
        except Exception as e:
            print(f"Error ingesting {f.name}: {e}")

    return total_chunks


def query_knowledge_base(query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Query ChromaDB knowledge base for top matching document chunks."""
    collection = get_chroma_collection()
    count = collection.count()
    if count == 0:
        return []

    results = collection.query(
        query_texts=[query_text],
        n_results=min(top_k, count),
    )

    formatted = []
    if results and results.get("documents") and results["documents"][0]:
        for doc_text, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0] if "distances" in results and results["distances"] else [0.0]*top_k
        ):
            formatted.append({
                "text": doc_text,
                "source": meta.get("source_file", "Unknown"),
                "pages": meta.get("page_numbers", "N/A"),
                "element_types": meta.get("element_types", "text"),
                "bboxes": meta.get("bboxes", "N/A"),
                "has_table": meta.get("has_table", False),
                "has_picture": meta.get("has_picture", False),
                "table_snippet": meta.get("table_snippet", ""),
                "distance": round(distance, 4),
            })
    return formatted


def interactive_cli():
    collection = get_chroma_collection()
    print("=== Q-AI RAG CLI (Docling + ChromaDB with Bounding Box & Rich Metadata) ===")
    print(f"Vector Store Path: {DB_DIR}")
    print(f"Total Chunks in Collection: {collection.count()}\n")
    print("Commands:")
    print("  ingest <path_to_pdf_or_folder>  - Ingest PDF or folder")
    print("  query <search_text>            - Test retrieval with rich metadata")
    print("  stats                          - View index status")
    print("  clear                          - Clear vector index")
    print("  quit                           - Exit CLI\n")

    while True:
        try:
            user_input = input("RAG-CLI> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input or user_input.lower() in {"quit", "exit", "q"}:
            print("Bye.")
            break

        parts = user_input.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "ingest":
            if not arg:
                print("Usage: ingest <file_or_directory_path>")
                continue
            path = Path(arg)
            if path.is_dir():
                ingest_directory(path)
            elif path.is_file():
                ingest_document(path)
            else:
                print(f"Error: path '{arg}' does not exist.")

        elif cmd == "query" or cmd != "stats" and cmd != "clear":
            search_text = arg if cmd == "query" else user_input
            results = query_knowledge_base(search_text)
            if not results:
                print("No matching documents found in knowledge base (is it empty?).")
            else:
                print(f"\n--- Top {len(results)} RAG Matches ---")
                for idx, res in enumerate(results, 1):
                    flags = []
                    if res["has_table"]:
                        flags.append("TABLE DETECTED")
                    if res["has_picture"]:
                        flags.append("IMAGE/PICTURE DETECTED")
                    flag_str = f" [{', '.join(flags)}]" if flags else ""

                    print(f"\n[{idx}] Source: {res['source']} | Pages: {res['pages']}{flag_str}")
                    print(f"    Elements: {res['element_types']}")
                    print(f"    Bounding Boxes (BBox): {res['bboxes']}")
                    print(f"    Distance Score: {res['distance']}")
                    print(f"    Content:\n{res['text']}")
                    if res['table_snippet']:
                        print(f"    Extracted Table Snippet:\n{res['table_snippet']}")
                    print()
                print("------------------------------\n")

        elif cmd == "stats":
            print(f"Total Chunks in DB: {collection.count()}")

        elif cmd == "clear":
            collection.delete(where={})
            print("Vector collection cleared.")

        else:
            # Default to query if text typed
            results = query_knowledge_base(user_input)
            if not results:
                print("No matches found.")
            else:
                print(f"\n--- Top {len(results)} RAG Matches ---")
                for idx, res in enumerate(results, 1):
                    table_flag = " [TABLE DETECTED]" if res["has_table"] else ""
                    print(f"\n[{idx}] Source: {res['source']} (Pages: {res['pages']}){table_flag}")
                    print(f"    Content:\n{res['text']}\n")
                print("------------------------------\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Docling RAG test CLI")
    parser.add_argument("--ingest", type=str, help="Path to PDF file or directory to ingest")
    parser.add_argument("--query", type=str, help="Query text to search")
    args = parser.parse_args()

    if args.ingest:
        p = Path(args.ingest)
        if p.is_dir():
            ingest_directory(p)
        else:
            ingest_document(p)
    elif args.query:
        matches = query_knowledge_base(args.query)
        if not matches:
            print("No matching documents found.")
        else:
            print(f"\n--- Top {len(matches)} RAG Matches ---")
            for idx, res in enumerate(matches, 1):
                flags = []
                if res["has_table"]:
                    flags.append("TABLE DETECTED")
                if res["has_picture"]:
                    flags.append("IMAGE/PICTURE DETECTED")
                flag_str = f" [{', '.join(flags)}]" if flags else ""

                print(f"\n[{idx}] Source: {res['source']} | Pages: {res['pages']}{flag_str}")
                print(f"    Elements: {res['element_types']}")
                print(f"    Bounding Boxes (BBox): {res['bboxes']}")
                print(f"    Distance Score: {res['distance']}")
                print(f"    Content:\n{res['text']}")
                if res['table_snippet']:
                    print(f"    Extracted Table Snippet:\n{res['table_snippet']}")
                print()
            print("------------------------------\n")
    else:
        interactive_cli()
