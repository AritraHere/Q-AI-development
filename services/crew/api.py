"""Q-AI Stakeholder Voice System — FastAPI REST Server.

Clean Endpoint Surface:
- POST   /chat                  - Multi-turn conversation turn
- GET    /memory/{session_id}   - Retrieve active session memories
- DELETE /memory/{session_id}   - Clear session memory
- POST   /rag/ingest            - Upload document file (PDF, DOCX, MD, TXT)
- POST   /rag/query             - Search RAG knowledge base directly
- GET    /rag/stats             - Vector database status
- POST   /style/setup           - Compile text description into StyleProfile
- POST   /stt                   - Transcribe uploaded audio (AssemblyAI)
- POST   /tts                   - Synthesize speech from text (Murf AI)
- GET    /health                - Health check
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from typing import Any, List, Optional

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dotenv import load_dotenv

load_dotenv(_REPO / ".env")

from fastapi import FastAPI, File, Header, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from packages.shared.mock_stakeholder import MOCK_STAKEHOLDER_NAME, MOCK_STYLE_DESCRIPTION, MOCK_STYLE_PROFILE
from packages.shared.schemas import SessionInput, StyleProfile, TurnResult
from services.crew.crews.style_setup_crew import run_style_setup
from services.crew.memory_test import SessionMemoryManager
from services.crew.rag_test import get_chroma_collection, ingest_document, query_knowledge_base
from services.crew.review_loop import run_turn
from services.crew.speech import SpeechServiceError, synthesize_speech, transcribe_audio

app = FastAPI(
    title="Q-AI Stakeholder Voice API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- DTO Models ---

class ChatTurnRequest(BaseModel):
    stakeholder_name: str = Field(default=MOCK_STAKEHOLDER_NAME)
    stakeholder_style_description: str = Field(default=MOCK_STYLE_DESCRIPTION)
    customer_message: str
    conversation_history: str = Field(default="")
    business_context: str = Field(default="")
    session_id: Optional[str] = Field(default=None)


class RAGQueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=10)


class StyleSetupRequest(BaseModel):
    stakeholder_name: str
    style_description: str


class TTSRequest(BaseModel):
    text: str
    voice_id: Optional[str] = Field(default=None)


# --- Endpoints ---

@app.get("/")
def root():
    return {
        "status": "healthy",
        "service": "Q-AI Stakeholder Voice API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "Q-AI Stakeholder Voice API"}


@app.post("/chat", response_model=TurnResult)
def chat_turn(
    request: ChatTurnRequest,
    x_session_id: Optional[str] = Header(default=None, alias="X-Session-ID"),
):
    session_id = request.session_id or x_session_id or f"session_{uuid.uuid4().hex[:8]}"
    session_mgr = SessionMemoryManager(session_id=session_id)

    try:
        turn_result = run_turn(
            stakeholder_name=request.stakeholder_name,
            stakeholder_style_description=request.stakeholder_style_description,
            style_profile=MOCK_STYLE_PROFILE,
            conversation_history=request.conversation_history,
            customer_message=request.customer_message,
            business_context=request.business_context,
            session_memory_mgr=session_mgr,
        )
        session_mgr.add(request.customer_message)
        return turn_result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Turn error: {str(e)}",
        )


@app.get("/memory/{session_id}")
def get_memory(session_id: str):
    session_mgr = SessionMemoryManager(session_id=session_id)
    memories = session_mgr.get_all()
    return {"session_id": session_id, "count": len(memories), "memories": memories}


@app.delete("/memory/{session_id}")
def clear_memory(session_id: str):
    session_mgr = SessionMemoryManager(session_id=session_id)
    session_mgr.clear()
    return {"status": "success", "session_id": session_id}


@app.post("/rag/ingest")
async def ingest_file(file: UploadFile = File(...)):
    upload_dir = _REPO / "data" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / file.filename

    try:
        contents = await file.read()
        with open(file_path, "wb") as f:
            f.write(contents)

        count = ingest_document(file_path)
        return {"filename": file.filename, "chunks_ingested": count, "status": "success"}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Ingestion error: {str(e)}",
        )


@app.post("/rag/query")
def query_rag(request: RAGQueryRequest):
    try:
        matches = query_knowledge_base(query_text=request.query, top_k=request.top_k)
        return {"query": request.query, "count": len(matches), "matches": matches}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG query error: {str(e)}",
        )


@app.get("/rag/stats")
def rag_stats():
    try:
        collection = get_chroma_collection()
        return {"collection_name": collection.name, "total_chunks": collection.count()}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG stats error: {str(e)}",
        )


@app.post("/style/setup", response_model=StyleProfile)
def style_setup(request: StyleSetupRequest):
    try:
        profile = run_style_setup(request.stakeholder_name, request.style_description)
        if isinstance(profile, StyleProfile):
            return profile
        if hasattr(profile, "model_dump"):
            return StyleProfile.model_validate(profile.model_dump())
        return MOCK_STYLE_PROFILE
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Style setup error: {str(e)}",
        )


@app.post("/stt")
async def speech_to_text(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )

    try:
        result = transcribe_audio(audio_bytes)
        return {"text": result["text"]}
    except SpeechServiceError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Speech-to-text failed.",
        )


@app.post("/tts")
def text_to_speech(request: TTSRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text must not be empty.",
        )

    try:
        result = synthesize_speech(text, voice_id=request.voice_id)
        return {"audio_url": result["audio_url"], "text": text}
    except SpeechServiceError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Text-to-speech failed.",
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("services.crew.api:app", host="0.0.0.0", port=8000, reload=True)
