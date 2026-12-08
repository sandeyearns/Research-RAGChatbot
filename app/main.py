"""
main.py - the FastAPI backend (Diagram 2).

It does two jobs:
  1. serves the chat page from the frontend/ folder
  2. gives the page 4 API routes: /api/health, /api/sample, /api/upload, /api/ask
"""
import logging
import os
import threading
import uuid
from pathlib import Path
from typing import List, Literal

from dotenv import load_dotenv

load_dotenv()  # reads GROQ_API_KEY from the .env file when you run on your own PC

from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from . import rag  # noqa: E402

log = logging.getLogger("ragchat")
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
sample_lock = threading.Lock()

app = FastAPI(title="Research RAGChat")

# CORS lets a separate frontend (for example React on another port) call this API.
# Not needed when the page is served by this same app, but it does no harm.
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

api = APIRouter(prefix="/api")


# ---------------------------------------------------------------- data shapes (JSON)
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    doc_id: str
    question: str = Field(min_length=2, max_length=1000)
    history: List[Message] = Field(default_factory=list, max_length=20)


# ---------------------------------------------------------------- routes
@api.get("/health")
def health():
    """Open /api/health in the browser to check the server and the key."""
    return {"status": "ok", "model": rag.GROQ_MODEL, "key_set": bool(os.getenv("GROQ_API_KEY"))}


@api.post("/sample")
def use_sample():
    """Prepare the bundled sample paper (the RAG paper from the mentor's zip)."""
    try:
        with sample_lock:
            return rag.get_info("sample") or rag.build_index(
                rag.SAMPLE_PDF, "sample", "RAGPaper.pdf (sample)"
            )
    except Exception:
        log.exception("Sample failed")
        raise HTTPException(500, "Could not prepare the sample paper.")


@api.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    """Receive a PDF, build its FAISS index, send back doc_id + page/chunk counts."""
    name = (file.filename or "paper.pdf")[:100]
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")

    doc_id = uuid.uuid4().hex
    tmp_path = rag.UPLOAD_DIR / f"{doc_id}.pdf"
    limit = MAX_UPLOAD_MB * 1024 * 1024
    try:
        size = 0
        with open(tmp_path, "wb") as out:
            while True:
                block = file.file.read(1024 * 1024)
                if not block:
                    break
                size += len(block)
                if size > limit:
                    raise HTTPException(413, f"File is too big. The limit is {MAX_UPLOAD_MB} MB.")
                out.write(block)
        with open(tmp_path, "rb") as check:
            if check.read(5) != b"%PDF-":
                raise HTTPException(400, "This file is not a real PDF.")
        return rag.build_index(tmp_path, doc_id, name)
    except HTTPException:
        raise
    except ValueError as err:
        raise HTTPException(400, str(err))
    except Exception:
        log.exception("Upload failed")
        raise HTTPException(500, "Could not read this PDF. Please try another file.")
    finally:
        tmp_path.unlink(missing_ok=True)   # the PDF itself is not kept, only the index


@api.post("/ask")
def ask_question(body: AskRequest):
    """Question in, answer + page sources out."""
    try:
        history = [m.model_dump() for m in body.history]
        return rag.ask(body.doc_id, body.question.strip(), history)
    except KeyError:
        raise HTTPException(
            404,
            "I can't find this paper on the server any more (free servers restart). "
            "Please upload it again.",
        )
    except rag.ConfigError as err:
        raise HTTPException(500, str(err))
    except Exception as err:
        log.exception("Ask failed")
        text = str(err).lower()
        if "429" in text or "rate limit" in text or "rate_limit" in text:
            raise HTTPException(429, "Too many questions right now (free AI limit). Wait a minute.")
        raise HTTPException(502, "The AI service had a problem. Please try again.")


# ---------------------------------------------------------------- the web page
app.include_router(api)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")
