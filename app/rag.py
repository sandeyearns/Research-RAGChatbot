"""
rag.py - the RAG engine (Diagram 1).

One time, when a paper arrives:
    PDF -> text (PyPDF) -> chunks (LangChain splitter) -> embeddings (MiniLM) -> FAISS (saved)
Every question:
    question -> embedding -> top 4 similar chunks -> prompt -> Groq LLM -> answer + page numbers
"""
import json
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastembed import TextEmbedding
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# ---------------------------------------------------------------- settings
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
INDEX_DIR = DATA_DIR / "indexes"      # one folder per paper (FAISS files)
UPLOAD_DIR = DATA_DIR / "uploads"     # PDFs wait here for a moment, then are deleted
SAMPLE_PDF = BASE_DIR / "sample" / "RAGPaper.pdf"
EMBED_CACHE_DIR = os.getenv("EMBED_CACHE_DIR", str(BASE_DIR / ".cache" / "fastembed"))

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
CHUNK_SIZE = 1000       # same numbers as the mentor's notebook
CHUNK_OVERLAP = 200
TOP_K = 4               # how many chunks we send to the LLM
MAX_PAGES = int(os.getenv("MAX_PAGES", "80"))
MAX_SAVED_PAPERS = 10   # free servers have small disks, so old papers are deleted

INDEX_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DOC_ID_PATTERN = re.compile(r"^(sample|[0-9a-f]{32})$")

SYSTEM_PROMPT = """You are Research RAGChat, a friendly assistant that explains research papers.
Rules:
- Answer ONLY from the context given below. Do not use outside knowledge.
- If the answer is not in the context, say: "I could not find this in the paper."
- Use simple words. Keep the answer short (3-6 sentences) unless the user asks for more.
- Write plain text only. No markdown symbols like ** or #. Use "-" for bullet points.
- Mention page numbers like (p. 3) when you use the context."""

CONDENSE_PROMPT = """Given the chat history and a follow-up question, rewrite the follow-up
question so it makes sense on its own. If it already makes sense on its own, return it unchanged.
Return only the question, nothing else.

Chat history:
{history}

Follow-up question: {question}
Standalone question:"""


class ConfigError(Exception):
    """Something is missing in the setup (for example the Groq key)."""


# ---------------------------------------------------------------- embeddings
class MiniLMEmbeddings(Embeddings):
    """Turns text into 384 numbers (a vector). Same MiniLM model, run with ONNX (no PyTorch)."""

    def __init__(self) -> None:
        self.model = TextEmbedding(model_name=EMBED_MODEL, cache_dir=EMBED_CACHE_DIR)

    def _encode(self, texts: List[str]) -> List[List[float]]:
        vectors = np.array(list(self.model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text])[0]


# Heavy objects are created only when first needed, then reused.
_lock = threading.Lock()
_embeddings: Optional[MiniLMEmbeddings] = None
_llm: Optional[ChatGroq] = None
_stores: Dict[str, FAISS] = {}   # papers kept in memory: doc_id -> FAISS


def get_embeddings() -> MiniLMEmbeddings:
    global _embeddings
    with _lock:
        if _embeddings is None:
            _embeddings = MiniLMEmbeddings()
        return _embeddings


def get_llm() -> ChatGroq:
    global _llm
    with _lock:
        if _llm is None:
            key = os.getenv("GROQ_API_KEY", "").strip()
            if not key:
                raise ConfigError("GROQ_API_KEY is missing. Add it to your .env file.")
            _llm = ChatGroq(model=GROQ_MODEL, api_key=key, temperature=0.2)
        return _llm


# ---------------------------------------------------------------- step 1: prepare the paper
def is_valid_doc_id(doc_id: str) -> bool:
    return bool(DOC_ID_PATTERN.match(doc_id or ""))


def _remember(doc_id: str, store: FAISS) -> None:
    with _lock:
        _stores[doc_id] = store
        while len(_stores) > 5:                      # keep at most 5 papers in memory
            _stores.pop(next(iter(_stores)))


def _prune_old_papers() -> None:
    folders = [p for p in INDEX_DIR.iterdir() if p.is_dir() and p.name != "sample"]
    folders.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for old in folders[MAX_SAVED_PAPERS:]:
        shutil.rmtree(old, ignore_errors=True)
        with _lock:
            _stores.pop(old.name, None)


def get_info(doc_id: str) -> Optional[dict]:
    if not is_valid_doc_id(doc_id):
        return None
    path = INDEX_DIR / doc_id / "info.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_index(pdf_path: Path, doc_id: str, filename: str) -> dict:
    """PDF -> text -> chunks -> embeddings -> FAISS index saved in data/indexes/<doc_id>/."""
    total_pages = len(PdfReader(str(pdf_path)).pages)
    if total_pages > MAX_PAGES:
        raise ValueError(
            f"This PDF has {total_pages} pages. The free demo allows up to {MAX_PAGES}."
        )

    pages = PyPDFLoader(str(pdf_path)).load()                  # one Document per page
    pages = [p for p in pages if p.page_content.strip()]
    if not pages:
        raise ValueError("No text found. This PDF may be a scanned image.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(pages)

    store = FAISS.from_documents(chunks, get_embeddings())     # embeddings + FAISS
    folder = INDEX_DIR / doc_id
    store.save_local(str(folder))                              # saves index.faiss + index.pkl

    info = {"doc_id": doc_id, "filename": filename, "pages": total_pages, "chunks": len(chunks)}
    (folder / "info.json").write_text(json.dumps(info), encoding="utf-8")
    _remember(doc_id, store)
    _prune_old_papers()
    return info


def get_store(doc_id: str) -> FAISS:
    """Get a paper's FAISS index (from memory, or load it from disk). KeyError if not found."""
    if not is_valid_doc_id(doc_id):
        raise KeyError(doc_id)
    with _lock:
        store = _stores.get(doc_id)
    if store is not None:
        return store
    folder = INDEX_DIR / doc_id
    if not (folder / "index.faiss").exists():
        raise KeyError(doc_id)
    # allow_dangerous_deserialization is OK here: we only load files our own app created.
    store = FAISS.load_local(str(folder), get_embeddings(), allow_dangerous_deserialization=True)
    _remember(doc_id, store)
    return store


# ---------------------------------------------------------------- step 2: answer a question
def _as_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    parts = [b if isinstance(b, str) else b.get("text", "") for b in content]
    return "".join(parts).strip()


def condense_question(question: str, history: List[dict]) -> str:
    """Follow-up like 'explain it more' becomes a full question (the notebook did this too)."""
    if not history:
        return question
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in history[-6:]]
    prompt = CONDENSE_PROMPT.format(history="\n".join(lines), question=question)
    try:
        reply = get_llm().invoke([HumanMessage(content=prompt)])
        return _as_text(reply.content) or question
    except Exception:
        return question


def ask(doc_id: str, question: str, history: List[dict]) -> dict:
    store = get_store(doc_id)
    standalone = condense_question(question, history)

    docs = store.similarity_search(standalone, k=TOP_K)        # find the 4 closest chunks
    context = "\n\n".join(
        f"[Page {int(d.metadata.get('page', 0)) + 1}]\n{d.page_content}" for d in docs
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {standalone}"),
    ]
    reply = get_llm().invoke(messages)                         # Groq gpt-oss-120b
    answer = _as_text(reply.content) or "Sorry, the AI sent an empty answer. Please try again."

    sources = [
        {
            "page": int(d.metadata.get("page", 0)) + 1,
            "text": " ".join(d.page_content.split())[:240],
        }
        for d in docs
    ]
    return {"answer": answer, "sources": sources}
