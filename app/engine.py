"""Document parsing, chunking, TF-IDF retrieval and answer generation.

No framework code lives here, so the whole pipeline can be tested without FastAPI.
"""
from __future__ import annotations

import io
import json
import os
import re
import threading
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


# --------------------------------------------------------------------------- #
# Text analysis
# --------------------------------------------------------------------------- #
def _stem(word: str) -> str:
    """Very light suffix stripper so 'invoices' matches 'invoice'."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def unigrams(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(w) for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 1]


def analyzer(text: str) -> list[str]:
    """Unigrams + bigrams, used by the TF-IDF vectorizer."""
    uni = unigrams(text)
    return uni + [f"{a}_{b}" for a, b in zip(uni, uni[1:])]


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s+", " ", para).strip()
        if para:
            sentences += [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"“(])', para) if s]
    return sentences


# --------------------------------------------------------------------------- #
# Parsing and chunking
# --------------------------------------------------------------------------- #
def extract_pages(filename: str, data: bytes) -> list[tuple[int, str]]:
    ext = Path(filename).suffix.lower()
    if ext in (".txt", ".md"):
        return [(1, data.decode("utf-8", errors="ignore"))]
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if ext == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        return [(1, "\n\n".join(parts))]
    raise ValueError(f"Unsupported file type '{ext}'. Use: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")


def chunk_pages(pages: list[tuple[int, str]], max_words: int = 120, overlap: int = 1) -> list[tuple[int, str]]:
    """Sentence-aware sliding window. Consecutive chunks share `overlap` sentences."""
    chunks: list[tuple[int, str]] = []
    for page, text in pages:
        current: list[str] = []
        count = 0
        for sentence in split_sentences(text):
            words = len(sentence.split())
            if current and count + words > max_words:
                chunks.append((page, " ".join(current)))
                current = current[-overlap:] if overlap else []
                count = sum(len(s.split()) for s in current)
            current.append(sentence)
            count += words
        if current:
            chunks.append((page, " ".join(current)))
    return chunks


# --------------------------------------------------------------------------- #
# Knowledge base (storage + retrieval)
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    doc_id: str
    doc_name: str
    idx: int  # position inside its document
    page: int
    text: str


class KnowledgeBase:
    def __init__(self, data_dir: str | None = None):
        self._lock = threading.RLock()
        self._docs: dict[str, dict] = {}
        self._chunks: list[Chunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._file = Path(data_dir) / "kb.json" if data_dir else None
        if self._file and self._file.exists():
            self._docs = json.loads(self._file.read_text())
            self._rebuild()

    # -- persistence / indexing ------------------------------------------------
    def _save(self) -> None:
        if self._file:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            self._file.write_text(json.dumps(self._docs))

    def _rebuild(self) -> None:
        self._chunks = [
            Chunk(d["id"], d["name"], i, c["page"], c["text"])
            for d in self._docs.values()
            for i, c in enumerate(d["chunks"])
        ]
        if not self._chunks:
            self._vectorizer, self._matrix = None, None
            return
        self._vectorizer = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform(c.text for c in self._chunks)

    # -- public API ------------------------------------------------------------
    def add_document(self, filename: str, data: bytes) -> dict:
        pages = extract_pages(filename, data)
        chunks = chunk_pages(pages)
        if not chunks:
            raise ValueError("No readable text found. Scanned PDFs need OCR first.")
        doc_id = uuid.uuid4().hex[:10]
        with self._lock:
            self._docs[doc_id] = {
                "id": doc_id,
                "name": filename,
                "pages": len(pages),
                "chunks": [{"page": p, "text": t} for p, t in chunks],
            }
            self._rebuild()
            self._save()
        return self.describe(doc_id)

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self._docs:
                return False
            del self._docs[doc_id]
            self._rebuild()
            self._save()
            return True

    def describe(self, doc_id: str) -> dict:
        d = self._docs[doc_id]
        return {"id": d["id"], "name": d["name"], "pages": d["pages"], "chunks": len(d["chunks"])}

    def list_documents(self) -> list[dict]:
        return [self.describe(i) for i in self._docs]

    def search(self, query: str, top_k: int = 4, doc_ids: list[str] | None = None,
               min_score: float = 0.05) -> list[tuple[Chunk, float]]:
        with self._lock:
            if self._vectorizer is None:
                return []
            scores = (self._matrix @ self._vectorizer.transform([query]).T).toarray().ravel()
            if doc_ids:
                mask = np.array([c.doc_id in doc_ids for c in self._chunks])
                scores = np.where(mask, scores, 0.0)
            order = np.argsort(scores)[::-1][:top_k]
            return [(self._chunks[i], float(scores[i])) for i in order if scores[i] >= min_score]


# --------------------------------------------------------------------------- #
# Conversation memory
# --------------------------------------------------------------------------- #
FOLLOW_UP_HINTS = {"it", "its", "this", "that", "they", "them", "those", "these", "he", "she", "his", "her", "also"}


class Sessions:
    def __init__(self, max_turns: int = 6):
        self._max = max_turns
        self._store: dict[str, deque] = {}

    def history(self, sid: str | None) -> list[tuple[str, str]]:
        return list(self._store.get(sid, [])) if sid else []

    def add(self, sid: str | None, question: str, answer: str) -> None:
        if sid:
            self._store.setdefault(sid, deque(maxlen=self._max)).append((question, answer))


def contextualize(question: str, history: list[tuple[str, str]]) -> str:
    """Make short follow-ups ('what about its price?') searchable by borrowing the last question."""
    if not history:
        return question
    words = re.findall(r"[a-z']+", question.lower())
    if len(words) <= 6 or FOLLOW_UP_HINTS & set(words):
        return f"{history[-1][0]} {question}"
    return question


# --------------------------------------------------------------------------- #
# Answer generation
# --------------------------------------------------------------------------- #
def extractive_answer(question: str, hits: list[tuple[Chunk, float]], max_sentences: int = 3) -> str:
    """Pick the sentences from the retrieved chunks that best match the question."""
    q_terms = set(unigrams(question))
    candidates = []
    for chunk, score in hits:
        for pos, sentence in enumerate(split_sentences(chunk.text)):
            overlap = len(q_terms & set(unigrams(sentence)))
            if overlap:
                candidates.append((overlap / max(len(q_terms), 1) + 0.5 * score, chunk, pos, sentence))
    candidates.sort(key=lambda c: c[0], reverse=True)

    picked, seen = [], set()
    for value, chunk, pos, sentence in candidates:
        if sentence not in seen:
            seen.add(sentence)
            picked.append((chunk.doc_id, chunk.idx, pos, sentence))
        if len(picked) == max_sentences:
            break
    picked.sort()  # restore reading order
    return " ".join(p[3] for p in picked)


def llm_answer(question: str, hits: list[tuple[Chunk, float]], history: list[tuple[str, str]]) -> str | None:
    """Optional: grounded generation with Claude. Returns None if no key or on any failure."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    import httpx

    context = "\n\n".join(f"[{i}] ({c.doc_name}, p.{c.page}) {c.text}" for i, (c, _) in enumerate(hits, 1))
    convo = "\n".join(f"Q: {q}\nA: {a}" for q, a in history[-3:])
    prompt = f"Context:\n{context}\n\nEarlier conversation:\n{convo or '(none)'}\n\nQuestion: {question}"
    try:
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={
                "model": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
                "max_tokens": 600,
                "system": ("Answer using only the numbered context. Cite sources like [1]. "
                           "If the context does not contain the answer, say so."),
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30,
        )
        resp.raise_for_status()
        return "".join(b.get("text", "") for b in resp.json()["content"]).strip() or None
    except Exception:
        return None


NO_ANSWER = "I couldn't find anything about that in the uploaded documents."


def answer_question(kb: KnowledgeBase, sessions: Sessions, question: str, top_k: int = 4,
                    doc_ids: list[str] | None = None, session_id: str | None = None) -> dict:
    history = sessions.history(session_id)
    hits = kb.search(contextualize(question, history), top_k=top_k, doc_ids=doc_ids)
    if not hits:
        return {"answer": NO_ANSWER, "mode": "none", "sources": []}

    answer = llm_answer(question, hits, history)
    mode = "llm" if answer else "extractive"
    if not answer:
        answer = extractive_answer(question, hits) or NO_ANSWER
    sessions.add(session_id, question, answer)
    return {
        "answer": answer,
        "mode": mode,
        "sources": [
            {"document": c.doc_name, "page": c.page, "score": round(s, 3), "text": c.text} for c, s in hits
        ],
    }
