from threading import Lock

from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag.engine import RAGEngine

app = FastAPI(title="Local RAG Engine")
engine = RAGEngine()
inference_lock = Lock()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": len(engine.index.chunks)}


@app.post("/ask")
def ask(payload: AskRequest):
    # Serialize access to avoid concurrently allocating multiple local models.
    with inference_lock:
        return engine.ask(payload.question)
