import hashlib
from dataclasses import dataclass

from rag.ingest import Document


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int | None
    start_token: int
    text: str


def chunk_documents(docs, tokenizer, size=180, overlap=30):
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")

    result = []
    step = size - overlap

    for doc in docs:
        ids = tokenizer.encode(doc.text, add_special_tokens=False)

        for start in range(0, len(ids), step):
            window = ids[start:start + size]
            text = tokenizer.decode(window, skip_special_tokens=True).strip()
            if not text:
                continue

            key = f"{doc.source}:{doc.page}:{start}:{text}"
            chunk_id = hashlib.sha256(key.encode()).hexdigest()[:20]
            result.append(Chunk(chunk_id, doc.source, doc.page, start, text))

            if start + size >= len(ids):
                break

    if not result:
        raise ValueError("No chunks generated")
    return result
