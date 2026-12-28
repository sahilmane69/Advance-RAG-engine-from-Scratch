import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rag.chunk import Chunk


class VectorIndex:
    def __init__(self, chunks, vectors, model_name, chunk_config):
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or len(chunks) != len(vectors) or not len(chunks):
            raise ValueError("Invalid index shape")
        if not np.isfinite(vectors).all():
            raise ValueError("Non-finite embeddings")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3):
            raise ValueError("Expected normalized embeddings")
        self.chunks = list(chunks)
        self.vectors = vectors
        self.model_name = model_name
        self.chunk_config = chunk_config

    def search(self, vector, k=5):
        q = np.asarray(vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.vectors.shape[1]:
            raise ValueError("Query dimension mismatch")
        norm = np.linalg.norm(q)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid query embedding")
        scores = self.vectors @ (q / norm)
        order = np.argsort(-scores, kind="stable")[:max(0, k)]
        return [(int(i), float(scores[i])) for i in order]

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors, allow_pickle=False)
        meta = {
            "schema_version": 1,
            "model_name": self.model_name,
            "chunk_config": self.chunk_config,
            "chunks": [asdict(c) for c in self.chunks],
        }
        (folder / "metadata.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if meta["schema_version"] != 1:
            raise ValueError("Unsupported index version")
        vectors = np.load(folder / "vectors.npy", allow_pickle=False)
        return cls(
            [Chunk(**c) for c in meta["chunks"]],
            vectors,
            meta["model_name"],
            meta["chunk_config"],
        )
