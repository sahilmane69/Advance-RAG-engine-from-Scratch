import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model_name=DEFAULT_EMBEDDER, device="cpu"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.tokenizer = self.model.tokenizer

    def encode(self, texts):
        return np.asarray(
            self.model.encode(
                list(texts),
                batch_size=16,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
