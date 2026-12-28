from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, device="cpu"):
        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L6-v2",
            device=device,
            max_length=512,
        )

    def search(self, query, candidates, chunks, k=4):
        if not candidates:
            return []

        pairs = [(query, chunks[i].text) for i, _ in candidates]
        scores = self.model.predict(pairs, batch_size=8)
        ranked = [(i, float(s)) for (i, _), s in zip(candidates, scores)]
        return sorted(ranked, key=lambda x: (-x[1], x[0]))[:max(0, k)]
