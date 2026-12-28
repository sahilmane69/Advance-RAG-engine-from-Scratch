import argparse
import json
from pathlib import Path
from time import perf_counter

from rag.engine import RAGEngine


def recall_at_k(retrieved, relevant):
    return len(set(retrieved) & set(relevant)) / len(set(relevant))


def reciprocal_rank(retrieved, relevant):
    return next((1 / rank for rank, source in enumerate(retrieved, 1)
                 if source in relevant), 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--questions", default="evaluation/questions.json")
    args = parser.parse_args()
    if not 1 <= args.k <= 20:
        parser.error("--k must be between 1 and 20")
    cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if not cases or any(not c["relevant"] for c in cases):
        parser.error("Provide nonempty relevance labels")
    engine = RAGEngine()
    print(f"{'mode':<10} {'Recall@K':>10} {'MRR@K':>10} {'avg ms':>10}")

    for mode in ["dense", "bm25", "hybrid", "rerank"]:
        engine.retrieve(cases[0]["question"], mode, k=args.k)  # warmup
        recalls, rrs, times = [], [], []
        for case in cases:
            start = perf_counter()
            hits = engine.retrieve(case["question"], mode, k=args.k)
            times.append((perf_counter() - start) * 1000)
            sources = [engine.index.chunks[i].source for i, _ in hits]
            recalls.append(recall_at_k(sources, case["relevant"]))
            rrs.append(reciprocal_rank(sources, case["relevant"]))

        n = len(cases)
        print(f"{mode:<10} {sum(recalls)/n:>10.3f} "
              f"{sum(rrs)/n:>10.3f} {sum(times)/n:>10.1f}")


if __name__ == "__main__":
    main()
