from collections import defaultdict


def rrf(rankings, k=10, constant=60):
    scores = defaultdict(float)

    for ranking in rankings:
        seen = set()
        for rank, (i, _) in enumerate(ranking, start=1):
            if i not in seen:
                scores[i] += 1 / (constant + rank)
                seen.add(i)

    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:max(0, k)]
