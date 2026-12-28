import math
import re
from collections import Counter, defaultdict


def tokenize(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        if not texts:
            raise ValueError("BM25 requires documents")
        self.k1, self.b = k1, b
        tokens = [tokenize(text) for text in texts]
        self.n = len(tokens)
        self.lengths = [len(t) for t in tokens]
        self.avgdl = sum(self.lengths) / self.n or 1.0
        self.postings = defaultdict(list)

        for i, words in enumerate(tokens):
            for term, count in Counter(words).items():
                self.postings[term].append((i, count))

        self.idf = {
            term: math.log1p((self.n - len(postings) + 0.5) /
                             (len(postings) + 0.5))
            for term, postings in self.postings.items()
        }

    def search(self, query, k=5):
        scores = defaultdict(float)

        for term in set(tokenize(query)):
            for i, tf in self.postings.get(term, []):
                norm = self.k1 * (
                    1 - self.b + self.b * self.lengths[i] / self.avgdl
                )
                scores[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)

        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:max(0, k)]
