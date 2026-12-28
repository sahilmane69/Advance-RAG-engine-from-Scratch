import numpy as np

from rag.bm25 import BM25
from rag.hybrid import rrf
from rag.chunk import Chunk
from rag.vector import VectorIndex


def test_bm25():
    bm = BM25(["kubernetes memory oomkilled", "docker image"])
    assert bm.search("oomkilled")[0][0] == 0
    assert bm.search("unrelatedterm") == []


def test_rrf():
    result = rrf([[(0, .8), (1, .7)], [(1, 5), (2, 3)]])
    assert result[0][0] == 1


def test_dense_and_persistence(tmp_path):
    chunks = [
        Chunk("a", "a.md", None, 0, "first"),
        Chunk("b", "b.md", None, 0, "second"),
    ]
    vectors = np.array([[1, 0], [0, 1]], dtype=np.float32)
    index = VectorIndex(chunks, vectors, "test-model", {})
    assert index.search([0, 1])[0][0] == 1
    index.save(tmp_path)
    reloaded = VectorIndex.load(tmp_path)
    assert reloaded.chunks == chunks
    assert reloaded.search([1, 0])[0][0] == 0
