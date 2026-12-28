import argparse

from rag.ingest import load_documents
from rag.chunk import chunk_documents
from rag.embeddings import Embedder
from rag.vector import VectorIndex


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default="data/documents")
    parser.add_argument("--index", default="index")
    parser.add_argument("--size", type=int, default=180)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    args = parser.parse_args()

    embedder = Embedder(device=args.device)
    limit = embedder.model.max_seq_length
    if args.size + embedder.tokenizer.num_special_tokens_to_add() > limit:
        parser.error(f"Chunk size exceeds embedding model limit ({limit})")

    docs = load_documents(args.docs)
    chunks = chunk_documents(docs, embedder.tokenizer, args.size, args.overlap)
    vectors = embedder.encode([c.text for c in chunks])

    index = VectorIndex(
        chunks, vectors, embedder.model_name,
        {"size": args.size, "overlap": args.overlap},
    )
    index.save(args.index)
    print(f"Indexed {len(docs)} documents into {len(chunks)} chunks")
    print(f"Stored embeddings: {vectors.shape}")


if __name__ == "__main__":
    main()
