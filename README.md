# Advanced RAG Engine from Scratch

A fully local Retrieval-Augmented Generation (RAG) engine built in Python to explore how modern retrieval systems work internally. It combines semantic search, keyword retrieval, hybrid ranking, cross-encoder reranking and local LLM inference without relying on LangChain or LlamaIndex.

![Vector indexing and semantic retrieval](assets/img2.png)

## Features

- Document ingestion for PDF, Markdown and text files.
- Token-based chunking with overlap and source metadata.
- Persistent NumPy vector index and cosine similarity search.
- BM25 keyword retrieval implemented from scratch.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking for more relevant context.
- Local Qwen LLM inference with source-ID validation and retrieval fallback.
- Retrieval evaluation using Recall@K, MRR@K and average query latency.

## Architecture

```mermaid
flowchart TD
    A[Documents] --> B[Ingestion and chunking]
    B --> C[Dense vector index]
    B --> D[BM25 index]
    Q[User query] --> C
    Q --> D
    C --> E[Reciprocal Rank Fusion]
    D --> E
    E --> F[Cross-encoder reranking]
    F --> G[Context construction]
    G --> H[Local LLM]
    H --> I[Answer with sources or retrieval fallback]
```

## Tech Stack

- Python, NumPy and PyTorch
- Hugging Face Transformers and Sentence Transformers
- MiniLM embeddings and MS MARCO cross-encoder
- Qwen2.5 Instruct (0.5B / 1.5B)
- pypdf and pytest

## Project Structure

```text
.
├── assets/
│   ├── img1.png
│   └── img2.png
├── data/documents/
├── index/
├── rag/
│   ├── ingest.py
│   ├── chunk.py
│   ├── embeddings.py
│   ├── vector.py
│   ├── bm25.py
│   ├── hybrid.py
│   ├── rerank.py
│   ├── generate.py
│   └── engine.py
├── evaluation/
├── tests/
├── build_index.py
├── evaluate.py
├── main.py
└── requirements.txt
```

## Getting Started

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python build_index.py
```

Run retrieval independently:

```bash
python main.py "What is OOMKilled?" --mode hybrid --retrieve-only
```

Generate an answer locally:

```bash
python main.py "What is OOMKilled?" --top-k 1 --llm Qwen/Qwen2.5-1.5B-Instruct
```

Use `--device mps` on compatible Apple Silicon systems. Model weights are downloaded on first use; no hosted inference API or API key is required.

## Results and Evaluation

![Local inference fallback, unit tests and retrieval benchmark](assets/img1.png)

The initial DevOps corpus contains three documents and three 384-dimensional embeddings. The semantic search example ranks the Kubernetes document first for a question about container memory limits.

| Retrieval method | Recall@K | MRR@K | Average latency |
| --- | ---: | ---: | ---: |
| Dense | 1.000 | 1.000 | 8.5 ms |
| BM25 | 1.000 | 1.000 | 0.0 ms |
| Hybrid | 1.000 | 1.000 | 12.5 ms |
| Rerank | 1.000 | 1.000 | 19.5 ms |

All three unit tests passed in 0.09 seconds.

These are initial smoke-test results from a small corpus on a local MacBook Air M2. The latency figures are rounded, and perfect retrieval metrics do not establish generalization or answer accuracy.

```bash
python -m pytest -q
python evaluate.py --k 1
```

### Current Limitations

The small local LLM may omit citations or produce unsupported claims even when retrieval succeeds. The engine validates source IDs and returns retrieved evidence when a cited answer cannot be produced. Source-ID validation alone does not verify factual grounding.

Future work includes larger evaluation datasets, evidence gating, improved chunking and incremental indexing.

## Author

**Sahil Mane** — [GitHub](https://github.com/sahilmane69)
