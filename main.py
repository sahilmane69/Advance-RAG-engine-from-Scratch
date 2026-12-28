import argparse
import json

from rag.engine import RAGEngine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid", "rerank"],
                        default="rerank")
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--index", default="index")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--llm", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.top_k <= 20:
        parser.error("--top-k must be between 1 and 20")

    engine = RAGEngine(args.index, args.device, args.llm)

    def run(question):
        if args.retrieve_only:
            for i, score in engine.retrieve(question, args.mode, args.top_k):
                chunk = engine.index.chunks[i]
                print(f"\n{chunk.source} | page={chunk.page} | score={score:.4f}")
                print(chunk.text)
        else:
            print(json.dumps(engine.ask(question, args.mode, args.top_k),
                             indent=2, ensure_ascii=False))

    if args.question is not None:
        run(args.question)
    else:
        print("Local RAG engine. Type exit to quit.")
        while True:
            try:
                question = input("\nAsk: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in {"exit", "quit"}:
                break
            if question:
                run(question)


if __name__ == "__main__":
    main()
