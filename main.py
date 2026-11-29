import argparse

from src.pipeline import NaiveRAG

DEMO_QUESTIONS = [
    "How many days of annual leave can be carried forward to next year?",
    "What is the hotel limit per night for staff travelling within Pakistan?",
    "Within how much time must a lost laptop be reported?",
    "What increment does an employee rated 4 receive?",
    "What is the company policy on cryptocurrency investments?",
]


def line(char="=", width=80):
    print(char * width)


def show_result(result, show_prompt=False):
    line()
    print(f"QUESTION: {result['question']}")
    line("-")
    print("RETRIEVED CHUNKS (cosine similarity):")
    for rank, chunk in enumerate(result["retrieved"], start=1):
        print(f"  {rank}. [{chunk['score']:.3f}] {chunk['id']}")
        print(f"     {chunk['text'][:160]}...")
    if show_prompt:
        line("-")
        print("AUGMENTED PROMPT SENT TO THE LLM:")
        print(result["prompt"])
    line("-")
    print("ANSWER:")
    print(result["answer"])
    print("SOURCES: " + ", ".join(sorted({c["source"] for c in result["used"]})))


def main():
    parser = argparse.ArgumentParser(description="Naive RAG over the Horizon Textiles employee handbook")
    parser.add_argument("--build", action="store_true", help="process documents and rebuild the vector index")
    parser.add_argument("--ask", type=str, help="ask a single question")
    parser.add_argument("--demo", action="store_true", help="run the full pipeline on sample questions")
    parser.add_argument("--chat", action="store_true", help="interactive question loop")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--show-prompt", action="store_true")
    parser.add_argument("--data", type=str, default="data")
    args = parser.parse_args()

    rag = NaiveRAG(data_dir=args.data, top_k=args.top_k)

    if args.build or args.demo:
        line()
        print("STAGE 1-3: LOAD, CHUNK, EMBED AND INDEX")
        line()
        rag.build_index()
    else:
        rag.load_index()

    if args.demo:
        print()
        line()
        print("STAGE 4-5: RETRIEVE AND GENERATE")
        for i, question in enumerate(DEMO_QUESTIONS):
            show_result(rag.answer(question), show_prompt=args.show_prompt or i == 0)
        print(f"\nGenerator backend: {rag.generator.backend}")

    if args.ask:
        show_result(rag.answer(args.ask), show_prompt=args.show_prompt)

    if args.chat:
        print("Type a question, or 'exit' to quit.")
        while True:
            question = input("\nYou: ").strip()
            if question.lower() in {"exit", "quit", ""}:
                break
            show_result(rag.answer(question), show_prompt=args.show_prompt)

    if not (args.build or args.demo or args.ask or args.chat):
        parser.print_help()


if __name__ == "__main__":
    main()
