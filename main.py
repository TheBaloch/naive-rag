import argparse

from src.pipeline import NaiveRAG

SAMPLE_QUESTIONS = [
    "How many days of annual leave can be carried forward to next year?",
    "What is the hotel limit per night for staff travelling within Pakistan?",
    "Within how much time must a lost laptop be reported?",
    "What increment does an employee rated 4 receive?",
    "What is the company policy on cryptocurrency investments?",
]


def ask(rag, question, show_prompt=False):
    chunks, prompt, answer = rag.answer(question)
    print("\nQ:", question)
    print("retrieved:")
    for c in chunks:
        print(f"  {c['score']:.3f}  {c['id']}")
    if show_prompt:
        print("\nprompt:\n" + prompt)
    print("A:", answer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--ask")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--show-prompt", action="store_true")
    args = parser.parse_args()

    rag = NaiveRAG(top_k=args.top_k)
    if args.build or args.demo:
        rag.build_index()
    else:
        rag.load_index()

    if args.demo:
        for i, q in enumerate(SAMPLE_QUESTIONS):
            ask(rag, q, show_prompt=args.show_prompt or i == 0)
    elif args.ask:
        ask(rag, args.ask, args.show_prompt)
    elif not args.build:
        while True:
            q = input("\nquestion (blank to quit): ").strip()
            if not q:
                break
            ask(rag, q, args.show_prompt)


if __name__ == "__main__":
    main()
