"""Ask TrustMem v3 questions from the terminal.

    python chat.py --demo                     three sample questions
    python chat.py --file facts.txt --reset   load one memory per line, then chat
    python chat.py                            chat with memories already stored
"""

from __future__ import annotations

import argparse
from pathlib import Path

from trustmem_v3 import TrustAnswerV3, TrustMemV3


def format_answer(result: TrustAnswerV3, show: int = 3) -> str:
    lines = [
        f"Answer : {result.answer}",
        f"Status : {'ABSTAINED' if result.abstained else 'ANSWERED'} ({result.reason})"
        + (" [found on retry]" if result.rescued else ""),
    ]
    if result.signals:
        lines.append("Signals: " + "  ".join(f"{k}={v:.2f}" for k, v in result.signals.items()))
    if not result.abstained and result.sources:
        lines.append("Sources (re-rank order; overlap = answer words found in that memory):")
        # keep the best-ranked memories, plus the best-overlapping one if it ranked lower
        shown = list(result.sources[:show])
        best = max(result.sources, key=lambda s: s.overlap)
        if best.overlap > max(s.overlap for s in shown):
            shown[-1] = best
        for number, source in enumerate(shown, start=1):
            lines.append(f"  {number}. overlap={source.overlap:.0%}  score={source.rerank_score:.2f}  {source.text}")
    lines.append(f"Time   : {result.latency_ms:.0f} ms")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="TrustMem v3 chat")
    parser.add_argument("--user", default="trustmem_v3", help="memory user id")
    parser.add_argument("--file", type=Path, help="text file with one memory per line")
    parser.add_argument("--reset", action="store_true", help="delete this user's memories first")
    parser.add_argument("--demo", action="store_true", help="run the sample questions from main.py")
    parser.add_argument("--no-cache", action="store_true", help="disable the LLM response cache")
    args = parser.parse_args()

    if args.demo and (args.file or args.reset or args.user != "trustmem_v3"):
        parser.error("--demo uses its own memories; do not combine it with --user, --file or --reset")

    facts: list[str] = []
    if args.file:  # read before --reset so a wrong path cannot leave the memory empty
        if not args.file.is_file():
            parser.error(f"file not found: {args.file}")
        facts = [line.strip() for line in args.file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if not facts:
            parser.error(f"no memories in {args.file}")

    tm = TrustMemV3(user_id="trustmem_v3_demo" if args.demo else args.user, use_cache=not args.no_cache)

    if args.demo:
        from main import QUERIES, SAMPLE_FACTS

        tm.clear()
        for fact in SAMPLE_FACTS:
            tm.add(fact["text"], metadata=fact["metadata"])
        for query in QUERIES:
            print("=" * 72)
            print(f"Query  : {query}")
            print(format_answer(tm.ask(query)))
        return

    if args.reset:
        tm.clear()
    for fact in facts:
        tm.add(fact)
    if facts:
        print(f"Loaded {len(facts)} memories.")

    print("Ask a question (type 'exit' to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        try:
            print(format_answer(tm.ask(question)))
        except Exception as exc:  # keep the session alive on provider errors
            print(f"Error: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()