"""Step 3 closed-book baseline: answer questions from LLM memory with no retrieval.

Never reads gold title, context, answers, or type for inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from llm_client import call_llm

UNANSWERABLE = "unanswerable"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def closed_book_prompt(question: str) -> str:
    return (
        "Answer the question concisely from your own knowledge.\n"
        "Return a single JSON object with one key \"answer_candidate\": a short answer span or phrase, "
        "or exactly \"unanswerable\" if the question cannot be answered from the public record.\n"
        "Return raw JSON without Markdown code fences.\n\n"
        f"Question: {question}"
    )


def parse_closed_book_response(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1]).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("answer_candidate"), str):
            ans = parsed["answer_candidate"].strip()
            return UNANSWERABLE if not ans or ans.lower() == UNANSWERABLE else ans
    except ValueError:
        pass

    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict) and isinstance(parsed.get("answer_candidate"), str):
                ans = parsed["answer_candidate"].strip()
                return UNANSWERABLE if not ans or ans.lower() == UNANSWERABLE else ans
        except ValueError:
            pass

    if not text or text.lower().strip(".! ") == UNANSWERABLE:
        return UNANSWERABLE
    return text.splitlines()[0].strip()


def run_closed_book(questions_path: Path, config_path: Path, out_path: Path) -> None:
    questions = load_jsonl(questions_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    gen_cfg = config["generation"]
    llm_kwargs = {
        key: gen_cfg[key]
        for key in ("model_name", "temperature", "seed")
        if key in gen_cfg
    }
    # Deterministic greedy-or-configured decoding using config["generation"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in questions:
            prompt = closed_book_prompt(row["question"])
            try:
                raw = call_llm(prompt, **dict(llm_kwargs))
                answer = parse_closed_book_response(raw)
            except Exception:
                answer = UNANSWERABLE

            out_row = {
                "answers": [{"answer_candidate": answer, "sources": []}],
                "id": row["id"],
                "question": row["question"],
                "type": row["type"],
                "context_titles": [],
            }
            handle.write(json.dumps(out_row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run closed-book baseline (no retrieval).")
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    run_closed_book(args.questions, args.config, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
