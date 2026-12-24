"""Draft training examples with a larger open model, then have it fact-check each one.

    python3 -m scripts.draft_training_examples --limit 10

Appends to data/training_examples.jsonl and skips papers already in it, so it can
be stopped and restarted. Needs `hf auth login` with inference access.
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from summarization_model.elife import fetch, paper_text
from summarization_model.factcheck import fact_check
from summarization_model.hosted import Hosted
from summarization_model.summarize import check, summarize

# Open weights (Apache 2.0). One provider, so every example comes from the same setup.
MODEL, PRICE_IN, PRICE_OUT = "Qwen/Qwen3.8-27B:deepinfra", 0.15, 1.875
OUT = Path("data/training_examples.jsonl")
SHOWN = 3


def style_examples() -> dict[str, str]:
    """The author's edited examples, without the credit line. Skips the Hemingway experiment."""
    files = [f for f in sorted(Path("examples").glob("*.md")) if "_" not in f.stem]
    return {f.stem: f.read_text().split("-->", 1)[1].strip() for f in files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-spend", type=float, default=5.0, help="dollars, for this run")
    args = parser.parse_args()

    done = {json.loads(line)["id"] for line in OUT.open()} if OUT.exists() else set()
    papers = [p for p in json.loads(Path("data/training_papers.json").read_text()) if p["id"] not in done]
    papers, styles = papers[: args.limit], style_examples()
    generate = Hosted(MODEL, PRICE_IN, PRICE_OUT, args.max_spend)

    def draft(paper: dict) -> dict:
        # Different examples per paper, so no single one is copied throughout.
        chosen = random.Random(paper["id"]).sample(sorted(styles), SHOWN)
        text = paper_text(fetch(f"articles/{paper['id']}"))
        first = summarize(text, generate, attempts=3, examples=[styles[i] for i in chosen])
        checked = fact_check(text, first.text, lambda prompt: generate(prompt, temperature=0.2))
        problems = check(text, checked.text).problems
        if checked.unchecked:
            problems.append(f"{checked.unchecked} sentences were not fact-checked")
        return {
            **paper,
            "model": MODEL,
            "summary": checked.text,
            "problems": problems,
            "fixes": checked.fixes,
            "checked_by_hand": False,
        }

    clean = written = 0
    with ThreadPoolExecutor(10) as pool, OUT.open("a") as out:
        for job in as_completed([pool.submit(draft, p) for p in papers]):
            try:
                example = job.result()
            except RuntimeError as error:
                print(f"  failed: {error}", flush=True)
                continue
            out.write(json.dumps(example, ensure_ascii=False) + "\n")
            out.flush()
            written += 1
            clean += not example["problems"]
            print(f"{written}/{len(papers)} {example['id']} ${generate.spent:.3f} {len(example['fixes'])} fixes {example['problems']}", flush=True)
    print(f"{clean} of {written} had no format problems. Spent about ${generate.spent:.2f}.")


if __name__ == "__main__":
    main()
