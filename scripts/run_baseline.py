"""Summarize the practice or test papers with a prompt-only local model.

    python -m scripts.run_baseline gemma3:4b --set practice --limit 1

Writes one file per paper to outputs/<model>/<set>/ and prints format problems.
"""

import argparse
import json
import time
from pathlib import Path

from summarization_model.elife import fetch, paper_text
from summarization_model.ollama import generator
from summarization_model.summarize import summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--set", choices=["practice", "test"], default="practice")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    papers = json.loads(Path(f"data/{args.set}_papers.json").read_text())[: args.limit]
    out = Path("outputs") / args.model.replace(":", "-").replace("/", "-") / args.set
    out.mkdir(parents=True, exist_ok=True)
    generate, clean = generator(args.model), 0
    for paper in papers:
        start = time.time()
        result = summarize(paper_text(fetch(f"articles/{paper['id']}")), generate)
        (out / f"{paper['id']}.md").write_text(result.text + "\n")
        clean += not result.problems
        print(f"{paper['id']} ({time.time() - start:.0f}s): {paper['title']}")
        for problem in result.problems:
            print(f"  - {problem}")
    print(f"{clean} of {len(papers)} had no format problems")


if __name__ == "__main__":
    main()
