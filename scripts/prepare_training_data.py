"""Write colab/training_data.jsonl.gz, the one data file the Colab notebook needs.

    python3 -m scripts.prepare_training_data

Run it again after saving hand-checked examples. The practice and test papers
are included without summaries, so the trained model can be tried on them.
"""

import gzip
import json
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from summarization_model.elife import fetch, paper_text
from summarization_model.summarize import build_prompt

OUT, VALIDATION_SHARE = Path("colab/training_data.jsonl.gz"), 0.05


def build(examples: list[dict], practice: list[dict], test: list[dict], text_of: Callable[[str], str]) -> list[dict]:
    held_out = {p["id"] for p in practice + test}
    if held_out & {e["id"] for e in examples}:
        raise ValueError("A held-out paper is among the training examples.")
    ids = sorted(e["id"] for e in examples)
    validation = set(random.Random(0).sample(ids, max(1, round(len(ids) * VALIDATION_SHARE))))
    rows = [("validation" if e["id"] in validation else "train", e["id"], e["summary"]) for e in examples]
    rows += [("practice", p["id"], "") for p in practice] + [("test", p["id"], "") for p in test]
    return [{"split": s, "id": i, "prompt": build_prompt(text_of(i)), "summary": y} for s, i, y in rows]


def main():
    examples = [json.loads(line) for line in Path("data/training_examples.jsonl").read_text().splitlines()]
    practice, test = (json.loads(Path(f"data/{n}_papers.json").read_text()) for n in ("practice", "test"))
    rows = build(examples, practice, test, lambda id: paper_text(fetch(f"articles/{id}")))
    with gzip.open(OUT, "wt", encoding="utf-8") as out:
        out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    checked = sum(e["checked_by_hand"] for e in examples)
    print(f"Wrote {OUT}: {dict(Counter(r['split'] for r in rows))}, {checked} checked by hand")


if __name__ == "__main__":
    main()
