"""Put training examples in readable files to check by hand, then save the edits.

    python3 -m scripts.hand_check export
    python3 -m scripts.hand_check save

Edit the files in review/ and change "Checked: no" to "Checked: yes" when done.
Only files marked yes are saved back.
"""

import json
import random
import re
import sys
from pathlib import Path

DATA, FOLDER, COUNT = Path("data/training_examples.jsonl"), Path("review"), 50
# Words that often mean a claim is stronger than the paper's. These get checked first.
STRONG = r"\b(prov(es?|ed|ing)|confirms?|all measured|always|never)\b"


def read(data: Path) -> list[dict]:
    return [json.loads(line) for line in data.read_text().splitlines()]


def export(data: Path, folder: Path, count: int) -> int:
    rows = [r for r in read(data) if not r["checked_by_hand"]]
    random.Random(1).shuffle(rows)
    strong = [r for r in rows if re.search(STRONG, r["summary"])][: count // 5]
    chosen = strong + [r for r in rows if r not in strong][: count - len(strong)]
    folder.mkdir(exist_ok=True)
    for row in chosen:
        file = folder / f"{row['id']}.md"
        if not file.exists():
            file.write_text(
                f"Checked: no\nPaper: {row['title']}\nLink: https://doi.org/{row['doi']}\n\n---\n\n{row['summary']}\n"
            )
    return len(chosen)


def save(data: Path, folder: Path) -> int:
    rows, saved = read(data), 0
    for row in rows:
        file = folder / f"{row['id']}.md"
        if not file.exists():
            continue
        header, _, summary = file.read_text().partition("\n---\n")
        if re.match(r"checked:\s*yes", header.strip(), re.I) and summary.strip():
            row.update(summary=summary.strip(), checked_by_hand=True)
            saved += 1
    data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return saved


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        print(f"{export(DATA, FOLDER, COUNT)} examples to check in {FOLDER}/")
    elif sys.argv[1:] == ["save"]:
        print(f"Saved {save(DATA, FOLDER)} checked examples")
    else:
        raise SystemExit(__doc__)
