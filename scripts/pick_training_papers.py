"""Choose about 300 papers to draft training examples from.

Takes the newest eLife papers that have a digest and an open license. Skips the
test, practice and style example papers, caps each subject so one field does not
dominate, and skips very long papers that would not fit in training.
"""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from summarization_model.elife import OPEN_LICENSES, fetch, record

COUNT, PER_SUBJECT, MAX_WORDS = 300, 30, 9000
OUT = Path("data/training_papers.json")


def reserved_ids() -> set[str]:
    ids = {p["id"] for name in ("test", "practice")
           for p in json.loads(Path(f"data/{name}_papers.json").read_text())}
    return ids | {file.stem.split("_")[0] for file in Path("examples").glob("*.md")}


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists.")
    reserved, papers, subjects, page = reserved_ids(), [], Counter(), 1
    while len(papers) < COUNT:
        digests = fetch(f"digests?per-page=50&page={page}")["items"]
        if not digests:
            break
        items = [i for i in digests if i["id"] not in reserved]
        with ThreadPoolExecutor(3) as pool:  # Three at a time, to be polite to eLife.
            articles = list(pool.map(lambda i: fetch(f"articles/{i['id']}"), items))
        for item, article in zip(items, articles):
            subject = item["subjects"][0]["name"] if item.get("subjects") else "None"
            if subjects[subject] >= PER_SUBJECT or len(papers) == COUNT:
                continue
            license = article.get("copyright", {}).get("license")
            if license not in OPEN_LICENSES or not article.get("body") or not article.get("abstract"):
                continue
            paper = record(article, subject)
            if paper["words"] <= MAX_WORDS:
                subjects[subject] += 1
                papers.append(paper)
        print(f"page {page}: {len(papers)} papers", flush=True)
        page += 1
    assert not reserved & {p["id"] for p in papers}
    OUT.write_text(json.dumps(papers, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(papers)} papers to {OUT}: {dict(subjects)}")


if __name__ == "__main__":
    main()
