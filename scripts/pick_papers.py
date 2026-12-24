"""Choose the 20 held-out test papers and 5 practice papers.

Takes the newest eLife papers that have a digest and an open license, at most
two per subject so one field does not dominate. Never train on either set, and
adjust prompts using the practice papers only.
"""

import json
from collections import Counter
from pathlib import Path

from summarization_model.elife import OPEN_LICENSES, fetch, paper_text, title

TEST, PRACTICE, PER_SUBJECT = 20, 5, 2
COUNT = TEST + PRACTICE
OUT = Path("data/test_papers.json")
PRACTICE_OUT = Path("data/practice_papers.json")


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists. The test set must not change.")
    papers, subjects, page = [], Counter(), 1
    while len(papers) < COUNT:
        digests = fetch(f"digests?per-page=50&page={page}")["items"]
        if not digests:
            raise SystemExit(f"Ran out of digests with {len(papers)} papers.")
        for item in digests:
            subject = item["subjects"][0]["name"] if item.get("subjects") else "None"
            if subjects[subject] >= PER_SUBJECT or len(papers) == COUNT:
                continue
            article = fetch(f"articles/{item['id']}")
            license = article.get("copyright", {}).get("license")
            if license not in OPEN_LICENSES or not article.get("body") or not article.get("digest"):
                continue
            subjects[subject] += 1
            papers.append({
                "id": article["id"],
                "title": title(article),
                "subject": subject,
                "authors": article["authorLine"],
                "doi": article["doi"],
                "published": article["published"][:10],
                "license": license,
                "words": len(paper_text(article).split()),
            })
        page += 1
    OUT.parent.mkdir(exist_ok=True)
    for file, chosen in ((OUT, papers[:TEST]), (PRACTICE_OUT, papers[TEST:])):
        file.write_text(json.dumps(chosen, indent=2, ensure_ascii=False) + "\n")
        print(f"Wrote {len(chosen)} papers to {file}")


if __name__ == "__main__":
    main()
