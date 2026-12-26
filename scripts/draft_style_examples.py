"""Draft 10 summaries for the author to edit into the style standard.

Uses the open Qwen model, on papers that are in neither the test nor the
practice set, one per subject. Writes examples/<id>.md and never overwrites one.
"""

import json
from pathlib import Path

from summarization_model.elife import OPEN_LICENSES, fetch, paper_text, title
from summarization_model.ollama import generator
from summarization_model.summarize import summarize

COUNT = 10
OUT = Path("examples")


def main():
    reserved = {
        paper["id"]
        for name in ("test", "practice")
        for paper in json.loads(Path(f"data/{name}_papers.json").read_text())
    }
    generate, subjects, page = generator("qwen3.5:4b"), set(), 1
    OUT.mkdir(exist_ok=True)
    while len(subjects) < COUNT:
        digests = fetch(f"digests?per-page=50&page={page}")["items"]
        if not digests:
            raise SystemExit(f"Ran out of digests with {len(subjects)} papers.")
        for item in digests:
            subject = item["subjects"][0]["name"] if item.get("subjects") else "None"
            if item["id"] in reserved or subject in subjects or len(subjects) == COUNT:
                continue
            article = fetch(f"articles/{item['id']}")
            license = article.get("copyright", {}).get("license")
            if license not in OPEN_LICENSES or not article.get("body"):
                continue
            subjects.add(subject)
            file = OUT / f"{article['id']}.md"
            if file.exists():
                continue
            result = summarize(paper_text(article), generate)
            source = f"{title(article)}. {article['authorLine']}. doi:{article['doi']} ({license})"
            file.write_text(f"<!-- {source} -->\n\n{result.text}\n")
            print(file, title(article), result.problems, flush=True)
        page += 1


if __name__ == "__main__":
    main()
