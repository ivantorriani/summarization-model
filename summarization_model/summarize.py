"""Turn a paper's text into a four-part summary and check its format."""

import re
from collections.abc import Callable
from dataclasses import dataclass

SECTIONS = ("Goal", "Context", "Summary", "Conclusion")
LABELLED_SECTIONS = ("Context", "Conclusion")

# The target is 300 to 400 words. Small misses are not worth flagging.
MIN_WORDS, MAX_WORDS = 270, 440

PROMPT = """\
Summarize the research paper below for a smart reader who works outside the field.

Write 300 to 400 words in exactly this format:

# Goal
One or two sentences: what the authors set out to do.

# Context
- What problem exists, and why anyone cares. [label]
- What was missing or unknown before this work (the gap). [label]

# Summary
One or two short paragraphs: what they did and what they found.

# Conclusion
- What this solves or changes. [label]
- Why it matters, and the main limit on it. [label]

Every bullet in Context and Conclusion ends with exactly one label:
[stated: "exact words copied from the paper"] when the paper says it.
[inferred] when you worked it out yourself.
[not stated] when the paper does not say. Never invent a gap.

How to write:
- Stay high level. Give the idea, not the procedure. Use a number only if it is the point.
- Use everyday words. If a technical term is unavoidable, explain it in a few words.
- Make every sentence say something specific to this paper. Cut any sentence that could appear in a summary of another paper.
- No hype and no filler such as "sheds light on", "paves the way", "crucial" or "plays a key role".
- Do not claim more than the authors do. A result in animals or cells is not a result in people.

Paper:
<paper>
{paper}
</paper>

Write only the summary, starting with "# Goal"."""

_LABEL = re.compile(
    r"""\[(?:stated:\s*["“](?P<quote>.+?)["”]|inferred|not\ stated)\]""",
    re.IGNORECASE | re.DOTALL | re.VERBOSE,
)


@dataclass
class Summary:
    text: str
    sections: dict[str, str]
    problems: list[str]


def build_prompt(paper: str) -> str:
    return PROMPT.format(paper=paper)


def summarize(paper: str, generate: Callable[[str], str]) -> Summary:
    """Summarize a paper. `generate` sends a prompt to a model and returns its reply."""
    if not paper.strip():
        raise ValueError("The paper text is empty.")
    return check(paper, generate(build_prompt(paper)))


def check(paper: str, output: str) -> Summary:
    """Parse a model's reply and list every way it breaks the format."""
    text = re.sub(r"<think>.*?</think>", "", output, flags=re.DOTALL).strip()
    parts = re.split(r"^#+[ \t]*(.+?)[ \t]*$", text, flags=re.MULTILINE)
    headings = parts[1::2]
    sections = {h: body.strip() for h, body in zip(headings, parts[2::2])}

    problems = [f"Missing section: {s}" for s in SECTIONS if not sections.get(s)]
    if not problems and headings != list(SECTIONS):
        problems.append(f"Sections are out of order or extra: {', '.join(headings)}")

    words = 0
    for name, body in sections.items():
        if name not in LABELLED_SECTIONS:
            words += len(body.split())
            continue
        for claim in _claims(body):
            words += len(_LABEL.sub("", claim).lstrip("-* ").split())
            problems += _claim_problems(name, claim, paper)

    if not MIN_WORDS <= words <= MAX_WORDS:
        problems.append(f"Length is {words} words, target is 300 to 400")
    return Summary(text, sections, problems)


def _claims(body: str) -> list[str]:
    """Split a section into bullets, keeping stray paragraphs as their own item."""
    return [c.strip() for c in re.split(r"\n(?=\s*[-*]\s)|\n\s*\n|\n(?=\S)", body) if c.strip()]


def _claim_problems(section: str, claim: str, paper: str) -> list[str]:
    problems = []
    if not re.match(r"[-*]\s", claim):
        problems.append(f"{section}: not written as a bullet: {claim[:80]}")
    labels = list(_LABEL.finditer(claim))
    if not labels:
        problems.append(f"{section}: no label on claim: {claim[:80]}")
    elif len(labels) > 1:
        problems.append(f"{section}: more than one label on claim: {claim[:80]}")
    for label in labels:
        if label["quote"] and _normalize(label["quote"]) not in _normalize(paper):
            problems.append(f"{section}: quote is not in the paper: {label['quote'][:80]}")
    return problems


def _normalize(text: str) -> str:
    for curly, plain in {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}.items():
        text = text.replace(curly, plain)
    return " ".join(text.lower().split()).rstrip(".,;")
