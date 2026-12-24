"""Turn a paper's text into a four-part summary and check its format."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

SECTIONS = ("Goal", "Context", "Summary", "Conclusion")
LABELLED_SECTIONS = ("Context", "Conclusion")

# The target is 300 to 400 words. Small misses are not worth flagging.
MIN_WORDS, MAX_WORDS = 270, 440
MIN_GOAL_SENTENCES = 3
BULLETS = 3

PROMPT = """\
Summarize the research paper below for a smart reader who works outside the field.

Write 300 to 400 words in total, under these four headings, in this order.

# Goal
Three or four short sentences that anyone can follow with no background. The first says what real-world thing is being studied. The second says what is puzzling or difficult about it. The third says what the authors set out to learn or build. Do not give the results here, and do not write "It is puzzling".

# Context
Exactly three bullets. Cover the problem and why anyone cares, then the gap: what was missing or unknown before this work. If the Summary relies on an unfamiliar idea, explain it inside one of these bullets.

# Summary
Two paragraphs, about 150 words together. Cover what they did, then what they found.

# Conclusion
Exactly three bullets. Cover what this work solves or changes, why that matters, and its main limit.

Each bullet in Context and Conclusion is a full sentence in your own words, followed by exactly one label:
[stated: "words copied exactly from the paper"] when the paper says it. Use one unbroken quote, with nothing skipped.
[inferred] when you worked it out yourself.
[not stated] only when the paper is silent on it. A limit the authors admit is stated, not "not stated". Never invent a gap.

Here is how bullets look. They come from a different paper, about bridges, so never reuse their words or quotes:
- Engineers could not tell which old bridges were about to fail, so repairs were often guesswork. [stated: "exact words from the bridge paper"]
- Cities with small repair budgets would probably gain the most. [inferred]

How to write:
- Stay high level. Give the idea, not the procedure. Use a number only if it is the point.
- Assume the reader is smart but has never studied this subject and will not look anything up. Any word you would not see in a daily newspaper is a technical term.
- Replace each technical term with everyday words. If the summary really needs the term, explain it in plain words the first time it appears, in whichever section that is. For example, write "metal fatigue, the slow weakening of metal that is bent over and over", not just "metal fatigue".
- This also applies to the names of genes, molecules, cells, methods and conditions: say what each one is or does, or leave the name out.
- Write about the research only. Never mention the reader, the summary or these instructions.
- Make every sentence say something specific to this paper. Cut any sentence that could appear in a summary of another paper.
- No hype and no filler such as "sheds light on", "paves the way", "crucial" or "plays a key role".
- Do not claim more than the authors do. Write "found" or "suggests", never "proves" or "confirms". If two things only go together, do not say one causes the other. A result in animals or cells is not a result in people.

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


def build_prompt(paper: str, examples: Sequence[str] = ()) -> str:
    """`examples` are finished summaries of other papers that show the style to match."""
    before, after = PROMPT.split("Paper:\n<paper>")
    shown = "".join(f"<example>\n{e.strip()}\n</example>\n" for e in examples)
    if shown:
        before += (
            "These summaries of other papers show the style and depth to match. "
            f"Never reuse their content.\n{shown}\n"
        )
    return before + "Paper:\n<paper>" + after.replace("{paper}", paper)


def summarize(
    paper: str,
    generate: Callable[[str], str],
    attempts: int = 1,
    examples: Sequence[str] = (),
) -> Summary:
    """Summarize a paper. `generate` sends a prompt to a model and returns its reply.

    Tries again, up to `attempts` times, while the summary breaks the format, and
    keeps the one with the fewest problems.
    """
    if not paper.strip():
        raise ValueError("The paper text is empty.")
    prompt, best = build_prompt(paper, examples), None
    for _ in range(attempts):
        result = check(paper, generate(prompt))
        if best is None or len(result.problems) < len(best.problems):
            best = result
        if not best.problems:
            break
    return best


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
            if name == "Goal" and (count := _sentence_count(body)) < MIN_GOAL_SENTENCES:
                problems.append(f"Goal: {count} sentences, needs at least {MIN_GOAL_SENTENCES}")
            continue
        claims = _claims(body)
        if len(claims) != BULLETS:
            problems.append(f"{name}: {len(claims)} bullets, needs {BULLETS}")
        for claim in claims:
            words += len(_LABEL.sub("", claim).lstrip("-* ").split())
            problems += _claim_problems(name, claim, paper)

    if not MIN_WORDS <= words <= MAX_WORDS:
        problems.append(f"Length is {words} words, target is 300 to 400")
    return Summary(text, sections, problems)


def _sentence_count(body: str) -> int:
    """Count sentences. A full stop before a lowercase word is an abbreviation."""
    return len(re.split(r"""[.!?]["”')]*\s+(?=["“'(]*[A-Z0-9])""", body.strip())) if body.strip() else 0


def _claims(body: str) -> list[str]:
    """Split a section into bullets, keeping stray paragraphs as their own item."""
    return [c.strip() for c in re.split(r"\n(?=\s*[-*]\s)|\n\s*\n|\n(?=\S)", body) if c.strip()]


def _claim_problems(section: str, claim: str, paper: str) -> list[str]:
    problems = []
    if not re.match(r"[-*]\s", claim):
        problems.append(f"{section}: not written as a bullet: {claim[:80]}")
    unlabelled = _LABEL.sub("", claim)
    if re.search(r"\[(stated|inferred|not stated)\b", unlabelled, re.IGNORECASE):
        problems.append(f"{section}: malformed label: {claim[:80]}")
    if _normalize(unlabelled.lstrip("-* ")) in _normalize(PROMPT):
        problems.append(f"{section}: copied from the prompt: {claim[:80]}")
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
