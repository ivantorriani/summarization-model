"""Check a summary against its paper, sentence by sentence, and fix what is wrong."""

import re
from collections.abc import Callable
from dataclasses import dataclass

PROMPT = """Fact-check a plain-language summary against the paper it describes.

The summary was written by a careless assistant and has several mistakes. Go through the numbered sentences in order. For each one:
1. Find the passage in the paper most likely to show the sentence is wrong, and copy a short exact quote from it.
2. Compare the two word by word: who or what, how many, which direction, which condition, how certain. Say in a few words how the sentence differs from the paper, or write none.
3. Decide.
Reply with one line per sentence and nothing else, in one of these two forms:
number | "quote" | difference | OK
number | "quote" | difference | FIX | the corrected sentence

A sentence is wrong if:
- the paper contradicts it, or never says it. Then write none in place of the quote.
- it presents a possible explanation, or something from earlier work, as a finding of this study
- it gives a number to the wrong thing, or claims more than the paper does, such as "proves" for "suggests" or "all" for "most"
- it is a bullet with a wrong label. [stated: "quote"] means the paper says it, and the quote must be copied exactly from the paper and support that very claim. [inferred] means a reasonable conclusion the paper does not state itself. [not stated] means the paper is silent on that point. It is not for things that were unknown before the study.

A sentence is not wrong because it is simplified or leaves out detail. Leave those alone.
Write a correction in simple words that someone outside the field knows, at about the same length as the original. Keep explanations of technical terms. A corrected bullet needs its label at the end.

Paper:
<paper>
{paper}
</paper>

Summary:
{numbered}
"""

LABEL = r"\[(stated|inferred|not stated)\b.*\]"


@dataclass
class FactCheck:
    text: str
    fixes: list[tuple[str, str]]
    unchecked: int
    reply: str


def sentences(summary: str) -> list[str]:
    """Every sentence in order. A bullet counts as one, label included."""
    out = []
    for line in summary.splitlines():
        line = line.strip()
        if line.startswith("- "):
            out.append(line)
        elif line and not line.startswith("#"):
            out += re.split(r"(?<=[.!?])\s+(?=[A-Z\"“])", line)
    return out


def fact_check(paper: str, summary: str, generate: Callable[[str], str]) -> FactCheck:
    originals = sentences(summary)
    numbered = "\n".join(f"{n}. {s}" for n, s in enumerate(originals, 1))
    reply = generate(PROMPT.replace("{numbered}", numbered).replace("{paper}", paper))
    text, fixes, checked = summary, [], set()
    for line in reply.splitlines():
        match = re.match(r"\s*(\d+)\s*\|.*\|\s*(OK|FIX)\b\s*\|?\s*(.*)$", line)
        if not match or not 1 <= int(match[1]) <= len(originals):
            continue
        checked.add(int(match[1]))
        original, corrected = originals[int(match[1]) - 1], match[3].strip()
        if match[2] == "OK" or not corrected:
            continue
        if original.startswith("- ") and not corrected.startswith("- "):
            corrected = "- " + corrected
        if original.startswith("- ") and not re.search(LABEL, corrected):
            label = re.search(LABEL, original)
            corrected += f" {label[0]}" if label else ""
        if corrected != original:
            text = text.replace(original, corrected, 1)
            fixes.append((original, corrected))
    return FactCheck(text, fixes, len(originals) - len(checked), reply)
