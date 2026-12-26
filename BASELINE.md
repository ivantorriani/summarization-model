# Prompt-only baseline

Qwen3.5-4B through Ollama (4-bit), thinking off, no fine-tuning, on the 20 test papers. Run 2026-12-23. The prompt was adjusted on the practice papers only.

These results are for the prompt in commit 52385ec. The prompt has since changed (longer goal, three bullets, technical terms explained), so rerun this before comparing it with a trained model.

| Measure | Result |
|---|---|
| Passed every format check | 16 of 20 |
| Failed, one quote not word for word in the paper | 4 of 20 |
| Time per paper on an M4 Mac | 32 to 69 seconds |
| Claims labelled inferred / stated / not stated | 82 / 33 / 5 |

These are format checks only. Nobody has judged accuracy or quality yet.

Weak spots to target when fine-tuning:

- Overclaiming: 9 of 20 summaries say the work "proves" something or describe it as "proving" it.
- About two thirds of claims are labelled "inferred", so few are backed by a quote.
- From reading the practice summaries: too much jargon, and generic limitations.

Not done yet: the Qwen3.5-9B baseline.
