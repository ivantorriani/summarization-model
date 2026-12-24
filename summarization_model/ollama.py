"""Run prompts on a local model through Ollama."""

import json
import urllib.request


def generator(model: str, context: int = 32768, url: str = "http://localhost:11434"):
    """Return a `generate` function for `summarize`. Fixed seed, so runs repeat."""

    def generate(prompt: str) -> str:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            # Some models default to a high presence penalty, which discourages exact quotes.
            "options": {"num_ctx": context, "temperature": 0.3, "presence_penalty": 0, "seed": 0},
        }
        if "qwen3" in model:
            body["think"] = False  # Thinking takes minutes per paper on a laptop.
        request = urllib.request.Request(
            f"{url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=1800) as response:
            reply = json.load(response)
        # Ollama silently cuts prompts that do not fit, which would hide missing text.
        if reply["prompt_eval_count"] + reply["eval_count"] >= context:
            raise RuntimeError(f"The paper does not fit in {context} tokens.")
        return reply["message"]["content"]

    return generate
