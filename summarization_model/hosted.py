"""Run prompts on an open model hosted through Hugging Face, with a spending limit."""

import json
import threading
import time
import urllib.error
import urllib.request

from huggingface_hub import get_token

URL = "https://router.huggingface.co/v1/chat/completions"


class Hosted:
    """A `generate` function for `summarize`. Prices are dollars per million tokens."""

    def __init__(self, model: str, price_in: float, price_out: float, limit: float):
        self.token = get_token()
        if not self.token:
            raise SystemExit("Not signed in to Hugging Face. Run: hf auth login")
        self.model, self.price_in, self.price_out = model, price_in, price_out
        self.limit, self.spent = limit, 0.0
        self._lock = threading.Lock()

    def __call__(self, prompt: str, temperature: float = 0.6) -> str:
        if self.spent >= self.limit:
            raise RuntimeError(f"Stopped at the ${self.limit:.2f} spending limit.")
        reply = self._post({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": 4000,
            "reasoning_effort": "none",  # Hidden reasoning often ran past the length limit.
        })
        used = reply["usage"]
        cost = (used["prompt_tokens"] * self.price_in + used["completion_tokens"] * self.price_out) / 1e6
        with self._lock:
            self.spent += cost
        choice = reply["choices"][0]
        text = (choice["message"]["content"] or "").strip()
        if not text or choice["finish_reason"] == "length":
            raise RuntimeError(f"The reply was empty or cut off ({choice['finish_reason']}).")
        return text

    def _post(self, body: dict, tries: int = 4) -> dict:
        request = urllib.request.Request(URL, json.dumps(body).encode(), {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.token}",
            "User-Agent": "python-client/1.0",
        })
        for attempt in range(tries):
            try:
                with urllib.request.urlopen(request, timeout=300) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                    raise RuntimeError(f"HTTP {error.code}: {error.read().decode()[:300]}") from None
            except (urllib.error.URLError, TimeoutError):
                if attempt == tries - 1:
                    raise
            time.sleep(5 * 2**attempt)
        raise AssertionError("unreachable")
