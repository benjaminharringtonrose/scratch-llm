"""One call to a large hosted model, for synth.py and eval.py --judge.

Uses ANTHROPIC_API_KEY or OPENAI_API_KEY from the environment or trainer/.env, and the model
name from the variable the caller names (SYNTH_MODEL, JUDGE_MODEL). There is no default model:
names change, so set one your provider currently serves.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent / ".env"


def _load_env_file() -> None:
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def available(model_variable: str) -> str | None:
    """None when ready, otherwise what is missing."""
    _load_env_file()
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        return "set ANTHROPIC_API_KEY or OPENAI_API_KEY (in the environment or trainer/.env)"
    if not os.environ.get(model_variable):
        return f"set {model_variable} to a model name your provider serves"
    return None


def complete(model_variable: str, system: str, prompt: str, max_tokens: int, temperature: float = 1.0) -> str:
    missing = available(model_variable)
    if missing:
        raise SystemExit(missing)
    model = os.environ[model_variable]
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if anthropic_key:
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": anthropic_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        body = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
    else:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "content-type": "application/json"}
        body = {
            "model": model,
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
    for attempt in range(5):
        request = urllib.request.Request(url, json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.loads(response.read())
            if anthropic_key:
                return "".join(part.get("text", "") for part in data["content"])
            return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as error:
            if error.code in (429, 500, 502, 503, 529) and attempt < 4:
                time.sleep(2**attempt * 5)
                continue
            raise SystemExit(f"{error.code} from {url}: {error.read().decode(errors='ignore')[:300]}") from error
    raise SystemExit("unreachable")
