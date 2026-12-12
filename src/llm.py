import json
import requests
from typing import Iterator, Optional


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434"):
        self.base_url = base_url.rstrip("/")

    def status(self):
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=2)
            if response.status_code == 200:
                names = [m["name"] for m in response.json().get("models", [])]
                return True, names
        except requests.RequestException:
            pass
        return False, []

    def generate(self, model: str, prompt: str, temperature: float = 0.1,
                 max_tokens: int = 256, context_window: int = 2048) -> Iterator[str]:
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": context_window,
            },
        }
        response = requests.post(f"{self.base_url}/api/generate", json=payload,
                                 stream=True, timeout=(5, 300))
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            data = json.loads(line)
            if "response" in data:
                yield data["response"]
