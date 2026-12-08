"""Minimal Ollama REST client (``/api/tags``, ``/api/generate``, ``/api/chat``).

Replies are sanity-checked (vn-live's rule): a reply that contains Chinese,
Japanese or Korean when the target is not one of those, or that is still
mostly Vietnamese, is retried once at a higher temperature.
"""
from __future__ import annotations

import logging
import re
import time

import httpx

from .prompts import build_messages

log = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_LABEL_RE = re.compile(r"^(>>>|translation|english|en|current line|output)\s*[:：]\s*", re.IGNORECASE)
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
# Letters that only Vietnamese uses (not shared with French/Spanish/Portuguese).
VI_ONLY = set("ăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹĩũ")
CJK_TARGETS = {"zh", "ja", "ko"}
RETRY_TEMPERATURE = 0.7
NUM_CTX = 4096
NUM_PREDICT = 160


class OllamaError(RuntimeError):
    pass


def list_models(base_url: str, timeout: float = 3.0) -> list[str]:
    try:
        r = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        raise OllamaError(f"Cannot reach Ollama at {base_url}: {exc}") from exc
    return sorted(m["name"] for m in r.json().get("models", []))


def clean_output(text: str) -> str:
    """Strip reasoning, keep the first non-empty line, drop labels and wrapping quotes."""
    text = _THINK_RE.sub("", text).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    text = lines[0] if lines else ""
    text = _LABEL_RE.sub("", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text.strip("“”").strip()


def looks_wrong(out: str, source: str, target: str) -> bool:
    """True when a reply is empty, an echo, in the wrong script, or still Vietnamese."""
    if not out:
        return True
    if target not in CJK_TARGETS and CJK.search(out):
        return True
    if target != "vi":
        letters = [c for c in out.lower() if c.isalpha()]
        if letters and sum(c in VI_ONLY for c in letters) / len(letters) > 0.08:
            return True
    if out.strip().lower() == source.strip().lower() and len(source) > 12:
        return True
    return False


class OllamaTranslator:
    def __init__(self, base_url: str, model: str, style: str = "documentary",
                 temperature: float = 0.3, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.style = style
        self.temperature = temperature
        self._client = httpx.Client(timeout=timeout)
        self._send_think = True   # disable reasoning on thinking models (qwen3 etc.)
        self.retries = 0          # how many replies needed a second try (shown in logs)

    def warm_up(self) -> None:
        """Load the model into VRAM so the first caption is not slow."""
        try:
            self._client.post(f"{self.base_url}/api/generate",
                              json={"model": self.model, "prompt": "", "keep_alive": "60m"}, timeout=300)
        except httpx.HTTPError as exc:
            log.warning("Ollama warm-up failed: %s", exc)

    def unload(self, model: str | None = None) -> None:
        """Free the model's VRAM now (vn-live does this on Stop)."""
        model = model or self.model
        if not model:
            return
        try:
            self._client.post(f"{self.base_url}/api/generate",
                              json={"model": model, "keep_alive": 0}, timeout=5)
        except httpx.HTTPError:
            pass

    def ping(self) -> bool:
        try:
            return self._client.get(f"{self.base_url}/api/tags", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False

    def _chat(self, messages: list[dict], temperature: float) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "60m",
            "options": {"temperature": temperature, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
        }
        if self._send_think:
            payload["think"] = False
        r = self._client.post(f"{self.base_url}/api/chat", json=payload)
        if r.status_code == 400 and "think" in r.text.lower() and self._send_think:
            self._send_think = False  # model/older server rejects the flag
            payload.pop("think", None)
            r = self._client.post(f"{self.base_url}/api/chat", json=payload)
        if r.status_code != 200:
            raise OllamaError(f"Ollama {r.status_code}: {r.text[:200]}")
        return clean_output(r.json().get("message", {}).get("content", ""))

    def translate(self, text: str, src: str, tgt: str,
                  context: list[tuple[str, str, str]] | None = None,
                  call_context: str = "", glossary: str = "") -> tuple[str, int]:
        messages = build_messages(text, src, tgt, self.style, context or [],
                                  call_context=call_context, glossary=glossary)
        t0 = time.perf_counter()
        best = ""
        for temp in (self.temperature, max(self.temperature, RETRY_TEMPERATURE)):
            out = self._chat(messages, temp)
            best = out or best
            if not looks_wrong(out, text, tgt):
                best = out
                break
            self.retries += 1
            log.info("Translation looked wrong (%r); retrying at %.1f", out[:60], RETRY_TEMPERATURE)
        return best, int((time.perf_counter() - t0) * 1000)

    def close(self) -> None:
        self._client.close()
