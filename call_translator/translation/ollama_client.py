"""Minimal Ollama REST client (``/api/tags``, ``/api/show``, ``/api/generate``, ``/api/chat``).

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
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_LABEL_RE = re.compile(r"^(>>>|translation|english|en|current line|output)\s*[:：]\s*", re.IGNORECASE)
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
# Letters that only Vietnamese uses (not shared with French/Spanish/Portuguese).
VI_ONLY = set("ăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹĩũ")
CJK_TARGETS = {"zh", "ja", "ko"}
RETRY_TEMPERATURE = 0.7
NUM_CTX = 4096
NUM_PREDICT = 160
# With thinking on, the reasoning counts against num_predict, so give it room.
NUM_CTX_THINKING = 8192
NUM_PREDICT_THINKING = 4096


class OllamaError(RuntimeError):
    pass


def list_models(base_url: str, timeout: float = 3.0) -> list[str]:
    try:
        r = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        raise OllamaError(f"Cannot reach Ollama at {base_url}: {exc}") from exc
    return sorted(m["name"] for m in r.json().get("models", []))


def model_capabilities(base_url: str, model: str, timeout: float = 5.0) -> set[str] | None:
    """The model's capabilities (e.g. {"completion", "thinking"}), or None when unknown.

    None means Ollama could not be reached or is too old to report capabilities.
    """
    if not model:
        return None
    try:
        r = httpx.post(f"{base_url.rstrip('/')}/api/show", json={"model": model}, timeout=timeout)
        r.raise_for_status()
        caps = r.json().get("capabilities")
    except (httpx.HTTPError, ValueError):
        return None
    return set(caps) if isinstance(caps, list) else None


def uses_think_levels(model: str) -> bool:
    """gpt-oss takes "low"/"medium"/"high" and cannot switch reasoning off entirely."""
    return "gpt-oss" in model.lower()


def extract_thinking(text: str) -> str:
    """Reasoning a model wrote inline as <think>...</think>."""
    return "\n".join(m.group(1).strip() for m in _THINK_BLOCK_RE.finditer(text)).strip()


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
                 temperature: float = 0.3, timeout: float = 60.0, think: bool = False):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.style = style
        self.temperature = temperature
        self.think = think        # let thinking models (qwen3, deepseek-r1, gpt-oss) reason first
        self._client = httpx.Client(timeout=timeout)
        self.retries = 0          # how many replies needed a second try (shown in logs)
        self.last_thinking = ""   # reasoning behind the last translation, if the model gave any

    @property
    def model(self) -> str:
        return self._model

    @model.setter
    def model(self, value: str) -> None:
        self._model = value
        self._send_think = True   # a new model may accept the think flag even if the last one did not

    def _think_value(self) -> bool | str:
        if uses_think_levels(self.model):
            return "medium" if self.think else "low"
        return self.think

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

    def _chat(self, messages: list[dict], temperature: float) -> tuple[str, str]:
        """One request; returns (cleaned reply, reasoning)."""
        thinking = self._send_think and (self.think or uses_think_levels(self.model))
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "60m",
            "options": {"temperature": temperature,
                        "num_ctx": NUM_CTX_THINKING if thinking else NUM_CTX,
                        "num_predict": NUM_PREDICT_THINKING if thinking else NUM_PREDICT},
        }
        if self._send_think:
            payload["think"] = self._think_value()
        r = self._client.post(f"{self.base_url}/api/chat", json=payload)
        if r.status_code == 400 and "think" in r.text.lower() and self._send_think:
            self._send_think = False  # model/older server rejects the flag
            payload.pop("think", None)
            payload["options"].update(num_ctx=NUM_CTX, num_predict=NUM_PREDICT)
            r = self._client.post(f"{self.base_url}/api/chat", json=payload)
        if r.status_code != 200:
            raise OllamaError(f"Ollama {r.status_code}: {r.text[:200]}")
        msg = r.json().get("message", {})
        content = msg.get("content", "")
        reasoning = (msg.get("thinking") or "").strip() or extract_thinking(content)
        return clean_output(content), reasoning

    def translate(self, text: str, src: str, tgt: str,
                  context: list[tuple[str, str, str]] | None = None,
                  call_context: str = "", glossary: str = "") -> tuple[str, int]:
        messages = build_messages(text, src, tgt, self.style, context or [],
                                  call_context=call_context, glossary=glossary)
        t0 = time.perf_counter()
        best, best_thinking = "", ""
        for temp in (self.temperature, max(self.temperature, RETRY_TEMPERATURE)):
            out, thinking = self._chat(messages, temp)
            if out or not best:
                best, best_thinking = out or best, thinking or best_thinking
            if not looks_wrong(out, text, tgt):
                break
            self.retries += 1
            log.info("Translation looked wrong (%r); retrying at %.1f", out[:60], RETRY_TEMPERATURE)
        self.last_thinking = best_thinking
        if best_thinking:
            log.debug("Model reasoned for %d characters", len(best_thinking))
        return best, int((time.perf_counter() - t0) * 1000)

    def close(self) -> None:
        self._client.close()
