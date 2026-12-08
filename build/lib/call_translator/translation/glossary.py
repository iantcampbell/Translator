"""Glossary file: lines like ``bố trí = placement`` that the translator must use.

Blank lines and lines starting with ``#`` are ignored. The file is re-read
automatically when it changes, so it can be edited during a call.
"""
from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def parse_glossary(text: str) -> list[tuple[str, str]]:
    pairs = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        src, _, tgt = line.partition("=")
        src, tgt = src.strip(), tgt.strip()
        if src and tgt:
            pairs.append((src, tgt))
    return pairs


class Glossary:
    def __init__(self, path: str = ""):
        self.path = path
        self._mtime: float | None = None
        self._pairs: list[tuple[str, str]] = []

    def set_path(self, path: str) -> None:
        if path != self.path:
            self.path, self._mtime, self._pairs = path, None, []

    def pairs(self) -> list[tuple[str, str]]:
        if not self.path:
            return []
        p = Path(self.path).expanduser()
        try:
            mtime = p.stat().st_mtime
        except OSError:
            if self._mtime is not None:
                log.warning("Glossary not found: %s", p)
            self._mtime, self._pairs = None, []
            return []
        if mtime != self._mtime:
            try:
                self._pairs = parse_glossary(p.read_text(encoding="utf-8"))
                self._mtime = mtime
                log.info("Glossary loaded: %d terms from %s", len(self._pairs), p)
            except (OSError, UnicodeDecodeError) as exc:
                log.warning("Cannot read glossary %s: %s", p, exc)
        return self._pairs

    def prompt_text(self) -> str:
        return "\n".join(f"{s} = {t}" for s, t in self.pairs())

    def source_terms(self) -> list[str]:
        return [s for s, _ in self.pairs()]
