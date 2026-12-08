"""Decides the passthrough (original call audio) volume while the voice is on.

Two modes:

* ``foreign`` (default): duck only while speech that is *not* in the target
  language is being heard. Language is only known after ASR, so ducking is
  sticky: it starts on the first foreign line and is released once no foreign
  speech has been heard (and the voice is quiet) for ``release_s`` seconds.
  English speakers stay at full volume.
* ``voice``: vn-live's behaviour, the call stays turned down the whole time
  the voice is on.
"""
from __future__ import annotations

import threading
import time
from typing import Callable


class Ducker:
    def __init__(self, set_volume: Callable[[int], None], duck_percent: int, release_s: float,
                 mode: str = "foreign"):
        self._set_volume = set_volume
        self.duck_percent = duck_percent
        self.release_s = release_s
        self.mode = mode
        self.tts_enabled = False
        self._last_foreign = 0.0
        self._tts_busy = False
        self._current: int | None = None
        self._lock = threading.Lock()

    def on_language(self, is_target: bool) -> None:
        with self._lock:
            self._last_foreign = 0.0 if is_target else time.time()
        self.update()

    def on_tts(self, busy: bool) -> None:
        with self._lock:
            self._tts_busy = busy
            if busy:
                self._last_foreign = max(self._last_foreign, time.time())
        self.update()

    def wanted(self) -> int:
        if not self.tts_enabled:
            return 100
        if self.mode == "voice":
            return self.duck_percent
        recent = (time.time() - self._last_foreign) < self.release_s
        return self.duck_percent if (self._tts_busy or recent) else 100

    def update(self) -> None:
        """Call periodically (the voice thread does every 500 ms)."""
        with self._lock:
            target = self.wanted()
            if target == self._current:
                return
            self._current = target
        self._set_volume(target)

    def force_update(self) -> None:
        with self._lock:
            self._current = None
        self.update()

    def reset(self) -> None:
        with self._lock:
            self._last_foreign = 0.0
            self._tts_busy = False
            self._current = 100
        self._set_volume(100)
