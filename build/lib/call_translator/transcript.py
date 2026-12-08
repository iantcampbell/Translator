"""Session transcripts: ``~/call-translator/YYYY-MM-DD_HHMM.txt`` (+ optional ``.srt``).

One line per caption with time, speaker name, language, original and translation.
Speaker renames during the session are written as notes, so the file still
makes sense when "Speaker 2" becomes "Anh Minh" halfway through.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from .config import LANGUAGES
from .events import Caption

log = logging.getLogger(__name__)


def _srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


class TranscriptWriter:
    def __init__(self, directory: str, srt: bool = False, header: str = ""):
        self.dir = Path(directory).expanduser()
        self.srt = srt
        self.header = header
        self.started = time.time()
        self.path: Path | None = None
        self._txt = None
        self._srt = None
        self._n = 0
        self._lock = threading.Lock()

    def _open(self) -> None:
        if self._txt is not None:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y-%m-%d_%H%M", time.localtime(self.started))
        self.path = self.dir / f"{stem}.txt"
        self._txt = open(self.path, "a", encoding="utf-8")
        self._txt.write(f"# Call Translator transcript · {time.strftime('%Y-%m-%d %H:%M', time.localtime(self.started))}"
                        + (f" · {self.header}" if self.header else "") + "\n")
        if self.srt:
            self._srt = open(self.dir / f"{stem}.srt", "a", encoding="utf-8")
        log.info("Transcript: %s", self.path)

    def write(self, cap: Caption, speaker_name: str) -> None:
        try:
            with self._lock:
                self._open()
                when = cap.started_at or cap.created_at
                ts = time.strftime("%H:%M:%S", time.localtime(when))
                lang = cap.language
                line = f"[{ts}] {speaker_name} ({lang}): {cap.original}\n"
                if cap.translation:
                    line += f"{' ' * 11}→ {cap.translation}\n"
                elif cap.failed:
                    line += f"{' ' * 11}→ (not translated)\n"
                self._txt.write(line)
                self._txt.flush()
                if self._srt:
                    self._n += 1
                    start = when - self.started
                    end = start + max(cap.duration, 1.0)
                    text = cap.translation or cap.original
                    self._srt.write(f"{self._n}\n{_srt_time(start)} --> {_srt_time(end)}\n"
                                    f"{speaker_name}: {text}\n\n")
                    self._srt.flush()
        except OSError as exc:
            log.warning("Could not write transcript: %s", exc)

    def note(self, text: str) -> None:
        try:
            with self._lock:
                self._open()
                self._txt.write(f"[{time.strftime('%H:%M:%S')}] -- {text}\n")
                self._txt.flush()
        except OSError as exc:
            log.warning("Could not write transcript: %s", exc)

    def close(self) -> None:
        with self._lock:
            for f in (self._txt, self._srt):
                if f:
                    f.close()
            self._txt = self._srt = None


def make_writer(settings) -> TranscriptWriter | None:
    if not settings.save_transcripts:
        return None
    target = LANGUAGES.get(settings.target_language, settings.target_language)
    return TranscriptWriter(settings.transcript_dir, settings.write_srt,
                            header=f"model {settings.ollama_model or '?'} · captions in {target}")
