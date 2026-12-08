"""Captions as plain lines in a terminal: ``call-translator --terminal``."""
from __future__ import annotations

import signal
import threading
import time

from .config import Settings
from .events import Caption
from .pipeline import Pipeline, PipelineCallbacks
from .transcript import make_writer


def format_caption(cap: Caption, name: str) -> str:
    ts = time.strftime("%H:%M:%S", time.localtime(cap.started_at or cap.created_at))
    head = f"[{ts}] {name} ({cap.language}): {cap.original}"
    if cap.translation:
        return f"{head}\n{' ' * 11}→ {cap.translation}   ({cap.latency_ms / 1000:.1f}s)"
    if cap.failed:
        return f"{head}\n{' ' * 11}→ (not translated)"
    return head


def run_terminal(settings: Settings, input_file: str | None = None) -> int:
    stop = threading.Event()
    router = None
    if not input_file:
        from .audio.routing import AudioRouter

        router = AudioRouter(settings.virtual_sink_name, settings.output_sink)
        if not router.open(settings.passthrough_enabled):
            print(f"-- virtual output unavailable ({router.error}); captioning the default output", flush=True)

    def name_for(key: str) -> str:
        o = settings.speakers.get(key)
        return o.name if o and o.name else key

    def on_caption(cap: Caption, final: bool) -> None:
        if final:
            print(format_caption(cap, name_for(cap.speaker_id)), flush=True)

    def on_status(text: str) -> None:
        print(f"-- {text}", flush=True)
        if text == "Stopped":
            stop.set()

    cb = PipelineCallbacks(on_status=on_status, on_caption=on_caption,
                           on_error=lambda m: print(f"!! {m}", flush=True),
                           on_speaker=lambda k: print(f"-- new speaker: {k}", flush=True))
    p = Pipeline(settings, cb, input_file, router=router, transcript=make_writer(settings))
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    if router:
        print(f"-- {router.describe()}", flush=True)
    p.start()
    try:
        idle_since = None
        while not stop.wait(0.5):
            if input_file and p.input_done.is_set():   # replay finished: wait for the queues to drain
                if p.idle():
                    idle_since = idle_since or time.monotonic()
                    if time.monotonic() - idle_since > 3:
                        break
                else:
                    idle_since = None
    finally:
        if p.running:
            p.stop()
        if router:
            router.close()
    return 0
