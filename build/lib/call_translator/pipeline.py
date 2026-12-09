"""The orchestrator. Pure Python (no Qt) so it can be tested headless.

Thread layout (each stage only ever blocks itself)::

    capture ─frames─► segmenter ─► [utter_q] ─► speakers + ASR ─► [trans_q] ─► translator ─► [tts_q] ─► voice
                                                    │                              │
                                                    └──── on_caption (original) ───┴── on_caption (final)

Falling behind is handled the vn-live way: each stage takes *everything* that
is waiting and joins it (audio from the same speaker into one Whisper request,
lines from the same speaker into one Ollama request), so the app catches up
without losing words. Only when more than a minute of audio is waiting is the
oldest audio skipped. The voice skips lines that are too late and talks a
little faster to catch up.
"""
from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import Settings
from .events import Caption, Transcript, Utterance

log = logging.getLogger(__name__)

MAX_MERGE_S = 28.0         # longest audio sent to Whisper in one go
MAX_BACKLOG_S = 60.0       # beyond this, the oldest waiting audio is skipped
MAX_MERGE_CHARS = 600      # longest text sent to Ollama in one go
OLLAMA_RETRY_S = 30.0      # after a failure, try Ollama again this often


@dataclass
class PipelineCallbacks:
    on_status: Callable[[str], None] = lambda s: None
    on_caption: Callable[[Caption, bool], None] = lambda c, final: None   # final=False: translation pending
    on_speaker: Callable[[str], None] = lambda key: None                   # first time a speaker is heard
    on_error: Callable[[str], None] = lambda msg: None
    on_state: Callable[[str, str], None] = lambda part, text: None         # "asr" | "mt" | "voice" | "lag"


_STOP = object()


def _drain(q: queue.Queue) -> list:
    items = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            return items


def group_utterances(items: list[tuple[str, Utterance]], max_s: float = MAX_MERGE_S):
    """Join back-to-back utterances of the same speaker, up to ``max_s`` seconds each group."""
    groups: list[tuple[str, list[Utterance]]] = []
    for speaker, u in items:
        if groups and groups[-1][0] == speaker and \
                sum(x.duration for x in groups[-1][1]) + u.duration <= max_s:
            groups[-1][1].append(u)
        else:
            groups.append((speaker, [u]))
    return groups


def group_lines(items: list[tuple[Transcript, Caption]], max_chars: int = MAX_MERGE_CHARS):
    """Join back-to-back lines with the same speaker and language."""
    groups: list[list[tuple[Transcript, Caption]]] = []
    for tr, cap in items:
        if groups:
            last_tr = groups[-1][-1][0]
            size = sum(len(t.text) + 1 for t, _ in groups[-1])
            if last_tr.speaker_id == tr.speaker_id and last_tr.language == tr.language \
                    and size + len(tr.text) <= max_chars:
                groups[-1].append((tr, cap))
                continue
        groups.append([(tr, cap)])
    return groups


class Pipeline:
    def __init__(self, settings: Settings, callbacks: PipelineCallbacks, input_file: str | None = None,
                 voice_pool=None, router=None, transcript=None):
        self.s = settings
        self.cb = callbacks
        self.input_file = input_file
        self._utter_q: queue.Queue = queue.Queue()
        self._trans_q: queue.Queue = queue.Queue()
        self._tts_q: queue.Queue = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._running = threading.Event()
        self._history: collections.deque[tuple[str, str, str]] = collections.deque(maxlen=8)
        self._known_speakers: set[str] = set()
        self.router = router              # app-lifetime router (None: file mode or create our own)
        self._own_router = False
        self.transcript = transcript      # optional TranscriptWriter
        self.capture = None
        self.segmenter = None
        self.ducker = None
        self.translator = None
        self.think = settings.ollama_think    # effective thinking mode (the UI turns it off for models without one)
        self.voice_pool = voice_pool
        self._player = None
        self._tts_engine = None
        self._tts_cut = threading.Event()
        self._mt_ok = True
        self._mt_next_try = 0.0
        self.paused = False
        self.voice_failed = ""
        self.input_done = threading.Event()
        self._busy = {"asr": False, "mt": False, "tts": False}   # stages working on an item
        self._lags: collections.deque[float] = collections.deque(maxlen=5)
        self._asr_times: collections.deque[int] = collections.deque(maxlen=5)   # ms per speech chunk
        self._mt_times: collections.deque[int] = collections.deque(maxlen=5)    # ms per translation
        from .translation.glossary import Glossary
        self.glossary = Glossary(settings.glossary_path)

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        if self._running.is_set():
            return
        self._running.set()
        threading.Thread(target=self._boot, name="boot", daemon=True).start()

    def stop(self) -> None:
        if not self._running.is_set():
            return
        self._running.clear()
        if self.capture:
            self.capture.stop()
        for q in (self._utter_q, self._trans_q, self._tts_q):
            q.put(_STOP)
        self._tts_cut.set()
        if self._player:
            self._player.cut()
        for t in self._threads:
            t.join(timeout=5)
        self._threads.clear()
        if self.ducker:
            self.ducker.reset()
        if self._own_router and self.router:
            self.router.teardown()
        if self._player:
            self._player.close()
        if self.translator:
            if not self.s.keep_model_loaded:
                self.translator.unload()
            self.translator.close()
        if self.transcript:
            self.transcript.close()
        self.cb.on_status("Stopped")

    @property
    def running(self) -> bool:
        return self._running.is_set()

    # --------------------------------------------------------- live settings
    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        if paused and self.segmenter:
            self.segmenter.reset()
        self.cb.on_state("asr", "paused" if paused else "listening")

    def set_tts_enabled(self, on: bool) -> None:
        self.s.tts_enabled = on
        if not on:
            self._cut_voice()
        if self.ducker:
            self.ducker.tts_enabled = on and self.s.tts_allowed() and not self.voice_failed
            self.ducker.update()
        self._voice_state()

    def _cut_voice(self) -> None:
        """Stop the line being spoken and forget the queued ones (vn-live's voice toggle)."""
        for item in _drain(self._tts_q):
            if item is _STOP:
                self._tts_q.put(_STOP)
        self._tts_cut.set()
        if self._player:
            self._player.cut()

    def set_target_language(self, code: str) -> None:
        self.s.target_language = code
        self._history.clear()
        self.set_tts_enabled(self.s.tts_enabled)

    def set_model(self, model: str) -> None:
        self.s.ollama_model = model
        if self.translator:
            old = self.translator.model
            self.translator.model = model
            self._mt_ok, self._mt_next_try = True, 0.0

            def swap():
                if old and old != model and not self.s.keep_model_loaded:
                    self.translator.unload(old)     # free VRAM for the new model
                self.cb.on_state("mt", f"loading {model}")
                self.translator.warm_up()
                self.cb.on_state("mt", model)

            threading.Thread(target=swap, daemon=True).start()

    def set_think(self, on: bool) -> None:
        """Thinking mode for the translation model; applies from the next line."""
        self.think = on
        if self.translator:
            self.translator.think = on

    def set_duck_volume(self, percent: int) -> None:
        self.s.duck_volume = percent
        if self.ducker:
            self.ducker.duck_percent = percent
            self.ducker.force_update()

    def set_voice_volume(self, volume: float) -> None:
        self.s.voice_volume = volume
        if self._player:
            self._player.set_volume(volume)

    def set_speaker_voice(self, speaker: str, voice: str) -> None:
        if self.voice_pool:
            self.voice_pool.set_override(speaker, voice)

    def voice_for(self, speaker: str) -> str | None:
        return self.voice_pool.voice_for(speaker) if self.voice_pool else None

    def set_output_sink(self, sink: str) -> None:
        if self._player:
            self._player.set_sink(sink)

    # ------------------------------------------------------------------ boot
    def _boot(self) -> None:
        try:
            self._boot_inner()
        except Exception as exc:
            log.exception("Startup failed")
            self.cb.on_error(f"Startup failed: {exc}")
            self.cb.on_state("asr", "failed")
            self._running.clear()
            if self._own_router and self.router:
                self.router.teardown()
            self.cb.on_status("Stopped")

    def _boot_inner(self) -> None:
        from .asr.whisper_asr import WhisperASR
        from .audio.ducking import Ducker
        from .audio.segmenter import Segmenter
        from .diarization.backends import Diarizer
        from .translation.ollama_client import OllamaTranslator, list_models, unload_other_models
        from .tts.piper_tts import PiperEngine, VoicePool

        s = self.s
        hw = s.resolved_hardware()
        mode = s.resolved_latency()

        # Translation model (a failure here is not fatal: captions show the original until Ollama is back)
        if not s.ollama_model:
            try:
                from .config import preferred_model
                models = list_models(s.ollama_url)
                s.ollama_model = preferred_model(models, hw.key) if models else ""
            except Exception as exc:
                log.warning("Ollama unavailable at start: %s", exc)
        if s.unload_other_models and s.ollama_model:
            self.cb.on_status("Freeing GPU memory…")
            freed = unload_other_models(s.ollama_url, keep=s.ollama_model)
            if freed:
                self.cb.on_status(f"Unloaded {', '.join(freed)} from Ollama to free GPU memory")
        self.translator = OllamaTranslator(s.ollama_url, s.ollama_model, s.translation_style,
                                           s.translation_temperature, think=self.think)
        if s.ollama_model:
            self.cb.on_state("mt", f"loading {s.ollama_model}")
            self.cb.on_status(f"Loading {s.ollama_model} in Ollama…")
            self.translator.warm_up()
            self._mt_ok = self.translator.ping()
        else:
            self._mt_ok = False
        self._mt_next_try = time.monotonic() + OLLAMA_RETRY_S
        self.cb.on_state("mt", s.ollama_model if self._mt_ok else "unavailable, retrying")

        self.cb.on_state("asr", "loading speech model")
        self.cb.on_status(f"Loading speech model ({hw.label})…")
        self._asr = WhisperASR(hw, s.asr_model_override)
        fallback = getattr(self._asr, "fallback_reason", "")
        if fallback:
            from .config import gpu_memory_note
            self.cb.on_state("device", f"CPU, slow ({fallback})")
            self.cb.on_error(f"Speech recognition is running on the CPU and will be slow: "
                             f"{fallback}. {gpu_memory_note()} "
                             "Close other GPU programs or Ollama models, then Stop and Start.")
        else:
            self.cb.on_state("device", "")
        self.cb.on_status("Loading speaker model…")
        self._diar = Diarizer(s.diarization_backend, hw.embed_device, s.hf_token,
                              s.speaker_threshold, s.max_speakers)

        # Voice (Piper voices load lazily on first use)
        if self.voice_pool is None:
            self.voice_pool = VoicePool(s.voice_pool, {k: v.voice for k, v in s.speakers.items()})
        self._tts_engine = PiperEngine(s.piper_voices_dir)

        # Audio
        self.segmenter = Segmenter(mode, self._utter_q.put)
        if self.input_file:
            from .audio.file_source import FileCapture

            self.capture = FileCapture(self.input_file, self._on_frame, on_done=self._input_finished)
            self.ducker = Ducker(lambda v: None, s.duck_volume, s.duck_release_s, s.duck_mode)
            self._player = _make_player(None, s.voice_volume)
        else:
            from .audio.capture import MonitorCapture

            if self.router is None:
                from .audio.routing import AudioRouter

                self.router = AudioRouter(s.virtual_sink_name, s.output_sink)
                self.router.setup(passthrough=s.passthrough_enabled)
                self._own_router = True
            self.capture = MonitorCapture(self.router.capture_source, self._on_frame, self._capture_error)
            self.ducker = Ducker(self.router.set_passthrough_volume, s.duck_volume, s.duck_release_s,
                                 s.duck_mode)
            self._player = _make_player(self.router.output_sink, s.voice_volume)
            if not self.router.ok:
                # Listening to the whole default output: our own voice would be captioned too.
                self.voice_failed = "needs the virtual output device"
        self.ducker.tts_enabled = s.tts_enabled and s.tts_allowed() and not self.voice_failed

        for name, fn in (("asr", self._asr_loop), ("translate", self._translate_loop), ("tts", self._tts_loop)):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        self.capture.start()
        self.cb.on_state("asr", "listening")
        self._voice_state()
        src = "file " + self.input_file if self.input_file else self.router.describe()
        self.cb.on_status(f"Listening: {src} · Whisper {self._asr.model_name} · speakers: {self._diar.backend}")

    def _input_finished(self) -> None:
        self.input_done.set()
        self.cb.on_status("File finished")

    def idle(self) -> bool:
        """Nothing waiting in any stage (used to end a file replay in terminal mode)."""
        return self._utter_q.empty() and self._trans_q.empty() and self._tts_q.empty() \
            and not any(self._busy.values())

    def _on_frame(self, frame: np.ndarray) -> None:
        if not self.paused:
            self.segmenter.push(frame)

    def _capture_error(self, msg: str) -> None:
        self.cb.on_error(msg)

    def _voice_state(self) -> None:
        s = self.s
        if not s.tts_enabled:
            text = "off"
        elif not s.tts_allowed():
            text = "English captions only"
        elif self.voice_failed:
            text = f"off ({self.voice_failed})"
        else:
            text = "on"
        self.cb.on_state("voice", text)

    # ----------------------------------------------------------------- stages
    def _asr_loop(self) -> None:
        while self._running.is_set():
            first = self._utter_q.get()
            batch = [first] + _drain(self._utter_q)
            stop = any(u is _STOP for u in batch)
            batch = self._shed_backlog([u for u in batch if u is not _STOP])
            if batch and not self.paused:
                try:
                    labelled = [(self._diar.identify(u.audio), u) for u in batch]
                except Exception as exc:
                    log.exception("Speaker detection failed")
                    labelled = [("Speaker 1", u) for u in batch]
                    self.cb.on_error(f"Speaker detection error: {exc}")
                self._busy["asr"] = True
                try:
                    for speaker, utts in group_utterances(labelled):
                        self._recognise(speaker, utts)
                finally:
                    self._busy["asr"] = False
            if stop:
                break

    def _shed_backlog(self, batch: list[Utterance]) -> list[Utterance]:
        total = sum(u.duration for u in batch)
        skipped = 0.0
        while batch and total > MAX_BACKLOG_S:
            u = batch.pop(0)
            total -= u.duration
            skipped += u.duration
        if skipped:
            log.warning("Falling behind: skipped %.0f s of audio", skipped)
            self.cb.on_error(f"Falling behind: skipped {skipped:.0f} s of audio. "
                             "Try a faster profile or the fast mode.")
        return batch

    def _recognise(self, speaker: str, utts: list[Utterance]) -> None:
        from .asr.whisper_asr import is_hallucination

        audio = utts[0].audio if len(utts) == 1 else np.concatenate([u.audio for u in utts])
        first = utts[0]
        try:
            r = self._asr.transcribe(audio, self.s.resolved_latency(), expected=self.s.expected_languages,
                                     prompt=self._whisper_prompt())
        except Exception as exc:
            log.exception("ASR failed")
            self.cb.on_error(f"Speech recognition error: {exc}")
            return
        self._asr_times.append(r.elapsed_ms)
        self._timing_state()
        if is_hallucination(r.text):
            return
        if speaker not in self._known_speakers:
            self._known_speakers.add(speaker)
            self.cb.on_speaker(speaker)

        duration = len(audio) / 16000
        tr = Transcript(first.id, speaker, r.text, r.language, r.language_prob, first.started_at, r.elapsed_ms)
        is_target = r.language == self.s.target_language
        self.ducker.on_language(is_target)
        cap = Caption(first.id, speaker, r.text, r.language,
                      None if is_target else "", self.s.target_language,
                      model=self.s.ollama_model, started_at=first.started_at, duration=duration,
                      asr_ms=r.elapsed_ms)
        if is_target:
            # Already in the target language: caption only, the original audio is the "voice".
            self._finish(cap, first.started_at)
            self._history.append((speaker, r.text, r.text))
        else:
            self.cb.on_caption(cap, False)   # show original now, translation follows
            self._trans_q.put((tr, cap))

    def _whisper_prompt(self) -> str | None:
        parts = [self.s.whisper_prompt.strip()]
        if self.s.glossary_in_whisper_prompt:
            self.glossary.set_path(self.s.glossary_path)
            parts.append(", ".join(self.glossary.source_terms()))
        prompt = ", ".join(p for p in parts if p)
        return prompt[:400] or None      # Whisper's prompt window is ~224 tokens

    def _translate_loop(self) -> None:
        while self._running.is_set():
            first = self._trans_q.get()
            batch = [first] + _drain(self._trans_q)
            stop = any(i is _STOP for i in batch)
            self._busy["mt"] = True
            try:
                for group in group_lines([i for i in batch if i is not _STOP]):
                    self._translate_group(group)
            finally:
                self._busy["mt"] = False
            if stop:
                break

    def _translate_group(self, group: list[tuple[Transcript, Caption]]) -> None:
        tr, cap = group[0]
        if len(group) > 1:
            text = " ".join(t.text for t, _ in group)
            cap.original = text
            cap.merged_ids = [c.utterance_id for _, c in group[1:]]
            cap.duration = sum(c.duration for _, c in group)
            tr = Transcript(tr.utterance_id, tr.speaker_id, text, tr.language, tr.language_prob,
                            tr.started_at, tr.asr_ms)
        if not self._mt_ok and time.monotonic() >= self._mt_next_try:
            self._mt_ok = self.translator.ping()
            self._mt_next_try = time.monotonic() + OLLAMA_RETRY_S
            if self._mt_ok:
                self.cb.on_state("mt", self.translator.model)
        if not self._mt_ok or not self.translator.model:
            cap.failed = True
            self._finish(cap, tr.started_at)
            return
        self.glossary.set_path(self.s.glossary_path)
        ctx = list(self._history)[-self.s.resolved_latency().context_lines:]
        try:
            text, mt_ms = self.translator.translate(tr.text, tr.language, cap.target_language, ctx,
                                                call_context=self.s.call_context,
                                                glossary=self.glossary.prompt_text())
        except Exception as exc:
            log.warning("Translation failed: %s", exc)
            self._mt_ok = False
            self._mt_next_try = time.monotonic() + OLLAMA_RETRY_S
            self.cb.on_state("mt", "unavailable, retrying")
            self.cb.on_error(f"Translation failed ({exc}); showing the original until Ollama is back")
            cap.failed = True
            self._finish(cap, tr.started_at)
            return
        cap.translation = text
        cap.model = self.translator.model
        cap.mt_ms = mt_ms
        self._mt_times.append(mt_ms)
        self._timing_state()
        cap.thinking = getattr(self.translator, "last_thinking", "")
        self._history.append((tr.speaker_id, tr.text, text))
        self._finish(cap, tr.started_at)
        if self.s.tts_enabled and self.s.tts_allowed() and text and not self.voice_failed:
            self._tts_q.put((cap, time.monotonic()))

    def _timing_state(self) -> None:
        """Average time of each stage over the last few lines, for the status bar."""
        parts = []
        if self._asr_times:
            parts.append(f"speech {sum(self._asr_times) / len(self._asr_times) / 1000:.1f} s")
        if self._mt_times:
            parts.append(f"translation {sum(self._mt_times) / len(self._mt_times) / 1000:.1f} s")
        self.cb.on_state("timing", " · ".join(parts))

    def _finish(self, cap: Caption, started_at: float) -> None:
        cap.latency_ms = int((time.time() - started_at) * 1000)
        self._lags.append(cap.latency_ms / 1000)
        self.cb.on_state("lag", f"{sum(self._lags) / len(self._lags):.1f}")
        self.cb.on_caption(cap, True)
        if self.transcript:
            o = self.s.speakers.get(cap.speaker_id)
            self.transcript.write(cap, o.name if o and o.name else cap.speaker_id)

    def _tts_loop(self) -> None:
        from .tts.piper_tts import catch_up_speed, speakable

        while self._running.is_set():
            try:
                item = self._tts_q.get(timeout=0.5)
            except queue.Empty:
                self.ducker.update()   # lets the duck release after silence
                continue
            if item is _STOP:
                break
            cap, queued_at = item
            if not (self.s.tts_enabled and self.s.tts_allowed()):
                continue
            text = speakable(cap.translation or "")
            if not text:
                continue
            behind = time.monotonic() - queued_at
            if behind > self.s.voice_max_lag:
                log.info("Voice is %.0f s behind; skipping a line", behind)
                continue
            voice = self.voice_pool.voice_for(cap.speaker_id)
            if not voice:
                self.cb.on_error("The voice is on but no Piper voices are installed "
                                 "(run scripts/download_voices.py).")
                continue
            try:
                pcm, rate = self._tts_engine.synthesize(text, voice, catch_up_speed(self.s.tts_speed, behind))
                if not (self.s.tts_enabled and self._running.is_set()):
                    continue
                self._tts_cut.clear()
                self._busy["tts"] = True
                self.ducker.on_tts(True)
                heard_at = self._player.play(pcm, rate)
                self._tts_cut.wait(max(0.0, heard_at - time.monotonic()))
            except Exception as exc:
                log.exception("TTS failed")
                self.cb.on_error(f"Voice error: {exc}")
            finally:
                self._busy["tts"] = False
                self.ducker.on_tts(False)


def _make_player(sink: str | None, volume: float):
    from .audio.playback import SinkPlayer

    if sink is None:  # file mode: play on the default device
        from .audio.routing import default_sink

        try:
            sink = default_sink()
        except Exception:
            sink = "@DEFAULT_SINK@"
    return SinkPlayer(sink, volume)
