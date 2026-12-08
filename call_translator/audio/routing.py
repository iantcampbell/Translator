"""The virtual output device ("CallTranslator-Input") and the passthrough.

Lives as long as the app window (not just between Start and Stop), like
vn-live's "Translator" output, so you can pick it in your call app before
pressing Start and keep hearing the call while captions are stopped::

    VOIP app ──► [call_translator]  (null sink, chosen as the app's output)
                      │
                      ├─ .monitor ──► parec ──► pipeline (only while captions run)
                      │
                      └─ .monitor ──► module-loopback ──► real speakers (always; duckable)

    voice ─────────────────────────────────────────────► real speakers (pacat -d <output>)

Neither the loopback nor the voice writes into the virtual sink, so there is no
feedback loop. A watcher thread keeps the loopback alive, follows the system
default output, and tracks which apps play into the sink. A small detached
helper removes the modules if the app is killed, so apps never play into
nothing. Works on PipeWire (pipewire-pulse) and PulseAudio.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

PASSTHROUGH_NAME = "CallTranslatorPassthrough"
OWN_CLIENTS = ("CallTranslator",)         # our parec / pacat client-name prefix
REFRESH_S = 1.5


class RoutingError(RuntimeError):
    pass


def _pactl(*args: str, check: bool = True) -> str:
    if not shutil.which("pactl"):
        raise RoutingError("pactl not found. Install it with: sudo apt install pulseaudio-utils")
    res = subprocess.run(["pactl", *args], capture_output=True, text=True, timeout=10)
    if check and res.returncode != 0:
        raise RoutingError(f"pactl {' '.join(args)} failed: {res.stderr.strip()}")
    return res.stdout


def _json(*what: str) -> list[dict]:
    try:
        out = _pactl("-f", "json", "list", *what)
        return json.loads(out) if out.strip() else []
    except (RoutingError, ValueError, subprocess.SubprocessError, OSError):
        return []


@dataclass
class Sink:
    name: str
    description: str


@dataclass
class PlayingApp:
    index: int
    name: str
    detail: str
    on_translator: bool


def list_sinks() -> list[Sink]:
    return [Sink(s["name"], s.get("description") or s["name"]) for s in _json("sinks") if s.get("name")]


def default_sink() -> str:
    return _pactl("get-default-sink").strip()


def list_modules() -> list[tuple[int, str, str]]:
    """(id, module name, arguments) for every loaded module."""
    out = []
    for line in _pactl("list", "short", "modules", check=False).splitlines():
        parts = line.split("\t")
        if parts and parts[0].strip().isdigit():
            out.append((int(parts[0]), parts[1] if len(parts) > 1 else "", parts[2] if len(parts) > 2 else ""))
    return out


def state_file() -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp") / "call-translator.modules"


WATCHDOG = r'''
pid="$1"; f="$2"
while kill -0 "$pid" 2>/dev/null; do sleep 2; done
[ -f "$f" ] || exit 0
read owner ids < "$f"
[ "$owner" = "$pid" ] || exit 0
for id in $ids; do pactl unload-module "$id" 2>/dev/null; done
rm -f "$f"
'''


class AudioRouter:
    def __init__(self, sink_name: str, output_sink: str = "",
                 on_change: Callable[[], None] | None = None):
        self.sink_name = sink_name
        self.requested_output = output_sink       # "" = follow the system default
        self.on_change = on_change
        self.ok = False                            # virtual sink exists
        self.error = ""
        self.output_sink = ""
        self.output_label = ""
        self.sources: list[str] = []               # apps playing into the virtual sink
        self.passthrough_enabled = True
        self._volume = 100
        self._volume_applied = False
        self._sink_module: int | None = None
        self._loopback_module: int | None = None
        self._loopback_key: tuple | None = None
        self._lock = threading.RLock()
        self._closing = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------ properties
    @property
    def monitor_source(self) -> str:
        return f"{self.sink_name}.monitor"

    @property
    def capture_source(self) -> str:
        """What the pipeline records: the virtual sink, or the whole default output as a fallback."""
        return self.monitor_source if self.ok else "@DEFAULT_MONITOR@"

    def describe(self) -> str:
        to = self.output_label or self.output_sink or "no output found"
        if not self.ok:
            return f"everything on the default output (virtual device unavailable) → {to}"
        if self.sources:
            return f"{' + '.join(self.sources)} → {to}"
        return f"nothing playing to CallTranslator-Input yet → {to}"

    # -------------------------------------------------------------- lifecycle
    def open(self, passthrough: bool = True) -> bool:
        self.passthrough_enabled = passthrough
        self._closing.clear()
        try:
            self._adopt_or_create_sink()
        except RoutingError as exc:
            self.error = str(exc)
            log.error("Virtual output unavailable: %s", exc)
            self.ok = False
            self._refresh()
            return False
        self.ok = True
        self._spawn_watchdog()
        self._refresh()
        self._thread = threading.Thread(target=self._watch, name="router", daemon=True)
        self._thread.start()
        log.info("Virtual output ready: %s", self.describe())
        return True

    def close(self) -> None:
        self._closing.set()
        with self._lock:
            self._unload_loopback()
            if self._sink_module is not None:
                _pactl("unload-module", str(self._sink_module), check=False)
                self._sink_module = None
            self.ok = False
            try:
                state_file().unlink()
            except OSError:
                pass

    # compatibility with the per-session API
    def setup(self, passthrough: bool) -> None:
        if not self.open(passthrough):
            raise RoutingError(self.error)

    def teardown(self) -> None:
        self.close()

    # ---------------------------------------------------------------- controls
    def set_output(self, name: str) -> None:
        """Choose the real output; "" follows the system default."""
        self.requested_output = name or ""
        self._refresh()

    def set_passthrough(self, enabled: bool) -> None:
        self.passthrough_enabled = enabled
        self._refresh()

    def set_passthrough_volume(self, percent: int) -> None:
        """0-100. Used for ducking while the voice speaks."""
        with self._lock:
            self._volume = max(0, min(100, int(percent)))
            self._volume_applied = self._apply_volume()

    def playing_apps(self) -> list[PlayingApp]:
        sinks = {s.get("index"): s.get("name") for s in _json("sinks")}
        apps = []
        for si in _json("sink-inputs"):
            props = si.get("properties") or {}
            name = str(props.get("application.name") or props.get("application.process.binary") or "app")
            if name.startswith(OWN_CLIENTS) or props.get("media.name") == PASSTHROUGH_NAME \
                    or str(si.get("owner_module", "")) == str(self._loopback_module):
                continue
            detail = str(props.get("media.name") or "")
            apps.append(PlayingApp(int(si["index"]), name, "" if detail == name else detail,
                                   sinks.get(si.get("sink")) == self.sink_name))
        return apps

    def move_app(self, index: int, to_translator: bool) -> None:
        target = self.sink_name if to_translator else (self.output_sink or default_sink())
        _pactl("move-sink-input", str(index), target, check=False)
        self._refresh()

    # --------------------------------------------------------------- internals
    def _watch(self) -> None:
        while not self._closing.wait(REFRESH_S):
            try:
                self._refresh()
            except Exception:  # never let the watcher die
                log.exception("Router refresh failed")

    def _refresh(self) -> None:
        with self._lock:
            if self._closing.is_set():
                return
            before = (self.output_sink, tuple(self.sources), self.ok)
            output, label = self._pick_output()
            self.output_sink, self.output_label = output, label
            if self.ok and self.passthrough_enabled and output:
                loaded = {m[0] for m in list_modules()}
                key = (output,)
                if self._loopback_module not in loaded or self._loopback_key != key:
                    self._load_loopback(output)
                    self._loopback_key = key
                if not self._volume_applied:
                    self._volume_applied = self._apply_volume()
            elif self._loopback_module is not None:
                self._unload_loopback()
            self.sources = sorted({a.name for a in self.playing_apps() if a.on_translator}) if self.ok else []
            changed = (self.output_sink, tuple(self.sources), self.ok) != before
        if changed and self.on_change:
            self.on_change()

    def _pick_output(self) -> tuple[str, str]:
        sinks = [s for s in list_sinks() if s.name != self.sink_name]
        by_name = {s.name: s.description for s in sinks}
        try:
            d = default_sink()
        except RoutingError:
            d = ""
        for name in (self.requested_output, d):
            if name and name in by_name:
                return name, by_name[name]
        return (sinks[0].name, sinks[0].description) if sinks else ("", "")

    def _adopt_or_create_sink(self) -> None:
        modules = list_modules()
        for mid, name, args in modules:
            # a loopback left over from a crash: remove it, we load our own
            if name == "module-loopback" and f"source={self.monitor_source}" in args:
                _pactl("unload-module", str(mid), check=False)
        for mid, name, args in modules:
            if name == "module-null-sink" and f"sink_name={self.sink_name}" in args.split():
                self._sink_module = mid
                log.info("Adopted existing virtual sink (module %d)", mid)
                return
        if any(s.name == self.sink_name for s in list_sinks()):
            log.warning("A sink named %s exists but was not created by a module we can see", self.sink_name)
            return
        out = _pactl("load-module", "module-null-sink", f"sink_name={self.sink_name}", "rate=48000",
                     "sink_properties=device.description=CallTranslator-Input")
        self._sink_module = int(out.strip())

    def _load_loopback(self, output: str) -> None:
        self._unload_loopback()
        out = _pactl("load-module", "module-loopback", f"source={self.monitor_source}", f"sink={output}",
                     "latency_msec=40", "source_dont_move=true", "sink_dont_move=true",
                     f"sink_input_properties=media.name={PASSTHROUGH_NAME}", check=False)
        if out.strip().isdigit():
            self._loopback_module = int(out.strip())
            self._volume_applied = False
            log.info("Passthrough → %s", output)
        self._write_state()

    def _unload_loopback(self) -> None:
        if self._loopback_module is not None:
            _pactl("unload-module", str(self._loopback_module), check=False)
            self._loopback_module = None
            self._write_state()

    def _loopback_sink_input(self) -> int | None:
        if self._loopback_module is None:
            return None
        for si in _json("sink-inputs"):
            props = si.get("properties") or {}
            if str(si.get("owner_module", "")) == str(self._loopback_module) \
                    or props.get("pulse.module.id") == str(self._loopback_module) \
                    or props.get("media.name") == PASSTHROUGH_NAME:
                return int(si["index"])
        return None

    def _apply_volume(self) -> bool:
        sid = self._loopback_sink_input()
        if sid is None:
            return False
        _pactl("set-sink-input-volume", str(sid), f"{self._volume}%", check=False)
        return True

    def _write_state(self) -> None:
        ids = [m for m in (self._loopback_module, self._sink_module) if m is not None]
        try:
            state_file().write_text(f"{os.getpid()} {' '.join(map(str, ids))}\n")
        except OSError:
            pass

    def _spawn_watchdog(self) -> None:
        self._write_state()
        try:
            subprocess.Popen(["sh", "-c", WATCHDOG, "call-translator-cleanup", str(os.getpid()), str(state_file())],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        except OSError as exc:
            log.warning("Could not start the cleanup helper: %s", exc)
