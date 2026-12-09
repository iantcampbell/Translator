"""Persistent settings, hardware profiles and latency modes.

Settings are stored as JSON in ``~/.config/call-translator/settings.json``
(or ``$XDG_CONFIG_HOME``). Unknown keys are ignored and missing keys fall back
to defaults, so the file survives upgrades.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

log = logging.getLogger(__name__)

APP_NAME = "call-translator"


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / APP_NAME


def data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / APP_NAME


SETTINGS_PATH = config_dir() / "settings.json"

# ---------------------------------------------------------------------------
# Languages
# ---------------------------------------------------------------------------
# ISO-639-1 code -> display name. Whisper detects these; Ollama translates to them.
LANGUAGES: dict[str, str] = {
    "en": "English",
    "vi": "Vietnamese",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "th": "Thai",
    "id": "Indonesian",
    "tl": "Tagalog",
    "hi": "Hindi",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ar": "Arabic",
}

# TTS output is deliberately limited to English (Piper English voices).
TTS_LANGUAGE = "en"

# ---------------------------------------------------------------------------
# Hardware profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwareProfile:
    key: str
    label: str
    asr_model: str          # faster-whisper model name or local path
    asr_device: str         # "cuda" | "cpu"
    asr_compute_type: str   # ctranslate2 compute type
    embed_device: str       # device for speaker-embedding model
    cpu_threads: int = 0    # 0 = library default
    note: str = ""


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    p.key: p
    for p in [
        HardwareProfile(
            "nvidia_12gb", "NVIDIA GPU, 12 GB+ VRAM",
            "large-v3-turbo", "cuda", "float16", "cuda",
            note="large-v3-turbo: close to large-v3's accuracy at several times the speed. "
                 "Leaves room for a 14B Ollama model. Set the Whisper override to large-v3 "
                 "for the last bit of accuracy.",
        ),
        HardwareProfile(
            "nvidia_8gb", "NVIDIA GPU, 8 GB VRAM",
            "large-v3-turbo", "cuda", "int8_float16", "cuda",
            note="~1.5 GB for Whisper so a 7B Q4 Ollama model still fits.",
        ),
        HardwareProfile(
            "nvidia_4gb", "NVIDIA GPU, 4-6 GB VRAM",
            "small", "cuda", "int8_float16", "cpu",
            note="Pair with a 3-4B Ollama model (e.g. gemma3:4b, qwen2.5:3b).",
        ),
        HardwareProfile(
            "cpu_strong", "CPU only, 8+ cores",
            "small", "cpu", "int8", "cpu", cpu_threads=8,
            note="Expect 3-6 s caption delay.",
        ),
        HardwareProfile(
            "cpu_light", "CPU only, laptop",
            "base", "cpu", "int8", "cpu", cpu_threads=4,
            note="Lowest resource use; Vietnamese accuracy drops noticeably.",
        ),
    ]
}


def detect_hardware_profile() -> str:
    """Pick a sensible profile for this machine."""
    try:
        import ctranslate2  # bundled with faster-whisper

        if ctranslate2.get_cuda_device_count() > 0:
            vram_gb = _nvidia_vram_gb()
            if vram_gb is None or vram_gb >= 11:
                return "nvidia_12gb" if vram_gb else "nvidia_8gb"
            if vram_gb >= 7:
                return "nvidia_8gb"
            return "nvidia_4gb"
    except Exception:  # pragma: no cover - depends on host
        pass
    cores = os.cpu_count() or 4
    return "cpu_strong" if cores >= 8 else "cpu_light"


def gpu_memory_note() -> str:
    """e.g. "The GPU had 0.1 of 16.0 GB free." (empty when nvidia-smi is unavailable)."""
    import shutil
    import subprocess

    if not shutil.which("nvidia-smi"):
        return ""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.splitlines()[0]
        free, total = (float(x) / 1024 for x in out.split(","))
    except Exception:
        return ""
    return f"The GPU had {free:.1f} of {total:.1f} GB free."


def _nvidia_vram_gb() -> float | None:
    import shutil
    import subprocess

    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
        return max(float(x) for x in out.split()) / 1024
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Latency / accuracy modes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LatencyMode:
    key: str
    label: str
    pause_scale: float       # multiplies the adaptive end-of-sentence pause (0.7 / 0.45 / 0.25 s)
    max_segment_s: float     # longest utterance before a cut at the quietest point
    min_segment_s: float     # drop blips shorter than this
    beam_size: int
    context_lines: int       # previous captions passed to the translator


LATENCY_MODES: dict[str, LatencyMode] = {
    m.key: m
    for m in [
        LatencyMode("fast", "Fastest captions", 0.6, 5.0, 0.4, 1, 2),
        LatencyMode("balanced", "Balanced", 1.0, 9.0, 0.5, 3, 4),
        LatencyMode("accurate", "Most accurate (whole sentences)", 1.3, 15.0, 0.6, 5, 6),
    ]
}

# ---------------------------------------------------------------------------
# Default Piper voice pool (downloaded by scripts/download_voices.py)
# ---------------------------------------------------------------------------
DEFAULT_VOICE_POOL = [
    "en_US-ryan-medium",
    "en_US-amy-medium",
    "en_GB-alan-medium",
    "en_US-lessac-medium",
    "en_GB-jenny_dioco-medium",
    "en_US-joe-medium",
    "en_GB-northern_english_male-medium",
    "en_US-kristin-medium",
]


@dataclass
class SpeakerOverride:
    name: str = ""
    voice: str = ""


@dataclass
class Settings:
    # Hardware / performance
    hardware_profile: str = "auto"        # "auto" or a HARDWARE_PROFILES key
    latency_mode: str = "balanced"
    asr_model_override: str = ""          # e.g. "medium" or a local CTranslate2 path

    # Language
    # Languages people on the call speak. Whisper's guess is limited to these
    # (empty = any language; one entry = always that language, no detection).
    expected_languages: list[str] = field(default_factory=lambda: ["vi", "en"])
    target_language: str = "en"

    # Translation
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = ""                # empty -> first installed model
    translation_style: str = "documentary"  # "documentary" | "literal"
    translation_temperature: float = 0.3
    keep_model_loaded: bool = False       # False: unload the Ollama model on Stop to free VRAM
    ollama_think: bool = False            # let thinking models reason before answering (slower)
    unload_other_models: bool = True      # on Start, unload other Ollama models to free GPU memory
    call_context: str = ""                # one line about the call, added to the translation prompt
    glossary_path: str = ""               # text file of "source = target" lines
    whisper_prompt: str = ""              # names/terms that help Whisper spell them
    glossary_in_whisper_prompt: bool = True  # also feed the glossary's source terms to Whisper

    # Diarization
    diarization_backend: str = "ecapa"    # "ecapa" (token-free) | "pyannote" | "off"
    hf_token: str = ""                    # only for pyannote
    speaker_threshold: float = 0.55       # cosine similarity to join an existing speaker
    max_speakers: int = 8

    # Audio routing
    virtual_sink_name: str = "call_translator"
    output_sink: str = ""                 # empty -> system default at start (never our sink)
    passthrough_enabled: bool = True      # hear the original call audio
    duck_volume: int = 15                 # % for non-target speech while TTS is on (0 = mute)
    duck_release_s: float = 4.0           # restore volume after this much non-foreign silence
    duck_mode: str = "foreign"            # "foreign": only while non-target speech | "voice": whenever the voice is on

    # TTS
    tts_enabled: bool = False
    piper_voices_dir: str = str(data_dir() / "piper-voices")
    voice_pool: list[str] = field(default_factory=lambda: list(DEFAULT_VOICE_POOL))
    tts_speed: float = 1.0                # >1 faster
    voice_max_lag: float = 8.0            # skip a line rather than speak it this many seconds late
    voice_volume: float = 1.0             # 0 to 1.5

    # Window
    log_font_pt: int = 12
    autostart: bool = False               # start captions as soon as the window opens

    # Transcripts
    save_transcripts: bool = True
    transcript_dir: str = "~/call-translator"
    write_srt: bool = False               # also write subtitles (.srt) for video work

    # Overlay
    overlay_enabled: bool = True
    overlay_position: str = "bottom"      # "top" | "bottom"
    overlay_font_pt: int = 20
    overlay_opacity: float = 0.75
    overlay_lines: int = 2
    show_original: bool = True

    # Speakers: "Speaker 1" -> {name, voice}. For this session only (see SESSION_ONLY).
    speakers: dict[str, SpeakerOverride] = field(default_factory=dict)

    # ---- derived helpers -------------------------------------------------
    def resolved_hardware(self) -> HardwareProfile:
        key = self.hardware_profile
        if key == "auto" or key not in HARDWARE_PROFILES:
            key = detect_hardware_profile()
        return HARDWARE_PROFILES[key]

    def resolved_latency(self) -> LatencyMode:
        return LATENCY_MODES.get(self.latency_mode, LATENCY_MODES["balanced"])

    def tts_allowed(self) -> bool:
        return self.target_language == TTS_LANGUAGE

    # ---- persistence -----------------------------------------------------
    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> "Settings":
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text())
        except Exception as exc:
            log.warning("Could not read %s (%s); using defaults", path, exc)
            return cls()
        _migrate(raw)
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in raw.items() if k in known and k not in SESSION_ONLY}
        return cls(**kwargs)

    def save(self, path: Path = SETTINGS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        data = {k: v for k, v in asdict(self).items() if k not in SESSION_ONLY}
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        tmp.replace(path)


# Kept while the app is open but never saved: speakers start fresh on every launch.
SESSION_ONLY = ("speakers",)


def _migrate(raw: dict) -> None:
    """Translate settings written by older versions."""
    src = raw.pop("source_language", None)
    if src and "expected_languages" not in raw:
        raw["expected_languages"] = [] if src == "auto" else [src]
    if "overlay_show_original" in raw and "show_original" not in raw:
        raw["show_original"] = raw.pop("overlay_show_original")


# ---------------------------------------------------------------------------
# Ollama model choice
# ---------------------------------------------------------------------------
# Largest model size (billions of parameters) that fits next to Whisper per profile.
MODEL_BUDGET_B = {"nvidia_12gb": 14, "nvidia_8gb": 8, "nvidia_4gb": 4, "cpu_strong": 8, "cpu_light": 4}
_SKIP = ("embed", "coder", "vision", "-vl", "guard")


def _model_size_b(name: str) -> float | None:
    import re

    m = re.search(r"[:\-_](\d+(?:\.\d+)?)b\b", name.lower())
    return float(m.group(1)) if m else None


def preferred_model(models: list[str], profile_key: str = "") -> str:
    """Pick a translation model: the largest Qwen 2.5/3 that fits the hardware, then Gemma 3."""
    if not models:
        return ""
    budget = MODEL_BUDGET_B.get(profile_key, 8)
    usable = [m for m in models if not any(x in m.lower() for x in _SKIP)] or models
    for families in (("qwen3", "qwen2.5"), ("gemma3",), ("qwen", "gemma")):
        fam = [m for m in usable if m.lower().startswith(families)]
        if not fam:
            continue
        sized = [(_model_size_b(m) or 0.0, m) for m in fam]
        fitting = [x for x in sized if x[0] <= budget]
        if fitting:
            return max(fitting)[1]
        return min(sized)[1]          # nothing fits: the smallest of the family
    return usable[0]
