#!/usr/bin/env python3
"""Download Piper voices from huggingface.co/rhasspy/piper-voices.

    python scripts/download_voices.py                 # the default pool
    python scripts/download_voices.py en_US-hfc_male-medium en_US-libritts_r-medium

Browse all voices: https://rhasspy.github.io/piper-samples/
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from call_translator.config import DEFAULT_VOICE_POOL, Settings  # noqa: E402

BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


def voice_url(voice_id: str, suffix: str) -> str:
    lang_region, name, quality = voice_id.split("-", 2)
    lang = lang_region.split("_")[0]
    return f"{BASE}/{lang}/{lang_region}/{name}/{quality}/{voice_id}{suffix}"


def main() -> int:
    voices = sys.argv[1:] or DEFAULT_VOICE_POOL
    out = Path(Settings.load().piper_voices_dir)
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for v in voices:
        for suffix in (".onnx.json", ".onnx"):
            dest = out / f"{v}{suffix}"
            if dest.exists():
                continue
            url = voice_url(v, suffix)
            print(f"↓ {url}")
            try:
                tmp = dest.with_suffix(dest.suffix + ".part")
                urllib.request.urlretrieve(url, tmp)
                tmp.rename(dest)
            except Exception as exc:
                print(f"  failed: {exc}")
                failed += 1
                break
    print(f"Voices in {out}: {sorted(p.stem for p in out.glob('*.onnx'))}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
