# Call Translator

Live translation of VOIP calls or any desktop audio on Ubuntu. It captures audio
through a virtual output device, transcribes it, labels speakers, translates with
a local Ollama model, shows captions in the main window and an always-on-top
overlay, can speak the translation with a different Piper voice per speaker, and
keeps a transcript of each session.

Main use case: Vietnamese to English, documentary/interview style. Version 0.2
adds everything from the earlier vn-live tool (see [CHANGELOG.md](CHANGELOG.md)).

## Install (Ubuntu 24.04)

```bash
cd call-translator
bash install.sh            # --with-pyannote, --no-shortcuts, --no-voices, --dry-run
```

The installer:
- adds `pulseaudio-utils`, `ffmpeg`, `libnotify-bin`, `libxcb-cursor0` and `python3-venv` if they are missing;
- creates a venv in `~/.local/share/call-translator/venv` and installs the app;
- downloads 8 English Piper voices;
- adds the `call-translator` and `call-translator-toggle` commands, a **Call Translator** app-menu
  entry, and the GNOME shortcuts **Super+Shift+C** (captions on/off) and **Super+Shift+V** (with the voice).

Run it again after changing the code. Your settings are kept. You also need
[Ollama](https://ollama.com) with a model, for example `ollama pull qwen2.5:7b`.

### Development setup (PyCharm)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"             # add [pyannote] for the pyannote backend
python scripts/download_voices.py
pytest                              # 79 tests, no audio hardware or models needed
./run.sh                            # or: python -m call_translator
```

`run.sh` adds the cuBLAS/cuDNN libraries that pip installs with torch to
`LD_LIBRARY_PATH`. faster-whisper needs these for the GPU. In PyCharm, run
`run.sh`, or create a run configuration for module `call_translator` and set
`LD_LIBRARY_PATH` the same way `run.sh` does.

## Using it

1. Open **Call Translator**. A new output device, **CallTranslator-Input**, exists as long
   as the window is open.
2. Send the call to it in one of two ways:
   - choose **CallTranslator-Input** as the speaker in your call app, or
   - open **♪ Sound** and tick the app while it is playing.

   You keep hearing the call on your normal output, even while captions are stopped.
3. Press **Start**. Optionally, fill in **About this call** so the translator knows the topic.
4. Rename speakers and pick their voices in the **Speakers** panel (▶ previews a voice).

| Control | What it does |
|---|---|
| Start / Stop | Loads the models and starts captioning; Stop frees the Ollama model's VRAM |
| Pause (Space) | Stops captioning without unloading anything |
| Model | Ollama model used for translation (also shown in the status bar) |
| Think | Lets the model reason before it translates (off by default). Slower, sometimes more accurate. Greyed out for models without a thinking mode. Click **▸ reasoning** under a caption to read the reasoning |
| Captions in | Caption language. The voice is English only |
| Speak translation (D) | Reads translations aloud. Speech that isn't English is turned down while it does |
| Show original (V) | Shows the original text under each translation |
| Overlay (O), Top/Bottom | Floating captions. Drag the overlay to snap it to the top or bottom |
| A− / A+ (Ctrl −/+) | Text size of the log and overlay |
| ♪ Sound | Output device, apps sent to the translator, passthrough, ducking and voice volume |
| Settings… | Hardware profile, speed vs accuracy, languages spoken, glossary, names and terms, speaker detection, voices, window, transcripts. Settings marked * restart captions automatically |

Status bar: the route (e.g. `ZOOM VoiceEngine → Headphones`), speech state, voice state,
average delay, how long speech recognition and translation each take, and the translation
model. Each caption in the log shows the same breakdown, e.g. `2.3s (speech 0.4 · translation 1.6)`.

If the GPU is out of memory when captions start, Whisper runs on the CPU instead and is many
times slower. The status bar then shows **Speech: … · CPU, slow** in red, with how much GPU
memory was free. To avoid this, the app unloads other Ollama models when captions start
(Settings → Translation → "Unload other Ollama models"). If something else is using the GPU,
close it and press Stop and Start.

Other commands:
- `call-translator --toggle [--speak]` starts or stops captions in the open window, or opens it and starts. This is what the shortcuts run.
- `call-translator --terminal` prints captions in the terminal, with no window.
- `call-translator --input-file interview.mp4` plays a recording through the pipeline in real time. Any format works with ffmpeg; combine it with `--terminal` for a headless run.
- `call-translator --list-outputs` lists your sound outputs.

Files:
- Settings: `~/.config/call-translator/settings.json`
- Transcripts: `~/call-translator/YYYY-MM-DD_HHMM.txt`, plus `.srt` if enabled
- Log when opened from the menu: `~/.local/state/call-translator/app.log`

### Wayland note

Ubuntu 24.04 defaults to Wayland, which does not let apps keep themselves on top or
choose their position. The app therefore starts Qt through XWayland
(`QT_QPA_PLATFORM=xcb`), which GNOME honours for always-on-top. If the overlay still
hides behind windows, log in with "Ubuntu on Xorg".

### pyannote backend (optional)

1. `bash install.sh --with-pyannote` (or `pip install -e ".[pyannote]"`)
2. Accept the terms at https://huggingface.co/pyannote/embedding
3. Create a read token at https://huggingface.co/settings/tokens and paste it in
   **Settings → Speakers**.

If loading fails, the app falls back to the ECAPA backend.

## Architecture

```
 VOIP app / browser / player
        │  (output: "CallTranslator-Input", or moved there from the Sound panel)
        ▼
 ┌──────────────────────┐ .monitor ┌────────┐ 30 ms ┌───────────┐       ┌─────────────────────────────┐
 │ virtual null sink     │────────►│ parec  │──────►│ Segmenter │──Q──►│ speaker label per chunk,    │
 │ (lives with the app)  │         │(restarts)      │ (VAD)     │       │ same-speaker chunks joined, │
 └─────────┬────────────┘         └────────┘       └───────────┘       │ Whisper + language check    │
           │ module-loopback (watched; duckable)                         └──────┬──────────────┬───────┘
           ▼                                                         caption lang│   other lang │
   your speakers ◄──── pacat ◄── Piper voice ◄──Q── Ollama (lines of one speaker joined, ◄──Q──┘
   /headphones          (voice)  per speaker,         checked, retried; context + glossary)
                                 catches up
             Qt GUI thread ◄── signals ── captions / speakers / state;  transcript writer
```

* **No feedback loop.** Only the call app writes into the virtual sink. The passthrough
  and the voice play to your real output, which is never captured.
* **Nothing slow blocks capture or the UI.** Each stage has its own thread. When a stage
  falls behind, it takes everything that is waiting and joins it. Audio from one speaker
  goes to Whisper as one request, and lines from one speaker go to Ollama as one request,
  so the app catches up without losing words. Audio is only skipped when more than 60 s
  is waiting.
* **Languages.** Whisper only chooses between the languages ticked under "Languages spoken"
  (default Vietnamese and English). Speech already in the caption language is shown as it
  is, with no translation and no voice, and stays at full volume.
* **Ducking.** By default, the original is turned down only while speech that isn't English
  is being voiced. It stays down a few seconds after the last such line. The Sound panel can
  switch to vn-live's behaviour: turned down whenever the voice is on.

### Modules

| Path | Responsibility | Library |
|---|---|---|
| `config.py` | Settings (JSON, migrated between versions), hardware profiles, latency modes, model auto-pick | stdlib |
| `pipeline.py` | Stages, queues, backlog merging, live setting changes. No Qt, so it can be tested headless | threading |
| `events.py` | `Utterance`, `Transcript`, `Caption` | |
| `audio/routing.py` | App-lifetime virtual sink and passthrough, crash cleanup, output following, app moving | `pactl` |
| `audio/capture.py` | Reads the sink monitor as 16 kHz mono; restarts if it dies | `parec` |
| `audio/segmenter.py` | Adaptive pauses, cuts at a quiet point, click rejection | `webrtcvad-wheels` |
| `audio/ducking.py` | Passthrough volume (two modes) | |
| `audio/playback.py` | Voice output to a named sink, volume, cut-off | `pacat` |
| `audio/file_source.py` | Replays any file in real time | `ffmpeg` / `wave` |
| `asr/whisper_asr.py` | Transcription, expected-language check, segment and hallucination filters | `faster-whisper` |
| `diarization/` | Online speaker tracking: ECAPA (no token) or pyannote embeddings, cosine clustering | `speechbrain` / `pyannote.audio` |
| `translation/` | Ollama client with reply checks and retry, thinking-mode detection and toggle, prompt with context and glossary, glossary file | `httpx` |
| `tts/piper_tts.py` | Piper synthesis, per-speaker voice pool, catch-up speed | `piper-tts` |
| `transcript.py` | Session transcripts (.txt, optional .srt) | |
| `instance.py` | One copy at a time, commands from `--toggle`, notifications | |
| `terminal.py` | `--terminal` mode | |
| `ui/` | Main window, Sound panel, settings dialog, speakers panel, overlay | `PySide6` |

### Hardware profiles

Pick one in **Settings → Performance**, or leave it on Auto. Auto uses `nvidia-smi` and the CPU core count.

| Profile | Whisper | Device | Ollama model picked automatically |
|---|---|---|---|
| NVIDIA 12 GB+ | large-v3-turbo | CUDA fp16 | up to 14b |
| NVIDIA 8 GB | large-v3-turbo | CUDA int8_fp16 | up to 8b |
| NVIDIA 4-6 GB | small | CUDA int8_fp16 | up to 4b |
| CPU 8+ cores | small | CPU int8 | up to 8b |
| CPU laptop | base | CPU int8 | up to 4b |

**Optimize for** (fast / balanced / accurate) scales the end-of-sentence pause, sets the
longest segment and the Whisper beam size, and sets how many previous lines the translator sees.

## Known limits / next steps

* One speaker per utterance. When two people talk over each other, the louder one gets the line.
* Speakers reset every time the app is closed. While it stays open, names and voices carry over
  Stop/Start by detection order, so after a restart of captions "Speaker 1" may be a different person.
* faster-whisper uses the GPU on NVIDIA only. A whisper.cpp backend (AMD and Intel GPUs via Vulkan) is a possible next step.
* Your own microphone isn't translated.
