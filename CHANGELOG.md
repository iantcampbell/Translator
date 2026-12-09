# Changelog

## 0.3.0: thinking mode and speed

### Speed
- **GPU memory is freed on Start:** other models Ollama has loaded are unloaded before captions
  start (Settings → Translation → "Unload other Ollama models when captions start", on by
  default). A model left loaded by another app had filled the GPU and pushed Whisper onto the CPU.
- **CPU fallback is shown:** when Whisper can't load on the GPU, the status bar shows
  "CPU, slow" in red and the app says why and how much GPU memory was free. Before, it fell back
  silently.
- **The NVIDIA 12 GB+ profile uses large-v3-turbo** instead of large-v3: several times faster
  and about 2 GB less GPU memory, with slightly lower accuracy. Put `large-v3` in Settings →
  Performance → Whisper model override to go back. The turbo model (~1.6 GB) downloads on the
  first Start.
- **Stage timings:** the status bar shows the average time for speech recognition and
  translation over the last few lines, and each caption shows its own breakdown.
- **Replies stop at the first line break** (only the first line was ever used). Models whose
  reply starts with a line break or inline `<think>` are detected and get full replies instead.
- **Fewer Chinese replies:** the prompt now forbids switching to another language partway
  through a long line. When a retry is needed, the model is told what was wrong (e.g. "your
  reply contained Chinese characters") instead of being asked the same thing again.

### Speakers
- **Speakers reset every time the app is closed.** Names and voices given in the Speakers
  panel are no longer saved to `settings.json`, and any saved by older versions are ignored.
  While the app stays open they still carry over Stop/Start.

### Thinking mode
- **Think** checkbox next to the model on the main window, off by default. It lets models
  with a thinking mode (qwen3, deepseek-r1, gpt-oss, gemma4…) reason before they translate.
  The app asks Ollama (`/api/show` capabilities) whether the chosen model can think, and greys
  the box out when it can't. The setting is saved (`ollama_think`) and applies from the next
  line, without restarting captions.
- The model's reasoning is kept with each caption: click **▸ reasoning** under a caption in
  the log to show or hide it. It isn't shown in the overlay, spoken, or written to transcripts.
- With thinking on, requests use `num_ctx 8192` and `num_predict 4096`, so the reasoning
  doesn't cut off the translation. Off keeps `4096` / `160`.
- gpt-oss can't switch reasoning off, so it gets `think: "low"` when off and `"medium"` when on,
  and always the larger token budget.
- Fixed: once one model rejected the `think` flag, it was never sent again, even after
  switching to a model that supports it. Changing the model now resets this.
- The caption log keeps its scroll position when re-drawn while scrolled up.

## 0.2.0: vn-live features ported

### Phase 1: accuracy
- **Expected languages** (Settings → Performance → Languages spoken; default Vietnamese + English).
  Whisper still detects the language, but a clip labelled with a language outside the list
  is transcribed again as the most likely listed language. One ticked language = always that
  language; none ticked = any language. Replaces the old "Spoken language" setting (migrated).
- **Segment filters:** Whisper segments with high no-speech probability and low confidence,
  or a compression ratio above 2.4, are dropped; so is highly repetitive text.
- **Hallucination patterns** from vn-live (đăng ký kênh, phụ đề, ghiền mì gõ, la la school,
  thanks for watching, amara.org…), matched per segment. A bare "Thank you." is no longer dropped.
- **Translation check and retry:** a reply containing Chinese/Japanese/Korean (when the target
  isn't one of those), still mostly Vietnamese, empty, or an echo of the input is retried once
  at temperature 0.7. Only the first line of a reply is kept; labels and quotes are stripped.
- Ollama requests use `num_ctx 4096`, `num_predict 160`.

### Phase 2: keeping up
- **Backlog is merged, not dropped.** The speech stage takes everything waiting, labels each
  chunk's speaker, and sends back-to-back chunks from the same speaker to Whisper together
  (up to 28 s). The translation stage joins back-to-back lines with the same speaker and
  language into one Ollama request; the UI folds the joined rows into one. Audio is only
  skipped when more than 60 s is waiting (the status bar says so).
- **Segmenter from vn-live:** 90 ms of speech to start (clicks ignored); the end-of-sentence
  pause shrinks as the chunk grows (0.7 / 0.45 / 0.25 s, scaled 0.6× / 1× / 1.3× by the
  fast / balanced / accurate mode); at the length limit the cut goes at the quietest point
  of the last 1.5 s; at least 0.3 s of speech is needed; 300 ms of lead-in is kept.
- **Voice catch-up:** lines more than "Skip lines later than" (default 8 s) behind are
  skipped; otherwise the voice talks up to 35 % faster to catch up. Notes in brackets or
  parentheses are not read; a 120 ms pause goes between sentences. Fixed: after a long
  line the app no longer waits for the clip twice.
- **Ollama outages:** if Ollama stops answering, captions show the original text marked
  "not translated" and the app retries every 30 s instead of erroring on every line.
- **Freeing resources:** the Ollama model is unloaded on Stop (Settings → Translation →
  "Keep the model loaded" to turn this off); `parec`/`pacat` end if the app crashes.
- Changing the model while running unloads the previous one.

### Phase 3: routing
- **The virtual output lasts as long as the window.** CallTranslator-Input is created when the
  app opens (so you can pick it in Zoom before pressing Start) and the call keeps playing to
  your headphones while captions are stopped or restarting. Start/Stop only attach capture.
- **Crash cleanup:** a small helper removes the virtual output and passthrough if the app is
  killed, so apps fall back to your normal output. A device left over from a crash is adopted
  and its stale passthrough replaced.
- **Watcher:** every 1.5 s the passthrough is checked (and reloaded if it died), the system
  default output is followed when "System default" is chosen, and the apps playing into the
  device are listed. The status bar shows the route, e.g. "ZOOM VoiceEngine → Speakers".
- **♪ Sound panel** (main window): output device (applies immediately), original-audio
  passthrough on/off, a live list of playing apps with a "Send to translator" tick box,
  original volume while the voice speaks, ducking mode ("only for speech that isn't English"
  or vn-live's "whenever the voice is on"), release time, and voice volume (0–150 %).
  These moved out of Settings → Audio.
- **Capture recovers:** if `parec` exits it is restarted after 2 s. If the virtual output can't
  be created, the app captions everything on the default output and turns the voice off.
- `--input-file` accepts any audio/video file through ffmpeg (WAV without it).

### Phase 4: translation inputs
- **About this call** field on the main window: one line given to the translator with every
  line ("Interview with a rice farmer in the Mekong Delta…"). Applies to the next line.
- **Glossary file** (Settings → Translation): lines like `bố trí = placement`; `#` comments and
  blank lines ignored. Added to the prompt as "always use these translations" and re-read
  automatically whenever the file changes, so you can edit it during a call.
- **Names and terms** (Settings → Translation): given to Whisper as its prompt so names are
  spelled right. By default the glossary's source terms are added too.
- **Model auto-pick:** with no model chosen, the largest Qwen 3 / Qwen 2.5 that fits the
  hardware profile is used (14b on 12 GB+, 8b on 8 GB, 4b on smaller), then Gemma 3;
  embedding/coder/vision models are skipped.

### Phase 5: controls
- **Pause / Resume** (button or Space): captioning stops without unloading any model; the
  call keeps playing.
- **Auto-restart:** saving a setting marked * restarts captions in the background. The
  virtual output stays up, so the call stays audible. No more manual Stop/Start.
- **Voice:** turning it off (checkbox or D) stops the line being spoken and clears the queue.
  Voice volume 0–150 % is in the Sound panel and applies immediately.
- **Keys** (ignored while typing in a field): Space pause, V show/hide original, D voice,
  O overlay, Ctrl +/− text size. **A− / A+** buttons change the log and overlay text together.
- **Show original** checkbox on the toolbar applies to the log and the overlay
  (replaces the overlay-only setting; migrated).
- **Autostart** (Settings → Window): start captions as soon as the app opens.
- **Status bar:** route · speech state (loading / listening / paused / failed) · voice state ·
  rolling average delay · translation model and its state.

### Phase 6: desktop and records
- **Transcripts** (on by default; Settings → Transcripts): `~/call-translator/YYYY-MM-DD_HHMM.txt`
  with time, speaker name, language, original and translation; speaker renames are noted.
  Optional `.srt` subtitles with the same timing.
- **One copy at a time.** A second launch brings the open window forward.
  `call-translator --toggle` starts/stops captions in the open window (or opens it and starts);
  `--speak` also turns the voice on.
- **`install.sh`**: system packages (incl. `libxcb-cursor0`, which Qt's X11 plugin needs on 24.04),
  a venv in `~/.local/share/call-translator/venv`, voices, the `call-translator` and
  `call-translator-toggle` commands (CUDA libraries wired up), an app-menu entry, and GNOME
  shortcuts Super+Shift+C / Super+Shift+V. Options: `--with-pyannote`, `--no-shortcuts`,
  `--no-voices`, `--dry-run`.
- **Errors you can see:** a desktop notification when Start fails while opened from the menu;
  a log at `~/.local/state/call-translator/app.log` when there is no terminal.
- **`--terminal`** prints captions with speaker names, no window (works with `--input-file` for
  a headless replay that exits when the file is done). **`--list-outputs`** lists outputs.
