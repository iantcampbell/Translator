#!/usr/bin/env bash
# Installs Call Translator for the current user.
#
#   bash install.sh                  # everything
#   bash install.sh --with-pyannote  # also the optional pyannote speaker backend
#   bash install.sh --no-shortcuts   # skip the GNOME keyboard shortcuts
#   bash install.sh --no-voices      # skip downloading the Piper voices
#   bash install.sh --dry-run        # only print what would be done
#
# Creates: a virtual environment in ~/.local/share/call-translator/venv, the commands
# ~/.local/bin/call-translator and ~/.local/bin/call-translator-toggle, an app-menu entry
# ("Call Translator") and, on GNOME, Super+Shift+C (captions on/off) and Super+Shift+V
# (captions with the voice). Run it again after changing the code; your settings are kept.
set -euo pipefail

dry=0 shortcuts=1 voices=1 extras=""
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry=1 ;;
        --no-shortcuts) shortcuts=0 ;;
        --no-voices) voices=0 ;;
        --with-pyannote) extras="[pyannote]" ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) echo "unknown option: $arg (see --help)"; exit 1 ;;
    esac
done
run() { if [ "$dry" = 1 ]; then echo "+ $*"; else "$@"; fi; }
write() {  # write <file> (content on stdin)
    if [ "$dry" = 1 ]; then echo "+ write $1"; cat >/dev/null; else cat >"$1"; fi
}

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$here/pyproject.toml" ] && [ -d "$here/call_translator" ] || { echo "run this from the project folder"; exit 1; }
appdir="${XDG_DATA_HOME:-$HOME/.local/share}/call-translator"
venv="$appdir/venv"
bin="$HOME/.local/bin"
apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"

# 1. System packages: pactl/parec/pacat, ffmpeg (any file for --input-file), notify-send,
#    libxcb-cursor0 (Qt's X11 plugin needs it on Ubuntu 24.04), venv support.
missing=()
for pkg in pulseaudio-utils ffmpeg libnotify-bin libxcb-cursor0 python3-venv; do
    dpkg -s "$pkg" >/dev/null 2>&1 || missing+=("$pkg")
done
if ((${#missing[@]})); then
    echo "Installing system packages: ${missing[*]}"
    run sudo apt-get install -y "${missing[@]}"
fi

# 2. The program, in its own virtual environment
echo "Installing Call Translator into $venv (torch and the models' libraries are large; this can take a while)"
run mkdir -p "$appdir" "$bin" "$apps"
[ -x "$venv/bin/python" ] || run python3 -m venv "$venv"
run "$venv/bin/pip" install --quiet --upgrade pip
run "$venv/bin/pip" install --upgrade "$here$extras"

# 3. Commands. The wrapper exposes the CUDA libraries pip installed (for faster-whisper on the GPU).
write "$bin/call-translator" <<WRAP
#!/usr/bin/env bash
NV=\$("$venv/bin/python" - <<'PY' 2>/dev/null
import importlib.util
paths = []
for mod in ("nvidia.cublas.lib", "nvidia.cudnn.lib"):
    spec = importlib.util.find_spec(mod)
    if spec and spec.submodule_search_locations:
        paths.append(list(spec.submodule_search_locations)[0])
print(":".join(paths))
PY
)
[ -n "\$NV" ] && export LD_LIBRARY_PATH="\$NV:\${LD_LIBRARY_PATH:-}"
exec "$venv/bin/python" -m call_translator "\$@"
WRAP
write "$bin/call-translator-toggle" <<WRAP
#!/usr/bin/env bash
# For a keyboard shortcut: starts/stops captions in the open window, or opens it and starts.
exec "$bin/call-translator" --toggle "\$@"
WRAP
run chmod 755 "$bin/call-translator" "$bin/call-translator-toggle"

# 4. App-menu entry
write "$apps/call-translator.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=Call Translator
Comment=Live captions and translation for calls and videos
Exec=$bin/call-translator
Icon=audio-headphones
Terminal=false
StartupWMClass=call-translator
Categories=AudioVideo;Utility;
DESK

# 5. Piper voices
if [ "$voices" = 1 ]; then
    run "$venv/bin/python" "$here/scripts/download_voices.py" || echo "Could not download every voice (see above)."
fi

# 6. GNOME keyboard shortcuts
schema=org.gnome.settings-daemon.plugins.media-keys
add_shortcut() {  # id, name, command, binding
    local key="/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/$1/" list
    list=$(gsettings get "$schema" custom-keybindings)
    if [[ "$list" != *"'$key'"* ]]; then
        if [[ "$list" == "@as []" || "$list" == "[]" ]]; then list="['$key']"; else list="${list%]}, '$key']"; fi
        run gsettings set "$schema" custom-keybindings "$list"
    fi
    run gsettings set "$schema.custom-keybinding:$key" name "$2"
    run gsettings set "$schema.custom-keybinding:$key" command "$3"
    run gsettings set "$schema.custom-keybinding:$key" binding "$4"
}
shortcut_note="not set (bind a key to $bin/call-translator-toggle yourself)"
if [ "$shortcuts" = 1 ] && command -v gsettings >/dev/null && gsettings list-schemas 2>/dev/null | grep -qx "$schema"; then
    add_shortcut call-translator "Call Translator captions on/off" "$bin/call-translator-toggle" "<Super><Shift>c"
    add_shortcut call-translator-voice "Call Translator with voice" "$bin/call-translator-toggle --speak" "<Super><Shift>v"
    shortcut_note="Super+Shift+C captions on/off, Super+Shift+V with the voice"
fi

echo
echo "Installed."
echo "  Open it:             'Call Translator' in the app menu, or run: call-translator"
echo "  Keyboard shortcuts:  $shortcut_note"
echo "  Settings:            ${XDG_CONFIG_HOME:-$HOME/.config}/call-translator/settings.json"
echo "  Transcripts:         ~/call-translator/"
echo "  Log (menu launches): ${XDG_STATE_HOME:-$HOME/.local/state}/call-translator/app.log"
case ":$PATH:" in *":$bin:"*) ;; *) echo "  Note: $bin is not on your PATH; log out and in, or add it." ;; esac
command -v ollama >/dev/null || echo "  Note: Ollama not found. Install it from https://ollama.com and pull a model (e.g. ollama pull qwen2.5:7b)."
