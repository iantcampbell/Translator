#!/usr/bin/env bash
# Launch helper: exposes the CUDA/cuDNN libraries that pip installed (via torch)
# to faster-whisper/CTranslate2, then starts the app.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"
NV_LIBS=$("$PY" - <<'PY' 2>/dev/null || true
import os, importlib.util
paths = []
for mod in ("nvidia.cublas.lib", "nvidia.cudnn.lib"):
    spec = importlib.util.find_spec(mod)
    if spec and spec.submodule_search_locations:
        paths.append(list(spec.submodule_search_locations)[0])
print(":".join(paths))
PY
)
if [[ -n "$NV_LIBS" ]]; then export LD_LIBRARY_PATH="$NV_LIBS:${LD_LIBRARY_PATH:-}"; fi
exec "$PY" -m call_translator "$@"
