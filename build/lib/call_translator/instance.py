"""One copy at a time, and commands from later launches (the toggle shortcut).

The first copy writes its pid to ``$XDG_RUNTIME_DIR/call-translator.pid``. A
later launch writes a command ("raise", "toggle", "start-voice") to
``call-translator.cmd`` and sends SIGUSR1 to the first copy, then exits.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path


def runtime_dir() -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp")


def pid_file() -> Path:
    return runtime_dir() / "call-translator.pid"


def cmd_file() -> Path:
    return runtime_dir() / "call-translator.cmd"


def running_pid() -> int | None:
    """The pid of another live copy of this app, if any."""
    try:
        pid = int(pid_file().read_text().strip())
    except (OSError, ValueError):
        return None
    if pid == os.getpid():
        return None
    try:
        os.kill(pid, 0)
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    return pid if (b"call_translator" in cmdline or b"call-translator" in cmdline) else None


def claim() -> None:
    pid_file().write_text(str(os.getpid()))


def release() -> None:
    try:
        if pid_file().read_text().strip() == str(os.getpid()):
            pid_file().unlink()
    except OSError:
        pass


def send(pid: int, command: str) -> None:
    cmd_file().write_text(command)
    os.kill(pid, signal.SIGUSR1)


def take_command() -> str:
    try:
        cmd = cmd_file().read_text().strip()
        cmd_file().unlink()
        return cmd
    except OSError:
        return "raise"


def notify(title: str, body: str) -> None:
    """Desktop notification when there is no terminal to print to."""
    if sys.stdout.isatty() or not shutil.which("notify-send"):
        return
    subprocess.run(["notify-send", "-a", "Call Translator", title, body[:300]], check=False)
