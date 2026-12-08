"""Entry point.

    call-translator                      open the window
    call-translator --toggle [--speak]   start/stop captions in the open window, or open it and start
    call-translator --terminal           captions as plain lines, no window
    call-translator --input-file f.mp4   play a recording through the pipeline (testing)
    call-translator --list-outputs       list sound outputs
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys

from . import instance
from .config import SETTINGS_PATH, Settings


def _prefer_x11() -> None:
    """Wayland blocks always-on-top and window positioning for native clients.

    Running Qt through XWayland keeps the overlay on top and lets us place it,
    so default to xcb unless the user picked a platform explicitly.
    """
    if os.environ.get("XDG_SESSION_TYPE") == "wayland" and "QT_QPA_PLATFORM" not in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "xcb"


def state_dir():
    from pathlib import Path

    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "call-translator"


def _setup_logging(debug: bool) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if not sys.stdout.isatty():   # opened from the app menu or a shortcut: keep a log file
        d = state_dir()
        d.mkdir(parents=True, exist_ok=True)
        handlers = [logging.FileHandler(d / "app.log", encoding="utf-8")]
    logging.basicConfig(level=logging.DEBUG if debug else logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "faster_whisper", "speechbrain"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def list_outputs() -> int:
    from .audio.routing import default_sink, list_sinks

    d = default_sink()
    for s in list_sinks():
        print(f"{'*' if s.name == d else ' '} {s.name}\n      {s.description}")
    print("\n* = the system default (used unless you choose another in the Sound panel)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="call-translator", description="Live call translator",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--input-file", help="audio/video file to play through the pipeline instead of the virtual device")
    ap.add_argument("--terminal", action="store_true", help="print captions in the terminal instead of a window")
    ap.add_argument("--toggle", action="store_true",
                    help="start/stop captions in the running window (or open it and start)")
    ap.add_argument("--speak", action="store_true", help="turn the voice on when starting")
    ap.add_argument("--autostart", action="store_true", help="start captions as soon as the window opens")
    ap.add_argument("--list-outputs", action="store_true", help="list sound outputs and exit")
    ap.add_argument("--debug", action="store_true", help="verbose logging")
    args = ap.parse_args(argv)

    if args.list_outputs:
        return list_outputs()
    _setup_logging(args.debug)
    log = logging.getLogger(__name__)

    # One copy at a time (a replay of a file doesn't touch the sound devices, so it may run alongside).
    if not args.input_file:
        pid = instance.running_pid()
        if pid:
            if args.terminal:
                print(f"Call Translator is already running (process {pid}).", file=sys.stderr)
                return 1
            command = ("start-voice" if args.speak else "toggle") if args.toggle else "raise"
            instance.send(pid, command)
            return 0
        instance.claim()

    settings = Settings.load()
    log.info("Settings: %s", SETTINGS_PATH)
    if args.speak:
        settings.tts_enabled = True
    try:
        if args.terminal:
            from .terminal import run_terminal

            return run_terminal(settings, args.input_file)
        return _run_gui(settings, args)
    finally:
        if not args.input_file:
            instance.release()


def _run_gui(settings: Settings, args) -> int:
    _prefer_x11()
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from .transcript import make_writer
    from .ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Call Translator")
    app.setDesktopFileName("call-translator")
    win = MainWindow(settings, input_file=args.input_file)
    win.transcript_factory = lambda: make_writer(settings)
    if args.autostart or args.toggle:
        QTimer.singleShot(300, win.start)
    win.show()

    # Signals arrive between Python bytecodes; a timer keeps Python running inside Qt's loop.
    pending: list[str] = []
    signal.signal(signal.SIGINT, lambda *_: pending.append("quit"))
    signal.signal(signal.SIGTERM, lambda *_: pending.append("quit"))
    signal.signal(signal.SIGUSR1, lambda *_: pending.append(instance.take_command()))

    def poll() -> None:
        while pending:
            cmd = pending.pop(0)
            if cmd == "quit":
                win.close()
                app.quit()
            else:
                win.handle_external(cmd)

    timer = QTimer(interval=200, timeout=poll)
    timer.start()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
