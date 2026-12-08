"""Small helpers shared by several modules."""
from __future__ import annotations

import ctypes
import signal

try:
    _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
except OSError:  # pragma: no cover - non-glibc systems
    _LIBC = None

PR_SET_PDEATHSIG = 1


def die_with_parent() -> None:
    """``preexec_fn`` for child processes: they get SIGTERM if this app dies (even on a crash).

    Linux sends the signal when the *thread* that spawned the child exits, so only use this
    for children started from a thread that lives as long as the child should.
    """
    if _LIBC is not None:
        _LIBC.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
