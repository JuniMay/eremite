"""Stop the SearXNG process group when Eremite closes its end of stdin."""

import os
import signal
import sys
import threading
import time

from granian import cli

# Allow Granian and its workers to shut down before escalating to SIGKILL.
SHUTDOWN_GRACE_SECONDS = 2.0


def _watch():
    """Wait for the parent pipe to close, then stop this group and its workers."""
    try:
        while os.read(0, 1):
            pass
    except OSError:
        pass
    try:
        os.killpg(os.getpgrp(), signal.SIGTERM)
    except OSError:
        return
    time.sleep(SHUTDOWN_GRACE_SECONDS)
    try:
        os.killpg(os.getpgrp(), signal.SIGKILL)
    except OSError:
        pass


threading.Thread(target=_watch, daemon=True).start()
sys.argv = ["granian", *sys.argv[1:]]
sys.exit(cli.entrypoint())
