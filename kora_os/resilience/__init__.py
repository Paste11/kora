"""Keeping Kora alive when a drive goes away.

Ella's D: drive is on a failing cable. Kora's code, virtualenv, and data
all live there, so a disconnect does not degrade her - it kills the
process outright, mid-sentence.

The fix is presence on both drives: a full copy of Kora on C: (which
never disconnects) and on D: (which holds the bulk data), with a launcher
that runs whichever one is actually there.
"""

from kora_os.resilience.mirror import (
    KoraInstall,
    choose_install,
    list_installs,
    sync_installs,
)

__all__ = ["KoraInstall", "choose_install", "list_installs", "sync_installs"]
