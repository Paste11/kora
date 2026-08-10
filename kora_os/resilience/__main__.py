"""Mirror Kora across drives: ``python -m kora_os.resilience``."""

from __future__ import annotations

import sys

from kora_os.resilience.mirror import choose_install, list_installs, sync_installs


def main() -> int:
    print("=" * 60)
    print("KORA MIRROR")
    print("=" * 60)

    print("\nBefore:")
    for install in list_installs():
        state = "runnable" if install.runnable else ("present" if install.exists else "missing")
        print(f"  {install.root}  [{state}]")

    print("\nSyncing (this copies the virtualenv on first run)...")

    try:
        result = sync_installs()
    except FileNotFoundError as error:
        print(f"  failed: {error}")
        return 1

    print(f"\n  source            : {result['source']}")
    print(f"  synced            : {', '.join(result['synced']) or 'nothing to do'}")
    print(f"  skipped           : {', '.join(result['skipped']) or 'none'}")
    print(f"  data paths updated: {result['data_paths_updated']}")

    print("\nAfter:")
    for install in list_installs():
        state = "runnable" if install.runnable else ("present" if install.exists else "missing")
        print(f"  {install.root}  [{state}]")

    active = choose_install()
    print(f"\nWould launch from: {active.root if active else 'NOTHING RUNNABLE'}")

    return 0 if active else 1


if __name__ == "__main__":
    sys.exit(main())
