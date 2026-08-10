"""Mirror Kora across both drives, and pick whichever one is alive.

Why a copy rather than a junction
---------------------------------
A junction from C: to D: would defeat the entire purpose: when D: drops,
the junction dangles and Kora is just as dead. Resilience against a drive
disappearing requires two genuinely independent copies.

Why copying the virtualenv works
--------------------------------
A Windows venv finds its base interpreter through ``pyvenv.cfg``, which
points at the system Python - and on this machine that lives on C:, not
inside the venv. Site-packages travel inside the copied tree. So the
copied ``python.exe`` resolves correctly from either drive, provided
everything is invoked as ``python -m kora_os`` rather than through the
console-script shims in ``Scripts\\``, which do bake in an absolute path.

Data
----
Runtime state - memory, knowledge, corrections, the audit log, Kora OS's
own data folder - is small (well under a megabyte) and must never
diverge between two copies. It is synced newest-wins on every mirror, and
the primary install on C: is authoritative because C: is always present.

Bulk data - checkpoints, datasets, downloaded models - stays on D: and is
not copied. Kora already degrades gracefully when a checkpoint or corpus
is missing; she does not degrade gracefully when her own interpreter
vanishes.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Where a copy of Kora may live, in preference order. C: first: it is
#: the drive that does not disconnect, so it is the one to run from.
INSTALL_ROOTS: tuple[Path, ...] = (
    Path("C:/Project-Kora"),
    Path("D:/Project-Kora"),
)

#: Directories copied to every install. Code and configuration only.
#: ``tests`` is included deliberately: an install that cannot be verified
#: is an install nobody should trust to be the fallback. Being able to
#: run the suite on the copy is how we know the copy actually works.
CODE_DIRECTORIES: tuple[str, ...] = (
    "app", "brain", "config", "core", "docs", "evaluation", "examples",
    "experiments", "exports", "kora_os", "learning", "model", "personality",
    "policies", "promotion", "rollback", "self_development", "services",
    "supervisor", "tests", "tokenizer", "tools", "training", "ui",
)

CODE_FILES: tuple[str, ...] = (
    "requirements.txt", "pytest.ini", "README.md", "run_kora.bat",
    "run_kora_os.bat", "kora.bat",
)

#: Small runtime state that must stay identical across installs.
SHARED_DATA_PATHS: tuple[str, ...] = (
    "memory", "knowledge", "kora_os/data", "datasets", "logs",
)

#: Big, drive-bound, and safe to leave behind. Kora already handles a
#: missing checkpoint or corpus without crashing.
BULK_ONLY_PATHS: tuple[str, ...] = ("checkpoints", "models", "backups", "sandbox")

_IGNORE = shutil.ignore_patterns(
    "__pycache__", "*.pyc", ".pytest_cache", "*.kora-backup", ".cache",
)


@dataclass(frozen=True)
class KoraInstall:
    """One copy of Kora on one drive."""

    root: Path

    @property
    def python(self) -> Path:
        return self.root / ".venv" / "Scripts" / "python.exe"

    @property
    def drive(self) -> str:
        return str(self.root)[:2]

    @property
    def exists(self) -> bool:
        try:
            return self.root.is_dir() and (self.root / "kora_os").is_dir()
        except OSError:
            return False

    @property
    def runnable(self) -> bool:
        """Whether this copy can actually start - interpreter included."""

        try:
            return self.exists and self.python.is_file()
        except OSError:
            return False

    def as_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "drive": self.drive,
            "exists": self.exists,
            "runnable": self.runnable,
            "python": str(self.python),
        }


def list_installs() -> list[KoraInstall]:
    """Every candidate install, in preference order."""

    return [KoraInstall(root) for root in INSTALL_ROOTS]


def choose_install() -> KoraInstall | None:
    """The first install that is actually present and runnable right now."""

    for install in list_installs():
        if install.runnable:
            return install

    return None


def _copy_tree(source: Path, destination: Path) -> int:
    if not source.exists():
        return 0

    shutil.copytree(
        source, destination, dirs_exist_ok=True, ignore=_IGNORE, symlinks=True
    )

    return sum(1 for path in destination.rglob("*") if path.is_file())


def _sync_newest(source: Path, destination: Path) -> str | None:
    """Copy source over destination only when source is strictly newer.

    Newest-wins keeps whichever install Ella actually used last as the
    source of truth, rather than silently reverting her memory database
    to whatever the other drive happened to hold.
    """

    if not source.exists():
        return None

    try:
        if destination.exists() and destination.stat().st_mtime >= source.stat().st_mtime:
            return None
    except OSError:
        pass

    destination.parent.mkdir(parents=True, exist_ok=True)

    if source.is_dir():
        shutil.copytree(source, destination, dirs_exist_ok=True, ignore=_IGNORE)
    else:
        shutil.copy2(source, destination)

    return str(destination)


def sync_installs(
    primary: Path | None = None,
    include_venv: bool = True,
) -> dict[str, Any]:
    """Bring every reachable install up to date from ``primary``.

    Unreachable drives are skipped and reported, not treated as failures -
    a disconnected D: is the normal condition this exists to survive.
    """

    source_root = Path(primary) if primary else Path(__file__).resolve().parents[2]
    source = KoraInstall(source_root)

    if not source.exists:
        raise FileNotFoundError(f"No Kora install at {source_root}")

    synced: list[str] = []
    skipped: list[str] = []
    data_updates: list[str] = []

    for target in list_installs():
        if target.root == source_root:
            continue

        # A drive that is not mounted is skipped quietly - that is the
        # scenario this whole module exists for.
        if not Path(target.drive + "/").exists():
            skipped.append(f"{target.drive} not mounted")
            continue

        target.root.mkdir(parents=True, exist_ok=True)

        for name in CODE_DIRECTORIES:
            _copy_tree(source_root / name, target.root / name)

        for name in CODE_FILES:
            origin = source_root / name
            if origin.exists():
                shutil.copy2(origin, target.root / name)

        # Runtime state: newest wins, in both directions, so whichever
        # copy Ella last used carries its memory over to the other.
        for relative in SHARED_DATA_PATHS:
            forward = _sync_newest(source_root / relative, target.root / relative)
            backward = _sync_newest(target.root / relative, source_root / relative)
            data_updates.extend(filter(None, (forward, backward)))

        if include_venv and not target.python.exists():
            venv_source = source_root / ".venv"
            if venv_source.exists():
                _copy_tree(venv_source, target.root / ".venv")

        synced.append(str(target.root))

    return {
        "source": str(source_root),
        "synced": synced,
        "skipped": skipped,
        "data_paths_updated": len(data_updates),
        "installs": [install.as_dict() for install in list_installs()],
    }
