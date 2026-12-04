"""Configuration for Kora OS.

Kept separate from ``config.settings`` (which describes the *model*) so
the assistant layer can change ports, models, and voice engines without
touching anything the trained checkpoint depends on.
"""

from __future__ import annotations

import os
from pathlib import Path

from config.settings import PROJECT_ROOT

KORA_OS_ROOT = PROJECT_ROOT / "kora_os"
KORA_OS_DATA_DIRECTORY = KORA_OS_ROOT / "data"
GUI_DIRECTORY = KORA_OS_ROOT / "gui"

# The token an external agent presents to attach to Kora. Generated on
# first run and never committed - see kora_os.api.auth.
AGENT_TOKEN_FILE = KORA_OS_DATA_DIRECTORY / "agent_token.txt"

# Model weights and download caches MUST live on D:. This machine's C:
# drive has roughly 6 GB free, while huggingface_hub and Ollama both
# default to %USERPROFILE% on C: - one Whisper or LLM download there
# fills the system drive. kora_os.voice sets HF_HOME from this before
# importing faster_whisper.
MODEL_CACHE_DIRECTORY = PROJECT_ROOT / "models"
HUGGINGFACE_CACHE_DIRECTORY = MODEL_CACHE_DIRECTORY / "hf"

# --- Local model memory ----------------------------------------------
# How long Ollama keeps the model resident after Kora finishes a reply.
#
# Ollama's own default is 5 minutes, which is wrong for this machine:
# qwen2.5:7b holds ~4.4 GB, and with 15.6 GB total already running at
# ~79% before Kora starts, five idle minutes of that pushes Windows into
# memory compression and swapping. The whole computer gets slower for
# five minutes after every question.
#
# Kora sends this per-request, so it overrides the global default without
# Ella having to change her Ollama configuration. The cost is a few
# seconds of reload on the next message after a gap - far cheaper than
# swapping.
OLLAMA_KEEP_ALIVE = os.getenv("KORA_OLLAMA_KEEP_ALIVE", "30s")

# --- Autonomy ---------------------------------------------------------
# How much Kora may do without stopping to ask.
#
#   guarded - reads are automatic, every action asks. The cautious start.
#   trusted - reversible actions are automatic too: writing (backed up),
#             deleting (to quarantine), relocating (logged and undoable),
#             device control. Arbitrary shell commands still ask.
#   full    - shell commands are automatic as well.
#
# "trusted" is the default because almost everything Kora does is already
# reversible by construction, which is what makes autonomy affordable.
# The hold-out is run_command: a shell string is unbounded and permanent,
# and a 7B local model will occasionally hallucinate its arguments. That
# combination is the one place where autonomy can do real damage.
#
# Credential stores and security settings stay refused at every level.
# That guard exists to protect Ella from the *model*, not from herself.
AUTONOMY = os.getenv("KORA_AUTONOMY", "trusted").strip().lower()

# --- Storage relocation ----------------------------------------------
# The drive Kora relocates bulk data onto. Configurable rather than
# hardcoded to "D:" so this survives the next machine without a rewrite.
STORAGE_DRIVE = os.getenv("KORA_STORAGE_DRIVE", "D:")
STORAGE_ROOT = Path(os.getenv("KORA_STORAGE_ROOT", f"{STORAGE_DRIVE}/KoraStorage"))

# Ella's D: drive is on a weak cable and disconnects intermittently.
# That single fact drives three rules in kora_os.capabilities.storage:
#
#   1. Data whose absence *breaks software* (package caches, Docker,
#      IDE caches) is never junctioned onto it. A dead junction is a
#      hard error for the program that follows it, which is strictly
#      worse than the disk being full.
#   2. Every relocation re-checks that the drive is still mounted
#      immediately before deleting anything from C:.
#   3. A drive that has disconnected recently is not a valid move
#      target at all - see RELOCATION_STABILITY_WINDOW_SECONDS.
#
# Set this False only once the cable is replaced.
STORAGE_DRIVE_IS_UNRELIABLE = (
    os.getenv("KORA_STORAGE_DRIVE_UNRELIABLE", "true").strip().lower() == "true"
)

# Refuse to start a relocation if the storage drive dropped within this
# many seconds. Moving 30 GB onto a drive that flapped a minute ago is
# how a "safe" copy-verify-remove still loses data.
RELOCATION_STABILITY_WINDOW_SECONDS = 900

# Headroom left free on the storage drive after any move.
RELOCATION_HEADROOM_BYTES = 5 * 1024**3

# --- Server ----------------------------------------------------------
# Loopback is deliberate, not a placeholder. Kora can read every drive
# attached to this machine; binding to 0.0.0.0 would publish that
# capability to anything that can reach the host. Devices connect *out*
# from Kora (kora_os.capabilities.devices), they do not dial in.
HOST = os.getenv("KORA_OS_HOST", "127.0.0.1")
PORT = int(os.getenv("KORA_OS_PORT", "8765"))

# --- Brain -----------------------------------------------------------
# The reasoning engine is Ollama, running on this machine. There is no API
# key and no paid tier anywhere in Kora: a machine with no network still
# answers from a model on this disk. Which model is chosen with
# KORA_OLLAMA_MODEL (see kora_os.brains.ollama_brain).

# Hard ceiling on tool-use round trips in a single turn, so a confused
# loop costs a bounded number of model calls instead of an unbounded one.
MAX_TOOL_ITERATIONS = 12

# How much of what Kora remembers may go in front of the model per
# message. Bounded in both count and characters: a 3B model handed a page
# of notes starts answering the notes instead of the question, so a few
# lines that match the message are worth more than a pile that might.
MEMORY_PROMPT_MAX_ITEMS = int(os.getenv("KORA_MEMORY_PROMPT_ITEMS", "5"))
MEMORY_PROMPT_MAX_CHARS = int(os.getenv("KORA_MEMORY_PROMPT_CHARS", "700"))

# --- Capability limits -----------------------------------------------
# Reading is unrestricted by tier, but not unbounded in size: a 4 GB log
# file would blow the context window and the websocket frame alike.
MAX_READ_BYTES = 400_000
MAX_SEARCH_RESULTS = 200
MAX_DIRECTORY_ENTRIES = 500

# Wall-clock ceiling on any command Kora runs, so a hung process cannot
# pin a core forever waiting on input that will never come.
COMMAND_TIMEOUT_SECONDS = 120

# --- Web fetching -----------------------------------------------------
# A page is the one input Kora reads that nobody on this machine wrote,
# so every limit here is about a remote server not getting to decide how
# much of Kora's time, memory, or context it consumes.
WEB_FETCH_TIMEOUT_SECONDS = 20.0

# Stop reading the body at this many bytes. Enforced while streaming, not
# after, so a server advertising a small Content-Length and then sending
# gigabytes still gets cut off.
MAX_WEB_FETCH_BYTES = 2 * 1024**2

# Redirects are followed manually, one hop at a time, so each new
# destination goes back through the same host checks the original URL
# passed. A public URL that redirects to 127.0.0.1 is exactly the trick
# this bound exists to survive.
MAX_WEB_REDIRECTS = 5

# Honest about who is calling. Kora does not pretend to be Chrome: a site
# that would refuse a bot should get to refuse this one.
WEB_USER_AGENT = "KoraOS/1.0 (local assistant; +https://localhost)"

# --- Voice -----------------------------------------------------------
# "base" is ~150 MB and accurate enough for dictation on this CPU;
# "small" (~500 MB) is noticeably better if the download is acceptable.
WHISPER_MODEL_SIZE = os.getenv("KORA_WHISPER_MODEL", "base")
WAKE_WORDS: tuple[str, ...] = ("kora", "hey kora", "okay kora")

# Recording only starts once a wake word is heard, so the microphone is
# sampled continuously but nothing is transcribed or stored until Ella
# actually addresses her.
VOICE_SAMPLE_RATE = 16_000
VOICE_CHUNK_SECONDS = 3.0
VOICE_SILENCE_THRESHOLD = 0.012


def ensure_runtime_directories() -> None:
    """Create the directories Kora OS writes to, if they do not exist."""

    for directory in (
        KORA_OS_DATA_DIRECTORY,
        MODEL_CACHE_DIRECTORY,
        HUGGINGFACE_CACHE_DIRECTORY,
    ):
        Path(directory).mkdir(parents=True, exist_ok=True)


# --- Routine checks ---------------------------------------------------
# How often the background checks run, in seconds.
ROUTINE_INTERVAL_SECONDS = int(os.getenv("KORA_ROUTINE_INTERVAL", "300"))

# Warn below this much free space on the system drive.
LOW_DISK_WARNING_GB = 15.0
LOW_DISK_CRITICAL_GB = 8.0

# Drive-presence history lives here so disconnect events survive a
# restart and Kora can tell Ella how often the cable actually drops.
DRIVE_HISTORY_FILE = KORA_OS_DATA_DIRECTORY / "drive_history.json"
