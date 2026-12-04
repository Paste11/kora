from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_DIRECTORY = PROJECT_ROOT / "tokenizer"
TOKENIZER_FILE = TOKENIZER_DIRECTORY / "kora_tokenizer.json"

DATASET_DIRECTORY = PROJECT_ROOT / "datasets"
RAW_DATASET_DIRECTORY = DATASET_DIRECTORY / "raw"
CONVERSATION_DATASET_DIRECTORY = DATASET_DIRECTORY / "conversations"
CORRECTION_DATASET_DIRECTORY = DATASET_DIRECTORY / "corrections"
COMPILED_DATASET_FILE = DATASET_DIRECTORY / "cleaned" / "kora_corpus.txt"
COMPILED_VALIDATION_DATASET_FILE = DATASET_DIRECTORY / "cleaned" / "kora_corpus_val.txt"

# Fraction of corpus *chunks* (whole files/records, not tokens) reserved
# for held-out validation. The split happens in training.build_corpus
# before chunks are repeated for extra training windows, so validation
# text never appears verbatim in the training stream. Selection is
# content-hash based (see training.build_corpus._split_chunks) so the
# same corpus content always produces the same split. A corpus with
# fewer than two chunks always trains on everything and validates on
# nothing - training still works, it just has no generalization signal
# until more source material exists.
VALIDATION_SPLIT = 0.15

CHECKPOINT_DIRECTORY = PROJECT_ROOT / "checkpoints"
LOG_DIRECTORY = PROJECT_ROOT / "logs"
BACKUP_DIRECTORY = PROJECT_ROOT / "backups"

# Self-development infrastructure: isolated workspaces, frozen candidate
# builds, and source patches all live under sandbox/ so production files
# are never touched directly. Rejected/deleted candidates are preserved
# (never destroyed) by moving them into quarantine/. Structured metadata
# for all of this lives in SQLite databases under self_development/data.
SANDBOX_DIRECTORY = PROJECT_ROOT / "sandbox"
QUARANTINE_DIRECTORY = PROJECT_ROOT / "quarantine"
WORKSPACE_DIRECTORY = SANDBOX_DIRECTORY / "workspaces"
CANDIDATE_DIRECTORY = SANDBOX_DIRECTORY / "candidates"
PATCH_DIRECTORY = SANDBOX_DIRECTORY / "patches"

SELF_DEVELOPMENT_DATA_DIRECTORY = PROJECT_ROOT / "self_development" / "data"
PROPOSAL_DATABASE_FILE = SELF_DEVELOPMENT_DATA_DIRECTORY / "proposals.db"
WORKSPACE_DATABASE_FILE = SELF_DEVELOPMENT_DATA_DIRECTORY / "workspaces.db"
CANDIDATE_DATABASE_FILE = SELF_DEVELOPMENT_DATA_DIRECTORY / "candidates.db"
PATCH_DATABASE_FILE = SELF_DEVELOPMENT_DATA_DIRECTORY / "patches.db"

# Autonomous candidate supervision and safe promotion. The supervisor
# never runs candidates against production paths: it launches them
# against isolated workspace/slot copies and only ever touches
# production through the guarded slot-switch performed by
# promotion.slot_manager after a candidate has fully passed evaluation
# and probation.
SUPERVISOR_DATA_DIRECTORY = PROJECT_ROOT / "supervisor" / "data"
SUPERVISOR_STATE_DATABASE_FILE = SUPERVISOR_DATA_DIRECTORY / "supervisor_state.db"

EVALUATION_DATA_DIRECTORY = PROJECT_ROOT / "evaluation" / "data"
EVALUATION_REPORT_DATABASE_FILE = EVALUATION_DATA_DIRECTORY / "evaluation_reports.db"
EVALUATION_REPORT_DIRECTORY = EVALUATION_DATA_DIRECTORY / "reports"

SLOT_DIRECTORY = SANDBOX_DIRECTORY / "slots"
SLOT_DATABASE_FILE = PROJECT_ROOT / "promotion" / "data" / "slots.db"

# Paths that a candidate may only change with MANUAL_REVIEW, never
# AUTOMATIC promotion. Expressed as project-root-relative prefixes.
PROTECTED_PATH_PREFIXES: tuple[str, ...] = (
    "supervisor",
    "rollback",
    "security",
    "policies",
    "promotion",
)

MEMORY_DATABASE_FILE = PROJECT_ROOT / "memory" / "kora_memory.db"
KNOWLEDGE_DATABASE_FILE = PROJECT_ROOT / "knowledge" / "kora_knowledge.db"

# Fallback vocabulary size, used only when no checkpoint records its own.
# A checkpoint always wins: brain/model_spec.py reads the real vocabulary
# out of the weights, so this value only describes a from-scratch build.
# kora_0002.pt was trained against tokenizer/kora_bpe_8192.json.
#
# tokenizer/train_tokenizer.py rewrites this line after training a new
# tokenizer, which is why it has to keep the exact `VOCAB_SIZE = <int>`
# shape that the regex there looks for.
VOCAB_SIZE = 8192

@dataclass(frozen=True)
class ModelProfile:
    context_length: int
    embedding_dim: int
    num_heads: int
    num_layers: int
    dropout: float
    max_new_tokens: int
    temperature: float
    top_k: int


# Architecture profiles.
#
# "balanced" deliberately mirrors the checkpoint that is actually trained
# - checkpoints/kora_0002.json, which is the "small" row of
# training.benchmark_throughput.SIZES. Keeping the two in step is what
# stops MODEL_PROFILE drifting away from the weights on disk, and stops
# every start printing a mismatch warning that is really the config
# talking about a model nobody has.
#
# The checkpoint still wins at load time (brain/model_spec.py): these
# values describe the untrained fallback and the generation defaults, not
# the trained model.
#
# "code-focused" mirrors the benchmark's "medium" row. Nothing has been
# trained at that size - roughly a week on this CPU - so it describes a
# target rather than a checkpoint.
MODEL_PROFILES: dict[str, ModelProfile] = {
    "balanced": ModelProfile(
        context_length=256,
        embedding_dim=256,
        num_heads=4,
        num_layers=4,
        dropout=0.1,
        max_new_tokens=60,
        temperature=0.75,
        top_k=25,
    ),
    "code-focused": ModelProfile(
        context_length=256,
        embedding_dim=384,
        num_heads=6,
        num_layers=6,
        dropout=0.08,
        max_new_tokens=120,
        temperature=0.55,
        top_k=40,
    ),
}

MODEL_PROFILE = os.getenv(
    "KORA_MODEL_PROFILE",
    "balanced",
).strip().lower()

if MODEL_PROFILE not in MODEL_PROFILES:
    valid_profiles = ", ".join(sorted(MODEL_PROFILES.keys()))
    raise ValueError(
        f"Unknown KORA_MODEL_PROFILE '{MODEL_PROFILE}'. "
        f"Valid options: {valid_profiles}."
    )

ACTIVE_MODEL_PROFILE = MODEL_PROFILES[MODEL_PROFILE]

CONTEXT_LENGTH = ACTIVE_MODEL_PROFILE.context_length
EMBEDDING_DIM = ACTIVE_MODEL_PROFILE.embedding_dim
NUM_HEADS = ACTIVE_MODEL_PROFILE.num_heads
NUM_LAYERS = ACTIVE_MODEL_PROFILE.num_layers
DROPOUT = ACTIVE_MODEL_PROFILE.dropout

BATCH_SIZE = 16
EPOCHS = 60
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.01

MAX_NEW_TOKENS = ACTIVE_MODEL_PROFILE.max_new_tokens
TEMPERATURE = ACTIVE_MODEL_PROFILE.temperature
TOP_K = ACTIVE_MODEL_PROFILE.top_k

USER_NAME = "Ella"
ASSISTANT_NAME = "Kora"

# Generation safeguards for the LLM fallback stage of the chat pipeline.
# These are deliberately tunable independent of the model profile so
# generation quality can be improved without retraining.
REPETITION_PENALTY = 1.3
NO_REPEAT_NGRAM_SIZE = 3
MAX_IDENTICAL_TOKEN_RUN = 3
GENERATION_STOP_SEQUENCES: tuple[str, ...] = (
    "\nElla:",
    "\nUser:",
    "\nKora:",
    "\nLesson:",
)
MIN_READABLE_CHARACTER_RATIO = 0.6
MAX_UNIQUE_WORD_REPETITION_RATIO_FLOOR = 0.35
SAFE_FALLBACK_MESSAGE = (
    "I'm not confident in that answer yet, Ella. "
    "Teach me how you want me to respond."
)