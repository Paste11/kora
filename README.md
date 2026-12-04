# Project Kora

Project Kora is Ella's locally developed AI assistant and original language-model project.

## Chat with Kora

The fastest way to talk to Kora right now:

    .\run_kora.bat

This sets `PYTHONPATH` for you and starts the interactive chat CLI
(`app/main.py`). From a manually activated shell you can run the same
thing directly:

    $env:PYTHONPATH = "D:\Project-Kora"
    python -m app.main

Type `/help` inside the chat for the full command list (`/remember`,
`/recall`, `/correct`, `/teach`, `/debug`, `/status`, `/quit`).

### Checkpoints describe themselves

Kora reads a checkpoint's architecture out of its own tensor shapes and
builds a model to match, so `KORA_MODEL_PROFILE` drifting away from the
trained checkpoint is no longer a failure — the checkpoint wins, and the
mismatch is reported at startup instead of causing one.

That matters because the old behaviour was the worst kind of bug: the
model was constructed from `config/settings.py`, the checkpoint didn't
fit, the exception was swallowed into the audit log, and Kora answered
out of **randomly initialised weights**. Confident nonsense, with nothing
on screen to distinguish it from a working assistant.

One thing still cannot be verified from weights alone: `num_heads`.
Attention packs its projections as `3*d x d` regardless of how many heads
split `d`, so a 4-head checkpoint loads *cleanly* into an 8-head model and
then computes something else. There is no exception to catch. If a
checkpoint doesn't record its head count, Kora says so at startup rather
than guessing quietly. See `brain/model_spec.py`.

Anything Kora had to work around — an untrained model, a tokenizer that
doesn't match the checkpoint's vocabulary, an architecture that disagrees
with settings — is printed under `/status`, not buried in a log.

### How Kora decides what to say (chat routing order)

Kora's chat pipeline (`brain/chat_router.py`) is deliberately
**deterministic-first**. The tiny local language model is one tool
among several, and it is only ever asked to generate text when nothing
stronger is available. Every message goes through this order:

1. **Command handling** - `/`-prefixed input never reaches the chat
   router; the CLI (`app/main.py`) handles commands directly.
2. **Correction resolution** - exact match, then case/punctuation/
   whitespace-normalized match, then a conservative fuzzy match
   against everything taught with `/correct` or `/teach`
   (`learning/correction_resolver.py`). A matching correction always
   wins - the model is never even called.
3. **Intent classification** - a lightweight, deterministic pattern
   matcher (`brain/intent_classifier.py`) recognizes greetings, good
   mornings, identity questions, memory queries, status questions,
   thanks, farewells, and correction requests.
4. **Deterministic response handlers** (`brain/responders/`) - answer
   high-confidence intents directly:
   - Greetings/good mornings/thanks/farewells get short, upbeat,
     hand-written responses.
   - Identity questions check the knowledge graph first (so Ella can
     teach Kora new facts about herself over time), falling back to a
     stable hard-coded description.
   - Memory queries ("what do you remember about me") search memory
     for anything about Ella, deduplicate identical entries, and
     format a concise bullet list - or honestly say there's nothing
     yet.
5. **LLM fallback** - only if nothing above applies does
   `brain/chat_engine.py` prompt the local model. Generation uses a
   repetition penalty, no-repeat-n-gram blocking, top-k/temperature
   sampling, and stop sequences (`\nElla:`, `\nUser:`, `\nKora:`,
   `\nLesson:`, and the tokenizer's `[EOS]` token if present). Output
   that is too short, too repetitive, or mostly unreadable is rejected
   in favor of an honest fallback message rather than shown to Ella.
6. **Output cleanup** (`brain/response_sanitizer.py`) - collapses
   whitespace, removes immediate word repetition and duplicate
   adjacent sentences, and drops obviously truncated trailing
   fragments, without trying to disguise a genuinely broken
   generation (that case goes through step 5's fallback instead).

### Teaching Kora

Two commands save a correction Kora will use immediately, before the
model is ever consulted again:

    /correct situation | wrong answer | correct answer | lesson
    /teach trigger | response

`/teach` is shorthand for `/correct`: it records the trigger and the
response and nothing else. The wrong answer and the lesson stay empty,
because `/teach` does not know them, and a placeholder there would be
invented text in the very file the training corpus is built from. Use
`/correct` when you also want to record what Kora said wrong and why; it
still requires all four fields. If you give either command the wrong
number of `|`-separated fields, Kora shows the exact format, a worked
example, and how many fields it actually received.

Both commands work from the Kora OS window as well as the terminal, as
do `/remember`, `/recall` and `/help` (`kora_os/commands.py`). Commands
are answered before the brain is consulted and never enter the
conversation history, so a correction applies from the next message on.
`/recall` matches each word of the query on its own, so `drive cable`
finds a memory mentioning either word, with memories that contain more
of the words ranked first.

Saved memories are not write-only: the few that match a message are
put in front of the model as notes (`kora_os/brains/memory_context.py`),
bounded in both count and characters (`MEMORY_PROMPT_MAX_ITEMS` and
`MEMORY_PROMPT_MAX_CHARS`), and common words like "the" are ignored so
a question does not drag in every note. Saving a fact twice keeps one
copy - near-duplicates are merged on save.

### Debug mode

    /debug on
    /debug off

When on, every chat reply is followed by a one-line summary of how it
was produced: the classified intent, the source (`correction`,
`intent_handler`, `memory`, `knowledge`, `model_fallback`, or
`safe_fallback`), the confidence/correction match score, and whether
the local model was actually invoked. Off by default so normal chat
stays clean.

## Commands

Activate:   .\.venv\Scripts\Activate.ps1
Chat:       python -m app.main
Train:      python -m training.trainer          # small model, persona corpus only
Generate:   python -m brain.generate
Tests:      python -m pytest
Examples:   python -m examples.example_memory
            python -m examples.example_knowledge_graph
            python -m examples.example_mission_control
            (see examples/README.md for the full list)

## Training a model that can actually write

`training.trainer` trains from scratch on the persona corpus alone. That
corpus is ~7,000 tokens, and a 677k-parameter model wants roughly 13.5
million, so what it produces is memorization, not language. The
`checkpoints/kora_0001.pt` shipped here reached a training loss of 0.031
that way — it reproduces its corpus and nothing else.

The staged pipeline below is what produces a model that writes English.
Every step is optional; the assistant runs without any of it, because the
model is only the last stage of the chat router.

    python -m training.benchmark_throughput   # what this machine can train, in hours
    python -m training.fetch_corpus           # ~576 MB of public-domain text
    python -m training.tokenize_corpus        # 8k BPE vocab -> uint16 memory map
    python -m training.pretrain --hours 6.5   # language competence
    python -m training.finetune               # Kora's voice, on top

`fetch_corpus` downloads Simple English Wikipedia, TinyStories, and
Project Gutenberg. Nothing is fetched automatically — Kora never
downloads training data on her own.

`finetune` mixes the persona corpus with replayed bulk text so learning a
voice does not erase the language underneath it (`--persona-ratio`,
default 0.25). It rebuilds the corpus first, so **every correction taught
with `/correct` becomes training signal on the next run** — that is what
closes the loop between teaching Kora something and her actually learning
it, rather than just looking it up.

Checkpoints are written as `kora_NNNN.pt` and the newest is loaded at
startup, so a finished fine-tune is picked up with no configuration.

### Measured on this machine

An i3-1215U with no CUDA, from `training.benchmark_throughput`:

| Model | Params | Compute-optimal training time |
| ----- | ------ | ----------------------------- |
| current checkpoint | 677k | 39 min |
| small | 5.3M | ~13-24 hr |
| medium | 13.8M | ~6 days |
| large | 29.4M | ~29 days |

A model that could hold a conversation *and* call tools reliably starts
around 1B parameters — roughly four orders of magnitude beyond this
hardware. That ceiling is real and no training trick moves it. What the
pipeline above buys is a small model that writes coherent simple English,
which is a genuinely better last-resort fallback than one that memorized
its own corpus.

## Self-Development Infrastructure

The `self_development/` package (proposals, workspaces, candidates, code
analysis, sandbox testing, and patches) plus `rollback/` (backup/verify/
restore), `evaluation/` (automated verdicts), `promotion/` (safe blue/green
rollout), and `supervisor/` (process health/crash/recovery) together form
the full self-improvement loop described in `docs/PROJECT_KORA_AGENT.md`.
See `self_development/__init__.py` for the package-level workflow summary
and `docs/KORA_ROADMAP.md` for what is built vs. still planned.

### The self-development cycle

```
Proposal (approved)
  -> Automatic Patch Generator (materialize missing affected files, if needed)
  -> Workspace (isolated copy of affected files)
  -> Code Analysis (syntax validity, protected-path awareness)
  -> Sandbox Test Runner (workspace's own test suite)
  -> Candidate (frozen, versioned build)
  -> Evaluator (tests + regressions + chat benchmarks + benchmark deltas
                + protected-path policy -> PROMOTE / REJECT /
                MANUAL_REVIEW / INCONCLUSIVE)
  -> Promotion Manager (stage -> simulate -> switch -> verify -> rollback
                         if verification fails)
  -> Probation Monitor (post-promotion crash/restart tracking)
  -> Automatic Merge System (auto-archive low-risk; hold high-risk for manual review)
  -> Proposal archived (auto-merge), manual_review (held), or rejected (denied/failed)
```

`self_development.supervisor.SelfDevelopmentSupervisor.process_next_proposal()`
drives one full cycle end to end and is the single entry point for this
loop. It never touches production directly: workspaces are isolated
copies, candidates are frozen builds under `sandbox/candidates/`, and the
only production-affecting step is `promotion.slot_manager`'s atomic
blue/green pointer flip, which is always reversible.

### Safety mechanisms

- **Two-slot (blue/green) promotion** (`promotion/slot_manager.py`): the
  previously active slot is never deleted until the next promotion
  overwrites it, so rollback is always just flipping an atomic pointer
  file back.
- **Protected paths** (`supervisor/protected_paths.py`): changes touching
  core safety infrastructure (`supervisor/`, `rollback/`, `promotion/`,
  etc.) always force `MANUAL_REVIEW`, never automatic promotion.
- **Probation** (`promotion/probation_monitor.py`): a promoted candidate is
  watched for crashes/restarts for a configured window before being
  considered fully trusted.
- **Recovery Manager** (`supervisor/recovery_manager.py`): restores the
  last known-good backup and, if that fails, enters maintenance mode
  rather than leaving Kora in a broken state.
- **Full audit trail**: every stage of every cycle is written to
  `core/audit_log.py`, so Ella can always see exactly what Kora tried,
  what she decided, and why.

None of this is hidden from Ella — the supervisor's entire purpose is to
watch over Kora's self-modifications transparently, not to operate
independently of her.

## Kora OS — the assistant layer

    .\run_kora_os.bat

`run_kora.bat` starts the chat CLI. `run_kora_os.bat` starts the whole
assistant: a desktop window, routine checks, access to the machine's
files and drives, Govee light control, and a token-authenticated API an
external agent can attach to. It listens on `127.0.0.1:8765` only.

Kora OS needs no API key and no account. Its reasoning engine is a local
model served by Ollama: install Ollama, then `ollama pull qwen2.5:3b`
(the right size for this machine's RAM), and start her. Kora never asks
for a key in the chat window and never sends anything to a paid service.
Without Ollama the GUI, routine checks, and every capability still work,
and corrections and greetings still answer; only the reasoning stage is
offline, and /api/status says exactly what to run.

### Running her — use `kora.bat`

    .\kora.bat

This launcher picks whichever drive is actually present, trying C: first
because C: does not disconnect. `run_kora_os.bat` still works but is
pinned to D:.

Kora is installed on **both drives**. That is not redundancy for its own
sake: her interpreter and modules live inside the install, so when D:
dropped mid-request during development the next import failed and killed
the process outright. Two independent copies are the only thing that
survives a drive vanishing — a junction from C: to D: would dangle and
die with it.

Re-mirror after changing code:

    python -m kora_os.resilience

Code and tests are copied to both. Small runtime state (memory,
knowledge, corrections, audit log, `kora_os/data`) syncs newest-wins in
both directions, so whichever copy was used last carries its memory over.
Bulk data — checkpoints, datasets, models — stays on D: and is not
copied; Kora already degrades gracefully without a checkpoint, but not
without her own interpreter.

Ollama's models are the exception that proves the rule: they live on
**C:**, because a model on a drive that disconnects breaks inference
mid-sentence.

### Autonomy levels

`KORA_AUTONOMY` controls how much Kora does without asking:

| Level     | Behaviour                                                    |
| --------- | ------------------------------------------------------------ |
| `guarded` | Reads automatic, every action asks                            |
| `trusted` | **(default)** Reversible actions automatic too                |
| `full`    | Arbitrary shell commands automatic as well                    |

`trusted` is the default because nearly everything Kora does is already
reversible by construction — writes leave a `.kora-backup`, deletes go to
quarantine, relocations are recorded in a manifest that `undo_relocation`
replays. The reversibility is the safety net, not the prompt.

The hold-out at `trusted` is `run_command`: a shell string is unbounded
and permanent, and a 7B local model will occasionally hallucinate its
arguments. That specific combination is where autonomy can do real
damage, so it keeps asking until `full`.

**No autonomy level unlocks credential stores or security settings.**
That guard protects Ella from the *model's* mistakes, not from her own
choices, so granting the model more freedom must not widen it. Autonomy
only ever relaxes a tier, and argument-based escalation runs afterwards —
a write aimed at `~/.ssh/id_rsa` is refused at every level.

### Permission tiers

Every capability declares a tier and is gated before it runs. This is
enforced in `kora_os/permissions/gate.py`, not left to the model's
judgement:

| Tier      | What it covers                                            |
| --------- | --------------------------------------------------------- |
| `AUTO`    | Reads, searches, listings, system state, paired lights     |
| `CONFIRM` | Writes, deletes, running commands, relocating data, the web |
| `NEVER`   | Credential stores, security settings, non-web URLs          |

Arguments can *raise* a tier but never lower it. `read_file` is `AUTO`,
but pointed at `~/.ssh/id_rsa` it escalates to `NEVER`; pointed at a
`.env` it escalates to `CONFIRM`. A CONFIRM call with no GUI window open
is denied rather than allowed — the gate fails closed.

Every decision, allowed or refused, is written to `core/audit_log.py`.

### Reading the web

`fetch_url` fetches a page and returns its text with the HTML stripped.
It sits at `CONFIRM` and stays there at *every* autonomy level, `full`
included: a request cannot be un-sent, so the reversibility argument that
makes writes automatic under `trusted` does not apply to it.

URLs escalate the same way paths do, from the other direction. A URL is
a path wearing a scheme — `file:///C:/Users/.../.ssh/id_rsa` would walk
straight past every credential pattern, because none of them inspect an
argument named `url`. So anything that is not `http`/`https` is refused
outright, as is Kora's own API on `127.0.0.1:8765`; a capability that can
drive the permission server has escaped the gate authorizing it. Private
and loopback addresses are labelled rather than refused — fetching your
own dev server on `localhost:3000` is normal, Ella just gets told that is
where the request is going.

Redirects are followed one hop at a time, and each new destination is
re-checked against the same rules. The approval Ella gave was for the URL
she saw, so a public page answering `302 -> 127.0.0.1:8765` is refused
rather than followed. The body cap is enforced while streaming, because
a `Content-Length` a remote server reports about itself is not evidence.

Kora sends an honest `KoraOS/1.0` User-Agent and does not impersonate a
browser: a site that would refuse a bot gets to refuse this one.

### Attaching an agent

A token is generated on first run and printed at startup
(`kora_os/data/agent_token.txt`):

    curl -H "Authorization: Bearer <token>" http://127.0.0.1:8765/api/status

The token authenticates *who is asking*, not *what is allowed* — an
attached agent's CONFIRM-tier calls raise the same approval card in
Ella's window that her own do.

### Storage: C: is nearly full, D: is not

`scan_reclaimable_space` reports what could move off C:, and
`relocate_to_storage_drive` moves it, leaving a Windows junction so the
original path keeps working. Nothing is ever deleted — moves are recorded
in `kora_os/data/relocations.json` and reversed by `undo_relocation`.

Two facts about this machine shape that code:

- **The storage drive's cable is unreliable.** Data whose absence breaks
  software (package caches, Docker, IDE caches) is never junctioned onto
  it — a program following a junction to a disconnected drive fails
  outright, which is worse than a full disk. Those folders are handled by
  `archive_stale_files` instead, which moves out only what has not been
  touched in 30+ days and needs no junction. Media and downloads are
  junctioned freely. Set `KORA_STORAGE_DRIVE_UNRELIABLE=false` once the
  cable is replaced.
- **Sparse files lie about their size.** RPCS3 leaves a 32 GB sparse
  scratch file in `Temp` whose real allocation is zero bytes. Sizes are
  measured with `GetCompressedFileSizeW`, not `st_size`, so Kora never
  reports reclaimable space that does not exist.

`KORA_STORAGE_DRIVE` and `KORA_STORAGE_ROOT` are environment variables,
so none of this is pinned to `D:` when the hardware changes.

### Routine checks

Read-only checks run every 5 minutes and report to the GUI: system drive
space, storage-drive connection (with a disconnect count, so "it drops a
lot" becomes a number), memory pressure, and mounted drives. A check that
finds something *suggests* an action — it never takes one.
