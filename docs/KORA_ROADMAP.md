# Project Kora

**Created By:** Ella

---

# Mission

Project Kora is a locally developed AI operating environment built from scratch.

Kora's purpose is to become Ella's intelligent partner capable of learning, planning, assisting, organizing, automating, researching, and improving while remaining under Ella's control.

---

# Core Principles

1. Ella is always the owner.
2. Kora explains major decisions.
3. Kora leaves an audit trail for every action.
4. Kora improves herself safely.
5. Kora earns autonomy through testing.
6. Every feature is modular.
7. Every failure becomes a lesson.

---

# Current Progress

## Brain

- [x] Tokenizer
- [x] Transformer
- [x] Dataset Loader
- [x] Trainer
- [x] Text Generation
- [x] Checkpoint Manager

## Core

- [x] Audit Log
- [x] Core Object
- [x] Mission Control
- [x] Scheduler
- [x] Approval Queue
- [x] Event Bus
- [x] Rollback / Backup Manager

## Memory

- [x] Long-Term Memory
- [ ] Working Memory
- [ ] Memory Ranking
- [x] Forgetting System

## Knowledge

- [x] Knowledge Database
- [x] Learning Engine
- [ ] Fact Verification (now reachable — `fetch_url` gives Kora a source
      to check against, which was the missing piece)

## Personality

- [x] Humor
- [ ] Confidence
- [ ] Curiosity
- [x] Emotional Style

## Self Improvement

- [x] Isolated Workspaces (self_development/workspace_manager.py)
- [x] Patch Manager (create/apply/reverse/validate, hash-verified)
- [x] Candidate Manager (frozen versions, promote/reject/quarantine)
- [x] Proposal Queue (persistent, priority-ordered, SQLite-backed)
- [x] Code Analysis (self_development/code_analysis.py — syntax + protected-path checks)
- [x] Automatic Patch Generator (self_development/automatic_patch_generator.py — deterministic missing-file materialization)
- [x] Sandbox Test Runner (self_development/sandbox_test_runner.py — workspace-scoped test execution)
- [x] Supervisor (self_development/supervisor.py — drives proposal -> workspace -> candidate -> promote/rollback end to end)
- [x] Automatic Merge System (self_development/automatic_merge_system.py — deterministic policy gates that hold high-risk changes for manual review)

## Autonomous Supervision, Evaluation & Promotion

- [x] Supervisor State Machine (supervisor/supervisor_state.py)
- [x] Supervisor Coordinator (supervisor/supervisor.py — health checks, emergency stop, maintenance mode)
- [x] Process Manager (supervisor/process_manager.py)
- [x] Health Check Runner (supervisor/health_check.py)
- [x] Crash Detector (supervisor/crash_detector.py)
- [x] Recovery Manager (supervisor/recovery_manager.py)
- [x] Protected Path Policy (supervisor/protected_paths.py)
- [x] Test Runner (evaluation/test_runner.py)
- [x] Regression Suite (evaluation/regression_suite.py)
- [x] Chat Benchmarks (evaluation/chat_benchmarks.py)
- [x] Benchmark Runner (evaluation/benchmark_runner.py)
- [x] Evaluation Report (evaluation/evaluation_report.py)
- [x] Evaluator (evaluation/evaluator.py — combines all signals into PROMOTE/REJECT/MANUAL_REVIEW/INCONCLUSIVE)
- [x] Slot Manager (promotion/slot_manager.py — blue/green atomic promotion)
- [x] Promotion Policy (promotion/promotion_policy.py)
- [x] Probation Monitor (promotion/probation_monitor.py)
- [x] Promotion Manager (promotion/promotion_manager.py — full stage/simulate/switch/verify/rollback workflow)

## Vision

- [ ] OCR
- [ ] Screen Reading
- [ ] Window Detection

## Voice

Built in `kora_os/voice/`. Both degrade to silence when their optional
package is absent, so Kora OS runs fully without this group installed.

- [x] Speech Recognition (voice/listener.py — faster-whisper)
- [x] Speech Synthesis (voice/speaker.py — pyttsx3)
- [x] Wake Word (settings.WAKE_WORDS; nothing is transcribed until heard)

## Computer Control

Built as gated capabilities in `kora_os/capabilities/`. Every one of
these declares a permission tier and is refused, confirmed, or allowed by
`kora_os/permissions/gate.py` before it runs — see "Safety" below.

- [ ] Mouse
- [ ] Keyboard
- [x] Files (capabilities/files.py — read, search, list, drives)
- [x] Processes (capabilities/system.py — live state, process list)
- [ ] Applications
- [x] Storage relocation (capabilities/storage.py — reversible, manifest-logged)
- [x] Devices (capabilities/devices.py — paired lights)
- [x] Web (capabilities/web.py — fetch a page as text, CONFIRM tier)

## The assistant layer — Kora OS

Not in the original plan, and now the largest subsystem. `kora_os/` is
the layer that turns the brain into an assistant: a desktop window, a
token-authenticated local API, routine health checks, a permission gate
in front of every capability, and a brain router that prefers whichever
reasoning engine actually works.

- [x] Permission gate with argument-based escalation (permissions/gate.py)
- [x] Capability registry — schema, handler, and tier in one object
- [x] Brain router (brains/router.py - deterministic first, then Ollama; no paid engine)
- [x] Tool-call discipline (brains/tool_discipline.py)
- [x] Two-drive resilience mirror (resilience/mirror.py)
- [x] Routine read-only checks (routines/checks.py)

## Language model pipeline

- [x] Throughput benchmark — what this machine can train, in hours
- [x] Bulk corpus fetch and normalization (training/fetch_corpus.py)
- [x] BPE tokenizer + memory-mapped pre-tokenization
- [x] Step-based, resumable, time-budgeted pretraining
- [x] Persona fine-tuning with replay (training/finetune.py)
- [x] Self-describing checkpoints (brain/model_spec.py)
- [ ] A model large enough for reliable tool use — **out of reach on this
      hardware.** See the ceiling table in README.md.

## Career

- [ ] Resume Manager
- [ ] Job Tracker
- [ ] Interview Manager

## Finance

- [ ] Balance Viewer
- [ ] Budget Tracking
- [ ] Upgrade Fund

## Side Gigs

- [ ] Client Manager
- [ ] Invoice Generator
- [ ] Deadline Tracker

## Projects

- [ ] Project Manager
- [ ] Progress Tracking
- [ ] Documentation

## Minecraft Training

- [ ] Navigation
- [ ] Building
- [ ] Resource Planning
- [ ] Decision Training

---

# Long-Term Goals

- Become a complete desktop AI.
- Manage projects independently.
- Monitor computer health.
- Help Ella earn money.
- Help Ella learn new skills.
- Build software with Ella.
- Maintain herself.
- Grow into a lifelong AI partner.

---

# Motto

> Learn.
>
> Build.
>
> Improve.
>
> Repeat.