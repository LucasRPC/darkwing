---
name: harness-harmonization
description: >-
  Use when designing, extending, refactoring, or debugging an AI agent harness,
  tool runtime, verifier, or local inference environment so new capabilities
  fit cleanly with zero tool/prompt overlap, zero regressions, and verified gains.
---

# Harness & Environment Harmonization

Use this protocol before adding features, tools, prompts, or runtime levers to an agent harness or its execution environment. The goal is **compounding leverage without bloat, overlap, or fragile special-cases**.

## 1. Map Existing Primitives Before Adding Anything
- Inspect existing hot paths first (tool registry, terminal runner, verifier/evidence tracker, undo/savepoints, context compaction, recovery loop).
- **Prefer upgrading an existing surface over adding a new one:**
  - Transform an existing tool cleanly across modes (e.g. `view_image` becoming a deterministic OCR/Braille/keyframe transducer when `supports_vision=false`) instead of adding 3 separate tools.
  - Extend an existing gate/evidence tracker instead of stacking competing system prompts or second loops.
- Reject any change that duplicates an existing responsibility or leaves two subsystems disagreeing on state.

## 2. Zero-Tax When Inactive
- Keep the always-exposed hot tool set lean (`<= 6` core tools); keep specialized or heavy capabilities deferred behind on-demand discovery.
- Make hints, guards, and telemetry **strictly conditional** — if a trigger (e.g. media files, external host boundary, unresolved diagnostics) is absent, emit **0 bytes** and add **0 ms**.
- Never let a cold-path feature increase per-turn prompt tokens or latency on routine tasks.

## 3. Harmonize Contracts Across Subsystem Boundaries
Every subsystem boundary must preserve one truthful source of state:
- **Writes ↔ Undo:** Snapshot pre-write *and* post-write digests so rollback reverts only agent edits, reports conflicts instead of clobbering later user work, and keeps conflicted entries retryable.
- **Processes ↔ Exit:** Separate transient build/test jobs (cleaned up on exit) from persistent daemons/services (`persist_on_exit=True`, `notify=False`, new session on POSIX) so cleanup never kills a live server and daemons never stall turn-end wakeups.
- **Evidence ↔ Verification:** Keep distinct record types for shell exits, test suites, browser inspections, and write receipts. Never let one evidence type impersonate another.
- **Decisions ↔ Execution:** Extract pure recovery decision functions (cancellation precedence, retry ceilings, transport vs logic errors) so retries never replay already-committed side effects.

## 4. Generalize Failure Classes — Never Patch Single Tasks
When a real failure or benchmark miss occurs:
1. Capture the **exact failure artifact** (trajectory, stderr, exit code, grader output) before proposing a fix.
2. Abstract the root failure into a **general engineering class** (e.g. *transport/principal shortcutting*, *testless-workspace premature stop*, *blind media endpoint*, *mid-stream socket drop*).
3. Enforce a **zero-false-positive check** on unrelated prompts/repos. Never hardcode task names, filenames, or benchmark strings.
4. Keep self-verification probes **hygienic**: put temporary keys/files in `/tmp` and clean them up so user home directories (e.g. `~/.ssh`) stay pristine.

## 5. Validate the Product Users Actually Install
- Never rely solely on editable checkouts. Build the real distribution (e.g. `.whl`), extract/install it into an isolated path, `cd` to an unrelated directory with an empty home, and prove bundled resources/skills/entrypoints resolve.
- Verify cross-OS & container path boundaries explicitly (e.g. Windows host paths vs mounted Linux container paths like `/logs/agent`, host loopback vs `host.docker.internal`).

## 6. Benchmark-Gated Keep or Kill
- Evaluate every non-trivial lever with **paired A/B runs on a frozen grader**, reporting:
  1. Pass rate first,
  2. Tool calls, API calls, tokens, and wall time **per passing task**,
  3. Exact provenance (git SHA, model, quant/engine, settings, grader revision).
- **Kill ruthlessly:** If a lever degrades speed, increases token cost, or adds complexity without a verified net win, revert or defer it immediately.
