---
name: system-harmonization
description: >-
  Universal systems engineering and refactoring discipline for designing,
  extending, refactoring, or debugging any software system, workflow, runtime,
  API, app, or agent harness so every component fits cleanly with zero overlap,
  zero silent regressions, and measured compounding gains.
---

# System & Workflow Harmonization

Apply this protocol before adding capabilities, refactoring a codebase, fixing systemic bugs, or tuning performance in **any** software project (apps, APIs, CLIs, libraries, inference stacks, infra, or agent harnesses). Every change must leave the system simpler, more truthful, and measurably stronger.

## Pre-Flight Gate (Write 4 Lines Before Coding)
Before editing non-trivial code, state explicitly:
1. **Owner / Reuse:** Which existing module, interface, or primitive owns this (and what duplicate/dead path gets removed)?
2. **Inactive Cost:** Proof that cold paths add `0` bytes / `0` ms / `0` complexity when inactive.
3. **Boundary Contract:** Which state, lifecycle, OS, container, or API boundaries could silently disagree?
4. **Keep / Kill Proof:** What exact test or paired A/B metric proves a net win (and triggers rollback if not)?

## 1. Map Existing Primitives Before Adding Anything
- Audit existing hot paths, abstractions, data stores, and entrypoints before writing new code.
- **Upgrade an existing surface before inventing a parallel one:** extend an existing interface across modes rather than duplicating tools, endpoints, flags, or middleware.
- Reuse existing validation, transactional, or recovery primitives instead of creating competing layers that disagree on state.

## 2. Refactor Around Decisions and Boundaries, Not Line Counts
When refactoring an existing codebase:
- **Lock behavior first:** Confirm or add characterization tests for existing contracts before moving code.
- **Extract pure decisions, not speculative frameworks:** Pull out pure decision logic (precedence, state transitions, validation) so it is deterministically testable without rewriting stable execution loops or inventing plugin layers.
- **Cut over atomically:** Update all callers/imports/docs and **delete the superseded path in the same change** -- never leave half-migrated compatibility shims or dead duplicates behind.
- **Preserve invariants:** Keep external signatures, error formats, and rollback guarantees intact unless the contract itself is the bug.

## 3. Zero-Tax When Inactive
- Keep core hot paths minimal (lean APIs, lean schemas, lean startup, lean memory footprint).
- Make optional or heavy capabilities **strictly conditional or lazy-loaded** so routine workloads pay zero latency, memory, or token tax.

## 4. One Truthful Source of State Across Every Boundary
- **Mutations <-> Rollback / Undo:** Verify pre-state and post-state digests so rollbacks revert only owned changes, surface conflicts instead of clobbering user/external edits, and keep failed operations retryable.
- **Lifecycles <-> Shutdown:** Separate ephemeral child work (always torn down on exit) from persistent services/daemons (detached cleanly, never killed by routine teardown, never stalling completion waits).
- **Telemetry <-> Reality:** Give distinct events distinct record types (UI/browser checks, shell exits, unit tests, write receipts, network errors). Never let one signal impersonate another or report success when partial errors occurred.
- **Decisions <-> Side Effects:** Keep retry/recovery decisions separate from side-effect execution so retries never replay already-committed writes.

## 5. Generalize Failure Classes -- Never Patch Symptoms
1. **Capture primary evidence first** (logs, tracebacks, diffs, exit codes, raw payloads) -- never guess.
2. **Name the abstract failure class**, not the single symptom (e.g. *shortcut transport verification*, *unverified mutation in a testless environment*, *stale cache reuse across version pins*, *host-vs-container path mismatch*).
3. **Prove zero false positives** on unrelated workflows. Never hardcode task/benchmark-specific strings.
4. **Keep probes hygienic:** Put temporary test keys/files in temp dirs and clean them up so user state stays pristine.

## 6. Validate the Real Shipped Artifact & Gate on Evidence
- Test the exact artifact users run (built package/wheel/binary/container) from an **unrelated working directory** with a **clean home/config**, checking cross-OS paths, mounts, and permissions.
- Gate non-trivial levers on **paired A/B measurements with frozen grading**: correctness/pass rate first, then resource cost per passing case, with full provenance (git SHA, versions, settings).
- **Kill ruthlessly:** If a change adds complexity or latency without a verified net win, revert or defer it immediately.

## Exit Audit (Required Before Claiming Done)
- [ ] Zero overlapping/dead paths or stale build artifacts left behind.
- [ ] Zero-false-positive unit tests + real E2E check on the shipped artifact passed.
- [ ] All error, partial, and conflict states reported truthfully.
- [ ] Net improvement verified (or unsuccessful lever cleanly reverted).
