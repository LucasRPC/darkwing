---
name: system-harmonization
description: >-
  Universal systems engineering discipline for designing, extending, refactoring,
  or debugging any software system, workflow, runtime, API, app, or agent harness
  so every component fits cleanly with zero overlap, zero silent regressions, and
  measured compounding gains.
---

# System & Workflow Harmonization

Apply this protocol whenever adding capabilities, fixing systemic bugs, refactoring architecture, or tuning performance in **any** software project (apps, APIs, CLIs, libraries, inference stacks, infra, or agent harnesses). Every addition must make the whole system cleaner, more truthful, and stronger -- never bloated or fragmented.

## 1. Map Existing Primitives Before Adding Anything
- Audit the existing hot paths, abstractions, data stores, and entrypoints before writing new code.
- **Upgrade an existing surface before inventing a parallel one:**
  - Extend an existing interface cleanly across modes (rather than duplicating tools, endpoints, config flags, or middleware).
  - Reuse existing validation, transactional, or recovery primitives instead of creating competing layers that disagree on state.
- If a proposed change overlaps an existing subsystem, consolidate into one clear owner or do not add it.

## 2. Zero-Tax When Inactive
- Keep core hot paths minimal (lean APIs, lean schemas, lean startup, lean memory footprint).
- Make specialized, optional, or heavy capabilities **strictly conditional or lazy-loaded** -- when their trigger is absent, they must add **0 bytes, 0 ms, and 0 dependencies** to normal execution.
- Never force common workloads to pay the latency, token, or complexity cost of an edge-case feature.

## 3. One Truthful Source of State Across Every Boundary
Subsystems must agree on ground truth instead of silently overriding or impersonating each other:
- **Mutations <-> Rollback / Undo:** Verify pre-state and post-state digests so rollbacks revert only owned changes, surface conflicts instead of clobbering external/user edits, and keep failed operations retryable.
- **Lifecycles <-> Shutdown:** Separate ephemeral child work (always torn down on exit) from persistent services/daemons (detached cleanly, never killed by routine teardown, never stalling completion waits).
- **Telemetry <-> Reality:** Give distinct events distinct record types (UI/browser checks, shell exits, unit tests, write receipts, network errors). Never let one signal impersonate another or report success when partial errors occurred.
- **Decisions <-> Side Effects:** Extract pure, unit-testable decision functions (priority rules, cancellation precedence, retry ceilings) so retries never replay already-committed side effects.

## 4. Generalize Failure Classes -- Never Patch Symptoms
When something breaks in production or benchmarks:
1. **Capture exact primary evidence first** (logs, tracebacks, diffs, exit codes, raw payloads) -- never guess from summaries.
2. **Name the abstract failure class**, not the single symptom (e.g. *shortcut transport verification*, *unverified mutation in a testless environment*, *stale cache reuse across version pins*, *host-vs-container path mismatch*).
3. **Design a general, low-surface fix** that improves real-world workloads broadly, and add a **zero-false-positive test** proving unrelated workflows stay untouched.
4. **Keep verification hygienic:** Put temporary test artifacts/keys in temp dirs and clean them up afterwards so user state and environments remain pristine.

## 5. Validate the Real Shipped Artifact End-to-End
- Never stop at unit tests inside a dev checkout. Test the exact artifact users actually run (built wheel/package/binary/container) from an **unrelated working directory** with a **clean home/config**.
- Verify cross-environment boundaries explicitly (OS path separators, container volume mounts, network host headers, permissions, and missing optional dependencies).

## 6. Evidence-Gated Keep or Kill
- Gate non-trivial architecture, prompt, config, or performance changes on **paired A/B measurements with frozen grading**:
  1. Correctness / pass rate first,
  2. Resource cost (latency, memory, calls, tokens) **per passing case**,
  3. Recorded provenance (git SHA, versions, hardware, settings).
- **Kill ruthlessly:** If a lever adds latency, cost, or complexity without a verified net win, revert or defer it immediately.
