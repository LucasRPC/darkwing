---
name: verify
description: Evidence-first QA verification protocol: verify diffs against real tests, immutable HEAD rubrics, and edge cases rather than trusting claims.
---

# Verify Skill

Never treat "looks fixed" as proof. Gather hard evidence:

1. Check `search_files(target='impact', pattern='<symbol>')` to confirm all callers and tests affected by a signature or behavior change.
2. For risky refactors, test first with `speculate(verify_command='pytest -q', ...)` (optionally with `differential_command`) so failed ideas never dirty the workspace.
3. Run targeted tests *after* your final edit — never modify existing test expectations just to make broken code pass.
4. Use `/verify` (or the Web UI Verify button) to run a fresh-context rubric audit against the actual on-disk diff, observed command output, and immutable `HEAD:REVIEW.md`.
