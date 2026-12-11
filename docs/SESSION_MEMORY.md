# Session memory and resume

## What Darkwing remembers

A model reply is a report. Only a structured tool result can record an edit or a check. Session search, the resume picker and context compaction use that distinction. A passing check refers to its command and its place in history. A later edit or restore makes that result stale. A subsequent check can provide fresh evidence. Resuming a conversation never grants a new verification pass.

A recovery records a failure, the files edited after that failure, and the same check passing later. The record describes the sequence. Other factors may have caused the recovery. Darkwing keeps the latest supported recovery in the existing session digest and working brief. A later edit or failed check retires it. Cross-session recall uses the existing searchable memory and its privacy controls. Darkwing never executes a remembered command automatically.

On the first model request after resume, an explicit filename can bring back one relevant historical line from an archived or RAM-paged read. The excerpt is attached to the old tool observation in the outbound request only. Compaction can also retain a line from a read about to leave context. Matches are limited to 240 recent messages, one unambiguous file, a 32,000-character inspection window and a 220-character excerpt. A known later write invalidates the old read. Missing or oversized archive pages are skipped. External changes cannot be inferred from the transcript. Recheck the file before editing.

The picker reads saved metadata and short summaries once. It filters the in-memory list as you type. Existing sessions keep their previously saved digests until the next save. Session loading still uses the agent's workspace, archive and revision handling. The current model stays selected. The prior undo stack and queued input do not cross into another workspace.

## Development measurements

Reference commit `1a66545230df6f552073b1604eef44f135af8e11`. The candidate is the revision adding this report. Windows, Python 3.12.10, Ryzen 7 7800X3D, RTX 3090. The budget was no lost existing passes, no new calls or idle prompt content, and less than 2 ms added per 100-event replay.

The initial 28 development checks covered observable outcomes, interrupted writes, recovery, archived reads, interactive navigation and the real CLI. The reference passed 8/28. Shared evidence passed 17/19 memory checks. Targeted recall raised that to 19/19. The picker and session changes passed all nine CLI checks for 28/28 combined. Four additional tests exercise old sessions, interrupted replies, ambiguous filenames and failed verification after a successful write. The full local suite moved from 430 passed and one skipped to 462 passed and one skipped.

### Live archived-value check

Two deliberately narrow Qwen3.5-9B UD-Q4_K_XL tasks each required the exact value of a field from a previously archived configuration. Each fixture had 150 distractor lines followed by a field, one masked read and no available source file. The prompts asked for only the historical value and prohibited shell commands and edits. Each run used a fresh server and session, local-only mode, thinking off, memory search off, no hybrid routing, no web fetch, no transient retries and a five-iteration limit.

| Metric | Reference | Candidate |
| --- | ---: | ---: |
| Exact values | 0/2 | 2/2 |
| Runtime errors | 0 | 0 |
| Calls per attempt | 1 | 1 |
| Tool calls | 0 | 0 |
| Prompt tokens per attempt | 3,371.5 | 3,397 |
| Total seconds over all attempts | 1.92 | 2.00 |
| Seconds per success | undefined | 1.00 |
| API calls per success | undefined | 1 |
| Fresh input tokens per success | undefined | 2,182 |
| Output tokens per success | undefined | 7 |

The first comparison used different checkout paths, which changed prompt length. The figures above use a matched repeat in one directory. Both cases used identical system prompt SHA-256 `e564c3ecefdf5d2e50f3433e5a8a5a6bfa138849a2a5e15cde3c2a6eac4eae4b`. The prompt digests were `65ed07258fa89f49e991767639868a0d72fdb3a820d74b8cad6b448094871950` and `a86a1c57b2ca8d3970b4a3bd3ed3403c46caffc48f07c28f5c433675ba27c4f5`. Order was reference, candidate, candidate, reference. Candidate success medians equal the per-success figures. These cases establish that the model could use the recovered line. They do not establish general model accuracy. The matched run preceded final changes to title preservation, historical failure labels, resume display and sensitive-file redaction.

### Local timing checks

Run `python benchmarks/receipt_replay.py .` and substitute a reference checkout for the dot to measure it with the same workload. Each value below is the mean of two 31-trial medians in reference, candidate, candidate, reference order. One earlier candidate run concurrent with a wheel build took 13.68 ms for archiving, exceeding the initial 11.38 ms reference by 2.30 ms. The isolated paired runs follow.

| Milliseconds per replay | Reference | Candidate |
| --- | ---: | ---: |
| Idle masking control | 0.0075 | 0.0077 |
| Fold and build brief | 1.080 | 1.569 |
| Mask and build brief | 11.442 | 12.026 |
| Archive and build brief | 11.387 | 11.983 |

Character savings were identical. Separately, generating the searchable digest for the 100-event fixture took 0.083 ms on the reference and 0.642 ms on the candidate. The command evidence adds CPU work during saving and compaction. The CLI timing probe `python -m benchmarks.cli_latency` measured 144.6 vs 143.8 ms for help and 3.13 vs 2.94 ms for 1,000 toolbar renders. These small differences can vary between runs.

Run `python -m pytest -q tests/test_session_evidence.py tests/test_resume_cli.py tests/test_continuity_boundaries.py` to reproduce the deterministic checks. The Windows terminal walkthrough also exercised a real picker, filtering and selection. A newly built wheel was installed in a clean environment and its executable restored a numbered session from an unrelated folder.
