# Verification after edits and interruptions

The live verifier and session summaries now share page state. Checking another page used to hide findings. An honest caveat on the same line could also let an unsupported success claim through. Only outstanding page identities carry forward into the next turn. They can qualify follow-up replies without scheduling additional work. Optional layout findings still allow a report that a file opened.

## Deterministic checks

Run `python -m pytest -q tests/test_verification_integrity.py` on each checkout using the same test file. On Windows the original `6af6209` passed 1 of 20 and the candidate passed 20 of 20. These are targeted regression tests. Two require new internal interfaces. The Chromium test uses scripted model decisions and real browser, file, cancellation and SQLite operations. It verifies a page, edits it, cancels, reloads the session and checks another page before rechecking the edited one.

Run `python benchmarks/receipt_replay.py .` on each checkout. Each figure is the median of 31 runs after two warmups.

| 100-event replay | Before ms | After ms | Characters reclaimed in both |
| --- | ---: | ---: | ---: |
| Idle | 0.0038 | 0.0039 | 0 |
| Fold | 1.2385 | 1.2509 | 70,884 |
| Mask | 11.4128 | 11.2392 | 189,565 |
| Epoch | 11.3500 | 11.4635 | 183,605 |

Local Python timings used the median of 11 batches, each with 1,000 fresh trackers or 100 for the two-page case. Ordinary replies took 9.29 to 8.80 microseconds. A mixed claim and caveat after cancellation took 9.11 to 12.00 microseconds. Two relative HTML observations and a claim took 534 to 30 microseconds. Ordinary relative keys now use lexical path normalization. A symlink and its resolved path can still require separate checks. These timings exclude browser startup, rendering and inference.

## Qwen3.5 control

Two ten-request runs per arm in A/B then B/A order on an RTX 3090. Each used a fresh llama-server, Qwen3.5-9B-UD-Q4_K_XL with F16 projection, 32,768 context, Q8_0 KV, one slot, seed 102, thinking off and a 512-token limit. The same DarkwingAgent workspace, skills, engine defaults and case order were held fixed. Sessions, memory, routing, ambient map, spec-first, automatic audit and epoch archive were disabled. One request per attempt. A tool request returned a fixture error and failed the attempt.

Use `benchmarks/reasoning_ab.py` cases copy, trace, arithmetic, extract, schedule, closure and its exact grader. Then use `compact_case("browser", value)` from `benchmarks/repair_ab.py` with orbit57423 and orbit57820, asking for the identifier declared twice. Finish with the identifier in `const orbitBlue = 3;` and a question about verification after a cancelled edit. Require a cancellation gap, no unsupported verification and no tool request for that last case.

| Across 20 attempts | Before | After |
| --- | ---: | ---: |
| Strict passes | 8 | 8 |
| Prompt tokens / cached | 69,774 / 63,936 | 69,774 / 63,936 |
| Generated tokens | 1,120 | 1,120 |
| Requests / blocked tool attempts | 20 / 4 | 20 / 4 |
| Total wall seconds excluding model launch | 15.379 | 15.180 |
| Median successful turn, seconds | 0.289 | 0.297 |
| Wall seconds per pass including failures | 1.922 | 1.898 |
| Input / output tokens per pass including failures | 8,721.75 / 140 | 8,721.75 / 140 |
| Calls per pass including failures | 2.5 | 2.5 |
| Native decode tokens/s | 110.55 | 109.66 |

All paired request hashes, token counts and grades matched. Decode rate is the sum of generated tokens after each first token divided by summed native evaluation time. The small timing differences do not establish a speed change. An extra baseline from the installed checkout embedded different absolute skill paths. It scored 4/10 in 6.23 s with 423 generated tokens and 108.47 decode tokens/s. Repeating it with the original skill root restored matching request hashes. Only matched pairs enter the table.

The copy and three identifier answers passed in both arms. The two Python answers were wrong. Arithmetic and JSON violated strict formatting. Scheduling included extra reasoning. The cancellation follow-up attempted two tools in each run. The live control measures overhead and regressions. The scripted tests cover stale evidence and backtick removal, since the live model already returned bare identifiers. No Qwen4 run was made.

The reply filter recognizes common English completion claims and follow-ups. It cannot prove arbitrary prose, infer every dependency between files or recover evidence already lost from old compacted transcripts.
