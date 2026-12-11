# What survives context pressure

An agent should be able to answer three questions after a long session. Which writes took effect? Which checks ran on those bytes? Where can I recover the exact result?

Darkwing uses the same tool receipt for verification, SQLite memory, context reduction and trace analysis. A failed patch leaves the previous read available. Code Mode can write a file and then throw an exception. Both facts matter. After compaction, the last five recorded commands are grouped around the last edit. This is a timeline. The verifier still decides whether any command is sufficient.

## Development comparison, 2026-12-11

Reference tree `212632f153e0dc543f8f1d9d692a7bf6f4e1544f`. Candidate is the change that adds this report. Windows, Python 3.12.10, Ryzen 7 7800X3D, RTX 3090. These are targeted development checks, selected to reproduce known failure modes.

| Check | Reference | Candidate |
| --- | ---: | ---: |
| Receipt continuity, including real Code Mode write and restart | 4/22 | 22/22 |
| Ordering of commands after full compaction, with and without the MMU | 0/6 | 6/6 |
| Incomplete archive transactions and independent recall handles | 0/3 | 3/3 |
| Live Gym task t13, errors | 2/2 passed, 0 errors | 2/2 passed, 0 errors |

On the same first 22 checks, the shared receipt decoder and edit tracking passed 8, read retention and summary changes passed 18, and both archive paths brought the total to 22. The other nine checks were added separately and replayed on the reference. The acceptance budget was no lost passes, no new model calls or idle prompt text, and at most 2 ms added per 100-event replay.

## Cost of keeping the evidence

Run `python benchmarks/receipt_replay.py .` with the development environment. Substitute a reference checkout for the final dot to apply the same workload to another version. Each active trial replays 25 groups of four events, including 13 rejected patches. Each trial uses a fresh SQLite store. Timings include the working brief and exclude database initialization. The idle control calls masking on three messages only. There are two warmups and 31 measured trials per path, with zero model calls.

| Median milliseconds | Reference | First batch | Second batch | Third batch | Final |
| --- | ---: | ---: | ---: | ---: | ---: |
| Idle | 0.0069 | 0.0073 | 0.0071 | 0.0066 | 0.0073 |
| Fold superseded reads | 1.087 | 1.008 | 1.308 | 1.338 | 1.043 |
| Mask older outputs | 12.712 | 12.225 | 12.191 | 11.449 | 11.266 |
| Archive 50 outputs | 462.624 | 458.989 | 464.199 | 11.291 | 11.044 |

The archive path now uses one SQLite transaction for the batch. This path runs with the MMU disabled. Default sessions use masking under pressure. The speedup depends on local storage. Folding reclaimed 70,884 characters instead of 147,675 because those 13 rejected patches left their reads useful. Masking reclaimed 189,565 characters versus 190,640, with the extra space carrying outcomes. The archive path reclaimed 183,605 versus 179,605. Linux CI publishes measurements for each tested revision. Compare runs on the same host before drawing latency conclusions.

## Live control

Gym `t13_needle_in_repo_search` used Qwen3.5-9B UD-Q4_K_XL, the same frozen `gym-frozen-checks-v1` grader, 12 iterations maximum, a 90 s wall budget, local-only mode, default thinking and Code Mode, with hybrid routing, web fetch and transient retries disabled. Each trial used a fresh project and server. The order was reference, candidate, candidate, reference. Prompt SHA-256 was `575d3a3c628debc5b9d55e223a53eda06e0a81b4d564a7316f904563baa2e06b`.

| Per pass, all attempts included | Wall s | API calls | Tools | Prompt tokens | Fresh input | Completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 5.41 | 3.5 | 2.5 | 13,920 | 3,048.5 | 371 |
| Candidate | 5.20 | 3.5 | 2.5 | 13,666.5 | 2,975.5 | 355 |

The successful medians equal the corresponding means because both trials in each arm passed. Individual times were 5.91 and 4.91 s on the reference, and 4.84 and 5.56 s on the candidate. Server startup and external grading are excluded. The grader verifies the final source with the original tests. The sequence of model actions can vary. This short task checks ordinary behavior and cannot establish long-session quality or a model speedup. The live check preceded final guards for malformed arguments, savepoint reporting and nested archive handles.

## How to repeat a change review

After each small group of changes, run the same targeted checks and replay against the prior revision. Keep the task prompts, grader, model, machine and settings fixed. Run `python -m pytest -q tests/test_receipt_continuity.py tests/test_command_handoff.py tests/test_archive_batch.py` for the 31 cases above. Follow with the full suite and a real task on affected paths. Review pass counts and errors first, then total cost per pass and successful medians. A zero-pass run has undefined cost per pass. Preserve evidence of regressions and explain any tradeoff before accepting a change.
