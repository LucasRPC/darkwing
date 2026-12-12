# Inline answers on local Qwen4

**Decision on 12 December 2026.** Keep this experiment off by default. The gate required every baseline pass, all required reads and verified edits, and at least a 10% reduction in seconds or tokens per success. Both enabled builds improved efficiency and lost one strict pass. The default preserved every baseline pass.

## What changes

Set `$env:DARKWING_INLINE_ANSWERS = '1'` in PowerShell before starting `darkwing`, then use `/load qwen4`. To return to normal in that shell, exit Darkwing, run `Remove-Item Env:DARKWING_INLINE_ANSWERS` and launch again.

The opt-in path only applies to a first message on local Qwen4 without hybrid routing or attachments. It recognizes bounded arithmetic, certain literal collections and simple Python print traces with an explicit output constraint. Python snippets are parsed without execution. A request for JSON or an integer alone is insufficient. Unknown inputs, workspace deliverables and existing conversations retain the normal tools.

For eligible turns, context accounting and generation use the same shorter system prompt and empty tool set. Project, memory and user instructions remain. The agent skips the workspace map and skill catalog and rejects native or text-encoded tool requests before dispatch. It adds no classifier call. A follow-up uses the ordinary tools again.

## Results

Each row covers 22 English cases, once in each order with requested seeds 101 and 102. The panel includes eight routed cases, seven other self-contained cases, four workspace reads, two history retrievals and one patch with a fixed verification command per pass. See the [220 per-attempt measurements](inline-answers-20261212.csv). Every input and output count matched the server logs across 317 calls. No API errors were reported.

| Build | Strict | Input | Generated | Calls | Time s | Decode tokens/s | Total tokens/pass | s/pass | Calls/pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 31/44 | 227,651 | 11,210 | 65 | 51.64 | 278.2 | 7,705 | 1.67 | 2.10 |
| First candidate | 34/44 | 169,030 | 10,543 | 62 | 47.51 | 287.7 | 5,282 | 1.40 | 1.82 |
| First candidate disabled | 31/44 | 227,878 | 11,453 | 65 | 50.55 | 287.4 | 7,720 | 1.63 | 2.10 |
| Revised, enabled | 35/44 | 164,637 | 9,525 | 61 | 43.58 | 290.0 | 4,976 | 1.25 | 1.74 |
| Revised, default | 32/44 | 223,485 | 10,444 | 64 | 47.38 | 288.1 | 7,310 | 1.48 | 2.00 |

Costs per pass include failed attempts. Median passing turns went from 0.544 seconds, 3,374 input tokens and 79 generated tokens before the change to 0.449 seconds, 3,361 input and 73 generated with the revised feature enabled. The median passing call count was one for both. Decode rate uses summed native generation time. Input counts include reused KV tokens. Server startup and agent construction are excluded.

**The 16 routed turns** went from 11 to 15 strict passes. Total input fell from 68,610 to 6,138 tokens, generated output from 2,637 to 1,605 and time from 12.76 to 7.71 seconds. Tool attempts fell from six to zero. Gains came from both JSON extraction trials, one closure question and one Python trace. The remaining closure response added an explanation.

**The 28 other turns** kept identical first-request messages and tool definitions. The enabled build gained a deadlock answer and lost a scheduling answer on seed 101. The scheduling response gave the correct number 14 with unrequested explanation. Both enabled runs lost it and all three other runs passed it. Prior requests influence cache state, but this experiment cannot establish the cause. The default also gained the deadlock case. Results on this small panel can vary despite the same seed.

All eight workspace reads and both verified edits passed in every run. The read of `data.json` on seed 101 also led to an attempted write in both the baseline and final enabled build. The fixture blocked it. The read grade requires the actual read and correct result. It does not require zero denied calls. The two historical browser replies retained backticks around the right identifier and failed strict grading.

## Checks and provenance

- The runtime matches the [previous XS panel](qwen4-reasoning-20261212.md) with xhigh, temperature 0.3, top-p 0.9, top-k 20 and a 16,384-token output limit. Each build started a fresh Strata process and kept cache state between cases. The 12 [reasoning questions](../../benchmarks/reasoning_ab.py) were supplemented by literal inputs, file-dependent counterparts and [compacted histories](../../benchmarks/repair_ab.py). Each case started with a fresh agent. Two iterations were allowed for direct questions, five for workspace reads and repair. Tools were confined to fixture files and a fixed checker.
- The final build passed 562 tests with one skip. The [21 new offline tests](../../tests/test_inline_answers.py) cover eligibility, context measurement, follow-ups and dispatch. A separate installed CLI run loaded XS, returned 5291 for 143 times 37 in one call and unloaded the model. A four-run offline check with a stubbed model measured median turn times of 0.0814 to 0.0823 ms before and 0.0828 ms by default over 400 measured turns per run.
- Base commit `1a2fe5168ff04a7d7d7bf42953f456d941075310` with local changes. The SHA-256 of sorted concatenated Python sources under `darkwing/` changed from `990337ccbc36536f725b3f91d69b241fbd4a2dbf22d1b9a6b43223b2d2345d4d` to `001fc7ff26333bcc8f40943ae2826fbcc21c505f5425595119147499487f802e`. The local runner in `results/visibility-20261212/run.py` had SHA-256 `c50f044a1e8b10096eda0ef4f2fd880e5043c77b3d48aa0d60bd9e3171fa6396`. The two imported benchmark files retained the hashes listed in the previous panel. Raw outputs stay local.
