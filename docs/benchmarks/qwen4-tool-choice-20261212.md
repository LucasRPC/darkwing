# Why Qwen asks for the terminal on a timing puzzle

12 December 2026 ? Darkwing on local Qwen4

**Decision.** Keep the current engine settings. Keep [restricted tool access](qwen4-file-input-20261212.md) opt-in. Test whether Darkwing can identify self-contained questions reliably before applying it to more requests.

## What actually failed

The [pipeline problem](../../benchmarks/reasoning_ab.py) has a first completion after 2 + 5 + 3 = 10 ms. The bottleneck then releases one item every 5 ms. Item 11 finishes at 10 + 10 ? 5 = 60 ms.

In the [earlier mixed panel](qwen4-file-input-20261212.md), all eight attempts at this problem reused 3,320 tokens on the first call. Seven attempted the terminal, received the fixture denial and tried again. One gave the correct answer directly. The panel requires a direct answer and allows two calls. This explains the two failed attempts. It cannot tell us whether a real command would have succeeded. The file-only rule never matched this puzzle.

## Separate the prompt from tool access

The diagnostic used fresh Darkwing agents and a fresh Strata process for each row. Within a row the seed was 102 throughout. It sent the pipeline puzzle four times, then scheduling, concurrent increments, deadlock, probability and the pipeline puzzle again. These are nine observations of five distinct questions. A pass requires a correct, format-compliant answer through Darkwing's existing checker on the first call. Native calls and text containing a tool-call tag count as attempts. A stub blocked all actions. This measures the model's initial choice before it can respond to a denial.

| System guidance | Available tools | Pass | Puzzle pass | Tool attempts | Prompt | Generated | Wall s | Native tok/s | s/pass | Tokens/pass | Median passing s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 9 | 3/9 | 0/5 | 6 | 30,433 | 4,062 | 15.69 | 300.7 | 5.229 | 11,498 | 1.043 |
| Ordinary | 0 | 5/9 | 1/5 | 2 | 13,621 | 4,157 | 16.07 | 290.3 | 3.213 | 3,556 | 0.916 |
| Short | 9 | 3/9 | 0/5 | 1 | 20,470 | 7,407 | 25.74 | 311.6 | 8.581 | 9,292 | 2.524 |
| Short | 0 | 9/9 | 5/5 | 0 | 3,658 | 2,549 | 9.60 | 319.6 | 1.066 | 690 | 1.274 |

The normal puzzle request had 3,387 input tokens. The short version without tools had 412. With the ordinary coding instructions and no tool definitions, the model still emitted text-encoded tool calls twice. Dropping only the guidance left tools visible and produced fewer tool attempts but more generated tokens. The diagnostic forced each combination at the model boundary. The production router does not classify these questions automatically.


## Eight additional questions

A [second panel](qwen4-tool-choice-questions-20261212.csv) used seed 211 and eight distinct prompts covering a bottling line, set overlap, SQL, probability, FIFO eviction, chair arrangements, shortest paths and units. I froze their answers before running them, then repeated the comparison in reverse configuration order. Each row began with a fresh server. I selected the mode for the entire panel. None of these questions matched the automatic inline or single-file rules.

| Run | Pass | Tool attempts | Prompt | Generated | Wall s | Native tok/s | Calls/pass | Tokens/pass | s/pass | Median passing s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 5/8 | 2 | 27,000 | 2,622 | 9.69 | 351.6 | 1.60 | 5,924 | 1.938 | 0.394 |
| Short, no tools | 8/8 | 0 | 3,200 | 1,210 | 4.86 | 365.9 | 1.00 | 551 | 0.608 | 0.309 |
| Short, no tools, repeat | 8/8 | 0 | 3,200 | 1,210 | 4.72 | 379.8 | 1.00 | 551 | 0.590 | 0.290 |
| Ordinary, repeat | 5/8 | 2 | 27,000 | 2,622 | 9.25 | 363.9 | 1.60 | 5,924 | 1.849 | 0.371 |

The ordinary setup requested the terminal on the bottling line and a file write on the FIFO question. The SQL answer had the correct number with extra explanation. Both repeats had the same outcomes by case. The smaller request also reduced newly processed prompt tokens from 3,760 to 785 per panel. The time saving mainly came from doing less work. The panels contained no editing tasks and cannot establish that hiding tools is safe in a real workspace.

## What cache reuse explains


Darkwing normally asks Strata to preserve the first message with `strata_prefix={"messages":1}`. Removing that one field leaves normal cache reuse enabled. For each unpinned request I reinserted the field offline and verified that the reconstructed bytes had the same SHA-256 as the corresponding pinned request. Each row below used the ordinary coding guidance.

| Available tools | Prompt cache | Pin | Deterministic | Puzzle outcomes in order | Panel pass | Reused | Wall s | Native tok/s |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 9 | On | On | Off | Terminal five times | 3/9 | 26,749 | 15.69 | 300.7 |
| 9 | On | Off | Off | 60 five times | 8/9 | 13,532 | 20.91 | 291.0 |
| 9 | On | On | On | Terminal five times | 3/9 | 26,749 | 15.48 | 298.7 |
| 9 | Off | Ignored | Off | 58 five times | 2/9 | 0 | 21.16 | 294.6 |
| 0 | On | On | On | 60 once, then 58 four times | 5/9 | 11,805 | 13.78 | 300.5 |
| 0 | On | Off | On | 60 five times | 9/9 | 6,060 | 13.26 | 303.1 |
| 0 | Off | Ignored | Off | 40 five times | 4/9 | 0 | 11.82 | 295.4 |
| 0 | Off | Ignored | On | 40 five times | 4/9 | 0 | 11.69 | 295.0 |

The first request of each run reused zero tokens. The difference between the two nine-tool setups was already visible on that first request. Cached content from a previous question cannot be required for the effect. Across four different questions the pinned setup reused 3,320 tokens per question and the unpinned setup reused zero. Turning off both the prompt and parked-conversation caches also disabled pinning, as confirmed by the engine log. These controls show sensitivity to how the prompt is processed. They do not establish KV corruption, a particular kernel defect or a universal advantage for disabling pinning.

Ordinary guidance with tools hidden also produced different first decisions on identical request bodies in a single process. The deterministic option made three consecutive 1,515-token reuses agree on 58, an incorrect answer. Reproducibility is a separate measurement from accuracy.

Repeating the ordinary nine-tool comparison in reverse configuration order gave the same decisions by case. With pinning off the repeat passed 8/9 in 20.68 s at 294.9 tok/s. With pinning on it passed 3/9 in 16.34 s at 284.4 tok/s. All five gained passes were the same puzzle. Switching pinning globally needs a larger panel of distinct tasks and real edits.
## Method and limits

- NVIDIA RTX 3090, local Strata v0.2.29, abliterated Qwen4-35B-A3B UD-IQ4_XS, INT8 KV, DFlash2 and lookup, xhigh, temperature 0.3, top-p 0.9, top-k 20, output limit 16,384 and context 262,144. Per-run engine configs were disposable. The existing preset and weights were unchanged.
- The [per-request data](qwen4-tool-choice-20261212.csv) includes SHA-256 of each actual HTTP request body. The content hash covers visible response text only. Empty visible content can accompany a tool call. Each turn used a single model call. The fixture held the question and sampling constant within each comparison. Prompt and generated token totals and reuse matched native logs. Native tok/s divides generated tokens by logged generation time. Elapsed time includes failed attempts and excludes agent and server startup. Tokens per pass include cached prompt tokens.
- `normal`, `hide`, `short` and `shorthide` denote the four guidance and schema combinations. `new` marks the second panel. The columns for cache, pin request and deterministic mode reflect actual runs. The engine ignored the pin request when prompt caching was disabled. An initial logging setup failed before any model request. A control script also reused a mutable flag list. The log audit caught it and I reran the intended configuration with independent copies. Both completed no-cache deterministic runs are retained in the CSV as `hidefixed` and `hidefixedfresh`.
- The local drivers and native logs are under `results/toolchoice-20261212/`. The working tree was based on `1a2fe51`. SHA-256 prefixes are `8dd695454d96` for the sorted Darkwing Python source contents, `3864c44e3ccd` for the base engine config, `b9c2d6d62067` for the primary probe and `38d256f3d06b` for the new panel. These are harness diagnostics with blocked tools. They measure neither raw Qwen capability nor real editing success.

## How the opt-in path works

[ReplyConstraint](../../darkwing/core/answer.py) recognizes narrow, explicit requests in Python. The [agent](../../darkwing/core/agent.py) selects zero tools for supported self-contained questions or [one file reader](../../darkwing/tools/registry.py) for an eligible single-file question. The [prompt builder](../../darkwing/core/prompt_builder.py) removes ordinary coding workflow and tool listings. It retains project, user and memory instructions. There is no extra classifier request or added instruction telling Qwen to avoid tools. The system text and tool metadata do change.

The agent checks proposed actions before dispatch, including mixed batches, deferred and text-encoded calls. It rejects a read of the wrong path and checks the matching read receipt before accepting a format-valid file answer. These checks establish access to the source. The result can still be wrong. Ordinary edits, follow-ups and unrecognized tasks keep the normal tool path. The runtime tests are in [test_inline_answers.py](../../tests/test_inline_answers.py).
