# Adaptive tools on local Qwen4

The existing `DARKWING_INLINE_ANSWERS=1` opt-in now selects tools automatically. Set it in the launch environment before starting Darkwing and use `/load qwen4`. Set it to `0` to disable the experiment. The distributed package defaults to off. Engine prefix pinning and the model preset are unchanged.

## What the model receives

| Evidence available to Darkwing | Tool selection |
| --- | --- |
| A recognized inline expression, collection, code trace, bounded numerical question or explicit numeric edge list | Shorter system text and no tools |
| A constrained request to read a single named data file | The one-file reader, bound to the user's path |
| A recognized local symbol lookup | File reads and search |
| A supported explicit command asking only for its integer exit code | A terminal schema limited to that command. The actual receipt supplies the answer. |
| Implementation or an ambiguous request | Ordinary tools, including deferred capabilities |
| The existing pre-finish check finds an unverified edit with no known repair blocker | Show reads, search, terminal and browser inspection for the next verification request. Restore the ordinary tool list for repair. |

Initial restrictions require a new local Qwen4 conversation without attachments, hybrid routing or an active spec-first build. A reply format alone is insufficient. Follow-ups, mid-turn user steering and existing conversations retain normal access. A later verification step changes visibility on an already authorized implementation task. It is not a sandbox. The initial restricted paths validate the entire batch before dispatch and reject unexpected calls. Real terminal execution still uses the registry and command guard.

The [selector](../../darkwing/core/capabilities.py) consumes the existing [reply constraints](../../darkwing/core/answer.py) and [turn evidence](../../darkwing/core/verifier.py). No additional classifier request, prompt instructions, sampling changes or new background process are involved. The heuristics recognize a subset of English requests. Incomplete data or ambiguous language can still cause a poor choice. An unsupported or contextual request normally keeps all tools, so the opt-in cannot guarantee read-only behavior for arbitrary prompts.

## Live measurements on 12 December 2026

The control was the previous opt-in, including single-file support. All panels exercised the actual automatic selection path. The grader required exact outputs after Darkwing's existing answer checks. The acceptance criteria were no lost reasoning passes, no lost required file or command operations, and lower time or tokens per success. Each panel started its own Strata process with reuse between questions. This is a harness comparison.

| Panel | Pass | Prompt | Generated | Calls | Wall s | Native tok/s | Tokens/pass | s/pass | Median passing s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Numerical control | 10/13 | 43,780 | 2,787 | 13 | 10.65 | 361.7 | 4,657 | 1.065 | 0.288 |
| Numerical automatic | 13/13 | 8,080 | 1,351 | 13 | 6.75 | 372.5 | 725 | 0.519 | 0.309 |
| Numerical repeat | 13/13 | 8,080 | 1,351 | 13 | 6.57 | 374.0 | 725 | 0.505 | 0.274 |
| Workspace control | 20/20 | 98,087 | 3,345 | 44 | 20.63 | 284.2 | 5,072 | 1.031 | 0.763 |
| Workspace automatic | 20/20 | 77,057 | 3,317 | 43 | 20.71 | 285.4 | 4,019 | 1.036 | 0.810 |
| Workspace repeat | 20/20 | 77,057 | 3,301 | 43 | 20.12 | 290.9 | 4,018 | 1.006 | 0.781 |
| Mixed control | 37/44 | 138,437 | 9,215 | 60 | 42.55 | 291.5 | 3,991 | 1.150 | 0.536 |
| Mixed with graph support | 41/44 | 91,610 | 5,787 | 56 | 29.74 | 298.2 | 2,376 | 0.725 | 0.563 |
| Mixed repeat | 41/44 | 91,610 | 5,780 | 56 | 29.76 | 298.6 | 2,375 | 0.726 | 0.564 |

The three remaining mixed failures were a Python closure and two questions about compacted browser history. The concurrent counter and pipeline questions gained both seeds. All required reads and repairs passed. In the workspace panel the median successful turn got slightly slower. Total time was similar and fresh prompt processing rose from 7,806 to 9,173 tokens despite the smaller total prompt count. Do not infer a uniform speedup from the token savings.

## Reproduction notes

- [Per-turn measurements](qwen4-capabilities-20261212.csv) include failures, intermediate builds, reused tokens, model calls and elapsed time. Native speed divides generated tokens by summed generation time from the server log. Each attempt's prompt, output and call counts were reconciled with the engine. Wall time excludes agent construction and engine startup. Cost per pass divides the whole run by its successful turns.
- The numerical panel used seed 211, the [eight questions](qwen4-tool-choice-questions-20261212.csv) from the prior experiment and five extra questions on weighted averages, travel, probability, trees and grid area. The router selected 12 short requests and one ordinary fallback. The workspace panel used the [paired read and edit protocol](qwen4-file-input-20261212.md) plus symbol search and an explicit exit-code check per seed. The mixed panel used the [existing 44 cases](inline-answers-20261212.md). All runs used synthetic inputs and confined dispatch. The earlier dataset informed the routing design, so this measures regression coverage rather than performance on unseen tasks.
- The first workspace trial scored 18/20. Both explicit command checks were rejected because the model appended a second shell command. A trace reproduced the failure. Binding the schema to the requested command and returning the recorded exit code restored 20/20 twice. A later mixed repeat dropped a graph case to a terminal attempt. The final change added explicit numeric edge lists, triggering two fresh mixed runs. The numerical and workspace rows predate only that graph-specific change.
- RTX 3090, Strata v0.2.29, Qwen4-35B-A3B abliterated UD-IQ4_XS with DFlash2, INT8 KV, prefix pinning, xhigh, temperature 0.3, top-p 0.9, top-k 20, context 262,144, generation limit 16,384. Working tree based on `1a2fe51`. The CSV identifies builds by SHA-256 prefixes of sorted Python source contents. Baseline `8dd695454d96`, command fix `ea82007def1e`, final `d398d93e54ad`. Local drivers and native logs are under the ignored capabilities, readscope and visibility results directories for 20261212.
- [Offline tests](../../tests/test_inline_answers.py) cover dispatch validation, steering, verification and access restoration. A local mock endpoint checked outgoing requests from the installed launcher and a separately built wheel from an unrelated working directory. The live results above used the agent with the real model.
