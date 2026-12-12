# Selective tool access and document reuse on Qwen4 XS

12 December 2026. [Per-attempt CSV](qwen4-selective-20261212.csv) and [previous cache study](qwen4-prefix-20261212.md).

## What changed

The [turn selector](../../darkwing/core/capabilities.py) recognizes a request to copy a supplied word, or extract a named field from a single inline record. The field label, requested answer and data must agree. It uses the existing short prompt and hides tools for that turn. There is no additional prompt instruction, answer substitution, classifier or retry. As before, this requires the inline opt-in, local Qwen4, a fresh conversation without attachments, no hybrid routing and no active spec-first build. The local Windows launcher already enables the opt-in. The package default is off.

For example, "Extract the label from the text below. Return only the label." followed by a line containing "Label: Robin" qualifies. Missing data, duplicate fields, a file path or another instruction leave ordinary selection in control. For multiline input via the Windows batch launcher, use stdin with `darkwing -q -`. Passing a literal newline inside a command argument lost the second line in the batch wrapper during testing. The wheel entry point accepted that argument intact.

Default cache behavior is unchanged. To try repeated questions on the same snapshot, set `$env:DARKWING_STRATA_PREFIX = 'document'` in PowerShell before starting Darkwing. Remove that environment variable to restore normal system pinning. Setting it to `0` disables explicit pinning. This does not disable ordinary KV reuse.

In document mode, the [Strata request builder](../../darkwing/core/agent.py) uses the [existing KV helpers](../../darkwing/runtime/stream_resilience.py) to set the checkpoint just after the previous user document. It checks the last three messages of the actual request. The previous user message must be multiline text of at least 16,384 **characters**, followed by a nonempty assistant reply without tool calls or a cancellation suffix, then a plain text user question. The threshold is a heuristic measured on text before tokenization. It cannot predict whether the next question will reuse the same document. Later ordinary turns use the original system boundary. A first read still costs time. No history is stored by this helper. Explicit request overrides and the existing model, port and environment checks remain in control.

## Tool selection

Required fewer unnecessary actions in both orders, no lost reasoning or required reads and no extra prompt tokens on inactive requests. Four fresh launches in baseline, candidate, candidate, baseline order used the same 26 cases per launch. Each extraction or reasoning task had one attempt. A tool call on these cases failed and was blocked. The two actual file checks per run allowed up to four calls and required the recorded read of the named file and correct answer. A stricter single-file request and a workspace question with a misleading old value both passed every time.

| Group | Strict | Unneeded attempts | Calls | Input | Reused | Output | Wall s | Native tok/s | s/pass | Calls/pass | Tokens/pass | Median passing s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Extraction before | 16/32 | 12 | 32 | 107,254 | 66,418 | 5,346 | 31.914 | 270.9 | 1.995 | 2.00 | 7,038 | 0.567 |
| Extraction after | 32/32 | 0 | 32 | 12,054 | 7,608 | 1,312 | 9.226 | 339.9 | 0.288 | 1.00 | 418 | 0.258 |
| Reasoning before | 16/16 | 0 | 16 | 6,334 | 4,830 | 3,338 | 13.451 | 315.8 | 0.841 | 1.00 | 605 | 0.572 |
| Reasoning after | 16/16 | 0 | 16 | 6,334 | 4,830 | 3,338 | 13.599 | 313.4 | 0.850 | 1.00 | 605 | 0.618 |
| File checks before | 4/4 | 0 | 8 | 16,018 | 7,922 | 288 | 3.893 | 259.0 | 0.973 | 2.00 | 4,077 | 0.973 |
| File checks after | 4/4 | 0 | 8 | 16,018 | 7,922 | 288 | 3.939 | 260.6 | 0.985 | 2.00 | 4,077 | 0.985 |
| All before | 36/52 | 12 | 56 | 129,606 | 79,170 | 8,972 | 49.258 | 285.6 | 1.368 | 1.56 | 3,849 | 0.619 |
| All after | 52/52 | 0 | 56 | 34,406 | 20,360 | 4,938 | 26.764 | 316.2 | 0.515 | 1.08 | 757 | 0.386 |

The earlier study found 26 terminal attempts across 32 tries of four prompts. This panel has a different mix and workspace paths. It repeats those four words in fixed and changing directories and adds eight variants involving literal words and labelled records. Baseline errors included a case change and an answer repeated many times. The twelve terminal attempts here are the matched comparison. Median passing extraction cost fell from 3,352.5 input and 71 generated tokens to 382 and 41, with one call in each. Short decoding rates vary with what the model generates.

## Document caching

Before testing, we required at least 20% lower time on repeated questions in both orders, no lost answers and at most 5% higher time on appended questions. The workload reused the [scripted shipment histories](qwen4-prefix-20261212.md) at about 19k to 35k tokens. Each run asked six questions about three shared histories followed by four appended questions, including a check of the corrected ticket. Runs shared no engine state. The CSV names the first candidate `doclong` and the second `reflong`. The first experiment used baseline 1, document 1, document 2, baseline 2. The second used baseline 2, reference 1, reference 2, baseline 3. The middle baseline appears in both comparisons.

| Pair | Cases | Pass | Wall s | Input | Reused | Output | Native tok/s | s/pass | Tokens/pass | Median passing s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First baseline | Shared | 12/12 | 36.785 | 352,932 | 173,960 | 308 | 272.1 | 3.065 | 29,437 | 2.507 |
| Persistent boundary | Shared | 12/12 | 16.221 | 352,932 | 283,248 | 348 | 274.9 | 1.352 | 29,440 | 0.320 |
| First baseline | Appended | 8/8 | 2.076 | 277,944 | 277,624 | 214 | 269.5 | 0.260 | 34,770 | 0.256 |
| Persistent boundary | Appended | 8/8 | 2.371 | 277,944 | 277,624 | 268 | 283.3 | 0.296 | 34,777 | 0.279 |
| Second baseline | Shared | 12/12 | 36.916 | 352,932 | 173,960 | 308 | 271.1 | 3.076 | 29,437 | 2.501 |
| Document only | Shared | 12/12 | 16.921 | 352,932 | 283,118 | 284 | 270.5 | 1.410 | 29,435 | 0.411 |
| Second baseline | Appended | 8/8 | 2.069 | 277,944 | 277,624 | 214 | 270.2 | 0.259 | 34,770 | 0.256 |
| Document only | Appended | 8/8 | 2.161 | 277,944 | 277,624 | 246 | 257.9 | 0.270 | 34,774 | 0.278 |

**Rejected** keeping the opening document and its reply pinned as questions accumulated. Appended turns cost 14.2% more. **Tested** a narrower document checkpoint. Shared questions took 18.469 to 8.511 seconds and 18.448 to 8.410 seconds. Appended questions took 1.087 to 1.134 seconds and 0.982 to 1.027 seconds. The increases were 4.3% and 4.7%, about 12 ms per question overall. Both settings read 40 fresh tokens per appended question. Extra generated tokens account for some of the difference. This is close to the limit, and eight appended questions per setting leave substantial uncertainty. A further installed comparison determined whether to enable the feature automatically. Every long case used one call. Median passing inputs were 34,604 for shared questions and 34,743 for appended ones. Median outputs were 26 except for 28 on the final appended candidate.

### Installed validation and decision

**Keep the original system prefix as the default.** The installed build passed all 36 live cases. A follow-up control kept the same installed code and forced only the original one-message hint. All ten long cases passed again. The six shared-history questions took 8.509 seconds with document caching versus 18.429 seconds in the control. However, the four ordinary appended questions took 1.107 seconds versus 1.020, an 8.6% increase. Prompt processing actually took 3 ms less, but the model generated 123 tokens instead of 107. This missed the 5% limit. The narrower behavior is available only when explicitly requested for document workloads. The always-on change was removed. No launch settings were changed.


The final installed mode check captured all ten outgoing hints in each setting. Default used one message throughout. Document mode used two messages for the first two questions and four for the next two, then reverted to one after the short correction. Both passed 10/10. Shared questions took 18.410 seconds by default versus 8.565 seconds with the opt-in. Appended turns took 1.039 versus 1.078 seconds. The earlier limit violation still stands. The mode check verifies request selection and does not replace the paired results.

## Method and limitations

- RTX 3090, Qwen4-35B-A3B abliterated UD-IQ4_XS, Strata v0.2.29, DFlash2, INT8 KV, context 262,144, output limit 16,384, xhigh, seed 102, temperature 0.3, top-p 0.9, top-k 20. Inline answers enabled, hybrid and ambient repo map disabled, memory and session persistence disabled. These measurements exercise Darkwing. No raw model ranking is implied.
- Base Git revision `1a2fe5168ff04a7d7d7bf42953f456d941075310` plus local work. The CSV records the first 12 SHA-256 digits of the combined sorted source files. The installed baseline was `d398d93e54ad`, selector `5b2693115c87`, first cache candidate `460e9a4a9592`, installed automatic trial `c169607ea6c9`, and final opt-in build `524681ab5d7c`. The control `baselong4` forces system-only pinning on the installed trial. The two runs marked by probe `user_document` substitute a test-only decision function on the first candidate. The code in document mode implements that decision directly. The local probe driver SHA-256 begins `4c407e9ec445`.
- We excluded two exploratory selector runs from the paired estimate because the development tree exposed different bundled skill paths in the system message. Both passed 26/26. The paired measurements resolve skills from the installed tree and load only changed modules from the development tree. Each user prompt and scripted history matched by hash. On unchanged routes and cache comparisons, the first HTTP bodies also matched after removing the pin. The word route intentionally changes tool schemas and system prompt. Native logs reconcile prompt, cached and generated counts across all calls.
- Exact answer grading uses [matches](../../benchmarks/reasoning_ab.py). The frozen driver in the ignored local folder `results/selective-20261212` is `bench.py` (SHA-256 prefix `041cd62089b2`). The paired and installed drivers retain the same grading code. A failed case contributes to the full cost per pass. Timers exclude server startup and agent construction. Native tokens/s divides total output by the sum of engine decode times. Counts include repeated prompts.
- No extra model prompt tokens on inactive routes. Local medians over five batches of 50,000 calls were 0.65 microseconds for a nonmatching word request and 0.20 microseconds for an ordinary prefix decision. These are isolated helper costs. The package and installed CLI were checked from an unrelated directory against an isolated loopback endpoint with opt-in on and off. Wheel SHA-256 starts `8818a31d0f19`. The full suite passed 652 tests with one platform skip. Ruff passed.
