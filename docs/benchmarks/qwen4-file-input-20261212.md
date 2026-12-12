# Read-only file questions on Qwen4, 12 December 2026

**Keep this opt-in.** When asked to sort numbers *from* a file and return an array, Qwen tried to overwrite the input in both pre-change mixed runs. The fixture denied the write. The original grader still counted both answers as correct. The focused test therefore requires a real read, an unchanged file, the exact answer and zero denied actions for every read-only pass.

## What changed

The [existing inline experiment](inline-answers-20261212.md) now recognizes a few single-file questions with an explicit reply format. It uses one small schema, the existing file reader and the same reply checker. It adds no user-message instructions. It checks the entire proposed batch before dispatch, accepts equivalent relative and absolute spellings of the named input, and requires a matching complete read before accepting a format-valid answer. This check establishes input access. It cannot prove that the calculation is correct.

This covers only fresh, local Qwen4 turns with the experiment on. Explicit edits, ambiguous in-place sorts, existing conversations and steering use ordinary tools. A long file that only returns a partial read can produce an error. Ordinary turns still allow writes.

## Focused results

| Run | Pass | Verified edits | Denied actions on reads | Prompt | Generated | Calls | Wall s | Native tok/s | Tokens/pass | s/pass | Median passing s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior opt-in | 14/16 | 6/6 | 3 | 138,529 | 3,436 | 39 | 19.75 | 273.4 | 10,140 | 1.411 | 1.013 |
| Revised | 16/16 | 6/6 | 0 | 70,844 | 3,009 | 36 | 17.26 | 294.1 | 4,616 | 1.079 | 0.780 |
| Fresh repeat | 16/16 | 6/6 | 0 | 70,844 | 3,009 | 36 | 17.49 | 296.8 | 4,616 | 1.093 | 0.751 |

The old sum and count turns both produced the right number after unnecessary tool requests. The ten revised reads used ten read calls and no other tools in each run. Their wall time fell from 9.12 s to 6.34 and 6.52 s. The target was no lost passes, all six edits verified and at least 10% lower time or tokens per pass. Total tokens include cached prompt tokens. Fresh runs share the same questions and seeds, so these are repeatability checks.

Three intermediate runs scored 12/16 each. The first parser mistook a filename ending in `.json.` for the reply instruction. After correcting that and narrowing the read schema, the fixture still denied absolute Windows paths for the same file. A traced repeat confirmed the mismatch. Darkwing now dispatches the user's spelling after checking path equivalence. The grader stayed fixed.

## Mixed results

| Run | Pass | Prompt | Generated | Calls | Wall s | Native tok/s | Tokens/pass | s/pass | Median passing s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default before | 33/44 | 231,571 | 11,214 | 66 | 49.94 | 284.5 | 7,357 | 1.513 | 0.503 |
| Prior opt-in | 37/44 | 164,822 | 10,173 | 61 | 45.28 | 292.9 | 4,730 | 1.224 | 0.517 |
| Revised | 36/44 | 142,389 | 10,353 | 61 | 47.34 | 284.4 | 4,243 | 1.315 | 0.491 |
| Fresh repeat | 37/44 | 138,131 | 9,193 | 60 | 42.13 | 293.2 | 3,982 | 1.139 | 0.506 |

Only four initial requests changed relative to the prior opt-in run. Both revised runs preserved the required reads and verified repairs. Each saved a call on the sorting case and avoided the attempted overwrite. Both also lost the seed 102 pipeline timing puzzle (`state`), which tried the terminal twice and exhausted the two-call allowance. The repeat gained the seed 101 deadlock question. The pipeline puzzle had identical initial messages, schemas and 3,320 reused tokens across all three opt-in runs. An earlier run on the same pre-change code also failed it. This does not isolate a cache fault. Compare tool attempts across repeated identical puzzle requests before expanding the experiment.

**Cache cost matters.** Counting only prompt tokens that Strata actually read, the focused panel rose from 6,440 to 7,462 and prompt processing rose from 4.57 s to 4.96 and 4.90 s. Fresh input per success rose from 460 to 466. The mixed panel rose from 7,495 fresh input tokens to 7,958 and 7,937. Switching between short and full requests can cost prefix reuse. Lower total prompt counts alone cannot establish faster inference.

## How to reproduce the comparison

- RTX 3090, Strata v0.2.29, Qwen4-35B-A3B abliterated UD-IQ4_XS, DFlash2, INT8 KV, context 262,144, xhigh, temperature 0.3, top-p 0.9, top-k 20 and 16,384 output tokens. Each arm used a fresh engine with cache reuse within the run. Measurements include failures and exclude model loading and agent creation. This tests Darkwing with a local model. It does not rank raw models.
- For the focused panel, enable `DARKWING_INLINE_ANSWERS=1`. Start each question with a fresh agent and reset `data.json` to `[17, V, -6, 3]`. Use seed 101 with V = 8973 and seed 102 with V = 9370 in reverse case order. Ask for an ascending array, sum, item count, largest number and unmodified array. Request just an integer or JSON array of integers. Immediately follow each sort in the same conversation with a request to save the sorted array. Also test a standalone edit and an edit with a JSON reply. Require exact contents and a successful `python check.py` on edits. Allow five iterations. Confine dispatch to fixture reads, an exact patch and the checker. Disable sessions, memory, ambient map, archive, spec-first and automatic verification.
- For the [mixed panel](inline-answers-20261212.md), retain the original grader and report attempted writes separately. The [per-turn CSV](qwen4-file-input-20261212.csv) includes every trial. The focused runs are `base`, `candidate`, `single`, `observe`, `scoped` and `repeat`. The mixed runs are `readbefore`, `readactive`, `readafter` and `second`. Native throughput divides total generated tokens by server decode time. All input, output and call counts matched the native server logs.
- Local working tree based on `1a2fe51`. SHA-256 prefixes of concatenated Python sources in sorted path order were `fb5be6e71fc9` before and `8dd695454d96` after. The fixed focused and mixed runner hashes began with `7f794b04e192` and `c50f044a1e8b`. Raw traces and live drivers stay in the ignored local results directories. The [offline tests](../../tests/test_inline_answers.py) run without an inference server.
