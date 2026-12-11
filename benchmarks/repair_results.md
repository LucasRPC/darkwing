# Repair and handoff measurements

Baseline `afc69b977b7e2b36c0202b1b1f340ccb8f47e6fa`. Windows, Python 3.12. These are small controlled fixtures. They measure handoff and patch behavior, with no inference about long-context KV quality.

## Live handoff comparison

One running llama.cpp server, build `b15469-fd96d1014`, served Qwen3.5 9B UD-Q4_K_XL. Temperature 0, thinking disabled, seeds 101–103, 256 output tokens, five iterations. Each row combines three variants. Both arms used the same checker, workspace path, skill index, system prompt, task prompts and active schemas. The first comparison used different skill paths and was discarded before the paired run.

| Task | Passes before / after | Seconds before / after | Prompt tokens before / after | Generated before / after |
|---|---:|---:|---:|---:|
| Ordinary read | 3 / 3 | 2.5810 / 2.2879 | 21,138 / 21,138 | 96 / 96 |
| Verified replacement | 3 / 3 | 6.3638 / 6.0956 | 21,525 / 21,525 | 373 / 373 |
| Find the failed assertion after compaction | 0 / 3 | 5.2708 / 0.9917 | 10,776 / 10,737 | 348 / 18 |
| Find the browser exception after compaction | 0 / 3 | 0.9343 / 1.0207 | 10,779 / 10,818 | 6 / 21 |
| Total | 6 / 12 | 15.1499 / 10.3959 | 64,218 / 64,218 | 823 / 508 |

Each arm made 18 model calls and six tool calls. No fixture calls were denied. The server reported 61,701 cached input tokens and 2,517 uncached in each arm. Cache state was left warm. Browser recall used 39 more prompt tokens and took 86 ms longer across three cases. Command recall saved 39 prompt tokens. Full-suite totals including failed attempts were 65,041 and 64,726 tokens. Dividing all costs by successful tasks gives 10,840 and 5,394 tokens per success, and 2.525 and 0.866 seconds per success. This change largely reflects more correct answers and shorter generations. It does not measure faster model decoding.

The live comparison covers the context changes. The subsequent retry guard and CPU optimizations were evaluated offline. No Qwen4 run is included.

### Reproduction

Use an already running compatible endpoint. From the candidate checkout, point the same runner at both trees. Use a new output filename per run and a disposable, initially nonexistent workspace. Check the recorded hashes for both arms before comparing.

```sh
python benchmarks/repair_ab.py --root ../baseline --workspace results/ab-work --output results/pre.jsonl
python benchmarks/repair_ab.py --root . --workspace results/ab-work --output results/post.jsonl
```

The original runner SHA-256 was `371d269ea3180fbf0e3171bdc3fec604991a160ec9a1a40ff156079d67279927`. The recorded Python tree hashes were `153e0955160a81e4f08afe2fd4fe1912969961ba2bf08b3c6f13f9257efd2051` and `70dd9a5415c62c62740f455c6318d4ab3724dcff59913788c8e5d25ee856b03f`. Byte hashes include checkout line endings.

## Offline repair sequence

A scripted assistant ran a real failing Python check and proposed the same incorrect replacement twice, followed by a correct replacement. The grade required the original bytes to survive both failed attempts and a verified final value. The baseline left the first wrong value in place on all three runs. All three guarded runs succeeded. Median elapsed time increased from 144 ms for a failed attempt sequence to 208 ms for a completed one. These runs used no model tokens. The equivalent regression test in `tests/test_repair_trials.py` also checks the number of checker executions, temporary directory cleanup and undo.

Only a replacement patch explicitly asking for the same failed local Python check in the same turn qualifies. Eligible check names start with `check_`, `verify_` or `test_`. The temporary copy is bounded to 256 entries and 8 MiB of input. Home directories, drive roots, links, sensitive inputs and larger workspaces bypass the trial. The copy isolates proposed file contents. The checker runs with the usual terminal permissions and can still access external resources. A repeated assertion failure is reused only for matching candidate contents, check and copied inputs in that turn.

## CPU replay

`python benchmarks/receipt_replay.py <tree>` runs a synthetic 100-event history. Results below are medians of three process medians per tree, each with two warmups and 31 samples. Order was baseline, candidate, candidate, baseline, baseline, candidate. An earlier candidate regressed on repeated checks. Reusing the last command classification in the existing evidence collector removed repeated parsing.

| Operation | Baseline ms | Candidate ms | Characters reclaimed in both |
|---|---:|---:|---:|
| Idle | 0.0096 | 0.0089 | 0 |
| Fold and summarize | 1.6640 | 1.3615 | 70,884 |
| Mask and summarize | 12.8925 | 12.2949 | 189,565 |
| Archive and summarize | 13.0428 | 12.1143 | 183,605 |

Timing varied under desktop load. One candidate archive run reached 17.25 ms. The benefit from classification reuse depends on repeated commands.
