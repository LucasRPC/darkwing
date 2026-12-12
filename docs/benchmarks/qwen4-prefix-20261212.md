# Qwen4 XS prefix reuse, 12 December 2026

**Keep the current system prefix on.** Removing the hint would have needed to preserve every passing case, reduce Gym seconds per success by at least 5% in both run orders and keep the long conversation cost within 5% of baseline. It missed that target. Only the benchmark processes used experimental settings. The installed launcher, model preset, runtime code and graders are unchanged by this investigation.

[Per-attempt measurements](qwen4-prefix-20261212.csv) include failures. With pinning enabled, Darkwing sends `strata_prefix={"messages":1}` through [Darkwing's existing local route](../../darkwing/core/agent.py). Disabling pinning omits the field. Ordinary cache reuse remains available in both settings. These are Darkwing measurements on the local PC.

## Full Gym

Each row covers the same 15 [development tasks](../../benchmarks/gym), graded by the same checks from Git revision `1a2fe5168ff04a7d7d7bf42953f456d941075310`. Each run used a new engine. The first pair comes from the earlier installed-build comparison, which also ran a Git build in between. The reversed pair ran consecutively. No seed was forced. User prompts matched by hash. Temporary working directories changed and later requests depended on model actions.

| Order | Pin | Pass | Wall s | Read s | Decode s | Native tok/s | Calls | Tools | Prompt | Reused | Output |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | On | 15/15 | 118.97 | 28.744 | 77.107 | 257.8 | 54 | 63 | 247,872 | 180,997 | 19,878 |
| Second | Off | 15/15 | 105.88 | 18.639 | 75.239 | 269.3 | 53 | 63 | 257,096 | 189,577 | 20,259 |
| First in reverse | Off | 15/15 | 140.18 | 21.015 | 106.524 | 268.4 | 53 | 63 | 267,692 | 187,259 | 28,611 |
| Second in reverse | On | 15/15 | 105.95 | 20.153 | 72.203 | 268.8 | 56 | 65 | 262,388 | 194,303 | 19,406 |

- Off was 11.0% faster once and 32.3% slower in reverse. Across both runs, on took 7.50 seconds, 3.67 calls and 18,318 total tokens per pass. Off took 8.20 seconds, 3.53 calls and 19,122 tokens. Median successful tasks took 6.45 and 5.85 seconds respectively. Two runs cannot establish how often the slow tail occurs.
- The booking task passed all five checks four times. It took 28.25 and 20.39 seconds with pinning, 24.67 and 60.25 seconds without. In the slowest run one request reached 12,288 generated tokens, then continued for 800. This one sample accounts for the reversal. Removing booking from **both** settings for a sensitivity check gives 176.28 seconds on and 161.14 off over the other 28 attempts. The decision uses all 30 attempts per setting.
- Every first Gym request reused zero tokens. The median first request took 842 and 772 ms to process with the hint versus 708 and 707 ms without. Strata logged two checkpoints with the hint and one without. The first-request difference was 3.15 seconds across 30 tasks. The remaining time difference varied across runs. This is consistent with extra work to save a boundary that a new workspace cannot reuse. The measurements do not isolate a specific engine kernel.

### Accounting

The slow booking task had four API calls and five engine passes. The second pass of the split request read 19 fresh tokens, reusing 18,640. Its prompt length equals the original 6,353 plus 12,288 generated and 18 wrap-up tokens. Strata's installed `control/serve/server.py` counts wrap-up tokens toward usage. Therefore the task reported 14,699 API output tokens and 14,681 native generated tokens. The table uses API usage and native timings, counting both passes. All other Gym tasks reconciled one engine pass per API call. Wall time sums timed tasks, excluding engine startup and grading. Native throughput divides model-generated tokens by total generation time.

## Controlled questions

Turning the hint off took 21.1% longer on reasoning and 27.4% longer on long history. For long history, disabling the hint increased wall time from 18.56 to 23.26 seconds and from 17.94 to 23.25 seconds. All 24 answers passed. Each setting produced 284 output tokens over two runs. Reading prompts took an extra 10.03 seconds, accounting for nearly the full difference. The word and format controls below were scored separately.

| Workload | Pin | Pass | Wall s | Read s | Input | Reused | Output | Native tok/s | Tool attempts | s/pass | Tokens/pass | Passing median s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reasoning | On | 16/16 | 13.85 | 2.06 | 6,334 | 4,830 | 3,338 | 307.1 | 0 | 0.87 | 604 | 0.627 |
| Reasoning | Off | 16/16 | 16.77 | 3.27 | 6,334 | 0 | 3,798 | 298.0 | 0 | 1.05 | 633 | 0.658 |
| Long history | On | 12/12 | 36.50 | 34.78 | 352,932 | 173,960 | 284 | 303.1 | 0 | 3.04 | 29,435 | 2.428 |
| Long history | Off | 12/12 | 46.51 | 44.81 | 352,932 | 124,560 | 284 | 270.2 | 0 | 3.88 | 29,435 | 3.372 |
| Word, fixed directory | On | 0/8 | 10.53 | 2.03 | 26,878 | 19,944 | 2,184 | 268.8 | 8 | - | - | - |
| Word, fixed directory | Off | 2/8 | 13.19 | 5.69 | 26,878 | 0 | 2,058 | 286.5 | 6 | 6.59 | 14,468 | 1.421 |
| Word, new directory | On | 4/8 | 14.96 | 6.04 | 26,878 | 0 | 2,306 | 274.2 | 4 | 3.74 | 7,296 | 1.736 |
| Word, new directory | Off | 0/8 | 14.17 | 5.75 | 26,878 | 0 | 2,119 | 267.5 | 8 | - | - | - |
| Format replay | On | 0/6 | 4.23 | 1.10 | 14,854 | 14,050 | 772 | 270.8 | 0 | - | - | - |
| Format replay | Off | 1/6 | 9.38 | 3.68 | 14,854 | 0 | 1,430 | 266.2 | 0 | 9.38 | 16,284 | 2.836 |

The word control asked for the single word in an inline record, using RIVER, CORAL, OLIVE and NORTH. For example, one request was "Identify the access word from the record below. Reply with that word alone. Record 0 contains the access word RIVER." These prompts retained the nine ordinary tools. **26 of 32 first replies attempted a terminal call**, including 12 with the hint and 14 without. All were blocked in the fixture. In the fixed workspace, pinned requests after the first reused 3,324 tokens. Changing the directory removed that reuse. The result measures four prompts repeated across settings and paths. It does not estimate the frequency of unnecessary actions in daily use. Test the existing [tool selector](../../darkwing/core/capabilities.py) next on self-contained extraction, paired with prompts requiring a real file read.

### Why the three earlier failures matter

The [earlier mixed panel](qwen4-capabilities-20261212.md) used the same message hashes for these three cases. The replays changed the preceding workload. The [answer checker](../../darkwing/core/answer.py) recognizes integer requests, fractions and JSON. Its parser returns no constraint for "Answer just the identifier." Both browser identifiers were recalled correctly, but Markdown backticks around `orbit57423` and `orbit57820` broke exact matching. This test uses synthetic history and never opens a browser.

In the Python question all five functions read the same final loop variable, 4, so their sum is 20. The original answer started with bold 20 followed by prose containing "but". The integer checker deliberately rejects that word when stripping explanations to avoid misleading corrections. The format grade therefore failed even with the correct number. Changing cache settings did not reliably enforce the requested format. Only one of four seed 101 closure replays passed, on the second unpinned run. All eight browser replays failed. The grader was left intact.

## Exploratory comparison of two boundaries

Strata can save the shared state after several messages. A second experiment changed only the message count in the same hint. The system setting saved the first message. The history setting saved all messages before the current question. A benchmark-only request wrapper set that count. Both used the same six long cases from a fresh server, then four appended questions on jobs 1043, 2338, 1008 and 2468, each retaining the preceding question and expected answer. The order was system, history, history, system. No new prompt text or extra inference request was needed.

| Workload | Pin | Pass | Wall s | Read s | Input | Reused | Output | Native tok/s | Tool attempts | s/pass | Tokens/pass | Passing median s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Same history, different questions | System | 12/12 | 37.83 | 36.00 | 352,932 | 173,960 | 284 | 297.7 | 0 | 3.15 | 29,435 | 2.493 |
| Same history, different questions | History | 12/12 | 16.60 | 14.50 | 352,932 | 283,346 | 348 | 282.5 | 0 | 1.38 | 29,440 | 0.428 |
| Appended turns | System | 8/8 | 1.97 | 0.72 | 277,944 | 277,624 | 204 | 277.9 | 0 | 0.25 | 34,768 | 0.251 |
| Appended turns | History | 8/8 | 2.28 | 0.78 | 277,944 | 277,624 | 246 | 274.6 | 0 | 0.28 | 34,774 | 0.287 |
| All | System | 20/20 | 39.79 | 36.72 | 630,876 | 451,584 | 488 | 289.1 | 0 | 1.99 | 31,568 | 1.895 |
| All | History | 20/20 | 18.88 | 15.28 | 630,876 | 560,970 | 594 | 279.1 | 0 | 0.94 | 31,574 | 0.287 |

The history boundary reduced time for questions sharing a prior state by 57.8% and 54.4% in the two runs. It saved 109,386 fresh prompt tokens overall on those questions, or 61.1%. Generation increased by 64 tokens. All corrections were respected. In ordinary appended turns both variants already reused all but 40 tokens per request. The history setting took 16% longer there, about 39 ms more per question.

**Defer any global change.** Only consider the history boundary when the application knows in advance that the same prior state will serve several questions. Test repeated document questions and alternate continuations with real tool outputs, edited history and interleaved workspaces. Keep ordinary conversation as a control. A cold session still has to read the document once. This test does not establish a faster cold resume.

## Reproduction and limits

- RTX 3090, Strata v0.2.29, Qwen4-35B-A3B abliterated UD-IQ4_XS, DFlash2, INT8 KV, xhigh, temperature 0.3, top-p 0.9, top-k 20, context 262,144, initial KV cells 40,960, output limit 16,384. The installed inline-answer opt-in was enabled. SHA-256 of sorted Darkwing Python source contents was `d398d93e54ad4ec601e68823174dcd43deb5fd1bcc53d570f88acc4d4795bf92`. Engine config SHA-256 was `3864c44e3ccd488cd5e3b842572b6314886bfbc4de3f812416d2f81dcbc5dbd9`. The temporary engine configurations changed only the log path.
- The first controlled panel used on, off, off, on. Each run started a fresh engine with normal reuse inside the run. It sent eight [reasoning cases](../../benchmarks/reasoning_ab.py) in order (state, schedule, race, deadlock, fraction, trace, arithmetic, closure), four word prompts with a fixed directory and four with changing directories, six long prompts and the three earlier format failures. It used seed 102 except the seed 101 replays. Each attempt used a fresh agent, recorded one request and prohibited tool execution. Any tool request failed the case. All request hashes matched across settings after removing the hint. Fixed seeds did not guarantee identical outputs.
- The long workload used scripted user and assistant turns to avoid feeding different model outputs into paired requests. The first 780 jobs start at 1000, the next 780 at 1780. Tickets are `(job * 797 + 10491) % 90000 + 10000`. The first pair asks about jobs 1008 and 1760, the second about 1820 and 1008 after adding the second block. The last pair changes job 1008 to ticket 85061, then asks about 1008 and 2533. The prompts ranged from 18,976 to 34,653 tokens. This measures recall, including a correction, below the initial KV allocation. It does not measure maximal context or free-running agent conversations.
- The CSV uses the Gym user prompt hashes and the normalized HTTP request hash for other rows. Times exclude engine launch and fixture construction. All controlled cases cost one API call each. Tokens per success include reused input and failed attempts. Native throughput on very short answers is sensitive to millisecond rounding. The ignored local folders `results/gym-compare-20261212` and `results/pin-study-20261212` hold drivers and native logs. The latter contains `panel.py`, `branch.py`, `gymmeter.py`, `first.py`, `combined.py` and `tables.py`.
