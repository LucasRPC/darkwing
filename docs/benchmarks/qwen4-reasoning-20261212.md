# Qwen4 reasoning and tool visibility, 12 December 2026

**Keep the current load preset while testing tool visibility.** On self-contained requests, omitting tool definitions from xhigh increased strict passes from 8 to 19 of 24. It kept every baseline pass and cut total time per success from 5.09 to 1.48 seconds. The experiment knew in advance that the answers required no external state. A real router would have to make that judgment.

The decision rule was to preserve passing cases on both runs and reduce time or tokens per success by at least 10%. A change to the default also needs evidence on tasks that depend on tools. See the [measurements for all attempts](qwen4-reasoning-20261212.csv) and [backlog](../../EXPERIMENTS.md).

## Self-contained questions

The [development panel](../../benchmarks/reasoning_ab.py) uses 12 English prompts twice. It covers copying, JSON, sorting, arithmetic, Python execution, probability, scheduling, concurrency and debugging. Each configuration goes first on different tasks. The second run reverses the order within each task. A strict pass requires the requested value and format with zero tool attempts. The fixture blocks tool dispatch and stops after two iterations. An otherwise correct response with Markdown wrapping can fail.

| Configuration | Passes by run | Total | Tool attempts | Input tokens | Generated | Wall s | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Darkwing xhigh | 3 + 5 | 8/24 | 14 | 120,539 | 9,844 | 40.75 | 285.2 |
| Darkwing auto | 6 + 6 | 12/24 | 13 | 110,279 | 8,420 | 34.93 | 280.7 |
| Darkwing high | 8 + 5 | 13/24 | 7 | 99,641 | 5,675 | 26.00 | 284.2 |
| Darkwing xhigh without tool schemas | 10 + 9 | 19/24 | 4 | 37,248 | 6,144 | 28.17 | 295.5 |
| Direct xhigh | 3 + 3 | 6/24 | 0 | 1,454 | 5,925 | 21.97 | 315.0 |

Adaptive chose high 16 times and xhigh eight times on first requests. In the second run, both adaptive and high lost the deadlock case that xhigh passed. High also lost the debugging case. The sample is too small to rank modes for general coding.

Direct xhigh sends only a user message, without Darkwing, tools, extra instructions, retries or answer cleanup. Strata acceleration remains on. Several direct answers contained the correct result with unwanted formatting. This grade measures instruction adherence as well as correctness. Streaming, different context, validation and follow-up calls all affect wall time. Subtracting the two totals would overstate what we know about Python overhead.

In the schema experiment only the outgoing API fields `tools` and `tool_choice` were removed. Darkwing still listed capabilities in its system prompt and retained its tool-call parser. On the race question the model emitted a textual `code_mode` call. Hiding schemas alone cannot enforce a no-tools boundary.

## Recovery

The existing [recovery fixtures](../../benchmarks/repair_ab.py) supplied compacted browser and terminal histories, an actual file read and a confined patch with a fixed checker. Each case ran twice per mode, with paired prompt, system and schema hashes. The runner called `trial` with the same server, overriding the fixture's off and 256-token settings immediately before `agent.run` with the named effort, native sampling and 16,384-token limit. The fixture retained its five-iteration limit and seeds 101 and 102.

| Mode | Passes | Input | Generated | Wall s | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| xhigh | 4/8 | 60,443 | 1,616 | 13.78 | 227.7 |
| auto | 5/8 | 60,685 | 1,683 | 13.17 | 240.9 |

Both modes succeeded on all terminal recall and file reads. All four browser responses recovered the correct identifier with extra backticks and failed the exact-output rule. Only the second adaptive repair passed. All four repair attempts requested four operations outside the fixture's allowed set. This exposes friction under restricted tools. It does not establish the failure rate of unrestricted workspace repairs.

## Costs

The first four columns include the cost of every failure divided across successful attempts. The last column gives medians on passing attempts only, in the same order.

| Configuration | Seconds/pass | Input/pass | Generated/pass | Calls/pass | Passing medians (seconds, input, generated, calls) |
| --- | ---: | ---: | ---: | ---: | --- |
| xhigh | 5.09 | 15,067 | 1,231 | 4.63 | 0.669, 3,116, 99, 1 |
| auto | 2.91 | 9,190 | 702 | 2.83 | 0.622, 3,115, 89.5, 1 |
| high | 2.00 | 7,665 | 437 | 2.38 | 0.619, 3,115, 111, 1 |
| xhigh without schemas | 1.48 | 1,960 | 323 | 1.47 | 0.674, 1,256, 113, 1 |
| direct | 3.66 | 242 | 988 | 4.00 | 0.323, 69, 63.5, 1 |
| recovery xhigh | 3.45 | 15,111 | 404 | 4.50 | 0.824, 4,807.5, 55, 1.5 |
| recovery auto | 2.63 | 12,137 | 337 | 3.60 | 1.057, 6,368, 84, 2 |

## Reproduction and limits

With the managed server already running on port 8084, run `python benchmarks/reasoning_ab.py results/new-panel.jsonl` from the repository in its Python environment. Use a fresh output path. This runs the 120 self-contained attempts. The separate 16 recovery attempts used the fixture settings above. The benchmark never launches or stops a server. No benchmark imports or instructions were added to the runtime.

- RTX 3090, Strata v0.2.29, abliterated Qwen4-35B-A3B UD-IQ4_XS with DFlash2, INT8 KV, 40,960 initial cells, 262,144 context, temperature 0.3, top-p 0.9, top-k 20. The main panel uses the engine's sampling seed policy. Cache state persists across requests. Model loading and agent construction are outside timed turns.
- All 136 attempts completed with no reported API errors. Input and output totals for each attempt matched the corresponding Strata log entries across 190 calls. Decode rate divides generated tokens by summed server generation time. The CSV includes reused input. Blank effort lists mean the recovery fixture did not record per-call effort. Blank denial counts apply to the separate self-contained fixture.
- Base commit `1a2fe5168ff04a7d7d7bf42953f456d941075310` with local changes including output validation and the XS preset. SHA-256 of the concatenated Python files under `darkwing/` in sorted path order was `990337ccbc36536f725b3f91d69b241fbd4a2dbf22d1b9a6b43223b2d2345d4d`.
- SHA-256 for the panel was `57c6c5cd2d5f79952476e94c37ae0345bcad157a7d8a8496d5c4bb8b67a64bf1`, the recovery fixture was `371d269ea3180fbf0e3171bdc3fec604991a160ec9a1a40ff156079d67279927` and the local Strata configuration was `3864c44e3ccd488cd5e3b842572b6314886bfbc4de3f812416d2f81dcbc5dbd9`.
