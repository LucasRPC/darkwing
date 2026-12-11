# Darkwing harness audit

Windows desktop environment, Python 3.12.10, 11 December 2026. The reference is [LucasRPC/darkwing at bc8e426](https://github.com/LucasRPC/darkwing/tree/bc8e426c19fe7f273105df3feff4c724c9f3dd57). The control used the same Python sources as that revision.

## What changed for users

- The header identifies the selected model independently of installed engines. It shows the workspace, branch, context window, output limit and routing mode. At widths below 64 columns it hides secondary hardware and project details. Use `/status` for the full view.
- The `dw >` prompt keeps keyboard controls. Use `/help` for grouped commands, `/load` for installed engines and `/trace` for tool receipts. The bottom line budgets terminal cells, including wide characters. A model on a custom endpoint no longer appears as an offline local engine.
- Headless runs keep answers on stdout. Invalid prompts and limits return exit code 2 before setup. A failed transcript export returns 1 and preserves the answer. Session persistence warnings go to stderr and are recorded in the trajectory.
- The project version remains 2.1.3. This change does not include a package release.

## Measured latency

The two runs used the same interpreter and benchmark script with piped stdin. Each number is the median of seven samples after one warm-up. The control ran first using the unchanged mirror, followed by the updated checkout. The working trees and background load differed. Git times in particular depend on repository state. These are component timings.

| Operation | Before, ms | After, ms | Speedup |
| --- | ---: | ---: | ---: |
| Fresh Python process through CLI help | 1119.147 | 145.913 | 7.7x |
| Refresh four idle engine states | 1024.629 | 1.212 | 845x |
| Read branch and dirty paths | 44.944 | 21.606 | 2.1x |
| Build 1,000 toolbars at width 90 | 34.882 | 3.002 | 11.6x |
| Assemble a tool argument from 20,000 fragments | 49.865 | 10.283 | 4.8x |

The idle result is specific to Windows with no managed engine listening. The original Qwen3.5 probe waited on a closed port. Each refresh now takes one initial TCP snapshot. Active and owned engines still perform their live checks. An earlier run under a restricted process token measured 44.8 ms for the updated idle check. The argument benchmark supplies prebuilt deltas in memory. Neither benchmark measures model decode speed.

Run from the repository root with the project environment active.

```powershell
python -m benchmarks.cli_latency
python -m ruff check darkwing tests benchmarks/cli_latency.py
python -m pytest -q -n 4 --dist worksteal tests -rs --tb=short
```

## Findings addressed

| Area | Failure or cost | Change and evidence |
| --- | --- | --- |
| CLI entry | Help eagerly initialized provider SDKs and terminal libraries. Empty input could enter interactive setup. | Delay imports and validate input before creating user state. Subprocess tests check modules, output and exit codes. |
| Engine supervision | Repeated idle probes and missing Qwen3.5 preflight dominated startup. Engine defaults overwrote explicit limits. | Share the idle snapshot within one poll, keep ownership checks live, preserve requested ceilings and zero output limits. |
| Backend switching | Client creation could fail after closing the working client and modifying its settings. | Build a candidate first. Commit settings and reset context accounting after successful construction. Discard previous explicit credentials and profile on destination changes. |
| Discovery | Ollama metadata calls ran serially. A directory with multiple models was rescanned for each projector check. | Use up to four concurrent metadata requests in input order and cache projector presence only during one scan. A barrier test checks overlap. |
| Agent streaming | Growing tool strings incurred repeated copying. Some exception paths left the stream open. | Append fragments by tool index, join once and close on every exit. A loopback server splits tool names, arguments and inline reasoning across SSE events. |
| Rendering | Full output was rejoined on each redraw. Toolbar HTML was reparsed on every keypress. Redirected output could crash on Windows. | Keep bounded previews separately from the complete response, avoid duplicate Markdown refreshes and use literal formatted fragments. Check both input and output terminals. |
| Tool feedback | Timing annotations prevented JSON parsing and made failed commands look successful. A request for verification was displayed as successful verification. | Decode the first receipt in CLI and web events. Present verification requests accurately. Tests cover nonzero exit codes with appended timing text. |
| Search and attachments | Whole-file prefiltering skipped line anchors. Inline attachment reads loaded entire files. Some display paths missed the read tool's redaction rules. | Search regexes by line, retain a literal prefilter, cap attachment reads at 4,001 bytes and redact snippets before truncation. Large attachments carry path and size. |
| Git and history | Two Git commands were used for one snapshot. Quoted names and renames were ambiguous. Completion could follow the original workspace after resume. | Use one NUL-delimited porcelain command with optional locks disabled, cover a Unicode rename and resolve completions against the active agent workspace. |
| Durability | A single predictable temporary path was shared by checkpoint writers. Final writes truncated the destination in place. Session errors were swallowed. | Publish through unique sibling files with atomic replacement. A failed replacement preserves the previous checkpoint. Surface conflicts and persistence failures. |

## Verification boundaries

The original suite passed 373 tests. The updated suite passed 398 tests, including 25 new cases. One POSIX metadata check was skipped on Windows. The tests exercise CLI subprocesses, prompt-toolkit input, HTTP streaming and ordinary responses, HTTP failures, web events, profile changes, engine ownership, patch recovery, compaction, memory, session concurrency and packaging.

A live local Qwen3.5 9B run read a temporary file via `read_file` and returned the exact value `TULIP-7362`. The saved transcript shows two model calls, one tool result, completion in 18.67 seconds of agent time and exit code 0. The engine returned to off. Concurrent GPU use and startup time make this unsuitable as an inference benchmark. The live check occurred during development. Final validation used the repeatable suite. The local checks excluded cloud inference, live Qwen4 and Flash comparisons, and Linux.

Chromium at 1440 × 900 and 390 × 844 opened `http://127.0.0.1:64178/` against an isolated Uvicorn server. A test database contained the completed local transcript. Both viewports resumed the saved session, reloaded, resumed again and displayed the expected answer. The browser accepted a draft. No console errors, page exceptions or unexpected HTTP errors occurred. Separate API checks returned 200 for status, resume and new session, and 422 for a malformed resume request. Synthetic presentation events verified failed-tool styling and the save warning. The server was shut down. The browser checks used an isolated test workspace.

## Remaining weaknesses and follow-up tests

These findings come from source inspection unless an observation is explicitly noted. Priority reflects likely user impact.

| Priority | Location | Remaining issue and next verification |
| --- | --- | --- |
| High | `web/server.py` chat worker | Each request creates a daemon thread before taking the shared run lock. The originating event queue is unbounded. A slow reader can retain many events. Exercise disconnects and overlapping turns before introducing bounded admission, coalescing and an explicit busy response. |
| High | `web/server.py` event subscribers | Peer queues drop messages when full. A missed final event can leave a tab showing a busy state. Test a paused tab with more than 2,048 events, then resynchronize it from a final snapshot. |
| High | `core/agent.py` turn loop | The wall budget informs progress and prompts. It does not enforce a hard deadline covering blocked provider calls, retries or tools. Test a deliberately stalled local fixture with cancellation during the first byte, tool wait and retry backoff. |
| High | `runtime/local_qwen.py` engine coordination | Ownership records and switch locks depend on the Darkwing home. Independent runtimes can compete for memory. This happened during the live test. Coordinate GPU allocation across launchers without stopping unrelated processes. |
| High | `tools/search_tool.py` | The scan deadline covers enumeration. A costly regex can still occupy the matching phase, and skipped oversized files reduce coverage. Add bounded matching and explicit incomplete-result counts, keeping pagination order stable. |
| Medium | `core/sessions.py` and `core/trajectory.py` | Prefix comparison and checkpoint serialization revisit earlier messages. Long sessions and embedded images amplify disk writes. Measure bytes written and lock duration across 100, 500 and 1,000 calls before changing recovery semantics. Atomic replacement alone provides no power-loss durability guarantee. |
| Medium | `core/agent.py` image input | Image encoding reads complete files and creates base64 copies. Large batches can inflate memory, prompts and transcripts. Add configurable byte and pixel budgets with clear feedback. |
| Medium | `runtime/llamacpp_guard.py` | Exact admission can fetch props, apply the template and tokenize on each turn. Measure with a warm real server. Cache only stable metadata with invalidation on engine changes. |
| Medium | `cli/main.py` and `cli/ui.py` | The touched-files summary compares Git status codes. Further edits to an already modified file can retain the same code. Treat the ribbon as a hint and use the diff and edit receipts for review. |
| Medium | Provider selection | Environment, profile and explicit endpoint overrides interact. Test each combination with dummy values on isolated endpoints. The backend switch fix covers the live agent transition only. |
| Medium | Web history | The browser walkthrough showed the automatic workspace map in a resumed user message. Store display text separately from inference context so history can show the original request without losing provenance. |
| Medium | Field coverage | Static engine speed estimates depend on GPU, context and concurrent jobs. Benchmark comparable cold and warm prompts on each target with identical settings, measuring time to first token, total time, exact outcomes and peak memory. |

The review focuses on reliability, performance and usability. No finite suite establishes the absence of other defects.
