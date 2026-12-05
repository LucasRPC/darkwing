---
name: prompt-sharpen
description: Rewrite terse or under-specified coding prompts into tight, workspace-grounded engineering contracts for local Qwen.
---

# Prompt Sharpen

When a request is brief or ambiguous:

1. Anchor immediately to actual files and symbols using `search_files(target='outline'|'symbols')` or `read_file`.
2. Keep changes minimal and atomic (`patch` with `edits[]` or `mode='patch'`).
3. Fix any inline post-edit diagnostics immediately before running tests.
4. Verify with the narrowest deterministic test (`pytest`, `TestClient`, or `python -c`) and **stop as soon as verification passes** — do not launch redundant live HTTP/uvicorn servers.
5. Summarize exact modified files and test results concisely.
