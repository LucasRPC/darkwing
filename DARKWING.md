# DARKWING.md — Darkwing

Project context automatically loaded by Darkwing at session start. Edit freely to teach Darkwing repo-specific rules.

## Stack & Verification
- **Stack:** Python 3.11+
- **Git branch:** `main`
- **Test command:** `pytest -q`
- **Lint command:** `ruff check darkwing tests`

## Workspace Layout
- `benchmarks/`
- `darkwing/`
- `results/`
- `skills/`
- `tests/`
- `pyproject.toml`
- `README.md`
- `Start-Darkwing-Web.cmd`
- `Start-Darkwing.cmd`

## Project Rules & Notes
- Prefer minimal, atomic edits (`patch`) and verify with the test command above before finishing.
- Do not modify existing test assertions unless explicitly requested.
- Add any repo-specific architecture notes, env vars, or gotchas below:
