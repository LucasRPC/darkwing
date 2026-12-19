"""Split-Brain Narrow-Lens Forensic Audit + Adversarial Skeptic Compressor.

Empirically validated in Experiment A v2 (zero domain hints):
- Lifted Strata 125B from 1/7 (14.3%) -> 6/7 (85.7%, +71.4%) on a multi-bug C++/D3D11 crash.
- Lifted Qwen3.8-27B from 1/7 (14.3%) -> 4/7 (57.1%, +42.8%) on the same benchmark.

Architecture (100% domain-agnostic):
  Phase 1   (3 isolated fresh-context micro-lenses):
            1. Causal Runtime Timeline (log/symptom -> exact file:line -> dirty state)
            2. Memory, Pointer Indirection & Resource Save/Restore
            3. Concurrency, Re-entrancy & Lifecycle Races
  Phase 1.5 (1 isolated fresh-context Adversarial Skeptic & Plan Compressor):
            - Verifies every claimed defect against actual source code; prunes false positives.
            - Compresses raw multi-lens prose into a crisp <=2,600-char numbered fix plan
              so 1 cohesive fixer applies all valid fixes cleanly without context bloat.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any, Optional

from darkwing.runtime.adaptive_thinking import build_auxiliary_thinking_kwargs, is_glimmer_model, is_qwen4_model
from darkwing.tools.file_safety import walk_workspace_files

_WITNESS_SKIP_IDENT = frozenset({
    "function", "local", "return", "pcall", "xpcall", "tostring", "tonumber", "ipairs", "pairs",
    "string", "format", "table", "print", "true", "false", "None", "True", "False", "self",
    "super", "len", "str", "int", "float", "bool", "dict", "list", "set", "tuple", "range",
    "enumerate", "isinstance", "getattr", "setattr", "hasattr", "open", "Path", "json", "re",
})

_WITNESS_LIFECYCLE_RE = re.compile(
    r"\b(function\s+Save\b|def\s+save\b|def\s+save_state\b|def\s+save_checkpoint\b|"
    r"SaveIgnores|TRANSIENT_GLOBALS|CHECKPOINT_IGNORES|SERIALIZE_IGNORES|"
    r"DisableWeapons|DisableCombatControls|ToggleControl|set_action_enabled|disable_action|"
    r"reset_stage|reset_modifiers|SHIPPING_BUILD|mode\s*[!=]=\s*['\"](?:production|shipping|development)['\"]|"
    r"if\s+debug\s+keys\s+not\s+available|register_action_hook|add_action_listener)\b",
    re.IGNORECASE,
)

_MODE_GUARD_RE = re.compile(
    r"(SHIPPING_BUILD|DEBUG_ONLY|IS_SHIPPING|not\s+is_shipping|"
    r"mode\s*[!=]=\s*['\"](?:production|shipping|development|debug)['\"]|"
    r"debug\s+keys\s+not\s+available|disabled\s+in\s+(?:shipping|retail|production))",
    re.IGNORECASE,
)

_LIFECYCLE_CONSUMER_RE = re.compile(
    r"\b(SaveIgnores|TRANSIENT_GLOBALS|CHECKPOINT_IGNORES|SERIALIZE_IGNORES|"
    r"def\s+save_state\b|def\s+save_checkpoint\b|function\s+Save\b|"
    r"DisableWeapons|DisableCombatControls|set_action_enabled|disable_action|blocked_actions|"
    r"reset_stage|reset_modifiers)\b",
    re.IGNORECASE,
)

_PROVENANCE_SKIP_CALLS = frozenset({
    "get", "set", "pop", "put", "add", "remove", "append", "extend", "update", "delete",
    "open", "read", "write", "close", "format", "print", "log", "info", "debug", "warn",
    "warning", "error", "exception", "assert", "raise", "split", "join", "strip", "replace",
    "startswith", "endswith", "match", "search", "findall", "sub", "compile", "loads", "dumps",
    "getenv", "environ", "execute", "executemany", "fetchall", "fetchone", "commit", "rollback",
    "route", "header", "status", "send", "recv", "encode", "decode", "encode_utf8", "Path",
})

_TEST_FILE_RE = re.compile(r"(?:^|/)(?:test_[^/]+|[^/]+_test\.[^/]+|[^/]*(?:mock|stub|harness|fake)[^/]*)$", re.IGNORECASE)

_WITNESS_EXTS = (".py", ".lua", ".js", ".ts", ".tsx", ".jsx", ".cpp", ".cc", ".c", ".h", ".hpp", ".go", ".rs")

CONTRACT_SKEPTIC_PROMPT = (
    "You are an adversarial Contract & Lifecycle Auditor inspecting newly written plugin/integration code "
    "against real host codebase witnesses in a FRESH context. Never assume mock tests prove runtime behavior.\n"
    "Audit strictly against 3 universal questions:\n"
    "  1. CALL-SITE WITNESS: For every host function, config option, or key the new code calls, verify "
    "its real signature and effect in the host witnesses. Flag any guessed option, display-only constant, "
    "or unverified key as UNVERIFIED MIRAGE and cite the real host API if shown.\n"
    "  2. LIFECYCLE & SERIALIZATION WITNESS: Check host save/checkpoint/reset/load-order paths against the "
    "new code's globals, state tables, and registrations (e.g. non-serializable globals, overwritten hooks, "
    "modifiers wiped on stage/room transition).\n"
    "  3. MODE & REACHABILITY WITNESS: Check whether hooked triggers/events actually fire in shipping/production "
    "builds and in all required runtime modes without being disabled.\n"
    "Output ONLY undeniable real defects (maximum 8 items, total output under 2,200 characters) citing exact "
    "`file:line` and concrete fix. Do NOT list 'No defect' items. If zero real defects exist, output exactly: ALL_CONTRACTS_VERIFIED."
)

FORENSIC_LENSES: tuple[tuple[str, str], ...] = (
    (
        "Lens 1 — Causal Runtime Timeline",
        (
            "You are a forensic execution-timeline analyst. Do NOT rewrite code yet.\n"
            "Given the runtime/crash log or failure symptom and source files below, map EVERY error, "
            "exception, or timestamped log event chronologically to the exact `file:line` executing at that moment.\n"
            "For every failure event determine:\n"
            "  1. Exact `file:line` and function executing right before/during the event.\n"
            "  2. What hidden exception, unwind, or dirty state that code leaves behind (unfinished begin/end pairs, "
            "corrupted state flags, torn-down objects still referenced by live callbacks).\n"
            "  3. Exact short code quote proving the defect.\n"
            "Be concise, surgical, and ONLY report concrete causal defects backed by exact `file:line` quotes."
        ),
    ),
    (
        "Lens 2 — Memory, Pointer Indirection & Resource Save/Restore",
        (
            "You are a forensic memory, pointer, and resource-ownership auditor. Ignore style and unrelated logic.\n"
            "Audit ONLY these 4 mechanical bug classes line by line:\n"
            "  1. Raw pointer / function-pointer casts, offset math, & indirection levels (is an address treated "
            "as a callable or value without dereferencing, or off-by-one framing/slicing?).\n"
            "  2. Unsafe memory-probing / address-validation / parsing APIs that can raise faults, unwind stacks, "
            "or silently corrupt data inside critical paths.\n"
            "  3. Resource / state save-and-restore symmetry (whenever graphics/OS/DB/lock state is bound or "
            "overwritten, is EVERY paired object/view/refcount saved, restored, and released on all exit paths?).\n"
            "  4. Object destruction / release ordering relative to installing live hooks or publishing globals.\n"
            "Report ONLY concrete defects with exact `file:line` and short code quotes."
        ),
    ),
    (
        "Lens 3 — Concurrency, Re-entrancy & Lifecycle Races",
        (
            "You are a forensic concurrency, re-entrancy, and lifecycle-race auditor. Ignore style.\n"
            "Audit ONLY these 3 mechanical bug classes line by line:\n"
            "  1. Races between initialization/teardown threads and live callback/worker threads (can a hook or "
            "handler fire while setup is still creating/destroying temporary objects, initializing locks, or patching tables?).\n"
            "  2. Same-thread re-entrancy & lock-ordering deadlocks (missing thread-local re-entrancy guard or "
            "inconsistent multi-lock acquisition order).\n"
            "  3. Exception/early-exit state corruption (if an exception or early return fires mid-operation between "
            "begin/end or lock/unlock pairs, are state flags, locks, or frame scopes left permanently broken?).\n"
            "Report ONLY concrete defects with exact `file:line` and short code quotes."
        ),
    ),
)

SKEPTIC_COMPRESSOR_PROMPT = (
    "You are an Adversarial Principal Systems Engineer reviewing 3 raw forensic audit reports against the actual source code.\n"
    "Your job is STRICTLY TWO THINGS:\n"
    "  1. FACT-CHECK & PRUNE: Verify every claimed defect against the actual source code. REJECT any false positive, "
    "hallucinated API signature (do NOT invent wrong argument counts for standard OS/SDK methods that already compile cleanly!), "
    "or purely speculative/cosmetic issue. Keep ONLY undeniable, concrete runtime bugs.\n"
    "  2. COMPRESS INTO A SURGICAL FIX PLAN: Deduplicate overlapping items across the 3 lenses and output a TIGHT numbered list "
    "(maximum 8 items, total output under 2,600 characters).\n"
    "Format EVERY item strictly as:\n"
    "  N. [file:line] DEFECT: <1-sentence concrete bug> | FIX: <1-sentence exact minimal code change>\n"
    "No tables, no long code blocks, no preamble, no epilogue. Every single real crash/race/pointer/resource/re-entrancy/probing defect MUST survive."
)


def _read_numbered(path: Path, max_chars: int = 24_000) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if len(raw) > max_chars:
        raw = raw[:max_chars] + "\n... [truncated]"
    return "\n".join(f"{i + 1:4d}: {ln}" for i, ln in enumerate(raw.splitlines()))


def _resolve_file(cwd: str, rel_or_abs: str) -> Optional[Path]:
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = Path(cwd) / p
    return p if p.is_file() else None


def _chat_pass(
    client: Any,
    model: str,
    system_prompt: str,
    user_content: str,
    *,
    max_tokens: int = 4096,
    reasoning_budget: int = 2048,
) -> tuple[str, float]:
    t0 = time.monotonic()
    # Always guarantee >=2K answer headroom above reasoning_budget so thinking never starves output!
    safe_max = max(int(max_tokens), int(reasoning_budget) + 2048)
    if is_qwen4_model(model) or is_glimmer_model(model):
        safe_max = max(safe_max, 8192)
    req: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": safe_max,
        "temperature": 0.1,
    }
    eb = build_auxiliary_thinking_kwargs(
        model,
        enable_thinking=True,
        effort="high",
        reasoning_budget=int(reasoning_budget),
    )
    if eb:
        req["extra_body"] = eb
    resp = client.chat.completions.create(**req)
    content = ""
    if resp and getattr(resp, "choices", None):
        content = str(resp.choices[0].message.content or "").strip()
    return content, round(time.monotonic() - t0, 1)


def run_forensic_audit(
    *,
    client: Any,
    model: str,
    cwd: str,
    files: list[str],
    symptom_or_log: str = "",
    log_file: str = "",
    reasoning_budget: int = 2048,
) -> dict[str, Any]:
    """Run 3 isolated narrow forensic lenses + Adversarial Skeptic Compressor on target files."""
    if client is None:
        return {"ok": False, "error": "No LLM client configured for forensic_audit."}

    sections: list[str] = []
    if log_file.strip():
        lp = _resolve_file(cwd, log_file.strip())
        if lp is not None:
            log_text = lp.read_text(encoding="utf-8", errors="replace")[-8000:]
            sections.append(f"=== {log_file.strip()} ===\n{log_text}")
    if symptom_or_log.strip():
        sections.append(f"=== Runtime Symptom / Crash Log ===\n{symptom_or_log.strip()[:8000]}")

    loaded_files: list[str] = []
    for f in files[:6]:
        fp = _resolve_file(cwd, str(f).strip())
        if fp is not None:
            sections.append(f"=== {f} ===\n{_read_numbered(fp)}")
            loaded_files.append(str(f))

    if not loaded_files:
        return {"ok": False, "error": f"None of the requested files could be read: {files}"}

    dossier_input = "\n\n".join(sections)
    t_total = time.monotonic()

    lens_outputs: dict[str, str] = {}
    lens_times: dict[str, float] = {}
    for title, sys_prompt in FORENSIC_LENSES:
        txt, dt = _chat_pass(
            client,
            model,
            sys_prompt,
            dossier_input,
            max_tokens=3584,
            reasoning_budget=reasoning_budget,
        )
        lens_outputs[title] = txt
        lens_times[title] = dt

    raw_dossier = "\n\n".join(f"### {title}\n{txt}" for title, txt in lens_outputs.items() if txt)
    skeptic_input = (
        dossier_input
        + "\n\n=== RAW 3-LENS AUDIT REPORTS (FACT-CHECK & COMPRESS) ===\n"
        + raw_dossier
    )
    verified_plan, skeptic_dt = _chat_pass(
        client,
        model,
        SKEPTIC_COMPRESSOR_PROMPT,
        skeptic_input,
        max_tokens=4096,
        reasoning_budget=reasoning_budget,
    )

    return {
        "ok": True,
        "files_audited": loaded_files,
        "verified_fix_plan": verified_plan or raw_dossier[:2600],
        "raw_dossier_chars": len(raw_dossier),
        "verified_plan_chars": len(verified_plan),
        "lens_times_s": lens_times,
        "skeptic_time_s": skeptic_dt,
        "total_elapsed_s": round(time.monotonic() - t_total, 1),
    }


def gather_contract_witnesses(
    *,
    host_dir: Path,
    target_paths: list[Path],
    max_chars: int = 12_000,
    max_files_scanned: int = 250,
) -> tuple[str, int]:
    """Deterministically gather real call-site & host-lifecycle witnesses across a host repo (<1s)."""
    combined_src = "\n".join(p.read_text(encoding="utf-8", errors="replace")[:20_000] for p in target_paths)
    calls = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{3,})\s*[\(\{]", combined_src)) - _WITNESS_SKIP_IDENT
    lits = set(re.findall(r"[\"']([A-Za-z_][A-Za-z0-9_]{3,28})[\"']", combined_src)) - _WITNESS_SKIP_IDENT

    target_resolved = {p.resolve() for p in target_paths}
    def_re = (
        re.compile(
            r"^\s*(?:async\s+)?(?:def|local\s+function|function)\s+("
            + "|".join(re.escape(c) for c in sorted(calls)[:80])
            + r")\b"
        )
        if calls
        else None
    )
    top_lits = sorted(lits)[:25]

    blocks: list[str] = []
    scanned = 0
    matched_files: list[str] = []
    if host_dir.is_dir():
        for p in walk_workspace_files(host_dir, exts=_WITNESS_EXTS, max_files=max_files_scanned + len(target_resolved) + 20):
            if scanned >= max_files_scanned:
                break
            if p.resolve() in target_resolved:
                continue
            rel = str(p.relative_to(host_dir)).replace("\\", "/")
            if any(part.startswith(".") for part in p.relative_to(host_dir).parts):
                continue
            scanned += 1
            try:
                lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            keep: set[int] = set()
            for i, ln in enumerate(lines):
                if def_re is not None and def_re.search(ln):
                    keep.update(range(max(0, i - 1), min(len(lines), i + 10)))
                elif _WITNESS_LIFECYCLE_RE.search(ln):
                    keep.update(range(max(0, i - 1), min(len(lines), i + 8)))
                elif top_lits and len(keep) < 28 and any((f'"{k}"' in ln or f"'{k}'" in ln) for k in top_lits):
                    keep.update(range(max(0, i), min(len(lines), i + 2)))
            if keep:
                matched_files.append(rel)
                blk = [f"=== {rel} ==="]
                prev = -10
                for idx in sorted(keep)[:40]:
                    if idx > prev + 1 and prev >= 0:
                        blk.append("  ...")
                    blk.append(f"L{idx + 1}: {lines[idx][:180]}")
                    prev = idx
                blocks.append("\n".join(blk))

    body = "\n\n".join(blocks)
    if len(body) > max_chars:
        body = body[:max_chars] + "\n...[truncated witnesses]"
    header = f"Scanned {scanned} host files in `{host_dir}`; witness matches ({len(matched_files)}): {', '.join(matched_files[:20])}"
    return f"{header}\n\n{body}", scanned


def run_contract_audit(
    *,
    client: Any,
    model: str,
    cwd: str,
    files: list[str],
    host_dir: str = "",
    symptom_or_log: str = "",
    reasoning_budget: int = 1536,
) -> dict[str, Any]:
    """On-demand Anti-Mirage Gate: Deterministic Symbol-Witness Gatherer + 1 Fresh-Context Skeptic pass."""
    if client is None:
        return {"ok": False, "error": "No LLM client configured for forensic_audit."}

    target_paths: list[Path] = []
    loaded_files: list[str] = []
    target_blocks: list[str] = []
    for f in files[:4]:
        fp = _resolve_file(cwd, str(f).strip())
        if fp is not None:
            target_paths.append(fp)
            loaded_files.append(str(f))
            target_blocks.append(f"=== {f} ===\n{_read_numbered(fp, max_chars=18_000)}")
    if not target_paths:
        return {"ok": False, "error": f"None of the requested files could be read: {files}"}

    hdir = Path(host_dir.strip()) if host_dir.strip() else Path(cwd)
    if not hdir.is_absolute():
        hdir = Path(cwd) / hdir

    t_total = time.monotonic()
    witnesses, scanned = gather_contract_witnesses(host_dir=hdir, target_paths=target_paths)
    user_parts = ["## NEW INTEGRATION / PLUGIN FILES\n" + "\n\n".join(target_blocks)]
    if symptom_or_log.strip():
        user_parts.append("## EXTRA CONTEXT / SYMPTOM\n" + symptom_or_log.strip()[:3000])
    user_parts.append("## DETERMINISTIC HOST CODEBASE WITNESSES\n" + witnesses)

    verified_plan, skeptic_dt = _chat_pass(
        client,
        model,
        CONTRACT_SKEPTIC_PROMPT,
        "\n\n".join(user_parts),
        max_tokens=4096,
        reasoning_budget=reasoning_budget,
    )
    return {
        "ok": True,
        "mode": "contract",
        "files_audited": loaded_files,
        "host_dir": str(hdir),
        "host_files_scanned": scanned,
        "witness_chars": len(witnesses),
        "verified_fix_plan": verified_plan,
        "skeptic_time_s": skeptic_dt,
        "total_elapsed_s": round(time.monotonic() - t_total, 1),
    }


def forensic_audit_tool(
    *,
    client: Any,
    model: str,
    cwd: str,
    files: list[str],
    symptom_or_log: str = "",
    log_file: str = "",
    mode: str = "crash",
    host_dir: str = "",
) -> str:
    """JSON tool wrapper for ToolRegistry."""
    try:
        if str(mode or "crash").strip().lower() == "contract":
            res = run_contract_audit(
                client=client,
                model=model,
                cwd=cwd,
                files=files,
                host_dir=host_dir,
                symptom_or_log=symptom_or_log,
            )
        else:
            res = run_forensic_audit(
                client=client,
                model=model,
                cwd=cwd,
                files=files,
                symptom_or_log=symptom_or_log,
                log_file=log_file,
            )
        return json.dumps(res, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"forensic_audit failed: {exc}"})


# ---------------------------------------------------------------------------
# Exp I — Harmonized Zero-LLM Host Provenance Linker (<30ms at write time)
# ---------------------------------------------------------------------------

_DEF_LINE_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:def|function|local\s+function|fn)\s+([A-Za-z_][A-Za-z0-9_]{2,})\b"
)
_CALL_STR_ARG_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]{3,})\s*\(\s*(?:[A-Za-z_][A-Za-z0-9_.]*\s*,\s*)?[\"']([A-Za-z0-9_:-]{2,32})[\"']"
)
_BARE_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{3,})\s*\(")
_STUB_ASSIGN_RE = re.compile(
    r"\b(?:env|stub|mock|host|globals_tbl|sandbox|api_stub)\s*\[\s*[\"']([A-Za-z_][A-Za-z0-9_]{3,})[\"']\s*\]\s*="
)
_MOCK_FN_DEF_RE = re.compile(r"^\s*(?:def|function|local\s+function)\s+(?:mock|fake|stub)_([A-Za-z_][A-Za-z0-9_]{3,})\b")
_MONKEYPATCH_RE = re.compile(r"setattr\s*\([^,]+,\s*[\"']([A-Za-z_][A-Za-z0-9_]{3,})[\"']")

_PROVENANCE_CACHE: dict[str, tuple[float, int, dict[str, Any]]] = {}


def _is_test_or_mock_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    if _TEST_FILE_RE.search(norm):
        return True
    parts = [p.lower() for p in norm.split("/")]
    return any(p in ("tests", "test", "__tests__", "mocks", "fixtures") for p in parts[:-1])


def _build_host_provenance_index(
    cwd: Path,
    *,
    exclude_rel: str = "",
    max_files: int = 250,
) -> dict[str, Any]:
    """Build or reuse a lightweight host symbol/call-site/lifecycle index (<30ms)."""
    root = cwd.resolve()
    code_files: list[tuple[str, Path, float]] = []
    max_mtime = 0.0
    if not root.is_dir():
        return {"file_count": 0}

    for p in walk_workspace_files(root, exts=_WITNESS_EXTS, max_files=max_files * 3):
        if len(code_files) >= max_files:
            break
        try:
            rel_parts = p.relative_to(root).parts
            if any(part.startswith(".") for part in rel_parts):
                continue
            rel = "/".join(rel_parts)
            mt = p.stat().st_mtime
        except OSError:
            continue
        if _is_test_or_mock_path(rel):
            continue
        code_files.append((rel, p, mt))
        if mt > max_mtime:
            max_mtime = mt

    cache_key = str(root)
    cached = _PROVENANCE_CACHE.get(cache_key)
    if cached and cached[0] == max_mtime and cached[1] == len(code_files):
        return cached[2]

    host_defs: dict[str, tuple[str, int]] = {}
    def_file_texts: dict[str, str] = {}
    mode_guarded_defs: dict[str, tuple[str, int, str]] = {}
    host_call_literals: dict[str, dict[str, set[str]]] = {}
    lifecycle_files: dict[str, str] = {}

    for rel, p, _ in code_files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        def_file_texts[rel] = txt
        lines = txt.splitlines()
        for i, ln in enumerate(lines):
            dm = _DEF_LINE_RE.match(ln)
            if dm:
                fn_name = dm.group(1)
                if fn_name not in _WITNESS_SKIP_IDENT and fn_name not in _PROVENANCE_SKIP_CALLS:
                    host_defs.setdefault(fn_name, (rel, i + 1))
                    # Check function body window (next 18 lines) for shipping/debug build guards
                    window = "\n".join(lines[i : min(len(lines), i + 18)])
                    gm = _MODE_GUARD_RE.search(window)
                    if gm:
                        mode_guarded_defs[fn_name] = (rel, i + 1, gm.group(0).strip())
            if rel not in lifecycle_files:
                lm = _LIFECYCLE_CONSUMER_RE.search(ln)
                if lm:
                    lifecycle_files[rel] = f"{rel}:{i + 1} ({lm.group(0).strip()})"
        for cm in _CALL_STR_ARG_RE.finditer(txt):
            fn_name, lit = cm.group(1), cm.group(2)
            if fn_name in _WITNESS_SKIP_IDENT or fn_name in _PROVENANCE_SKIP_CALLS:
                continue
            host_call_literals.setdefault(fn_name, {}).setdefault(rel, set()).add(lit)

    idx = {
        "file_count": len(code_files),
        "host_defs": host_defs,
        "def_file_texts": def_file_texts,
        "mode_guarded_defs": mode_guarded_defs,
        "host_call_literals": host_call_literals,
        "lifecycle_files": lifecycle_files,
    }
    if len(_PROVENANCE_CACHE) >= 8 and cache_key not in _PROVENANCE_CACHE:
        _PROVENANCE_CACHE.pop(next(iter(_PROVENANCE_CACHE)), None)
    _PROVENANCE_CACHE[cache_key] = (max_mtime, len(code_files), idx)
    return idx


def check_workspace_write_provenance(cwd: str, file_path: str, read_files: set[str]) -> list[dict[str, str]] | None:
    """Read only a supported source file within this project after a reported edit."""
    path = Path(cwd) / file_path
    if path.suffix.lower() not in _WITNESS_EXTS:
        return None
    try:
        path = path.resolve()
        if not path.is_relative_to(Path(cwd).resolve()) or not path.is_file():
            return None
        content = path.read_text(encoding="utf-8", errors="ignore")
        return check_write_provenance(cwd=cwd, file_path=file_path, content=content, read_files=read_files)
    except (OSError, RuntimeError, ValueError):
        return None


def check_write_provenance(
    *,
    cwd: str,
    file_path: str,
    content: str,
    read_files: set[str],
    min_host_files: int = 4,
) -> list[dict[str, str]]:
    """Deterministic <30ms write-time host provenance check.

    Returns structured warnings (empty list when clean or on small/standalone projects):
      - kind: UNWITNESSED_KEY | MODE_GUARDED_API | UNWITNESSED_MOCK | UNREAD_LIFECYCLE
      - target: normalized host file or symbol
      - message: concise 1-line warning for tool feedback
    """
    if not file_path or not content:
        return []
    p = Path(file_path)
    if p.suffix.lower() not in _WITNESS_EXTS:
        return []

    root = Path(cwd).resolve()
    try:
        rel = str((p if p.is_absolute() else (root / p)).resolve().relative_to(root)).replace("\\", "/")
    except Exception:
        rel = file_path.replace("\\", "/").lstrip("./")

    idx = _build_host_provenance_index(root)
    if int(idx.get("file_count", 0)) < min_host_files:
        return []

    host_defs: dict[str, tuple[str, int]] = idx["host_defs"]
    def_file_texts: dict[str, str] = idx["def_file_texts"]
    mode_guarded_defs: dict[str, tuple[str, int, str]] = idx["mode_guarded_defs"]
    host_call_literals: dict[str, dict[str, set[str]]] = idx["host_call_literals"]
    lifecycle_files: dict[str, str] = idx["lifecycle_files"]

    is_test = _is_test_or_mock_path(rel)
    norm_reads = {r.replace("\\", "/").lstrip("./") for r in read_files}
    warnings: list[dict[str, str]] = []
    seen_msgs: set[str] = set()

    def _add(kind: str, target: str, msg: str) -> None:
        if msg not in seen_msgs and len(warnings) < 5:
            seen_msgs.add(msg)
            warnings.append({"kind": kind, "target": target, "message": msg})

    # 1) Unwitnessed Mock Stub Check (Witness-Locked Mocks)
    if is_test:
        stubbed: set[str] = set()
        for m in _STUB_ASSIGN_RE.finditer(content):
            stubbed.add(m.group(1))
        for m in _MOCK_FN_DEF_RE.finditer(content):
            stubbed.add(m.group(1))
        for m in _MONKEYPATCH_RE.finditer(content):
            stubbed.add(m.group(1))
        for sym in sorted(stubbed):
            if sym in _WITNESS_SKIP_IDENT or sym in _PROVENANCE_SKIP_CALLS:
                continue
            if sym not in host_defs:
                _add(
                    "UNWITNESSED_MOCK",
                    sym,
                    f"UNWITNESSED_MOCK: stubbing `{sym}` in `{rel}`, which is not defined in host codebase — verify real host API before trusting mock pass.",
                )
        return warnings

    # 2) Unwitnessed Host String-Key Check (e.g. award_currency("gold") when host only defines "shards"/"obols")
    for m in _CALL_STR_ARG_RE.finditer(content):
        fn_name, lit = m.group(1), m.group(2)
        if fn_name in _WITNESS_SKIP_IDENT or fn_name in _PROVENANCE_SKIP_CALLS:
            continue
        def_loc = host_defs.get(fn_name)
        if not def_loc or def_loc[0] == rel:
            continue
        by_file = host_call_literals.get(fn_name, {})
        witnessed_lits = {x for src_rel, lits in by_file.items() if src_rel != rel for x in lits}
        def_txt = def_file_texts.get(def_loc[0], "")
        if witnessed_lits and lit not in witnessed_lits and (f'"{lit}"' not in def_txt and f"'{lit}'" not in def_txt):
            sample = ", ".join(repr(x) for x in sorted(witnessed_lits)[:5])
            _add(
                "UNWITNESSED_KEY",
                f"{fn_name}:{lit}",
                f"UNWITNESSED_KEY: `{fn_name}({lit!r})` never appears in host `{def_loc[0]}:{def_loc[1]}`; host witnesses only: [{sample}].",
            )

    # 3) Build / Shipping-Mode Guarded API Check
    called_fns = {
        m.group(1)
        for m in _BARE_CALL_RE.finditer(content)
        if m.group(1) not in _WITNESS_SKIP_IDENT and m.group(1) not in _PROVENANCE_SKIP_CALLS
    }
    for fn_name in sorted(called_fns):
        guard = mode_guarded_defs.get(fn_name)
        if guard and guard[0] != rel:
            g_file, g_line, g_token = guard
            _add(
                "MODE_GUARDED_API",
                f"{g_file}:{fn_name}",
                f"MODE_GUARDED_API: `{fn_name}()` is gated by `{g_token}` at `{g_file}:{g_line}` — verify shipping/production reachability.",
            )

    # 4) Unread Host Lifecycle / Serialization Consumer Check
    unread_lc = [
        (lc_rel, desc)
        for lc_rel, desc in sorted(lifecycle_files.items())
        if lc_rel != rel and lc_rel not in norm_reads and Path(lc_rel).name not in {Path(r).name for r in norm_reads}
    ]
    if unread_lc:
        for lc_rel, desc in unread_lc[:3]:
            _add(
                "UNREAD_LIFECYCLE",
                lc_rel,
                f"UNREAD_LIFECYCLE: host lifecycle/guard file `{desc}` has not been read yet — inspect before finishing.",
            )

    return warnings

