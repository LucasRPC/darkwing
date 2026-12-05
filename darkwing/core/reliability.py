"""Anthropic-style Diff-Filtered Reliability Checklist ("incidents as evals").

Instead of bloating every prompt with 40 generic rules, Darkwing stores concrete
historical failure checks and dynamically injects ONLY the 3-6 checks whose
file extensions or diff patterns match the current code change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Optional

from darkwing.config import _dump_yaml_text, _load_yaml_text, get_darkwing_home


@dataclass(frozen=True)
class ReliabilityCheck:
    id: str
    rule: str
    severity: str = "BUG"  # CRITICAL or BUG (never NIT)
    file_exts: tuple[str, ...] = ()
    patterns: tuple[str, ...] = ()
    always: bool = False


DEFAULT_RELIABILITY_CHECKS: tuple[ReliabilityCheck, ...] = (
    ReliabilityCheck(
        id="no-handrolled-x64-decoder-or-rel32",
        severity="CRITICAL",
        file_exts=(".cpp", ".c", ".cc", ".h", ".hpp"),
        patterns=(r"VirtualProtect", r"0xE9", r"trampoline", r"SafePatchSize", r"FF\s*25", r"InlineHook"),
        rule=(
            "Never hand-roll an x86-64 instruction-length decoder or unchecked 32-bit 0xE9 relative jump on x64 "
            "(>2 GB displacement overflows and toy decoders slice REX/multi-byte prologues). Use a vetted library "
            "(MinHook/Detours) or a simple COM vtable swap, and never call the patched target recursively instead of a trampoline."
        ),
    ),
    ReliabilityCheck(
        id="com-vtable-inheritance-index",
        severity="CRITICAL",
        file_exts=(".cpp", ".c", ".cc", ".h", ".hpp"),
        patterns=(r"IDXGISwapChain", r"ID3D11", r"vtable", r"vtbl"),
        rule=(
            "Verify the FULL COM parent inheritance chain against the actual SDK header before indexing a vtable: "
            "IDXGISwapChain inherits IUnknown(0-2) + IDXGIObject(3-6) + IDXGIDeviceSubObject(7: GetDevice), "
            "so Present is [8], GetBuffer is [9], GetDesc is [12], and ResizeBuffers is [13]. ID3D11DeviceContext has NO Present."
        ),
    ),
    ReliabilityCheck(
        id="d3d11-present-render-order",
        severity="BUG",
        file_exts=(".cpp", ".c", ".cc", ".h", ".hpp"),
        patterns=(r"ImGui_ImplDX11_RenderDrawData", r"DetourPresent", r"OMSetRenderTargets"),
        rule=(
            "In a D3D11 Present hook, bind the swapchain backbuffer ID3D11RenderTargetView (GetBuffer(0) -> "
            "CreateRenderTargetView -> OMSetRenderTargets) and render ImGui BEFORE calling the original Present()."
        ),
    ),
    ReliabilityCheck(
        id="win32-createprocess-cwd-suspend",
        severity="BUG",
        file_exts=(".cpp", ".c", ".cc", ".h", ".hpp", ".py"),
        patterns=(r"CreateProcess", r"CREATE_SUSPENDED", r"CreateRemoteThread", r"LoadLibrary"),
        rule=(
            "Pass the target executable's own directory as lpCurrentDirectory (not NULL) when spawning apps/games, "
            "and avoid injecting via CreateRemoteThread(LoadLibrary) during CREATE_SUSPENDED before OS loader/DRM init."
        ),
    ),
    ReliabilityCheck(
        id="no-dead-locks-or-unused-sync",
        severity="BUG",
        file_exts=(".cpp", ".c", ".cc", ".h", ".hpp", ".py", ".ts", ".js", ".go", ".rs"),
        patterns=(r"CRITICAL_SECTION", r"InitializeCriticalSection", r"std::mutex", r"threading\.Lock", r"asyncio\.Lock"),
        rule=(
            "Every initialized lock/mutex/CRITICAL_SECTION must actually guard shared state (and unlock on all paths), "
            "and unused locks or dead globals must be deleted."
        ),
    ),
    ReliabilityCheck(
        id="sql-parameterized-queries",
        severity="CRITICAL",
        file_exts=(".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs"),
        patterns=(r"SELECT\s+.+\s+FROM", r"INSERT\s+INTO", r"UPDATE\s+\w+\s+SET", r"DELETE\s+FROM", r"\.execute\("),
        rule="Never interpolate untrusted variables into SQL strings (f-strings/template literals); always use parameterized query bindings.",
    ),
    ReliabilityCheck(
        id="stripe-webhook-raw-body-idempotency",
        severity="CRITICAL",
        file_exts=(".py", ".ts", ".tsx", ".js", ".jsx"),
        patterns=(r"stripe", r"webhook", r"construct_event", r"constructEvent"),
        rule="Verify Stripe/payment webhook signatures against raw unparsed request bytes (never re-serialized JSON) and handle duplicate events idempotently.",
    ),
    ReliabilityCheck(
        id="auth-server-trust-and-vetted-crypto",
        severity="CRITICAL",
        file_exts=(".py", ".ts", ".tsx", ".js", ".jsx"),
        patterns=(r"\bjwt\b", r"password", r"bcrypt", r"argon2", r"NEXT_PUBLIC_", r"Authorization", r"session"),
        rule=(
            "Never hand-roll crypto/JWT parsing, never trust client-supplied user_id/role without server-side auth verification, "
            "and never expose secret keys in client bundles or NEXT_PUBLIC_ env vars."
        ),
    ),
    ReliabilityCheck(
        id="api-validation-and-error-hygiene",
        severity="BUG",
        file_exts=(".py", ".ts", ".tsx", ".js", ".jsx"),
        patterns=(r"@app\.", r"@router\.", r"FastAPI", r"NextResponse", r"req\.body", r"request\.json"),
        rule="Validate request payloads with a schema library (Pydantic/Zod), return explicit 4xx codes on bad input, and never pass raw request dicts straight into DB updates.",
    ),
    ReliabilityCheck(
        id="react-nextjs-hydration-and-cleanup",
        severity="BUG",
        file_exts=(".tsx", ".jsx", ".ts", ".js"),
        patterns=(r"useEffect", r"window\.", r"document\.", r"localStorage", r"setInterval"),
        rule="Guard browser-only globals against SSR hydration mismatches, clean up listeners/intervals in useEffect return callbacks, and check dependency arrays for infinite render loops.",
    ),
    ReliabilityCheck(
        id="resource-and-handle-cleanup",
        severity="BUG",
        file_exts=(".py", ".cpp", ".c", ".ts", ".js"),
        patterns=(r"\bfopen\(", r"\bopen\(", r"sqlite3\.connect", r"CreateWindow", r"VirtualAlloc"),
        rule="Ensure opened files, DB connections, and OS handles are closed cleanly on error paths and never leaked in hot loops.",
    ),
    ReliabilityCheck(
        id="no-hardcoded-secrets",
        severity="CRITICAL",
        file_exts=(".py", ".ts", ".tsx", ".js", ".jsx", ".env", ".yaml", ".yml", ".json", ".cpp"),
        patterns=(r"sk_live_", r"sk_test_", r"AKIA[0-9A-Z]{16}", r"ghp_[A-Za-z0-9]{20,}", r"AIza[0-9A-Za-z_-]{30,}"),
        rule="Never hardcode live API keys, tokens, or credentials in source code; load from environment variables.",
    ),
    ReliabilityCheck(
        id="no-reinvent-standard-libs",
        severity="BUG",
        file_exts=(".py", ".ts", ".tsx", ".js", ".jsx", ".cpp", ".c"),
        patterns=(r"re\.compile\([^)]*<[^>]+>", r"def\s+parse_(?:json|csv|jwt|url|html)", r"function\s+parse(?:Json|Csv|Jwt|Html)"),
        rule="Do not reinvent standard parsers or libraries (HTML/JSON/CSV/JWT/crypto/disassemblers) when stdlib or an installed package handles it safely.",
    ),
    ReliabilityCheck(
        id="evidence-over-claims",
        severity="BUG",
        always=True,
        rule="Never claim a feature, server, UI, or DLL works solely from build exit=0 or a process PID — require real observable runtime proof (passing E2E/unit test, HTTP 200, log line, or verified rendered output).",
    ),
)


def _load_custom_checks_file(path: Path) -> list[ReliabilityCheck]:
    if not path.is_file():
        return []
    try:
        raw = _load_yaml_text(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    items = raw.get("checks") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    out: list[ReliabilityCheck] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        cid = str(it.get("id") or "").strip()
        rule = str(it.get("rule") or "").strip()
        if not cid or not rule:
            continue
        sev = str(it.get("severity") or "BUG").strip().upper()
        if sev not in ("CRITICAL", "BUG"):
            sev = "BUG"
        exts = tuple(str(e).lower() for e in (it.get("file_exts") or []) if str(e).strip())
        pats = tuple(str(p) for p in (it.get("patterns") or []) if str(p).strip())
        always = bool(it.get("always", False))
        out.append(ReliabilityCheck(id=cid, rule=rule, severity=sev, file_exts=exts, patterns=pats, always=always))
    return out


def load_all_reliability_checks(
    *,
    home: Optional[Path] = None,
    cwd: Optional[str] = None,
) -> list[ReliabilityCheck]:
    """Merge built-in reliability checks with global (~/.darkwing) and repo (.darkwing) incident checks."""
    by_id: dict[str, ReliabilityCheck] = {c.id: c for c in DEFAULT_RELIABILITY_CHECKS}
    h = home or get_darkwing_home()
    for c in _load_custom_checks_file(h / "reliability_checks.yaml"):
        by_id[c.id] = c
    if cwd:
        for c in _load_custom_checks_file(Path(cwd).resolve() / ".darkwing" / "reliability_checks.yaml"):
            by_id[c.id] = c
    return list(by_id.values())


def add_reliability_check(
    *,
    check_id: str,
    rule: str,
    severity: str = "BUG",
    file_exts: Optional[list[str]] = None,
    patterns: Optional[list[str]] = None,
    always: bool = False,
    home: Optional[Path] = None,
) -> Path:
    """Persist a new incident-derived reliability check into ~/.darkwing/reliability_checks.yaml."""
    h = home or get_darkwing_home()
    dest = h / "reliability_checks.yaml"
    existing: list[dict[str, Any]] = []
    if dest.is_file():
        try:
            loaded = _load_yaml_text(dest.read_text(encoding="utf-8", errors="replace"))
            raw_list = loaded.get("checks") if isinstance(loaded, dict) else loaded
            if isinstance(raw_list, list):
                existing = [x for x in raw_list if isinstance(x, dict) and str(x.get("id") or "") != check_id]
        except Exception:
            existing = []
    sev = severity.upper() if severity.upper() in ("CRITICAL", "BUG") else "BUG"
    entry: dict[str, Any] = {
        "id": check_id,
        "severity": sev,
        "rule": rule.strip(),
    }
    if file_exts:
        entry["file_exts"] = [e if e.startswith(".") else f".{e}" for e in file_exts]
    if patterns:
        entry["patterns"] = list(patterns)
    if always:
        entry["always"] = True
    existing.append(entry)
    dest.write_text(_dump_yaml_text({"checks": existing}), encoding="utf-8")
    return dest


def _extract_diff_extensions(diff_text: str, target_files: Optional[list[str]]) -> set[str]:
    exts: set[str] = set()
    for f in target_files or []:
        suf = Path(f).suffix.lower()
        if suf:
            exts.add(suf)
    for m in re.finditer(r"(?:=== FILE:|^\+\+\+\s+[ab]/|^diff --git\s+a/)\s*([^\s\n]+)", diff_text, re.MULTILINE):
        suf = Path(m.group(1)).suffix.lower()
        if suf:
            exts.add(suf)
    return exts


def select_reliability_checks(
    diff_text: str,
    target_files: Optional[list[str]] = None,
    *,
    home: Optional[Path] = None,
    cwd: Optional[str] = None,
    max_checks: int = 6,
) -> list[ReliabilityCheck]:
    """Select ONLY the highest-signal reliability checks matching this diff's files and patterns."""
    checks = load_all_reliability_checks(home=home, cwd=cwd)
    diff_exts = _extract_diff_extensions(diff_text, target_files)
    scored: list[tuple[int, ReliabilityCheck]] = []

    for chk in checks:
        if chk.always:
            scored.append((10, chk))
            continue
        if chk.file_exts and diff_exts and not (diff_exts & set(chk.file_exts)):
            continue
        pat_hits = 0
        for pat in chk.patterns:
            try:
                if re.search(pat, diff_text, re.IGNORECASE):
                    pat_hits += 1
            except re.error:
                if pat.lower() in diff_text.lower():
                    pat_hits += 1
        if chk.patterns and pat_hits == 0:
            continue
        sev_bonus = 20 if chk.severity == "CRITICAL" else 10
        scored.append((sev_bonus + pat_hits * 5, chk))

    scored.sort(key=lambda x: (-x[0], x[1].id))
    return [c for _, c in scored[:max(1, max_checks)]]


def format_reliability_checks_block(checks: list[ReliabilityCheck]) -> str:
    if not checks:
        return ""
    lines = ["## Targeted Reliability Checks (filtered for this diff)"]
    for c in checks:
        lines.append(f"- [{c.severity}] `{c.id}`: {c.rule}")
    return "\n".join(lines)
