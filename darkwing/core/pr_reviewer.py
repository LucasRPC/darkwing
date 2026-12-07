"""Two-stage, 5-lens cross-model PR & diff reviewer for Darkwing.

Architecture:
1. Stage 1 (Parallel Specialist Lenses): runs 5 focused, narrow passes
   (`correctness`, `security`, `tests`, `dry`, `docs`) over the unified diff
   and numbered file context using `reviewer_model`.
2. Stage 2 (Independent Cross-Model Skeptic Verifier): a second model family
   (`verifier_model`) checks every candidate finding against the actual source
   lines, rejects false positives, deduplicates overlaps, grades P1/P2/P3, and
   emits the final `APPROVE` / `REQUEST_CHANGES` / `COMMENT` verdict.

Works both locally (`darkwing review --base main`) and in GitHub Actions
(`darkwing review --github-pr <N>`) posting real inline PR review comments.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Optional
import urllib.error
import urllib.request

from darkwing.providers import build_harmonized_client

REVIEW_LENSES: tuple[str, ...] = ("correctness", "security", "tests", "dry", "docs")
_BLOCKING_LENSES = frozenset({"correctness", "security"})
_VALID_SEVERITIES = frozenset({"P1", "P2", "P3"})

_LENS_PROMPTS: dict[str, str] = {
    "correctness": (
        "You are a ruthless **correctness** code reviewer. Inspect ONLY real bugs in the diff: "
        "logic errors, off-by-one bugs, Windows/POSIX path or CRLF portability bugs, unhandled exceptions "
        "(e.g. ValueError/RecursionError/OSError), race conditions, state-reset bugs, or broken contracts. "
        "Ignore style nits. Report ONLY concrete defects with exact file and line numbers."
    ),
    "security": (
        "You are a ruthless **security** code reviewer. Inspect ONLY real security vulnerabilities in the diff: "
        "path traversal/workspace escape, command or SQL injection, leaked secrets/tokens, SSRF, unsafe "
        "deserialization, or permission/auth bypasses. Ignore non-security issues."
    ),
    "tests": (
        "You are a **test-mutation** reviewer. For each new guard, branch, error path, or cap in the diff, "
        "mentally delete or invert that condition and ask: would any test in the diff actually fail? "
        "Flag hollow tests (e.g. asserting a path-escape guard without creating an outside file, or never "
        "exercising a max-attempts cap) and missing cross-platform CI edge cases."
    ),
    "dry": (
        "You are a **DRY & simplification** reviewer. Inspect ONLY duplicated logic within the diff, "
        "redundant wrappers, or dead branches that can be simplified cleanly with zero behavior change. "
        "Do NOT suggest broad refactors outside the touched code."
    ),
    "docs": (
        "You are a **docs & contract accuracy** reviewer. Inspect ONLY docstrings, comments, README claims, "
        "or version strings in the diff that contradict the actual code behavior, bounds, or CLI flags. "
        "Ignore subjective wording preferences."
    ),
}

_LENS_SCHEMA_INSTRUCTION = (
    "\n\nScope & anti-drift rules:\n"
    "- Review ONLY code introduced or broken by this diff. Do NOT flag pre-existing untouched code unless this diff creates a new bug or contract mismatch with it.\n"
    "- Group repeated instances of the same bug pattern into ONE concise finding instead of emitting duplicate comments.\n"
    "\nReturn ONLY a JSON object with this exact shape (no prose outside JSON):\n"
    '{"findings": [{"file": "path/to/file.py", "line": 42, "severity": "P1|P2|P3", '
    '"title": "Short crisp title", "body": "Concrete trigger + impact", '
    '"suggestion": "Optional concise code/fix suggestion"}]}\n'
    "Severity rules:\n"
    "- P1: real bug, crash, security hole, data loss, or cross-platform CI failure (blocks merge).\n"
    "- P2: real edge-case defect, hollow test, or missing boundary check (advisory).\n"
    "- P3: minor docs accuracy or local simplification (advisory).\n"
    'If there are zero real issues for your lens, return {"findings": []}.'
)

_VERIFIER_SYSTEM = (
    "You are an independent **cross-model Skeptic Verifier** reviewing candidate code-review findings "
    "produced by specialist lenses. You have ZERO loyalty to the Stage-1 reviewer.\n"
    "For each candidate finding:\n"
    "1. Check the actual diff and numbered source context carefully.\n"
    "2. REJECT any false positive (already guarded elsewhere, pre-existing untouched code unrelated to the diff, misread line, speculative nit, or suggestion that breaks callers).\n"
    "3. DEDUPLICATE overlapping findings across lenses and GROUP repeated instances of the same bug pattern into ONE sharp finding.\n"
    "4. Calibrate severity strictly:\n"
    "   - P1: proven bug, security vulnerability, data corruption, or CI failure (blocking).\n"
    "   - P2: proven edge-case defect or genuinely hollow/missing test assertion (non-blocking advisory).\n"
    "   - P3: concrete docs inaccuracy or clean local simplification (non-blocking advisory).\n"
    "Return ONLY a JSON object (no prose outside JSON):\n"
    '{"verified": [{"file": "path/to/file.py", "line": 42, "severity": "P1|P2|P3", '
    '"lens": "correctness|security|tests|dry|docs", "title": "...", "body": "...", "suggestion": ""}], '
    '"rejected_count": 0}'
)

_DIFF_FILE_RE = re.compile(r"^\+\+\+\s+b/(.+)$")
_DIFF_HUNK_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,(\d+))?\s+@@")
_GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class ReviewFinding:
    file: str
    line: int
    severity: str
    lens: str
    title: str
    body: str
    suggestion: str = ""


@dataclass
class ReviewReport:
    verdict: str  # "APPROVE" | "REQUEST_CHANGES" | "COMMENT"
    findings: list[ReviewFinding] = field(default_factory=list)
    lens_errors: dict[str, str] = field(default_factory=dict)
    rejected_count: int = 0
    reviewer_model: str = ""
    verifier_model: str = ""
    files_reviewed: list[str] = field(default_factory=list)
    diff_right_lines: dict[str, set[int]] = field(default_factory=dict)
    elapsed_s: float = 0.0
    partial: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "partial": self.partial,
            "reviewer_model": self.reviewer_model,
            "verifier_model": self.verifier_model,
            "files_reviewed": self.files_reviewed,
            "rejected_count": self.rejected_count,
            "lens_errors": self.lens_errors,
            "elapsed_s": self.elapsed_s,
            "findings": [
                {
                    "file": f.file,
                    "line": f.line,
                    "severity": f.severity,
                    "lens": f.lens,
                    "title": f.title,
                    "body": f.body,
                    "suggestion": f.suggestion,
                }
                for f in self.findings
            ],
        }


def parse_diff_right_lines(diff_text: str) -> dict[str, set[int]]:
    """Map each modified file path in a unified diff to its valid right-hand line numbers."""
    valid: dict[str, set[int]] = {}
    cur_file: Optional[str] = None
    cur_line = 0
    for raw in diff_text.splitlines():
        if raw.startswith("+++ "):
            m = _DIFF_FILE_RE.match(raw)
            cur_file = m.group(1).strip() if m else None
            if cur_file and cur_file != "/dev/null":
                valid.setdefault(cur_file, set())
            else:
                cur_file = None
            continue
        if raw.startswith("@@ "):
            hm = _DIFF_HUNK_RE.match(raw)
            if hm:
                cur_line = int(hm.group(1))
            continue
        if cur_file is None or cur_line <= 0:
            continue
        if raw.startswith("+") and not raw.startswith("+++"):
            valid[cur_file].add(cur_line)
            cur_line += 1
        elif raw.startswith(" "):
            valid[cur_file].add(cur_line)
            cur_line += 1
        elif raw.startswith("-"):
            continue
    return valid


def collect_git_review_context(
    cwd: str,
    *,
    base_ref: Optional[str] = None,
    staged: bool = False,
    max_diff_chars: int = 32_000,
    max_source_chars: int = 36_000,
) -> tuple[str, list[str], str, dict[str, set[int]]]:
    """Collect unified git diff, changed file list, numbered source context, and valid diff lines."""
    root = Path(cwd).resolve()
    if staged:
        cmd = ["git", "diff", "--cached", "--unified=3"]
    elif base_ref:
        cmd = ["git", "diff", "--unified=3", f"{base_ref}...HEAD"]
    else:
        cmd = ["git", "diff", "--unified=3", "HEAD"]

    res = subprocess.run(
        cmd,
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    diff_text = res.stdout or ""
    if not diff_text.strip() and base_ref:
        # Fallback to two-dot diff on shallow clones without merge-base history
        res2 = subprocess.run(
            ["git", "diff", "--unified=3", f"{base_ref}..HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if res2.returncode != 0 and res.returncode != 0:
            err = (res2.stderr or res.stderr or "").strip()
            raise RuntimeError(f"git diff failed for base ref {base_ref!r}: {err}")
        diff_text = res2.stdout or ""
    elif res.returncode != 0 and not diff_text.strip():
        err = (res.stderr or "").strip()
        raise RuntimeError(f"git diff failed ({' '.join(cmd)}): {err}")

    right_lines = parse_diff_right_lines(diff_text)
    files = sorted(right_lines.keys())

    # Build numbered source snapshots of touched files for full surrounding context
    source_chunks: list[str] = []
    budget = max_source_chars
    per_file_cap = max(2_500, max_source_chars // max(1, len(files)))
    for rel in files:
        if budget <= 0:
            break
        p = (root / rel).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            continue
        try:
            raw_bytes = p.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes[:4096]:
            continue
        lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
        numbered = "\n".join(f"{i + 1:4d}: {ln}" for i, ln in enumerate(lines))
        cap = min(per_file_cap, budget)
        if len(numbered) > cap:
            numbered = numbered[:cap] + "\n... [truncated]"
        chunk = f"=== FILE: {rel} ({len(lines)} lines) ===\n{numbered}"
        source_chunks.append(chunk)
        budget = max(0, budget - len(chunk))

    return diff_text[:max_diff_chars], files, "\n\n".join(source_chunks), right_lines


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM reply, tolerating markdown code fences or preamble."""
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if m:
        try:
            obj = json.loads(m.group(1))
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    end = text.rfind("}")
    if 0 <= start < end:
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            pass
    return {}


def _coerce_finding(item: Any, default_lens: str) -> Optional[ReviewFinding]:
    if not isinstance(item, dict):
        return None
    file_s = str(item.get("file") or "").strip().replace("\\", "/")
    while file_s.startswith("./"):
        file_s = file_s[2:]
    file_s = file_s.lstrip("/")
    title = str(item.get("title") or "").strip()
    body = str(item.get("body") or "").strip()
    if not file_s or not (title or body):
        return None
    try:
        line = max(1, int(item.get("line") or 1))
    except (TypeError, ValueError):
        line = 1
    sev = str(item.get("severity") or "P2").strip().upper()
    if sev not in _VALID_SEVERITIES:
        sev = "P2"
    lens = str(item.get("lens") or default_lens).strip().lower()
    if lens not in REVIEW_LENSES:
        lens = default_lens
    suggestion = str(item.get("suggestion") or "").strip()
    return ReviewFinding(
        file=file_s,
        line=line,
        severity=sev,
        lens=lens,
        title=title or body[:80],
        body=body or title,
        suggestion=suggestion,
    )


def _call_json_review(
    client: Any,
    model: str,
    system_prompt: str,
    user_payload: str,
    *,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    raw = str(resp.choices[0].message.content or "") if (resp and getattr(resp, "choices", None)) else ""
    return _extract_json_object(raw)


def run_cross_model_pr_review(
    *,
    diff_text: str,
    source_context: str,
    files_reviewed: list[str],
    diff_right_lines: dict[str, set[int]],
    reviewer_client: Any,
    reviewer_model: str,
    verifier_client: Optional[Any] = None,
    verifier_model: Optional[str] = None,
    lenses: Sequence[str] = REVIEW_LENSES,
    pr_title: str = "",
) -> ReviewReport:
    """Execute 5 parallel specialist lenses followed by an independent cross-model Skeptic verifier."""
    t0 = time.monotonic()
    v_client = verifier_client if verifier_client is not None else reviewer_client
    v_model = (verifier_model or "").strip() or reviewer_model
    active_lenses = tuple(ln for ln in lenses if ln in _LENS_PROMPTS)

    if not diff_text.strip():
        return ReviewReport(
            verdict="APPROVE",
            reviewer_model=reviewer_model,
            verifier_model=v_model,
            files_reviewed=[],
            diff_right_lines={},
            elapsed_s=round(time.monotonic() - t0, 2),
        )

    header = f"## PR Title\n{pr_title}\n\n" if pr_title.strip() else ""
    base_payload = (
        f"{header}"
        f"## Modified Files ({len(files_reviewed)})\n"
        + "\n".join(f"- {f}" for f in files_reviewed)
        + f"\n\n## Unified Diff\n```diff\n{diff_text}\n```"
        + (f"\n\n## Numbered Source Context\n{source_context}" if source_context else "")
    )

    candidates: list[ReviewFinding] = []
    lens_errors: dict[str, str] = {}

    def _run_lens(lens_name: str) -> tuple[str, list[ReviewFinding], Optional[str]]:
        sys_p = _LENS_PROMPTS[lens_name] + _LENS_SCHEMA_INSTRUCTION
        try:
            parsed = _call_json_review(reviewer_client, reviewer_model, sys_p, base_payload, max_tokens=2048)
            raw_list = parsed.get("findings")
            if not isinstance(raw_list, list):
                return lens_name, [], None
            out: list[ReviewFinding] = []
            for item in raw_list:
                finding = _coerce_finding(item, lens_name)
                if finding is not None:
                    out.append(finding)
            return lens_name, out, None
        except Exception as exc:
            return lens_name, [], str(exc)

    with ThreadPoolExecutor(max_workers=min(5, max(1, len(active_lenses)))) as pool:
        futures = [pool.submit(_run_lens, ln) for ln in active_lenses]
        for fut in as_completed(futures):
            lname, found, err = fut.result()
            if err is not None:
                lens_errors[lname] = err
            else:
                candidates.extend(found)

    verified: list[ReviewFinding] = []
    rejected_count = 0
    verifier_failed = False

    if candidates:
        cand_json = json.dumps(
            [
                {
                    "file": f.file,
                    "line": f.line,
                    "severity": f.severity,
                    "lens": f.lens,
                    "title": f.title,
                    "body": f.body,
                    "suggestion": f.suggestion,
                }
                for f in candidates
            ],
            indent=2,
            ensure_ascii=False,
        )
        verify_payload = f"{base_payload}\n\n## Candidate Findings From Stage 1 ({len(candidates)})\n```json\n{cand_json}\n```"
        try:
            v_parsed = _call_json_review(v_client, v_model, _VERIFIER_SYSTEM, verify_payload, max_tokens=2500)
            v_list = v_parsed.get("verified")
            if isinstance(v_list, list):
                for item in v_list:
                    finding = _coerce_finding(item, "correctness")
                    if finding is not None:
                        verified.append(finding)
                rejected_count = max(0, len(candidates) - len(verified))
            else:
                lens_errors["verifier"] = "verifier returned non-JSON or missing 'verified' list"
                verifier_failed = True
                verified = candidates
        except Exception as exc:
            lens_errors["verifier"] = str(exc)
            verifier_failed = True
            verified = candidates

    # Sort deterministically: P1 -> P2 -> P3, then file, then line
    sev_rank = {"P1": 0, "P2": 1, "P3": 2}
    verified.sort(key=lambda f: (sev_rank.get(f.severity, 9), f.file, f.line))

    blocking_error = verifier_failed or bool(_BLOCKING_LENSES.intersection(lens_errors.keys()))
    has_p1 = any(f.severity == "P1" for f in verified)
    if has_p1:
        verdict = "REQUEST_CHANGES"
    elif blocking_error:
        verdict = "COMMENT"
    else:
        verdict = "APPROVE"

    return ReviewReport(
        verdict=verdict,
        findings=verified,
        lens_errors=lens_errors,
        rejected_count=rejected_count,
        reviewer_model=reviewer_model,
        verifier_model=v_model,
        files_reviewed=files_reviewed,
        diff_right_lines=diff_right_lines,
        elapsed_s=round(time.monotonic() - t0, 2),
        partial=blocking_error,
    )


def _format_review_header(report: ReviewReport, *, inline_count: int = 0) -> str:
    p1 = sum(1 for f in report.findings if f.severity == "P1")
    p2 = sum(1 for f in report.findings if f.severity == "P2")
    p3 = sum(1 for f in report.findings if f.severity == "P3")
    inline_note = f" ({inline_count} posted inline)" if inline_count else ""

    if report.partial:
        failed = ", ".join(sorted(report.lens_errors.keys()))
        return (
            f"**Partially reviewed:** `{failed}` failed, so this review did not auto-approve"
            f"{inline_note}. Re-run to retry."
        )
    if p1:
        return (
            f"**Changes requested:** {p1} blocking P1 issue(s) found "
            f"({p2} P2, {p3} P3 advisory){inline_note}."
        )
    if report.findings:
        return (
            f"**Approved:** {len(report.findings)} non-blocking advisory note(s) "
            f"({p2} P2, {p3} P3){inline_note}."
        )
    return "**Approved:** No issues found across correctness, security, tests, DRY, and docs."


def _format_review_footer(report: ReviewReport) -> str:
    return (
        f"<sub>darkwing review · correctness, security, tests, DRY & docs by `{report.reviewer_model}`, "
        f"verified by `{report.verifier_model}` ({report.elapsed_s:.1f}s, {report.rejected_count} false positives filtered)</sub>"
    )


def format_review_markdown(report: ReviewReport) -> str:
    """Format a crisp markdown review summary suitable for terminal or GitHub PR body."""
    lines: list[str] = [_format_review_header(report)]

    if report.findings:
        lines.append("")
        for f in report.findings:
            lines.append(f"- **[{f.severity}] `{f.file}:{f.line}` ({f.lens}) — {f.title}:** {f.body}")
            if f.suggestion:
                lines.append(f"  - *Suggested fix:* {f.suggestion}")

    lines.append("")
    lines.append(_format_review_footer(report))
    return "\n".join(lines)


def post_github_pr_review(
    *,
    repo: str,
    pr_number: int,
    token: str,
    report: ReviewReport,
    commit_sha: Optional[str] = None,
) -> dict[str, Any]:
    """Post inline diff comments + verdict to GitHub Pull Request Reviews API."""
    if not _GITHUB_REPO_RE.fullmatch(repo.strip()):
        raise ValueError(f"Invalid GitHub repository slug: {repo!r}")
    if int(pr_number) <= 0:
        raise ValueError(f"Invalid GitHub PR number: {pr_number!r}")

    inline_comments: list[dict[str, Any]] = []
    overflow_findings: list[ReviewFinding] = []

    for f in report.findings:
        valid_lines = report.diff_right_lines.get(f.file) or set()
        if f.line in valid_lines:
            comment_body = f"**[{f.severity}] {f.title}** ({f.lens})\n\n{f.body}"
            if f.suggestion:
                comment_body += f"\n\n**Suggested fix:** {f.suggestion}"
            inline_comments.append({
                "path": f.file,
                "line": f.line,
                "side": "RIGHT",
                "body": comment_body,
            })
        else:
            overflow_findings.append(f)

    body_lines: list[str] = [_format_review_header(report, inline_count=len(inline_comments))]
    if overflow_findings:
        body_lines.append("")
        if inline_comments:
            body_lines.append("**Additional findings outside diff hunks:**")
        for f in overflow_findings:
            body_lines.append(f"- **[{f.severity}] `{f.file}:{f.line}` ({f.lens}) — {f.title}:** {f.body}")
            if f.suggestion:
                body_lines.append(f"  - *Suggested fix:* {f.suggestion}")
    body_lines.append("")
    body_lines.append(_format_review_footer(report))
    body = "\n".join(body_lines)

    url = f"https://api.github.com/repos/{repo.strip()}/pulls/{int(pr_number)}/reviews"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "darkwing-pr-reviewer",
    }

    def _submit(event_name: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "event": event_name,
            "body": body,
            "comments": inline_comments,
        }
        if commit_sha:
            payload["commit_id"] = commit_sha
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    try:
        return _submit(report.verdict)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        # Default GitHub Actions tokens may lack permission to submit APPROVE reviews;
        # fall back to COMMENT so the full review + inline notes still post cleanly.
        if exc.code in (403, 422) and report.verdict == "APPROVE":
            try:
                return _submit("COMMENT")
            except urllib.error.HTTPError as exc2:
                detail2 = exc2.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"GitHub PR review POST failed ({exc2.code}): {detail2}") from exc2
        raise RuntimeError(f"GitHub PR review POST failed ({exc.code}): {detail}") from exc


def build_review_clients(
    *,
    reviewer_provider: Optional[str] = None,
    reviewer_base_url: Optional[str] = None,
    reviewer_api_key: Optional[str] = None,
    reviewer_model: str,
    verifier_provider: Optional[str] = None,
    verifier_base_url: Optional[str] = None,
    verifier_api_key: Optional[str] = None,
    verifier_model: Optional[str] = None,
) -> tuple[Any, Any, str]:
    """Create harmonized Stage-1 reviewer & Stage-2 cross-model verifier clients."""
    r_base = reviewer_base_url or os.environ.get("DARKWING_REVIEW_BASE_URL") or "https://openrouter.ai/api/v1"
    r_key = reviewer_api_key or os.environ.get("DARKWING_REVIEW_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or "local-only"
    r_client = build_harmonized_client(
        provider=reviewer_provider,
        base_url=r_base,
        api_key=r_key,
        model=reviewer_model,
    )
    v_model = (verifier_model or os.environ.get("DARKWING_VERIFIER_MODEL") or "").strip() or reviewer_model
    v_base = verifier_base_url or os.environ.get("DARKWING_VERIFIER_BASE_URL") or r_base
    v_key = verifier_api_key or os.environ.get("DARKWING_VERIFIER_API_KEY") or r_key
    if v_base == r_base and v_key == r_key and (verifier_provider or reviewer_provider) == reviewer_provider:
        v_client = r_client
    else:
        v_client = build_harmonized_client(
            provider=verifier_provider,
            base_url=v_base,
            api_key=v_key,
            model=v_model,
        )
    return r_client, v_client, v_model
