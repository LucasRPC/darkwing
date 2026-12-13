"""Native Darkwing file tools: read_file, write_file, and patch (edits[], checked V4A rollback,
smart patch-failure recovery, and instant post-edit static diagnostics).
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from contextvars import ContextVar
import difflib
import hashlib
import io
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional

from darkwing.config import env_flag
from darkwing.tools.file_safety import get_read_block_error, redact_secrets, resolve_safe_path
from darkwing.tools.patch_publication import publish_patch
from darkwing.tools.post_edit_diagnostics import collect_diagnostics, compute_post_edit_delta, diagnostics_enabled
from darkwing.tools.turn_undo import TurnUndoManager

_MAX_READ_CHARS = 48_000
_MAX_FILE_BYTES = 2_000_000
# Scoped to one dispatch, including nested dw.patch calls on its execution thread.
patch_receipt_sink: ContextVar[Optional[Callable[[str, str], bool]]] = ContextVar("patch_receipt_sink", default=None)


def _norm_nl(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


_EOL = re.compile(r"\r\n|\r|\n")


_SKIP_SUGGEST_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv", ".pytest_cache", ".ruff_cache", "dist", "build"})


def _not_found_payload(path: str, resolved: Path, cwd: str) -> str:
    """Return a File-not-found error enriched with closest workspace paths and parent entries."""
    payload: dict[str, Any] = {"error": f"File not found: {path}"}
    root = Path(cwd).resolve()
    raw_norm = str(path or "").replace("\\", "/").strip()
    needle_name = Path(raw_norm).name if raw_norm else ""

    # 1. Sibling entries when the target's parent directory exists
    try:
        parent = resolved.parent
        if parent.is_dir():
            siblings = sorted(p.name + ("/" if p.is_dir() else "") for p in parent.iterdir())[:20]
            if siblings:
                payload["parent_entries"] = siblings
    except OSError:
        pass

    # 2. Bounded difflib search across workspace files (fast: capped at 600 files)
    candidates: list[str] = []
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_SUGGEST_DIRS)
            rel_dir = Path(dirpath).relative_to(root)
            for fn in filenames:
                rel = (rel_dir / fn).as_posix() if str(rel_dir) != "." else fn
                candidates.append(rel)
                if len(candidates) >= 600:
                    break
            if len(candidates) >= 600:
                break
    except OSError:
        pass

    if candidates and raw_norm:
        scored: list[tuple[float, str]] = []
        low_raw = raw_norm.lower()
        low_name = needle_name.lower()
        for rel in candidates:
            low_rel = rel.lower()
            bn = Path(rel).name.lower()
            r_full = difflib.SequenceMatcher(None, low_raw, low_rel).ratio()
            r_name = difflib.SequenceMatcher(None, low_name, bn).ratio() if low_name else 0.0
            score = max(r_full, r_name)
            if low_name and low_name == bn:
                score = 1.0
            if score >= 0.55:
                scored.append((score, rel))
        scored.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
        suggestions = [rel for _, rel in scored[:5]]
        if suggestions:
            payload["did_you_mean"] = suggestions
    return json.dumps(payload, ensure_ascii=False)


def read_file_tool(
    path: str,
    *,
    cwd: str,
    offset: int = 1,
    limit: int = 500,
    line_numbers: bool = True,
) -> str:
    try:
        resolved = resolve_safe_path(path, cwd)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    blocked = get_read_block_error(resolved)
    if blocked:
        return json.dumps({"error": blocked})
    if not resolved.exists():
        return _not_found_payload(path, resolved, cwd)
    if resolved.is_dir():
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in resolved.iterdir())[:200]
        return json.dumps({"path": str(resolved), "type": "directory", "entries": entries}, ensure_ascii=False)

    try:
        with resolved.open("rb") as fh:
            file_size = os.fstat(fh.fileno()).st_size
            # A concurrent append must not bypass the read limit.
            data = fh.read(4096 if file_size > _MAX_FILE_BYTES else file_size + 1)
            if len(data) > file_size:
                data += fh.read(_MAX_FILE_BYTES + 1 - len(data))
                file_size = len(data)
        if b"\x00" in data[:4096]:
            return json.dumps({
                "error": f"Refused to read binary file ({file_size:,} bytes): {path}. Use specialized binary tools or a Python script instead."
            })
        if file_size > _MAX_FILE_BYTES:
            return json.dumps({
                "error": f"File too large for read_file ({file_size:,} bytes > 2 MB): {path}. Use search_files or a targeted Python slice instead."
            })
        raw = data.decode("utf-8", errors="replace")
        del data
        if "\r" in raw:
            raw = io.IncrementalNewlineDecoder(None, True).decode(raw, final=True)
    except OSError as exc:
        return json.dumps({"error": f"Could not read {path}: {exc}"})

    raw, redacted_count = redact_secrets(raw, path=resolved)
    lines = raw.splitlines()
    total = len(lines)
    start_idx = max(0, int(offset or 1) - 1)
    lim = max(1, min(int(limit or 500), 2000))
    end_idx = min(total, start_idx + lim)
    slice_lines = lines[start_idx:end_idx]

    out_lines: list[str] = []
    chars = 0
    truncated = False
    partial_line = None
    for idx, ln in enumerate(slice_lines, start=start_idx + 1):
        row = f"{idx:4d}|{ln}" if line_numbers else ln
        if chars + len(row) > _MAX_READ_CHARS:
            truncated = True
            if not out_lines:
                out_lines.append(row[:_MAX_READ_CHARS])
                partial_line = idx
            break
        out_lines.append(row)
        chars += len(row) + 1

    result = {
        "path": str(resolved),
        "total_lines": total,
        "start_line": start_idx + 1,
        "end_line": start_idx + len(out_lines),
        "truncated": truncated or end_idx < total,
        "content": "\n".join(out_lines),
    }
    if redacted_count:
        result["secrets_redacted"] = redacted_count
    if partial_line is not None:
        result["partial_line"] = partial_line
        result["hint"] = "Only the prefix of this line is shown. Use dw.read(path, start=line, end=line) in Code Mode to slice its full text."
    return json.dumps(result, ensure_ascii=False)


def read_files_batch_tool(
    paths: list[str],
    *,
    cwd: str,
    limit: int = 500,
    line_numbers: bool = False,
) -> str:
    """Read up to 8 files in a single tool round-trip with verbatim SuffixDrafter-friendly content."""
    all_clean = [p.strip() for p in paths if isinstance(p, str) and p.strip()]
    clean_paths = all_clean[:8]
    if not clean_paths:
        return json.dumps({"error": "No valid file paths provided."})
    if len(clean_paths) == 1:
        return read_file_tool(clean_paths[0], cwd=cwd, limit=limit, line_numbers=line_numbers)
    files: list[dict[str, Any]] = []
    budget = _MAX_READ_CHARS
    for p in clean_paths:
        raw = read_file_tool(p, cwd=cwd, limit=limit, line_numbers=line_numbers)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj = {"path": p, "error": raw}
        content = obj.get("content")
        if isinstance(content, str) and len(content) > budget:
            obj["content"] = content[: max(0, budget)]
            obj["truncated"] = True
            if budget == 0:
                obj["hint"] = "Batch character budget exhausted; read this file individually with read_file(path=...)."
        budget = max(0, budget - len(str(obj.get("content") or "")))
        files.append(obj)
    out: dict[str, Any] = {"files": files, "count": len(files)}
    if len(all_clean) > len(clean_paths):
        out["omitted_paths"] = all_clean[8:]
    return json.dumps(out, ensure_ascii=False)


def _tracks_savepoint(path: Path, mgr: Optional[TurnUndoManager]) -> bool:
    return (mgr is not None and path.suffix.lower() in (".py", ".js", ".mjs", ".cjs")
            and diagnostics_enabled() and env_flag("DARKWING_SAVEPOINT_ROLLBACK", mgr.savepoint_rollback))


def _finish_file_edit(result: dict, path: Path, text: str, before_issues: list[str], previous: Optional[bytes],
                      written: bytes, manager: Optional[TurnUndoManager]) -> str:
    if not diagnostics_enabled():
        return json.dumps(result, ensure_ascii=False)
    delta = compute_post_edit_delta(path, before_issues=before_issues, after_text=text)
    if _tracks_savepoint(path, manager) and len(written) <= manager.max_file_bytes:
        health = manager.record_edit_health(path, broken=bool(delta), previous=previous,
                                            expected=written, previous_clean=not before_issues)
        if health["rolled_back"]:
            result.update(success=False, error="Two consecutive broken edits. Restored the pre-edit savepoint.",
                          savepoint_rollbacks=[str(path)])
            return json.dumps(result, ensure_ascii=False)
        if health.get("error"):
            result["savepoint_errors"] = {str(path): health["error"]}
    if delta:
        result.update(diagnostics=delta, diagnostics_note="New static errors introduced — fix immediately before running tests.")
    return json.dumps(result, ensure_ascii=False)


def write_file_tool(
    path: str,
    content: str,
    *,
    cwd: str,
    undo_mgr: Optional[TurnUndoManager] = None,
) -> str:
    try:
        resolved = resolve_safe_path(path, cwd)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    if not isinstance(content, str):
        return json.dumps({"error": "content must be a string"})

    try:
        initial = resolved.stat()
    except FileNotFoundError:
        initial = None
    except OSError as exc:
        return json.dumps({"error": f"Could not inspect {path}: {exc}"})
    previous = None
    if initial is not None and resolved.is_file() and _tracks_savepoint(resolved, undo_mgr) and initial.st_size <= undo_mgr.max_file_bytes:
        try:
            previous = resolved.read_bytes()
        except OSError as exc:
            return json.dumps({"error": f"Could not snapshot {path}: {exc}"})
    before_issues = (collect_diagnostics(resolved, text=previous.decode("utf-8", errors="replace") if previous is not None else None)
                     if initial is not None and resolved.is_file() and diagnostics_enabled() else [])
    newly_tracked = undo_mgr.record_before_write(resolved) if undo_mgr is not None else False

    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        data = _norm_nl(content).replace("\n", os.linesep).encode("utf-8")
        if initial is None:
            # A concurrent creator owns the file if it wins this race.
            with resolved.open("xb") as stream:
                if stream.write(data) != len(data):
                    raise OSError("Incomplete write to new file")
            publication = "created"
        else:
            # Match the native newline translation used by open(..., "w").
            publication = publish_patch(resolved, data, initial)
    except OSError as exc:
        if undo_mgr is not None and newly_tracked:
            undo_mgr.discard_uncommitted_write(resolved)
        return json.dumps({"error": f"Failed to write {path}: {exc}"})
    if undo_mgr is not None:
        undo_mgr.record_after_write(resolved, written=data)

    res: dict[str, Any] = {
        "success": True,
        "path": str(resolved),
        "bytes_written": len(data),
        "lines": content.count("\n") + (1 if content else 0),
    }
    if publication == "created":
        res["created"] = True
    elif publication.startswith("in_place_"):
        res["publication"] = publication
    return _finish_file_edit(res, resolved, content, before_issues, previous, data, undo_mgr)


def _smart_recovery_context(norm_text: str, old_string: str) -> str:
    """On ambiguous or failed match, return exact numbered nearby lines so Qwen fixes without re-reading."""
    if not env_flag("DARKWING_SMART_PATCH_RECOVERY", default=True):
        return ""
    lines = norm_text.splitlines()
    needle_lines = [ln.strip() for ln in _norm_nl(old_string).splitlines() if ln.strip()]
    if not needle_lines:
        return ""
    anchor = needle_lines[0]

    # Case 1: exact multiple occurrences -> show all occurrences with +/-2 lines
    occ = [i for i, ln in enumerate(lines) if anchor in ln]
    if occ:
        snippets = []
        for idx in occ[:5]:
            s = max(0, idx - 2)
            e = min(len(lines), idx + 3)
            block = "\n".join(f"  L{k + 1}: {lines[k]}" for k in range(s, e))
            snippets.append(block)
        return "\nCandidate match regions in file:\n" + "\n---\n".join(snippets)

    # Case 2: fuzzy closest line
    best_idx, best_ratio = -1, 0.0
    for i, ln in enumerate(lines):
        ratio = difflib.SequenceMatcher(None, anchor, ln.strip()).ratio()
        if ratio > best_ratio:
            best_ratio, best_idx = ratio, i
    if best_idx >= 0 and best_ratio >= 0.45:
        s = max(0, best_idx - 3)
        e = min(len(lines), best_idx + 4)
        block = "\n".join(f"  L{k + 1}: {lines[k]}" for k in range(s, e))
        return f"\nClosest region in file (similarity={best_ratio:.2f}):\n{block}"
    return ""


def _read_text_preserve(path: Path) -> tuple[str, str]:
    """Read raw file bytes preserving exact newlines and detecting original text encoding."""
    return _decode_text_preserve(path.read_bytes())


def _decode_text_preserve(raw_bytes: bytes) -> tuple[str, str]:
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return raw_bytes.decode("utf-8-sig"), "utf-8-sig"
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1"), "latin-1"


def _splice_ranges(raw: str, spans: Iterable[tuple[int, int]], replacement: str) -> str:
    """Map normalized match offsets back to the original physical text."""
    crlf_ends = []
    eol_ends = []
    styles = []
    for eol in _EOL.finditer(raw):
        normalized_end = eol.end() - len(crlf_ends) - (eol.group() == "\r\n")
        if eol.group() == "\r\n":
            crlf_ends.append(normalized_end)
        eol_ends.append(normalized_end)
        styles.append(eol.group())

    parts = replacement.split("\n")
    pieces = []
    previous = 0
    for start, end in spans:
        left = start + bisect_right(crlf_ends, start)
        right = end + bisect_right(crlf_ends, end)
        pieces.extend((raw[previous:left], parts[0]))
        first = bisect_right(eol_ends, start)
        last = bisect_right(eol_ends, end)
        suffix = 0
        if last - first != len(parts) - 1 and len(parts) > 1:
            old_parts = _norm_nl(raw[left:right]).split("\n")
            for old_line, new_line in zip(reversed(old_parts), reversed(parts)):
                if old_line != new_line:
                    break
                suffix += 1
        for i, part in enumerate(parts[1:]):
            # Preserve delimiters in the match in order. Added ones use the
            # adjacent line's style; a retained final terminator keeps its own.
            index = min(first + i, last - 1) if first < last else min(first, len(styles) - 1)
            if i >= len(parts) - suffix:
                index = last - (len(parts) - 1 - i)
            if i == len(parts) - 2 and not part and last > first and eol_ends[last - 1] == end:
                index = last - 1
            pieces.extend((styles[index] if styles else "\n", part))
        previous = right
    pieces.append(raw[previous:])
    return "".join(pieces)


_UNICODE_PUNCT_TABLE = str.maketrans({
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u00a0": " ", "\u2002": " ", "\u2003": " ", "\u2004": " ", "\u2005": " ",
    "\u2006": " ", "\u2007": " ", "\u2008": " ", "\u2009": " ", "\u200a": " ",
    "\u202f": " ", "\u205f": " ", "\u3000": " ",
})


def _norm_unicode_punct(s: str) -> str:
    return s.translate(_UNICODE_PUNCT_TABLE).strip()


def _apply_single_replace(raw: str, old_s: str, new_s: str, *, replace_all: bool = False) -> tuple[Optional[str], Optional[str]]:
    work = _norm_nl(raw)
    norm_old = _norm_nl(old_s)
    norm_new = _norm_nl(new_s)
    if not norm_old:
        return None, "old_string must be non-empty"

    count = work.count(norm_old)
    if count == 1 or (count and replace_all):
        if "\r" not in raw or ("\n" not in norm_old and "\n" not in norm_new):
            return raw.replace(norm_old, norm_new), None
        if norm_old == norm_new:
            return raw, None
        # Uniform newline files can use one native string replacement.
        pairs = raw.count("\r\n")
        if raw.count("\r") == raw.count("\n") == pairs:
            return raw.replace(norm_old.replace("\n", "\r\n"), norm_new.replace("\n", "\r\n")), None
        if "\n" not in raw:
            return raw.replace(norm_old.replace("\n", "\r"), norm_new.replace("\n", "\r")), None
        matches = (m.span() for m in re.finditer(re.escape(norm_old), work))
        return _splice_ranges(raw, matches, norm_new), None
    if count > 1:
        ctx = _smart_recovery_context(work, norm_old)
        return None, f"Found {count} matches for old_string. Provide more surrounding context or set replace_all=true.{ctx}"

    # Strictly ordered 3-tier fallback (passes 2-4): rstrip -> strip -> unicode punct/space normalized (uniqueness enforced!)
    work_lines = work.splitlines(keepends=True)
    raw_old_lines = norm_old.splitlines()
    n = len(raw_old_lines)
    if n > 0:
        passes: tuple[tuple[str, Any], ...] = (
            ("trailing-whitespace", lambda s: s.rstrip("\r\n").rstrip()),
            ("whitespace-tolerant", lambda s: s.strip()),
            ("unicode-normalized", _norm_unicode_punct),
        )
        for pass_label, norm_fn in passes:
            target_norm = [norm_fn(ln) for ln in raw_old_lines]
            work_norm = [norm_fn(ln) for ln in work_lines]
            found = [
                i for i in range(0, len(work_lines) - n + 1)
                if work_norm[i : i + n] == target_norm
            ]
            if len(found) == 1:
                idx = found[0]
                orig_slice = [ln.rstrip("\r\n") for ln in work_lines[idx : idx + n]]
                new_lines = norm_new.splitlines()
                # Preserve the file's real untouched lines on every equal/context span; write ONLY changed lines!
                merged_lines: list[str] = []
                sm = difflib.SequenceMatcher(None, raw_old_lines, new_lines, autojunk=False)
                for tag, i1, i2, j1, j2 in sm.get_opcodes():
                    if tag == "equal":
                        merged_lines.extend(orig_slice[i1:i2])
                    elif tag in ("replace", "insert"):
                        merged_lines.extend(new_lines[j1:j2])
                trailing_nl = "\n" if work_lines[idx + n - 1].endswith("\n") else ""
                replacement = "\n".join(merged_lines) + trailing_nl
                start = sum(map(len, work_lines[:idx]))
                end = start + sum(map(len, work_lines[idx : idx + n]))
                if "\r" not in raw:
                    return raw[:start] + replacement + raw[end:], None
                return _splice_ranges(raw, [(start, end)], replacement), None
            if len(found) > 1:
                ctx = _smart_recovery_context(work, norm_old)
                return None, f"Found {len(found)} {pass_label} matches for old_string. Provide more surrounding context.{ctx}"

    ctx = _smart_recovery_context(work, norm_old)
    return None, f"old_string not found in file.{ctx}"


def _publish_v4a_bytes(path: Path, expected: Optional[bytes], desired: Optional[bytes]) -> None:
    """Publish a planned file state only while its expected input still matches."""
    if expected is None:
        if desired is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                if output.write(desired) != len(desired):
                    raise OSError(f"Incomplete new file: {path}")
        elif path.exists():
            raise OSError(f"Concurrent creation of {path}")
        return
    initial = path.stat()
    if path.read_bytes() != expected:
        raise OSError(f"Concurrent change to {path}")
    if desired is None:
        path.unlink()
    elif desired != expected:
        publish_patch(path, desired, initial)


def _apply_v4a_hunk(raw: str, hlines: list[str]) -> tuple[Optional[str], Optional[str]]:
    """Apply a single V4A hunk with tolerant matching while preserving untouched ' ' context lines verbatim."""
    old_lines = [hl[1:] for hl in hlines if hl.startswith((" ", "-"))]
    new_lines = [hl[1:] for hl in hlines if hl.startswith((" ", "+"))]
    if not old_lines:
        return None, "old_string must be non-empty"
    old_block = "\n".join(old_lines)
    new_block = "\n".join(new_lines)

    work = _norm_nl(raw)
    if work.count(old_block) > 0:
        # Exact match: every ' ' context line is already byte-identical to the file.
        return _apply_single_replace(raw, old_block, new_block)

    work_lines = work.splitlines(keepends=True)
    n = len(old_lines)
    passes: tuple[tuple[str, Any], ...] = (
        ("trailing-whitespace", lambda s: s.rstrip("\r\n").rstrip()),
        ("whitespace-tolerant", lambda s: s.strip()),
        ("unicode-normalized", _norm_unicode_punct),
    )
    for pass_label, norm_fn in passes:
        target_norm = [norm_fn(ln) for ln in old_lines]
        work_norm = [norm_fn(ln) for ln in work_lines]
        found = [
            i for i in range(0, len(work_lines) - n + 1)
            if work_norm[i : i + n] == target_norm
        ]
        if len(found) == 1:
            idx = found[0]
            orig_slice = [ln.rstrip("\r\n") for ln in work_lines[idx : idx + n]]
            merged_lines: list[str] = []
            oi = 0
            for hl in hlines:
                if hl.startswith(" "):
                    merged_lines.append(orig_slice[oi])
                    oi += 1
                elif hl.startswith("-"):
                    oi += 1
                elif hl.startswith("+"):
                    merged_lines.append(hl[1:])
            trailing_nl = "\n" if work_lines[idx + n - 1].endswith("\n") else ""
            replacement = "\n".join(merged_lines) + trailing_nl
            start = sum(map(len, work_lines[:idx]))
            end = start + sum(map(len, work_lines[idx : idx + n]))
            if "\r" not in raw:
                return raw[:start] + replacement + raw[end:], None
            return _splice_ranges(raw, [(start, end)], replacement), None
        if len(found) > 1:
            ctx = _smart_recovery_context(work, old_block)
            return None, f"Found {len(found)} {pass_label} matches for hunk. Provide more surrounding context.{ctx}"

    ctx = _smart_recovery_context(work, old_block)
    return None, f"old_string not found in file.{ctx}"


def _apply_v4a_patch(patch_text: str, cwd: str, undo_mgr: Optional[TurnUndoManager] = None) -> dict[str, Any]:
    """Preflight all files, publish each file, and verify rollback on a caught failure."""
    lines = _norm_nl(patch_text).splitlines()
    ops: list[dict[str, Any]] = []
    cur: Optional[dict[str, Any]] = None

    for ln in lines:
        if ln.startswith("*** Begin Patch") or ln.startswith("*** End Patch"):
            continue
        if ln.startswith("*** Update File:"):
            cur = {"kind": "update", "path": ln.split(":", 1)[1].strip(), "hunks": []}
            ops.append(cur)
        elif ln.startswith("*** Add File:"):
            cur = {"kind": "add", "path": ln.split(":", 1)[1].strip(), "lines": []}
            ops.append(cur)
        elif ln.startswith("*** Delete File:"):
            cur = {"kind": "delete", "path": ln.split(":", 1)[1].strip()}
            ops.append(cur)
        elif cur is not None:
            if cur["kind"] == "add":
                cur["lines"].append(ln[1:] if ln.startswith("+") else ln)
            elif cur["kind"] == "update":
                if ln.startswith("@@"):
                    cur["hunks"].append([])
                else:
                    if not cur["hunks"]:
                        cur["hunks"].append([])
                    cur["hunks"][-1].append(ln)

    if not ops:
        return {"error": "Invalid V4A patch: no *** Update/Add/Delete File sections found."}

    # Prepare every edit, including its exact encoded bytes, before publishing any.
    originals: dict[Path, Optional[bytes]] = {}
    staged: dict[Path, Optional[bytes]] = {}
    final_text: dict[Path, str] = {}
    before_issues: dict[Path, list[str]] = {}
    for op in ops:
        try:
            resolved = resolve_safe_path(op["path"], cwd)
            if resolved not in originals:
                try:
                    originals[resolved] = resolved.read_bytes()
                except FileNotFoundError:
                    originals[resolved] = None
                staged[resolved] = originals[resolved]
        except (OSError, ValueError) as exc:
            return {"error": str(exc)}
        if op["kind"] == "add":
            body = "\n".join(op["lines"]) + ("\n" if op["lines"] else "")
            try:
                staged[resolved] = body.encode("utf-8")
            except UnicodeEncodeError as exc:
                return {"error": f"Cannot encode {resolved}: {exc}"}
            final_text[resolved] = body
        elif op["kind"] == "delete":
            if staged[resolved] is None:
                return {"error": f"Cannot delete missing file: {op['path']}"}
            staged[resolved] = None
        else:
            if staged[resolved] is None:
                return {"error": f"File not found for update: {op['path']}"}
            work, file_enc = _decode_text_preserve(staged[resolved])
            if resolved not in before_issues and originals[resolved] is not None:
                original_text, _ = _decode_text_preserve(originals[resolved])
                before_issues[resolved] = collect_diagnostics(resolved, text=_norm_nl(original_text))
            for h_idx, hlines in enumerate(op["hunks"], 1):
                work_next, err = _apply_v4a_hunk(work, hlines)
                if err is not None:
                    return {"error": f"V4A patch aborted atomically (no files modified): {op['path']} hunk #{h_idx}: {err}"}
                if work_next is not None:
                    work = work_next
            try:
                encoded = work.encode(file_enc)
            except UnicodeEncodeError:
                return {"error": f"Replacement cannot be represented in {file_enc} for {resolved}; no files modified"}
            staged[resolved] = encoded
            final_text[resolved] = work

    # Phase 2: snapshot originals and write with rollback guard
    published: list[Path] = []
    newly_tracked_paths: list[Path] = []
    all_diags: dict[str, list[str]] = {}
    try:
        for resolved, desired in staged.items():
            if undo_mgr is not None and undo_mgr.record_before_write(resolved):
                newly_tracked_paths.append(resolved)
            _publish_v4a_bytes(resolved, originals[resolved], desired)
            if undo_mgr is not None:
                undo_mgr.record_after_write(resolved, written=desired)
            published.append(resolved)
            if desired is not None:
                d = compute_post_edit_delta(resolved, before_issues=before_issues.get(resolved, []), after_text=final_text[resolved])
                if d:
                    all_diags[str(resolved)] = d
    except Exception as exc:
        if undo_mgr is not None:
            for untracked_p in newly_tracked_paths:
                if untracked_p not in published:
                    undo_mgr.discard_uncommitted_write(untracked_p)
        # Never undo someone else's edit, including changes to the target of the failure.
        errors: dict[str, str] = {}
        for path in reversed(published):
            try:
                _publish_v4a_bytes(path, staged[path], originals[path])
            except OSError as err:
                errors[str(path)] = str(err)
        for path in dict.fromkeys([*published, resolved]):
            try:
                current = path.read_bytes() if path.exists() else None
                if current != originals[path]:
                    errors.setdefault(str(path), "Contents differ from the pre-patch snapshot")
            except OSError as err:
                errors[str(path)] = str(err)
        return {"error": f"V4A patch write error: {exc}", "rollback_complete": not errors,
                "rollback_scope": "file contents and existence", "recovery_required": errors}

    res: dict[str, Any] = {"success": True, "mode": "patch", "files_modified": [str(path) for path in published]}
    if all_diags:
        res["diagnostics"] = all_diags
    return res


def patch_tool(
    *,
    cwd: str,
    mode: str = "replace",
    path: Optional[str] = None,
    old_string: Optional[str] = None,
    new_string: Optional[str] = None,
    edits: Optional[Any] = None,
    replace_all: bool = False,
    patch: Optional[str] = None,
    undo_mgr: Optional[TurnUndoManager] = None,
    trial: Optional[Callable[[Path, bytes], Optional[dict]]] = None,
) -> str:
    m = (mode or "replace").strip().lower()
    if m == "patch" or (patch and not path):
        if not isinstance(patch, str) or not patch.strip():
            return json.dumps({"error": "patch string is required for mode='patch'"})
        return json.dumps(_apply_v4a_patch(patch, cwd, undo_mgr=undo_mgr), ensure_ascii=False)

    if not path:
        return json.dumps({"error": "path is required for mode='replace'"})
    try:
        resolved = resolve_safe_path(path, cwd)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    if not resolved.is_file():
        return _not_found_payload(path, resolved, cwd)

    # Tolerate edits serialized as a JSON string by local models
    if isinstance(edits, str) and edits.strip().startswith("["):
        try:
            edits = json.loads(edits)
        except Exception:
            pass

    edit_list: list[dict[str, Any]] = []
    if edits is not None:
        if not isinstance(edits, list) or not edits:
            return json.dumps({"error": "edits must be a non-empty list of {old_string, new_string} objects"})
        edit_list = edits
    elif old_string is not None and new_string is not None:
        edit_list = [{"old_string": old_string, "new_string": new_string, "replace_all": replace_all}]
    else:
        return json.dumps({"error": "Provide either old_string+new_string or edits=[{old_string, new_string}, ...]"})

    initial = resolved.stat()
    raw, file_enc = _read_text_preserve(resolved)
    work = raw
    before_diags = collect_diagnostics(resolved, text=_norm_nl(work)) if diagnostics_enabled() else []

    # Atomic in-memory application of every edit in edits[]
    for idx, item in enumerate(edit_list, 1):
        if isinstance(item, dict):
            old_val = item.get("old_string") if "old_string" in item else item.get("old_text")
            new_val = item.get("new_string") if "new_string" in item else item.get("new_text")
        else:
            old_val = new_val = None
        if old_val is None or new_val is None:
            return json.dumps({"error": f"Edit #{idx}/{len(edit_list)} missing old_string/new_string (no changes written)"})
        work_next, err = _apply_single_replace(
            work, str(old_val), str(new_val), replace_all=bool(item.get("replace_all", replace_all))
        )
        if err is not None:
            return json.dumps({"error": f"Edit #{idx}/{len(edit_list)} failed (no changes written to {resolved}): {err}"})
        if work_next is not None:
            work = work_next

    try:
        written = work.encode(file_enc)
    except UnicodeEncodeError:
        return json.dumps({"error": f"Replacement cannot be represented in {file_enc} for {path}; file unchanged"})
    probe = None
    if trial:
        try:
            probe = trial(resolved, written)
        except (OSError, ValueError) as exc:
            return json.dumps({"error": f"Could not complete trial, no edit applied. {exc}"})
        if probe and probe.get("error"):
            return json.dumps(probe, ensure_ascii=False)
    newly_tracked = undo_mgr.record_before_write(resolved) if undo_mgr is not None else False
    try:
        publication = publish_patch(resolved, written, initial)
    except OSError as exc:
        if undo_mgr is not None and newly_tracked:
            undo_mgr.discard_uncommitted_write(resolved)
        return json.dumps({"error": f"Could not publish patch for {path}: {exc}"})
    if undo_mgr is not None:
        undo_mgr.record_after_write(resolved, written=written)
    sink = patch_receipt_sink.get()
    receipt = None
    if sink is not None:
        sha256 = hashlib.sha256(written).hexdigest()
        receipt = {"source": "Darkwing patch writer", "sha256": sha256, "saved": sink(str(resolved), sha256)}

    res: dict[str, Any] = {
        "success": True,
        "path": str(resolved),
        "edits_applied": len(edit_list),
    }
    if publication.startswith("in_place_"):
        res["publication"] = publication
    if receipt is not None:
        res["write_receipt"] = receipt
    previous = raw.encode(file_enc) if _tracks_savepoint(resolved, undo_mgr) and initial.st_size <= undo_mgr.max_file_bytes else None
    result = _finish_file_edit(res, resolved, _norm_nl(work), before_diags, previous, written, undo_mgr)
    if probe and res.get("success") and not res.get("diagnostics"):
        return json.dumps(dict(res, verification=probe), ensure_ascii=False)
    return result
