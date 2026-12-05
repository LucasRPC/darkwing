"""Strictly opt-in, SSRF-protected web docs fetcher for Darkwing.

Privacy & safety invariants:
- Disabled by default (`DARKWING_WEB_FETCH=1` or `/web on` required).
- Unconditionally blocked when `DARKWING_LOCAL_ONLY=1` or active prompt contains `[local-only]`.
- Only permits public `http://` / `https://` URLs; resolves DNS and blocks loopback,
  RFC-1918 private networks, link-local, multicast, and reserved IP ranges.
- Strips HTML boilerplate cleanly and archives oversized pages into `EpochArchiveStore`.
"""

from __future__ import annotations

from html.parser import HTMLParser
import ipaddress
import json
import re
import socket
from typing import Any, Optional
import urllib.error
from urllib.parse import urlsplit
import urllib.request

from darkwing.config import env_flag
from darkwing.core.epoch_archive import EpochArchiveStore
from darkwing.runtime.hybrid_router import local_only_enforced

_MAX_DOWNLOAD_BYTES = 1_500_000
_MAX_INLINE_CHARS = 12_000


def web_fetch_enabled() -> bool:
    return env_flag("DARKWING_WEB_FETCH", default=False)


class _ReadableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1
        elif t in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "pre", "section", "article"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t in ("p", "h1", "h2", "h3", "h4", "pre"):
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def validate_public_url(url: str) -> tuple[bool, str]:
    """Validate URL scheme and verify resolved IP(s) are strictly public."""
    raw = (url or "").strip()
    if not raw:
        return False, "URL is required"
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return False, "Malformed URL"
    if parsed.scheme not in ("http", "https"):
        return False, f"Blocked scheme {parsed.scheme!r}: only http/https allowed"
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "localhost.localdomain"):
        return False, "Blocked local/loopback host"
    if parsed.username is not None or parsed.password is not None:
        return False, "Credentials in URL are not allowed"

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError as exc:
        return False, f"DNS resolution failed for {host}: {exc}"

    if not infos:
        return False, f"Could not resolve host {host}"

    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return False, f"Invalid resolved IP: {ip_str}"
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False, f"Blocked non-public IP address ({ip_str}) for host {host}"

    return True, raw


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validates every HTTP 3xx redirect target against SSRF/private-IP rules."""

    max_redirections = 5

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Optional[urllib.request.Request]:
        ok, detail = validate_public_url(newurl)
        if not ok:
            raise urllib.error.URLError(f"Blocked redirect target: {detail}")
        return super().redirect_request(req, fp, code, msg, headers, detail)


def web_fetch_tool(
    url: str,
    *,
    archive_store: Optional[EpochArchiveStore] = None,
    user_prompt: str = "",
    force_local_only: bool = False,
    max_chars: int = _MAX_INLINE_CHARS,
    timeout: float = 15.0,
) -> str:
    """Fetch a public documentation URL as clean plain text (opt-in + SSRF-safe)."""
    if force_local_only or local_only_enforced(user_prompt):
        return json.dumps({"error": "Blocked: local-only mode is enforced (DARKWING_LOCAL_ONLY=1 or [local-only])."})
    if not web_fetch_enabled():
        return json.dumps({
            "error": "web_fetch is disabled by default for local privacy. Enable with `/web on` or DARKWING_WEB_FETCH=1."
        })

    ok, detail = validate_public_url(url)
    if not ok:
        return json.dumps({"error": detail})

    req = urllib.request.Request(
        detail,
        headers={"User-Agent": "Darkwing-LocalDocs/1.0 (+local-first)"},
    )
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    try:
        with opener.open(req, timeout=max(2.0, min(float(timeout), 30.0))) as resp:
            ctype = str(resp.headers.get("Content-Type") or "").lower()
            raw_bytes = resp.read(_MAX_DOWNLOAD_BYTES + 1)
            truncated_dl = len(raw_bytes) > _MAX_DOWNLOAD_BYTES
            if truncated_dl:
                raw_bytes = raw_bytes[:_MAX_DOWNLOAD_BYTES]
            text = raw_bytes.decode("utf-8", errors="replace")
    except Exception as exc:
        return json.dumps({"error": f"Failed to fetch {url}: {exc}"})

    if "html" in ctype or "<html" in text[:400].lower():
        parser = _ReadableHTMLParser()
        parser.feed(text)
        cleaned = parser.get_text()
    else:
        cleaned = text.strip()

    lim = max(500, min(int(max_chars or _MAX_INLINE_CHARS), 24_000))
    digest: Optional[str] = None
    if len(cleaned) > lim:
        if archive_store is not None:
            digest = archive_store.put("web_fetch", cleaned)
        shown = cleaned[:lim] + (
            f"\n\n[Truncated from {len(cleaned):,} chars; full text archived: read_archive(digest='{digest[:12]}', mode='read'|'search')]"
            if digest
            else f"\n\n[Truncated from {len(cleaned):,} chars]"
        )
    else:
        shown = cleaned

    out = {"url": detail, "total_chars": len(cleaned), "content": shown}
    if digest:
        out["archive_digest"] = digest[:12]
    return json.dumps(out, ensure_ascii=False)
