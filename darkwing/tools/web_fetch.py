"""Strictly opt-in, SSRF-protected web docs fetcher for Darkwing.

Privacy & safety invariants:
- Disabled by default (`DARKWING_WEB_FETCH=1` or `/web on` required).
- Unconditionally blocked when `DARKWING_LOCAL_ONLY=1` or active prompt contains `[local-only]`.
- Only permits public `http://` / `https://` URLs; resolves DNS and blocks loopback,
  RFC-1918 private networks, link-local, multicast, and reserved IP ranges.
- Strips HTML boilerplate cleanly and archives oversized pages into `EpochArchiveStore`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import html as _html
from html.parser import HTMLParser
import ipaddress
import json
import os
import re
import socket
from typing import Any, Optional
import urllib.error
from urllib.parse import quote, urlencode, urlsplit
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


_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WIN_DOCS_HINT_RE = re.compile(
    r"\b(?:win32|winapi|winnt|windows|virtualalloc|virtualprotect|ntdll|kernel32|user32|advapi32|"
    r"createfile|createprocess|directx|d3d11|d3d12|dxgi|powershell|wmi|registry|hkey|com\b|ole32|"
    r"msvc|dotnet|\.net|azure|wdk|ioctl|page_[a-z0-9_]+|mem_[a-z0-9_]+|error_[a-z0-9_]+)\b",
    re.I,
)
_WEB_DOCS_HINT_RE = re.compile(
    r"\b(?:mdn|javascript|typescript|ecmascript|dom\b|html5?|css|fetch\s+api|abortcontroller|"
    r"websocket|webgpu|webgl|indexeddb|serviceworker|cors\b|csp\b|aria-|http\s+(?:header|status))\b",
    re.I,
)


def _clean_snippet(raw: str, limit: int = 240) -> str:
    txt = _html.unescape(_HTML_TAG_RE.sub(" ", str(raw or "")))
    txt = re.sub(r"\s+", " ", txt).strip()
    if len(txt) > limit:
        txt = txt[: limit - 1].rstrip() + "…"
    return txt


def _fetch_json_public(url: str, *, headers: Optional[dict[str, str]] = None, timeout: float = 10.0) -> dict[str, Any]:
    ok, detail = validate_public_url(url)
    if not ok:
        raise ValueError(detail)
    req_headers = {
        "User-Agent": "Darkwing-LocalDocs/1.0 (+local-first)",
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(detail, headers=req_headers)
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    with opener.open(req, timeout=max(2.0, min(float(timeout), 20.0))) as resp:
        raw = resp.read(512_000)
        if str(resp.headers.get("Content-Encoding") or "").lower() == "gzip":
            raw = gzip.decompress(raw)
        data = json.loads(raw.decode("utf-8", errors="replace"))
    return data if isinstance(data, dict) else {}


def _search_ms_learn(query: str, limit: int, timeout: float) -> list[dict[str, str]]:
    url = "https://learn.microsoft.com/api/search?" + urlencode({
        "search": query,
        "locale": "en-us",
        "$top": str(limit),
    })
    data = _fetch_json_public(url, timeout=timeout)
    out: list[dict[str, str]] = []
    for item in (data.get("results") or [])[:limit]:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        out.append({
            "title": _clean_snippet(item.get("title") or "", 140),
            "url": str(item["url"]),
            "snippet": _clean_snippet(item.get("description") or "", 240),
            "source": "ms_learn",
        })
    return out


def _search_mdn(query: str, limit: int, timeout: float) -> list[dict[str, str]]:
    url = "https://developer.mozilla.org/api/v1/search?" + urlencode({"q": query, "size": str(limit)})
    data = _fetch_json_public(url, timeout=timeout)
    out: list[dict[str, str]] = []
    for item in (data.get("documents") or [])[:limit]:
        if not isinstance(item, dict) or not item.get("mdn_url"):
            continue
        mdn_path = str(item["mdn_url"])
        full_url = mdn_path if mdn_path.startswith("http") else f"https://developer.mozilla.org{mdn_path}"
        out.append({
            "title": _clean_snippet(item.get("title") or "", 140),
            "url": full_url,
            "snippet": _clean_snippet(item.get("summary") or "", 240),
            "source": "mdn",
        })
    return out


def _search_stackoverflow(query: str, limit: int, timeout: float) -> list[dict[str, str]]:
    url = "https://api.stackexchange.com/2.3/search/advanced?" + urlencode({
        "order": "desc",
        "sort": "relevance",
        "q": query,
        "site": "stackoverflow",
        "pagesize": str(limit),
    })
    data = _fetch_json_public(url, timeout=timeout)
    out: list[dict[str, str]] = []
    for item in (data.get("items") or [])[:limit]:
        if not isinstance(item, dict) or not item.get("link"):
            continue
        tags = ", ".join(str(t) for t in (item.get("tags") or [])[:4])
        score = item.get("score")
        answered = "answered" if item.get("is_answered") else "open"
        snip = f"[{answered}, score={score}] tags: {tags}" if tags else f"[{answered}, score={score}]"
        out.append({
            "title": _clean_snippet(item.get("title") or "", 160),
            "url": str(item["link"]),
            "snippet": snip,
            "source": "stackoverflow",
        })
    return out


def _search_wikipedia(query: str, limit: int, timeout: float) -> list[dict[str, str]]:
    url = "https://en.wikipedia.org/w/api.php?" + urlencode({
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": str(limit),
    })
    data = _fetch_json_public(url, timeout=timeout)
    out: list[dict[str, str]] = []
    for item in ((data.get("query") or {}).get("search") or [])[:limit]:
        if not isinstance(item, dict) or not item.get("title"):
            continue
        title = str(item["title"])
        out.append({
            "title": _clean_snippet(title, 140),
            "url": "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_")),
            "snippet": _clean_snippet(item.get("snippet") or "", 240),
            "source": "wikipedia",
        })
    return out


def _search_brave(query: str, limit: int, timeout: float, api_key: str) -> list[dict[str, str]]:
    url = "https://api.search.brave.com/res/v1/web/search?" + urlencode({"q": query, "count": str(limit)})
    data = _fetch_json_public(url, headers={"X-Subscription-Token": api_key}, timeout=timeout)
    out: list[dict[str, str]] = []
    for item in ((data.get("web") or {}).get("results") or [])[:limit]:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        out.append({
            "title": _clean_snippet(item.get("title") or "", 140),
            "url": str(item["url"]),
            "snippet": _clean_snippet(item.get("description") or "", 240),
            "source": "brave",
        })
    return out


def _select_search_sources(query: str, source: str = "auto", domain: str = "") -> list[str]:
    src = (source or "auto").strip().lower()
    dom = (domain or "").strip().lower()
    if src in ("ms_learn", "mdn", "stackoverflow", "wikipedia", "brave"):
        return [src]
    if "microsoft.com" in dom or "msdn" in dom:
        return ["ms_learn"]
    if "mozilla.org" in dom or "mdn" in dom:
        return ["mdn"]
    if "stackoverflow.com" in dom or "stackexchange.com" in dom:
        return ["stackoverflow"]
    if "wikipedia.org" in dom:
        return ["wikipedia"]
    if os.environ.get("BRAVE_API_KEY", "").strip():
        return ["brave"]
    if _WIN_DOCS_HINT_RE.search(query):
        return ["ms_learn", "stackoverflow"]
    if _WEB_DOCS_HINT_RE.search(query):
        return ["mdn", "stackoverflow"]
    return ["stackoverflow", "wikipedia"]


def web_search_tool(
    query: str,
    *,
    source: str = "auto",
    domain: str = "",
    max_results: int = 6,
    user_prompt: str = "",
    force_local_only: bool = False,
    timeout: float = 10.0,
) -> str:
    """Opt-in public documentation search across official JSON APIs (no scraping/CAPTCHA, SSRF-safe)."""
    if force_local_only or local_only_enforced(user_prompt):
        return json.dumps({"error": "Blocked: local-only mode is enforced (DARKWING_LOCAL_ONLY=1 or [local-only])."})
    if not web_fetch_enabled():
        return json.dumps({
            "error": "web_search is disabled by default for local privacy. Enable with `/web on` or DARKWING_WEB_FETCH=1."
        })
    q = (query or "").strip()
    if not q:
        return json.dumps({"error": "A non-empty search query is required."})

    lim = max(1, min(int(max_results or 6), 12))
    sources = _select_search_sources(q, source=source, domain=domain)
    brave_key = os.environ.get("BRAVE_API_KEY", "").strip()
    effective_q = f"site:{domain.strip()} {q}" if (domain.strip() and "brave" in sources and "site:" not in q.lower()) else q

    def _run_one(src_name: str) -> tuple[str, list[dict[str, str]], Optional[str]]:
        try:
            if src_name == "ms_learn":
                return src_name, _search_ms_learn(q, lim, timeout), None
            if src_name == "mdn":
                return src_name, _search_mdn(q, lim, timeout), None
            if src_name == "stackoverflow":
                return src_name, _search_stackoverflow(q, lim, timeout), None
            if src_name == "wikipedia":
                return src_name, _search_wikipedia(q, lim, timeout), None
            if src_name == "brave":
                if not brave_key:
                    return src_name, [], "BRAVE_API_KEY is not set"
                return src_name, _search_brave(effective_q, lim, timeout, brave_key), None
            return src_name, [], f"Unsupported source: {src_name}"
        except Exception as exc:
            return src_name, [], str(exc)

    results: list[dict[str, str]] = []
    errors: dict[str, str] = {}
    if len(sources) == 1:
        sname, hits, err = _run_one(sources[0])
        if err:
            errors[sname] = err
        results.extend(hits)
    else:
        with ThreadPoolExecutor(max_workers=len(sources)) as pool:
            futs = [pool.submit(_run_one, s) for s in sources]
            per_src: list[list[dict[str, str]]] = []
            for fut in futs:
                sname, hits, err = fut.result()
                if err:
                    errors[sname] = err
                if hits:
                    per_src.append(hits)
            # Interleave results across sources so primary docs stay near the top
            max_len = max((len(x) for x in per_src), default=0)
            for idx in range(max_len):
                for bucket in per_src:
                    if idx < len(bucket):
                        results.append(bucket[idx])

    dedup: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for r in results:
        u = r.get("url", "")
        if not u or u in seen_urls:
            continue
        seen_urls.add(u)
        dedup.append(r)
        if len(dedup) >= lim:
            break

    out: dict[str, Any] = {
        "query": q,
        "sources": sources,
        "results": dedup,
    }
    if dedup:
        out["hint"] = "Call web_fetch(url=...) on an authoritative result to verify exact API flags or documentation details."
    if errors and not dedup:
        out["errors"] = errors
    return json.dumps(out, ensure_ascii=False)
