"""Zero-dependency headless browser visual, layout, accessibility, and anti-slop auditor.

Uses any locally installed Chromium/Chrome/Edge (or Playwright's cached Chromium binary)
over native Chrome DevTools Protocol (CDP) via Python stdlib sockets — zero pip or npm
dependencies required.

When invoked on a local HTML file, starts an ephemeral loopback HTTP server for the
duration of the audit so relative CSS/JS/SVG/assets load cleanly, then tears everything
down cleanly in ``finally``.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from typing import Any, Optional
import urllib.parse
import urllib.request

from darkwing.tools.file_safety import resolve_safe_path


_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})

_AUDIT_JS = r"""
(() => {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const sw = document.documentElement.scrollWidth;
  const sh = document.documentElement.scrollHeight;

  function isVisible(el) {
    if (!el || el.nodeType !== 1) return false;
    const st = getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0.5 && r.height > 0.5;
  }

  function parseRGBA(str) {
    if (!str || str === 'transparent') return [0, 0, 0, 0];
    const m = str.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,\s/]+([\d.]+))?\s*\)/i);
    if (!m) return null;
    return [parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3]), m[4] === undefined ? 1 : parseFloat(m[4])];
  }

  function blendOver(fg, bg) {
    const a = fg[3];
    return [
      fg[0] * a + bg[0] * (1 - a),
      fg[1] * a + bg[1] * (1 - a),
      fg[2] * a + bg[2] * (1 - a),
      1,
    ];
  }

  function parseGradientBg(bgImg) {
    if (!bgImg || bgImg === 'none' || !/gradient\(/i.test(bgImg)) return null;
    const matches = Array.from(bgImg.matchAll(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,\s/]+([\d.]+))?\s*\)/gi));
    if (!matches.length) return null;
    // Use the last opaque-ish color stop (typically the dominant base stop in radial/linear gradients)
    for (let i = matches.length - 1; i >= 0; i--) {
      const m = matches[i];
      const a = m[4] === undefined ? 1 : parseFloat(m[4]);
      if (a > 0.5) return [parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3]), a];
    }
    const m = matches[matches.length - 1];
    return [parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3]), m[4] === undefined ? 1 : parseFloat(m[4])];
  }

  function effectiveBg(el) {
    const stack = [];
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const st = getComputedStyle(cur);
      const c = parseRGBA(st.backgroundColor);
      if (c && c[3] > 0.01) {
        stack.push(c);
        if (c[3] >= 0.99) break;
      } else {
        const gc = parseGradientBg(st.backgroundImage);
        if (gc && gc[3] > 0.01) {
          stack.push(gc);
          if (gc[3] >= 0.99) break;
        }
      }
      cur = cur.parentElement;
    }
    let res = [255, 255, 255, 1];
    for (let i = stack.length - 1; i >= 0; i--) {
      res = blendOver(stack[i], res);
    }
    return res;
  }

  function luminance(r, g, b) {
    const a = [r, g, b].map((v) => {
      v /= 255;
      return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    });
    return a[0] * 0.2126 + a[1] * 0.7152 + a[2] * 0.0722;
  }

  function contrastRatio(c1, c2) {
    const l1 = luminance(c1[0], c1[1], c1[2]);
    const l2 = luminance(c2[0], c2[1], c2[2]);
    return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  }

  // Headings & hierarchy
  const headings = Array.from(document.querySelectorAll('h1,h2,h3,h4,h5,h6')).filter(isVisible);
  const h1Count = headings.filter((h) => h.tagName === 'H1').length;
  const headingSkips = [];
  let prevLevel = 0;
  for (const h of headings) {
    const lvl = parseInt(h.tagName.slice(1), 10);
    if (prevLevel > 0 && lvl > prevLevel + 1) {
      headingSkips.push(`H${prevLevel}->H${lvl}: ${(h.textContent || '').trim().slice(0, 40)}`);
    }
    prevLevel = lvl;
  }

  // Orphaned form inputs
  const orphanedInputs = Array.from(document.querySelectorAll('input,select,textarea'))
    .filter((i) => {
      if (i.type === 'hidden' || !isVisible(i)) return false;
      const hasAria = !!(i.getAttribute('aria-label') || i.getAttribute('aria-labelledby'));
      return (!i.labels || i.labels.length === 0) && !hasAria;
    })
    .slice(0, 8)
    .map((i) => ({ tag: i.tagName.toLowerCase(), id: i.id || '', name: i.name || '', placeholder: i.placeholder || '' }));

  // Missing alt images
  const missingAlt = Array.from(document.querySelectorAll('img'))
    .filter((img) => isVisible(img) && img.getAttribute('alt') === null)
    .length;

  // Small tap targets on mobile
  const smallTapTargets = [];
  if (vw <= 500) {
    for (const el of document.querySelectorAll('button,a,input,select,[role="button"]')) {
      if (!isVisible(el)) continue;
      if (el.tagName === 'A' && el.closest('p,li')) continue;
      const r = el.getBoundingClientRect();
      if (r.width < 44 || r.height < 44) {
        smallTapTargets.push({
          tag: el.tagName.toLowerCase(),
          text: (el.textContent || el.getAttribute('aria-label') || '').trim().slice(0, 28),
          w: Math.round(r.width),
          h: Math.round(r.height),
        });
      }
    }
  }

  // Typography, contrast, tiny text above fold, decorative pills
  const fontFamilies = new Set();
  const bodySizes = new Set();
  const tinyAboveFold = [];
  const contrastFailures = [];
  let decorativePills = 0;
  let clippedHeadings = 0;
  let emDashCount = 0;

  const textEls = Array.from(document.querySelectorAll('h1,h2,h3,h4,p,li,a,button,span,label,th,td,small,div'));
  for (const el of textEls) {
    if (!isVisible(el)) continue;
    const st = getComputedStyle(el);
    const r = el.getBoundingClientRect();

    // Direct non-empty text check
    let directText = '';
    for (const node of el.childNodes) {
      if (node.nodeType === 3) directText += node.textContent || '';
    }
    directText = directText.trim();

    if (directText.length > 0) {
      const rawFam = (st.fontFamily || '').split(',')[0].trim().replace(/^["']|["']$/g, '');
      const famLow = rawFam.toLowerCase();
      let fam = rawFam;
      if (['ui-monospace', 'monospace', 'sfmono-regular', 'sf mono', 'menlo', 'monaco', 'consolas', 'cascadia code', 'cascadia mono', 'lucida console', 'courier new'].includes(famLow)) {
        fam = 'monospace';
      } else if (['system-ui', '-apple-system', 'ui-sans-serif', 'segoe ui', 'roboto', 'sans-serif'].includes(famLow)) {
        fam = 'system-sans';
      }
      if (fam) fontFamilies.add(fam);
      const fs = parseFloat(st.fontSize) || 16;
      const fw = parseInt(st.fontWeight, 10) || 400;

      if (['P', 'LI', 'TD', 'H2', 'H3', 'BUTTON', 'LABEL'].includes(el.tagName) && !el.closest('nav,header')) {
        bodySizes.add(Math.round(fs));
      }

      if (r.top < 900 && r.bottom > 0 && fs < 12.9) {
        tinyAboveFold.push({
          tag: el.tagName.toLowerCase(),
          px: Math.round(fs * 10) / 10,
          text: directText.slice(0, 32),
        });
      }

      if (!el.closest('pre,code')) {
        const ems = directText.match(/\u2014/g);
        if (ems) emDashCount += ems.length;
      }

      // Skip gradient clipped text (-webkit-text-fill-color: transparent) for RGB contrast
      const fg = parseRGBA(st.color);
      const bg = effectiveBg(el);
      const fillTransp = st.webkitTextFillColor === 'rgba(0, 0, 0, 0)' || st.webkitTextFillColor === 'transparent';
      if (fg && !fillTransp && fg[3] > 0.2) {
        const ratio = contrastRatio(blendOver(fg, bg), bg);
        const isLarge = fs >= 24 || (fs >= 18.66 && fw >= 700);
        const threshold = isLarge ? 3.0 : 4.5;
        if (ratio < threshold) {
          contrastFailures.push({
            tag: el.tagName.toLowerCase(),
            text: directText.slice(0, 30),
            ratio: Math.round(ratio * 100) / 100,
            need: threshold,
            fg: st.color,
            bg: `rgb(${Math.round(bg[0])},${Math.round(bg[1])},${Math.round(bg[2])})`,
          });
        }
      }
    }

    const visuallyHidden = r.width <= 1 && r.height <= 1 &&
      (st.clip !== 'auto' || st.clipPath !== 'none');
    if (!visuallyHidden && ['H1', 'H2', 'H3'].includes(el.tagName)) {
      if ((st.overflowX === 'hidden' || st.overflow === 'hidden') && el.scrollWidth > el.clientWidth + 2) {
        clippedHeadings += 1;
      }
    }

    // Non-interactive capsule pills (e.g. eyebrow/badge slop)
    if (['SPAN', 'DIV', 'P'].includes(el.tagName) && !el.closest('button,a,td,th')) {
      const br = parseFloat(st.borderTopLeftRadius) || 0;
      const bgc = parseRGBA(st.backgroundColor);
      const bw = parseFloat(st.borderTopWidth) || 0;
      if (br >= 99 && r.height > 12 && r.height <= 40 && r.width < 360 && ((bgc && bgc[3] > 0.02) || bw > 0)) {
        decorativePills += 1;
      }
    }
  }

  // CSS rules check: transition: all & prefers-reduced-motion
  let transitionAllCount = 0;
  let hasReducedMotion = false;
  for (const sheet of Array.from(document.styleSheets || [])) {
    let rules;
    try { rules = sheet.cssRules; } catch { continue; }
    if (!rules) continue;
    const walk = (list) => {
      for (const rule of Array.from(list)) {
        const txt = rule.cssText || '';
        if (rule.type === CSSRule.MEDIA_RULE && /prefers-reduced-motion/i.test(rule.conditionText || txt)) {
          hasReducedMotion = true;
        }
        if (rule.style && /\ball\b/i.test(rule.style.transition || rule.style.transitionProperty || '')) {
          transitionAllCount += 1;
        }
        if (rule.cssRules) walk(rule.cssRules);
      }
    };
    walk(rules);
  }

  contrastFailures.sort((a, b) => a.ratio - b.ratio);

  // Mobile breathing room (edge cramping & wide tables)
  const edgeCramped = [];
  let mobileWideTable = null;
  if (vw <= 500) {
    for (const el of document.querySelectorAll('h1,h2,h3,p,button,a.btn,a.cta')) {
      if (!isVisible(el)) continue;
      const r = el.getBoundingClientRect();
      if (el.closest('header,nav,table') && r.left >= 0 && r.right <= vw) continue;
      if (r.width > 40 && (r.left < 10 || (vw - r.right) < 10)) {
        // The element may be shifted by a transformed ancestor, not its padding.
        let node = el;
        while (node.parentElement && getComputedStyle(node).transform === 'none' &&
               !['fixed','absolute'].includes(getComputedStyle(node).position)) {
          node = node.parentElement;
        }
        const css = getComputedStyle(node);
        edgeCramped.push({
          tag: el.tagName.toLowerCase(),
          text: (el.textContent || '').trim().slice(0, 28),
          left: Math.round(r.left),
          rightGap: Math.round(vw - r.right),
          container: node.id ? '#' + node.id : node.tagName.toLowerCase(),
          css: {position:css.position, left:css.left, right:css.right, width:css.width,
                transform:css.transform, overflow:css.overflow, flexWrap:css.flexWrap},
        });
      }
    }
    for (const tbl of document.querySelectorAll('table')) {
      if (!isVisible(tbl)) continue;
      if (tbl.scrollWidth > vw) {
        mobileWideTable = { scrollWidth: Math.round(tbl.scrollWidth), viewportWidth: vw };
        break;
      }
    }
  }

  return {
    viewport: { width: vw, height: vh },
    scroll: { width: sw, height: sh },
    horizontal_overflow: sw > vw + 1,
    lang: document.documentElement.lang || '',
    title: document.title || '',
    meta_viewport: document.querySelector('meta[name="viewport"]')?.content || '',
    h1_count: h1Count,
    heading_skips: headingSkips.slice(0, 6),
    clipped_headings: clippedHeadings,
    orphaned_inputs: orphanedInputs,
    missing_alt_images: missingAlt,
    small_tap_targets: smallTapTargets.slice(0, 8),
    edge_cramped: edgeCramped.slice(0, 6),
    wide_table: mobileWideTable,
    font_families: Array.from(fontFamilies).slice(0, 8),
    body_font_sizes_px: Array.from(bodySizes).sort((a, b) => a - b),
    tiny_text_above_fold: tinyAboveFold.slice(0, 6),
    contrast_failures: contrastFailures.slice(0, 8),
    transition_all_count: transitionAllCount,
    has_reduced_motion_css: hasReducedMotion,
    decorative_pills_count: decorativePills,
    em_dash_count: emDashCount,
  };
})()
"""


def find_chromium_binaries() -> list[str]:
    """Return ordered list of locally installed headless-capable Chromium/Chrome/Edge binaries.

    On Windows, dedicated ``chrome-headless-shell`` binaries (if present) are prioritized first
    because full GUI browsers can exit early when delegating to an existing desktop session.
    """
    out: list[str] = []
    seen: set[str] = set()

    def _add(path_like: str | Path) -> None:
        try:
            p = Path(path_like)
            if p.is_file():
                resolved = str(p.resolve())
                key = resolved.lower() if os.name == "nt" else resolved
                if key not in seen:
                    seen.add(key)
                    out.append(resolved)
        except OSError:
            pass

    override = (os.environ.get("DARKWING_BROWSER_BIN") or "").strip()
    if override:
        _add(override)

    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            pw_root = Path(local_app) / "ms-playwright"
            if pw_root.is_dir():
                for pat in (
                    "chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe",
                    "chromium_headless_shell-*/chrome-headless-shell-win/chrome-headless-shell.exe",
                ):
                    for m in sorted(pw_root.glob(pat), reverse=True):
                        _add(m)

    for cmd in ("chrome-headless-shell", "chrome", "google-chrome", "chromium", "chromium-browser", "msedge", "brave"):
        found = shutil.which(cmd)
        if found:
            _add(found)

    candidates: list[Path] = []
    if os.name == "nt":
        pf = os.environ.get("PROGRAMFILES", r"C:\Program Files")
        pf86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
        local_app = os.environ.get("LOCALAPPDATA", "")
        candidates.extend([
            Path(pf) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(pf86) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(pf86) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            Path(pf) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            Path(pf) / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
        ])
        if local_app:
            pw_root = Path(local_app) / "ms-playwright"
            if pw_root.is_dir():
                for pat in (
                    "chromium-*/chrome-win64/chrome.exe",
                    "chromium-*/chrome-win/chrome.exe",
                ):
                    candidates.extend(sorted(pw_root.glob(pat), reverse=True))
    else:
        candidates.extend([
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
            Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
            Path("/usr/bin/google-chrome"),
            Path("/usr/bin/chromium"),
            Path("/usr/bin/chromium-browser"),
        ])
        for pw_root in (
            Path.home() / ".cache" / "ms-playwright",
            Path.home() / "Library" / "Caches" / "ms-playwright",
        ):
            if pw_root.is_dir():
                for pat in (
                    "chromium_headless_shell-*/chrome-linux/headless_shell",
                    "chromium-*/chrome-linux/chrome",
                    "chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium",
                ):
                    candidates.extend(sorted(pw_root.glob(pat), reverse=True))

    for p in candidates:
        _add(p)
    return out


def find_chromium_binary() -> Optional[str]:
    """Locate a local Chromium, Chrome, Edge, or Playwright Chromium binary."""
    bins = find_chromium_binaries()
    return bins[0] if bins else None


class _CDPWebSocket:
    """Minimal pure-stdlib RFC 6455 WebSocket client for local Chrome DevTools Protocol."""

    def __init__(self, ws_url: str, *, timeout: float = 20.0) -> None:
        parsed = urllib.parse.urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(req.encode("ascii"))

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP WebSocket handshake closed early")
            buf += chunk
        header_bytes, self._leftover = buf.split(b"\r\n\r\n", 1)
        first_line = header_bytes.split(b"\r\n", 1)[0].decode("latin1", errors="replace")
        if " 101 " not in first_line:
            raise ConnectionError(f"CDP WebSocket handshake failed: {first_line}")

        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected.encode("ascii") not in header_bytes:
            raise ConnectionError("CDP WebSocket Sec-WebSocket-Accept mismatch")

        self._next_id = 0
        self.events: list[dict[str, Any]] = []

    def _recv_exact(self, n: int) -> bytes:
        out = bytearray()
        if self._leftover:
            take = min(n, len(self._leftover))
            out.extend(self._leftover[:take])
            self._leftover = self._leftover[take:]
        while len(out) < n:
            chunk = self._sock.recv(max(4096, n - len(out)))
            if not chunk:
                raise ConnectionError("CDP WebSocket connection closed")
            need = n - len(out)
            if len(chunk) <= need:
                out.extend(chunk)
            else:
                out.extend(chunk[:need])
                self._leftover = chunk[need:]
        return bytes(out)

    def _send_frame(self, payload: bytes, opcode: int = 0x1) -> None:
        mask = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | opcode])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> Optional[str]:
        chunks: list[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            data = self._recv_exact(length) if length else b""
            if masked:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:  # close
                return None
            if opcode == 0x9:  # ping -> pong
                self._send_frame(data, opcode=0xA)
                continue
            if opcode == 0xA:  # pong
                continue
            chunks.append(data)
            if fin:
                return b"".join(chunks).decode("utf-8", errors="replace")

    def call(self, method: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        self._next_id += 1
        call_id = self._next_id
        msg = {"id": call_id, "method": method, "params": params or {}}
        self._send_frame(json.dumps(msg, ensure_ascii=False).encode("utf-8"))
        while True:
            raw = self._recv_message()
            if raw is None:
                raise ConnectionError(f"CDP closed while awaiting {method}")
            obj = json.loads(raw)
            if obj.get("id") == call_id:
                if "error" in obj:
                    raise RuntimeError(f"CDP {method} error: {obj['error']}")
                return obj.get("result") or {}
            if "method" in obj:
                self.events.append(obj)

    def drain_events(self, duration_s: float = 0.25) -> None:
        end = time.monotonic() + max(0.0, duration_s)
        old_timeout = self._sock.gettimeout()
        try:
            while time.monotonic() < end:
                rem = max(0.02, end - time.monotonic())
                self._sock.settimeout(rem)
                try:
                    raw = self._recv_message()
                except socket.timeout:
                    break
                if raw is None:
                    break
                obj = json.loads(raw)
                if "method" in obj:
                    self.events.append(obj)
        finally:
            self._sock.settimeout(old_timeout)

    def close(self) -> None:
        try:
            self._send_frame(b"", opcode=0x8)
        except Exception:
            pass
        try:
            self._sock.close()
        except Exception:
            pass


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


def _start_static_server(root_dir: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    handler = functools.partial(_QuietHandler, directory=str(root_dir))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def _resolve_target(target: str, *, cwd: str, root_dir: Optional[str] = None) -> tuple[Optional[str], Optional[Path], Optional[str]]:
    """Return ``(url, static_root_to_serve_or_None, error_or_None)``."""
    raw = (target or "").strip()
    if not raw:
        return None, None, "web_inspect requires a local HTML file path or localhost http:// URL."

    if raw.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(raw)
        host = (parsed.hostname or "").lower()
        if host not in _LOCAL_HOSTS:
            return None, None, f"web_inspect only allows local files or localhost URLs (blocked host: {host!r})."
        return raw, None, None

    try:
        p = resolve_safe_path(raw, cwd)
    except (ValueError, OSError) as exc:
        return None, None, str(exc)
    if not p.is_file():
        return None, None, f"Local HTML file not found: {p}"

    if root_dir:
        try:
            serve_root = resolve_safe_path(root_dir, cwd)
        except (ValueError, OSError) as exc:
            return None, None, str(exc)
        if not serve_root.is_dir():
            return None, None, f"root_dir is not a directory: {serve_root}"
    else:
        serve_root = p.parent

    try:
        rel = p.relative_to(serve_root).as_posix()
    except ValueError:
        serve_root = p.parent
        rel = p.name
    return urllib.parse.quote(rel), serve_root, None


def _launch_browser_cdp(binary: str, user_data_dir: Path, *, timeout_s: float = 15.0) -> tuple[subprocess.Popen[str], int]:
    is_headless_shell = "headless-shell" in Path(binary).name.lower() or "headless_shell" in Path(binary).name.lower()
    args = [
        binary,
        "--headless" if is_headless_shell else "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-sync",
        "--disable-extensions",
        "--hide-scrollbars",
        "--mute-audio",
        "--remote-debugging-address=127.0.0.1",
        "--remote-debugging-port=0",
        f"--user-data-dir={user_data_dir}",
        "about:blank",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        args,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
    port_box: list[int] = []
    err_lines: list[str] = []

    def _read_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            err_lines.append(line.strip())
            m = re.search(r"DevTools listening on ws://(?:127\.0\.0\.1|localhost):(\d+)/", line)
            if m and not port_box:
                port_box.append(int(m.group(1)))

    reader = threading.Thread(target=_read_stderr, daemon=True)
    reader.start()

    active_port_file = user_data_dir / "DevToolsActivePort"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if port_box:
            return proc, port_box[0]
        if active_port_file.is_file():
            try:
                first_ln = active_port_file.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
                if first_ln.isdigit() and int(first_ln) > 0:
                    return proc, int(first_ln)
            except Exception:
                pass
        if proc.poll() is not None:
            break
        time.sleep(0.05)

    try:
        proc.kill()
    except Exception:
        pass
    raise RuntimeError(f"Headless browser failed to expose CDP port. stderr: {' | '.join(err_lines[-6:])}")


def _get_page_ws_url(port: int) -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(10):
        try:
            with opener.open(f"http://127.0.0.1:{port}/json/list", timeout=3) as resp:
                targets = json.loads(resp.read().decode("utf-8"))
            for t in targets:
                if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                    return str(t["webSocketDebuggerUrl"])
        except Exception:
            pass
        time.sleep(0.1)
    with opener.open(f"http://127.0.0.1:{port}/json/new?about:blank", timeout=3) as resp:
        t = json.loads(resp.read().decode("utf-8"))
        if t.get("webSocketDebuggerUrl"):
            return str(t["webSocketDebuggerUrl"])
    raise RuntimeError("Could not obtain CDP page WebSocket target")


def _summarize_issues(desktop: dict[str, Any], mobile: dict[str, Any], console_errors: list[str], failed_requests: list[str]) -> list[str]:
    issues: list[str] = []
    if console_errors:
        issues.append(f"console_errors ({len(console_errors)}): {console_errors[0]}")
    if failed_requests:
        issues.append(f"failed_requests ({len(failed_requests)}): {failed_requests[0]}")
    if desktop.get("horizontal_overflow"):
        issues.append(f"desktop_horizontal_overflow: scrollWidth={desktop['scroll']['width']} > innerWidth={desktop['viewport']['width']}")
    if mobile.get("horizontal_overflow"):
        issues.append(f"mobile_horizontal_overflow: scrollWidth={mobile['scroll']['width']} > innerWidth={mobile['viewport']['width']}")
    if not desktop.get("lang"):
        issues.append("missing_html_lang: <html lang='...'> is absent")
    if not desktop.get("title"):
        issues.append("missing_title: <title> is empty")
    if not desktop.get("meta_viewport"):
        issues.append("missing_meta_viewport: <meta name='viewport'> is absent")
    if desktop.get("h1_count", 0) == 0:
        issues.append("missing_h1: page has no visible <h1>")
    if desktop.get("heading_skips"):
        issues.append(f"heading_hierarchy_skip: {desktop['heading_skips'][0]}")
    if desktop.get("clipped_headings", 0) > 0:
        issues.append(f"clipped_headings: {desktop['clipped_headings']} heading(s) clipped horizontally")
    if desktop.get("orphaned_inputs"):
        issues.append(f"orphaned_inputs: {len(desktop['orphaned_inputs'])} input(s) missing label/aria-label")
    if desktop.get("missing_alt_images", 0) > 0:
        issues.append(f"missing_alt_images: {desktop['missing_alt_images']} image(s) missing alt attribute")
    if mobile.get("small_tap_targets"):
        sample = mobile["small_tap_targets"][0]
        issues.append(f"small_mobile_tap_targets: {len(mobile['small_tap_targets'])} control(s) <44px (e.g. {sample['tag']} '{sample['text']}' {sample['w']}x{sample['h']})")
    if mobile.get("edge_cramped"):
        sample = mobile["edge_cramped"][0]
        issues.append(
            f"mobile_edge_cramp: {len(mobile['edge_cramped'])} element(s) flush against mobile edge "
            f"(e.g. {sample['tag']} '{sample['text']}' left={sample['left']}px rightGap={sample['rightGap']}px; "
            f"{sample.get('container', '')} transform={sample.get('css', {}).get('transform', 'unknown')})"
        )
    if mobile.get("wide_table"):
        wt = mobile["wide_table"]
        issues.append(
            f"mobile_wide_table: table width {wt['scrollWidth']}px exceeds mobile viewport ({wt['viewportWidth']}px); "
            "hide secondary columns or compact cells below 640px"
        )
    if desktop.get("tiny_text_above_fold"):
        sample = desktop["tiny_text_above_fold"][0]
        issues.append(f"tiny_text_above_fold: {len(desktop['tiny_text_above_fold'])} element(s) <13px above fold (e.g. {sample['px']}px '{sample['text']}')")
    if desktop.get("contrast_failures"):
        worst = desktop["contrast_failures"][0]
        issues.append(f"wcag_contrast_failure: {len(desktop['contrast_failures'])} element(s) below AA (worst {worst['ratio']}:1 < {worst['need']}:1 on '{worst['text']}')")
    if desktop.get("transition_all_count", 0) > 0:
        issues.append(f"transition_all: {desktop['transition_all_count']} CSS rule(s) use 'transition: all' (animate explicit properties instead)")
    if not desktop.get("has_reduced_motion_css"):
        issues.append("missing_reduced_motion: no @media (prefers-reduced-motion: reduce) rule found")
    if desktop.get("decorative_pills_count", 0) > 0:
        issues.append(f"decorative_pills: {desktop['decorative_pills_count']} non-interactive rounded-full capsule(s) detected")
    if desktop.get("em_dash_count", 0) > 0:
        issues.append(f"em_dashes_in_copy: {desktop['em_dash_count']} em-dash character(s) found in visible copy")
    if len(desktop.get("font_families") or []) > 2:
        issues.append(f"too_many_font_families: {len(desktop['font_families'])} families ({', '.join(desktop['font_families'])})")
    if len(desktop.get("body_font_sizes_px") or []) > 4:
        issues.append(f"too_many_body_font_sizes: {len(desktop['body_font_sizes_px'])} distinct sizes ({desktop['body_font_sizes_px']})")
    return issues


def web_inspect_tool(
    target: str,
    *,
    cwd: str,
    root_dir: Optional[str] = None,
    wait_ms: int = 400,
    capture_screenshots: bool = True,
    screenshot_dir: Optional[str] = None,
) -> str:
    """Render a local HTML file or localhost URL in headless Chromium, audit DOM/a11y, and capture desktop+mobile screenshots."""
    resolved, serve_root, err = _resolve_target(target, cwd=cwd, root_dir=root_dir)
    if err:
        return json.dumps({"ok": False, "error": err}, ensure_ascii=False)

    binaries = find_chromium_binaries()
    if not binaries:
        return json.dumps(
            {
                "ok": False,
                "error": (
                    "No local Chrome, Edge, or Playwright Chromium binary found. "
                    "Install Chrome/Edge or set DARKWING_BROWSER_BIN."
                ),
            },
            ensure_ascii=False,
        )

    srv: Optional[http.server.ThreadingHTTPServer] = None
    proc: Optional[subprocess.Popen[str]] = None
    cdp: Optional[_CDPWebSocket] = None
    tmp_profile = Path(tempfile.mkdtemp(prefix="darkwing_cdp_"))

    if screenshot_dir:
        out_dir = Path(screenshot_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(tempfile.gettempdir()) / "darkwing_web_inspect"
        out_dir.mkdir(parents=True, exist_ok=True)
    run_tag = f"{int(time.time())}_{os.getpid()}"

    try:
        if serve_root is not None:
            srv, http_port = _start_static_server(serve_root)
            url = f"http://127.0.0.1:{http_port}/{resolved}"
        else:
            assert resolved is not None
            url = resolved

        last_launch_err: Optional[Exception] = None
        cdp_port = 0
        for idx, cand_bin in enumerate(binaries[:4]):
            cand_profile = tmp_profile / f"b{idx}"
            cand_profile.mkdir(parents=True, exist_ok=True)
            try:
                proc, cdp_port = _launch_browser_cdp(cand_bin, cand_profile)
                break
            except Exception as exc:
                last_launch_err = exc
                proc = None
        if proc is None:
            raise last_launch_err or RuntimeError("Headless browser failed to expose CDP port.")
        ws_url = _get_page_ws_url(cdp_port)
        cdp = _CDPWebSocket(ws_url, timeout=20.0)

        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call("Network.enable")

        # 1. Desktop 1440x900
        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False},
        )
        cdp.call("Page.navigate", {"url": url})
        # Wait for load + document.fonts.ready
        cdp.drain_events(min(2.0, max(0.3, wait_ms / 1000.0)))
        cdp.call(
            "Runtime.evaluate",
            {
                "expression": "Promise.race([document.fonts ? document.fonts.ready : Promise.resolve(), new Promise(r => setTimeout(r, 1200))])",
                "awaitPromise": True,
                "returnByValue": True,
            },
        )
        cdp.drain_events(0.15)

        desk_eval = cdp.call("Runtime.evaluate", {"expression": _AUDIT_JS, "returnByValue": True})
        desktop_audit = (desk_eval.get("result") or {}).get("value") or {}

        screenshots: list[dict[str, str]] = []
        if capture_screenshots:
            shot = cdp.call("Page.captureScreenshot", {"format": "jpeg", "quality": 82})
            p_top = out_dir / f"inspect_{run_tag}_desktop_top.jpg"
            p_top.write_bytes(base64.b64decode(shot["data"]))
            screenshots.append({"label": "desktop_top (1440x900)", "path": str(p_top)})

            sh = int((desktop_audit.get("scroll") or {}).get("height") or 900)
            if sh > 1050:
                scroll_y = min(850, max(300, sh - 900))
                cdp.call("Runtime.evaluate", {"expression": f"window.scrollTo(0, {scroll_y});"})
                cdp.drain_events(0.25)
                shot_sc = cdp.call("Page.captureScreenshot", {"format": "jpeg", "quality": 82})
                p_sc = out_dir / f"inspect_{run_tag}_desktop_scroll.jpg"
                p_sc.write_bytes(base64.b64decode(shot_sc["data"]))
                screenshots.append({"label": f"desktop_scroll (1440x900 @ y={scroll_y})", "path": str(p_sc)})
                cdp.call("Runtime.evaluate", {"expression": "window.scrollTo(0, 0);"})

        # 2. Mobile 390x844
        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True},
        )
        cdp.drain_events(0.25)
        mob_eval = cdp.call("Runtime.evaluate", {"expression": _AUDIT_JS, "returnByValue": True})
        mobile_audit = (mob_eval.get("result") or {}).get("value") or {}

        if capture_screenshots:
            shot_mob = cdp.call("Page.captureScreenshot", {"format": "jpeg", "quality": 82})
            p_mob = out_dir / f"inspect_{run_tag}_mobile.jpg"
            p_mob.write_bytes(base64.b64decode(shot_mob["data"]))
            screenshots.append({"label": "mobile (390x844)", "path": str(p_mob)})

        # Collect console errors & failed requests from CDP events
        console_errors: list[str] = []
        failed_requests: list[str] = []
        for ev in cdp.events:
            m = ev.get("method")
            params = ev.get("params") or {}
            if m == "Runtime.exceptionThrown":
                detail = params.get("exceptionDetails") or {}
                exc = detail.get("exception") or {}
                reason = exc.get("description") or exc.get("value") or detail.get("text") or "Uncaught JS exception"
                source = detail.get("url") or url
                line = int(detail.get("lineNumber") or 0) + 1
                column = int(detail.get("columnNumber") or 0) + 1
                message = str(reason).partition("\n")[0][:300]
                console_errors.append(f"{message} at {source[:200]}:{line}:{column}")
            elif m == "Runtime.consoleAPICalled" and params.get("type") == "error":
                args_txt = " ".join(str(a.get("value") or a.get("description") or "") for a in (params.get("args") or []))
                console_errors.append((args_txt or "console.error")[:180])
            elif m == "Network.responseReceived":
                resp = params.get("response") or {}
                status = int(resp.get("status") or 0)
                rurl = str(resp.get("url") or "")
                if status >= 400 and not rurl.endswith("/favicon.ico"):
                    failed_requests.append(f"HTTP {status} {rurl[:120]}")

        issues = _summarize_issues(desktop_audit, mobile_audit, console_errors, failed_requests)
        payload: dict[str, Any] = {
            "ok": True,
            "target": target,
            "url": url,
            "issue_count": len(issues),
            "issues": issues,
            "desktop": desktop_audit,
            "mobile": {
                "viewport": mobile_audit.get("viewport"),
                "scroll": mobile_audit.get("scroll"),
                "horizontal_overflow": mobile_audit.get("horizontal_overflow"),
                "small_tap_targets": mobile_audit.get("small_tap_targets"),
                "edge_cramped": mobile_audit.get("edge_cramped"),
                "wide_table": mobile_audit.get("wide_table"),
                "clipped_headings": mobile_audit.get("clipped_headings"),
            },
            "console_errors": console_errors[:8],
            "failed_requests": failed_requests[:8],
            "screenshots": screenshots,
        }
        return json.dumps(payload, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "target": target, "error": str(exc)}, ensure_ascii=False)
    finally:
        if cdp is not None:
            cdp.close()
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
        shutil.rmtree(tmp_profile, ignore_errors=True)
