"""Standalone Darkwing CLI — 'Flight Deck' Rich/PTK REPL + 3-engine RTX 3090 hub + Vision + --web."""

from __future__ import annotations

import argparse
from collections import deque
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, Callable, Optional

from darkwing.config import (
    env_flag,
    get_darkwing_home,
    load_config,
    save_default_config_if_missing,
    update_config_feature,
    update_config_model_setting,
)
from darkwing.core.prompt_sharpen import sharpen_prompt
from darkwing.tools.command_guard import get_permission_mode
from darkwing.tools.file_safety import get_read_block_error, redact_secrets

from darkwing.runtime.adaptive_thinking import is_glimmer_model, next_thinking_effort, normalize_thinking_effort
from darkwing.runtime.local_qwen import (
    ENGINE_ORDER,
    ENGINE_SPECS,
    GlimmerControl,
    LocalEngineHub,
    Qwen4Control,
    QwenControl,
    SeppiaControl,
    StrataControl,
    resolve_engine_key,
)

if TYPE_CHECKING:
    from darkwing.cli.ui import DarkwingUI
    from darkwing.core.agent import DarkwingAgent
else:
    def DarkwingAgent(**kwargs):
        """Load the agent and its provider SDKs only for a real session."""
        from darkwing.core.agent import DarkwingAgent as Agent
        return Agent(**kwargs)


_AT_FILE_RE = re.compile(r"(?:^|(?<=\s))@([A-Za-z0-9_./\\-]{1,180})")


def _win32_clipboard_has_image_format() -> bool:
    """Fast (<0.05ms) Win32 check for DIB/bitmap/PNG image formats on the clipboard."""
    if os.name != "nt":
        return False
    try:
        user32 = ctypes.windll.user32
        # CF_BITMAP=2, CF_DIB=8, CF_DIBV5=17, plus registered "PNG" format used by browsers/Snipping Tool
        for fmt in (2, 8, 17):
            if user32.IsClipboardFormatAvailable(fmt):
                return True
        png_fmt = user32.RegisterClipboardFormatW("PNG")
        if png_fmt and user32.IsClipboardFormatAvailable(png_fmt):
            return True
    except Exception:
        return False
    return False


def grab_clipboard_text() -> Optional[str]:
    """Read plain Unicode text from the Windows clipboard in <1ms (fallback for Ctrl+V)."""
    if os.name != "nt":
        return None
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        cf_unicodetext = 13
        if not user32.IsClipboardFormatAvailable(cf_unicodetext):
            return None
        user32.GetClipboardData.argtypes = [ctypes.c_uint]
        user32.GetClipboardData.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        if not user32.OpenClipboard(None):
            return None
        try:
            handle = user32.GetClipboardData(cf_unicodetext)
            if not handle:
                return None
            ptr = kernel32.GlobalLock(handle)
            if not ptr:
                return None
            try:
                val = ctypes.wstring_at(ptr)
                return val if val else None
            finally:
                kernel32.GlobalUnlock(handle)
        finally:
            user32.CloseClipboard()
    except Exception:
        return None


def grab_clipboard_image(home: Optional[Path] = None) -> Optional[Path]:
    """Capture a screenshot or copied image from the Windows clipboard into ``~/.darkwing/clipboard/``."""
    out_dir = (home or get_darkwing_home()) / "clipboard"
    try:
        from PIL import Image, ImageGrab
        data = ImageGrab.grabclipboard()
        if isinstance(data, list):
            for item in data:
                p = Path(str(item))
                if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"):
                    return p
        elif isinstance(data, Image.Image):
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out_path = out_dir / f"clip_{stamp}.png"
            data.save(out_path, format="PNG")
            return out_path
    except Exception:
        pass

    # Windows fallback for PNG-stream / Snipping Tool / browser clipboard entries that PIL misses
    if os.name == "nt" and _win32_clipboard_has_image_format():
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_path = out_dir / f"clip_{stamp}.png"
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "Add-Type -AssemblyName System.Drawing; "
            "$img = [System.Windows.Forms.Clipboard]::GetImage(); "
            "if ($null -ne $img) { "
            f"$img.Save('{str(out_path).replace(chr(39), chr(39)*2)}', [System.Drawing.Imaging.ImageFormat]::Png); "
            "exit 0 } else { exit 1 }"
        )
        try:
            r = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )
            if r.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
                return out_path
        except Exception:
            pass
    return None


def _parse_image_cmd(rest: str) -> tuple[Optional[str], str]:
    text = rest.strip()
    if not text:
        return None, ""
    try:
        tokens = shlex.split(text, posix=False)
    except ValueError:
        tokens = text.split(None, 1)
    if not tokens:
        return None, ""
    img = tokens[0].strip().strip('"').strip("'")
    prompt = " ".join(tokens[1:]).strip() if len(tokens) > 1 else "Describe this image in detail."
    return img, prompt


def expand_at_mentions(text: str, cwd: str) -> tuple[str, list[str]]:
    """Resolve inline ``@path/to/file`` mentions confined safely inside ``cwd``.

    Returns ``(augmented_prompt, attached_relative_paths)``. Small files (<=4 KB, up to 3)
    are attached directly so the model skips redundant read calls; larger files include
    their verified relative path and size.
    """
    root = Path(cwd).resolve()
    attached: list[str] = []
    seen: set[str] = set()
    snippets: list[str] = []

    for m in _AT_FILE_RE.finditer(text):
        raw_rel = m.group(1).strip().rstrip(".,;:!?)\"'")
        if not raw_rel or raw_rel in seen:
            continue
        try:
            cand = (root / raw_rel).resolve()
            cand.relative_to(root)
        except Exception:
            continue
        if get_read_block_error(cand) or not cand.is_file():
            continue
        rel_posix = cand.relative_to(root).as_posix()
        if rel_posix in seen:
            continue
        seen.add(rel_posix)
        attached.append(rel_posix)
        try:
            with cand.open("rb") as stream:
                data = stream.read(4001)
            if len(data) > 4000 or len(snippets) >= 3:
                snippets.append(f"### @{rel_posix} ({cand.stat().st_size:,} bytes — use read_file to inspect sections)")
            elif b"\x00" in data:
                snippets.append(f"### @{rel_posix} (binary file)")
            else:
                content, _ = redact_secrets(data.decode("utf-8", errors="replace"), path=cand)
                n_lines = len(content.splitlines())
                snippets.append(f"### @{rel_posix} ({n_lines} lines)\n```\n{content.rstrip()}\n```")
        except OSError:
            snippets.append(f"### @{rel_posix}")

    if not snippets:
        return text, []
    block = "\n\n[Attached workspace @file references]\n" + "\n\n".join(snippets)
    return text + block, attached


def _make_confirm_callback(ui: DarkwingUI, pause_watch: threading.Event) -> object:
    def _confirm(command: str, reason: str) -> bool:
        from darkwing.tools.command_guard import set_permission_mode

        pause_watch.set()
        try:
            ui.render_safety_prompt(command, reason)
            sys.stdout.flush()
            try:
                ans = input("Allow this destructive command? [y/N/a(lways)]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return False
            if ans in ("a", "always", "auto"):
                set_permission_mode("auto")
                ui.warn("Permissions set to AUTO for this session (/permissions ask to re-enable prompts).")
                return True
            return ans in ("y", "yes")
        finally:
            pause_watch.clear()

    return _confirm


class _TurnInputController:
    """Thread-safe live type-ahead, screenshot paste, and Esc/Ctrl+C cancel controller during active turns."""

    def __init__(
        self,
        *,
        on_cancel: Callable[[], None],
        on_background: Optional[Callable[[], str]] = None,
        on_slash_command: Optional[Callable[[str], Optional[str]]] = None,
        on_ui_update: Optional[Callable[[str, list[str], int, str], None]] = None,
        paste_image_fn: Optional[Callable[[], Optional[Path]]] = None,
        paste_text_fn: Optional[Callable[[], Optional[str]]] = None,
        paste_store: Optional[object] = None,
        history: Optional[list[str]] = None,
        on_record_history: Optional[Callable[[str], None]] = None,
    ) -> None:
        from darkwing.cli.ui import PasteStore

        self._lock = threading.Lock()
        self._on_cancel = on_cancel
        self._on_background = on_background
        self._on_slash_command = on_slash_command
        self._on_ui_update = on_ui_update
        self._on_record_history = on_record_history
        self._paste_image_fn = paste_image_fn
        self._paste_text_fn = paste_text_fn
        self._paste_store: PasteStore = paste_store if isinstance(paste_store, PasteStore) else PasteStore()
        self._draft: list[str] = []
        self._draft_images: list[Path] = []
        self._queue: deque[tuple[str, list[str]]] = deque()
        self._post_turn_commands: deque[tuple[str, list[str]]] = deque()
        self._history: list[str] = []
        for h_item in (history or []):
            h_clean = str(h_item).strip()
            if h_clean and (not self._history or self._history[-1] != h_clean):
                self._history.append(h_clean)
        self._history_idx: Optional[int] = None
        self._history_saved_draft: str = ""
        self._pending_scan_prefix: Optional[str] = None
        self._in_bracketed_paste = False
        self._bracketed_paste_buf: list[str] = []
        self._bracketed_paste_tail = ""
        self.cancelled = False

    def _reset_history_cursor(self) -> None:
        self._history_idx = None
        self._history_saved_draft = ""

    def _append_history_unlocked(self, text: str) -> bool:
        clean = (text or "").strip()
        if not clean:
            return False
        if not self._history or self._history[-1] != clean:
            self._history.append(clean)
            if len(self._history) > 250:
                self._history = self._history[-250:]
            return True
        return False

    def _navigate_history(self, delta: int) -> None:
        """Navigate prompt history (delta=-1 for Up/older, delta=+1 for Down/newer)."""
        changed = False
        with self._lock:
            if not self._history:
                return
            if delta < 0:
                if self._history_idx is None:
                    self._history_saved_draft = "".join(self._draft)
                    self._history_idx = len(self._history) - 1
                elif self._history_idx > 0:
                    self._history_idx -= 1
                else:
                    return
                recalled = self._history[self._history_idx]
                self._paste_store.clear()
                self._draft = [recalled] if recalled else []
                changed = True
            elif delta > 0:
                if self._history_idx is None:
                    return
                if self._history_idx < len(self._history) - 1:
                    self._history_idx += 1
                    recalled = self._history[self._history_idx]
                    self._paste_store.clear()
                    self._draft = [recalled] if recalled else []
                else:
                    self._history_idx = None
                    restored = self._history_saved_draft
                    self._history_saved_draft = ""
                    self._paste_store.clear()
                    self._draft = [restored] if restored else []
                changed = True
        if changed:
            self._emit_ui()

    def _handle_extended_scan_code(self, scan: Optional[str], *, prefix: str = "\xe0") -> None:
        if not scan:
            return
        if scan == "H":  # Up Arrow
            self._navigate_history(-1)
        elif scan == "P":  # Down Arrow
            self._navigate_history(+1)
        elif prefix == "\x00" and scan == "/":  # Win32 console Alt+V (VK_V scan 0x2F)
            self._attach_image_or_notice(fallback_text=False)
        elif prefix == "\x00" and scan == "-":  # Win32 console Alt+X (VK_X scan 0x2D)
            with self._lock:
                self._draft_images.clear()
            self._emit_ui("Cleared attached draft image(s)")
        # Other Win32 extended keys (K=Left, M=Right, G=Home, O=End, S=Del, I=PgUp, Q=PgDn, Fn)
        # are intentionally consumed here so their scan-code letters never leak into _draft.

    def _emit_ui(self, notice: str = "") -> None:
        if self._on_ui_update is None:
            return
        with self._lock:
            draft_s = "".join(self._draft)
            q_previews = [
                (txt if txt else f"[{len(imgs)} image(s)]")
                for txt, imgs in (*self._queue, *self._post_turn_commands)
            ]
            n_img = len(self._draft_images)
        self._on_ui_update(draft_s, q_previews, n_img, notice)

    def feed_paste(self, raw_text: str) -> None:
        """Insert a clipboard/bracketed paste atomically, collapsing large blocks into a paste pill."""
        if not raw_text:
            return
        notice = ""
        with self._lock:
            self._reset_history_cursor()
            cur = "".join(self._draft)
            del_n, ins_txt, bid, collapsed = self._paste_store.record_paste(raw_text, before_cursor=cur)
            if del_n > 0:
                cur = cur[:-del_n]
            if ins_txt:
                self._draft = [cur + ins_txt]
            if collapsed and bid is not None:
                full = self._paste_store.get_pill_text(ins_txt) or ""
                n_lines = full.count("\n") + 1
                notice = f"Pasted #{bid} ({n_lines} lines, {len(full):,} chars) · expands on Enter"
        self._emit_ui(notice)

    def _attach_image_or_notice(self, *, fallback_text: bool) -> None:
        img = self._paste_image_fn() if self._paste_image_fn is not None else None
        if img is not None:
            with self._lock:
                self._draft_images.append(Path(img))
            self._emit_ui(f"Attached {Path(img).name}")
            return
        if fallback_text and self._paste_text_fn is not None:
            txt = self._paste_text_fn()
            if txt:
                self.feed_paste(txt)
                return
        self._emit_ui("No image on clipboard (Win+Shift+S first)")

    def feed_char(
        self,
        ch: str,
        *,
        peek_next: Optional[Callable[[], Optional[str]]] = None,
        is_extended_prefix: bool = True,
    ) -> None:
        if not ch:
            return
        if ch == "\x03":  # Ctrl+C always cancels immediately
            self._pending_scan_prefix = None
            self._in_bracketed_paste = False
            self._bracketed_paste_buf.clear()
            self._bracketed_paste_tail = ""
            self.cancelled = True
            self._on_cancel()
            return

        if self._pending_scan_prefix is not None:
            pfx = self._pending_scan_prefix
            self._pending_scan_prefix = None
            self._handle_extended_scan_code(ch, prefix=pfx)
            return

        if self._in_bracketed_paste:
            # Persistent bracketed-paste state machine: survives arbitrary gaps and drains >512KB frames
            # cleanly until ESC[201~ without ever submitting embedded CR/LF as Enter.
            self._bracketed_paste_tail = (self._bracketed_paste_tail + ch)[-6:]
            if len(self._bracketed_paste_buf) < 512_000:
                self._bracketed_paste_buf.append(ch)
            if self._bracketed_paste_tail == "\x1b[201~":
                self._in_bracketed_paste = False
                self._bracketed_paste_tail = ""
                body = "".join(self._bracketed_paste_buf)
                self._bracketed_paste_buf.clear()
                if body.endswith("\x1b[201~"):
                    body = body[:-6]
                if body:
                    self.feed_paste(body)
            return

        if ch == "\x1b":  # Esc OR ANSI/Alt escape sequence (Windows Terminal VT mode)
            nxt = peek_next() if peek_next is not None else None
            if nxt is None:
                # Standalone Esc: clear active draft first; if draft is empty, cancel turn!
                with self._lock:
                    had_draft = bool(self._draft or self._draft_images)
                    self._draft.clear()
                    self._draft_images.clear()
                    self._paste_store.clear()
                    self._reset_history_cursor()
                if had_draft:
                    self._emit_ui("Draft cleared — press Esc again to cancel turn")
                else:
                    self.cancelled = True
                    self._on_cancel()
                return
            if nxt in ("v", "V"):  # Alt+V pastes clipboard screenshot
                self._attach_image_or_notice(fallback_text=False)
                return
            if nxt in ("x", "X"):  # Alt+X clears attached draft images
                with self._lock:
                    self._draft_images.clear()
                self._emit_ui("Cleared attached draft image(s)")
                return
            if nxt in ("[", "O") and peek_next is not None:
                # Drain CSI / SS3 sequences (arrow keys, Home/End/PgUp/Fn, or Bracketed Paste 200~...201~)
                seq_chars: list[str] = []
                for _ in range(16):
                    seq_ch = peek_next()
                    if seq_ch is None:
                        break
                    seq_chars.append(seq_ch)
                    if 0x40 <= ord(seq_ch) <= 0x7E:
                        break
                seq = "".join(seq_chars)
                if nxt == "[" and seq == "200~":
                    self._in_bracketed_paste = True
                    self._bracketed_paste_buf.clear()
                    self._bracketed_paste_tail = ""
                    # Opportunistically drain already-available paste chars without terminating on gap
                    while self._in_bracketed_paste:
                        pc = peek_next()
                        if pc is None:
                            break
                        self.feed_char(pc)
                elif seq == "A":  # ANSI Up Arrow (ESC[A / ESCOA)
                    self._navigate_history(-1)
                elif seq == "B":  # ANSI Down Arrow (ESC[B / ESCOB)
                    self._navigate_history(+1)
            return

        if is_extended_prefix and ch in ("\x00", "\xe0"):  # Win32 console extended scan-code prefix
            scan = peek_next() if peek_next is not None else None
            if scan is not None:
                self._handle_extended_scan_code(scan, prefix=ch)
            else:
                self._pending_scan_prefix = ch
            return

        if ch == "\x02":  # Ctrl+B moves active foreground command / wait to background
            mode = self._on_background() if self._on_background is not None else ""
            if mode == "foreground":
                self._emit_ui("Moved command to background — keep chatting!")
            elif mode == "wait":
                self._emit_ui("Detached wait — job keeps running in background")
            elif mode == "bg_wait":
                self._emit_ui("Returning to prompt — job keeps running in background")
            else:
                self._emit_ui("No running command to background")
            return

        if ch == "\x16":  # Ctrl+V smart paste (image first, else text)
            self._attach_image_or_notice(fallback_text=True)
            return

        if ch in ("\r", "\n"):  # Enter commits draft into queued follow-up / mid-turn steering (or executes live slash commands)
            slash_cmd: Optional[str] = None
            recorded_text: str = ""
            with self._lock:
                raw_text = "".join(self._draft).strip()
                text = self._paste_store.expand(raw_text, clear_after=True).strip() if raw_text else ""
                imgs = [str(p) for p in self._draft_images]
                if not text and not imgs:
                    return
                self._draft.clear()
                self._draft_images.clear()
                self._reset_history_cursor()
                if text.startswith("/") and not imgs:
                    from darkwing.cli.ui import resolve_slash_prefix
                    resolved = resolve_slash_prefix(text)
                    slash_cmd = resolved or text
                    if self._append_history_unlocked(slash_cmd):
                        recorded_text = slash_cmd
                else:
                    self._queue.append((text, imgs))
                    if text and self._append_history_unlocked(raw_text if "[Pasted text #" in raw_text else text):
                        recorded_text = raw_text if "[Pasted text #" in raw_text else text
            if recorded_text and self._on_record_history is not None:
                try:
                    self._on_record_history(recorded_text)
                except Exception:
                    pass
            if slash_cmd is not None:
                handled_note = self._on_slash_command(slash_cmd) if self._on_slash_command is not None else None
                if handled_note is not None:
                    self._emit_ui(handled_note)
                else:
                    with self._lock:
                        self._post_turn_commands.append((slash_cmd, []))
                    self._emit_ui(f"Queued `{slash_cmd}` for right after this turn (Esc to stop turn now)")
                return
            self._emit_ui("Sent — steers immediately while thinking, or after current tool")
            return

        if ch in ("\x08", "\x7f"):  # Backspace
            with self._lock:
                self._reset_history_cursor()
                if self._draft:
                    cur = "".join(self._draft)
                    pill = self._paste_store.trailing_pill(cur)
                    if pill:
                        rem = cur[: -len(pill)]
                        self._draft = [rem] if rem else []
                        if pill not in rem:
                            self._paste_store.discard_pill(pill)
                    else:
                        # Pop single char even if last entry was a pasted multi-char chunk
                        last = self._draft[-1]
                        if len(last) > 1:
                            self._draft[-1] = last[:-1]
                        else:
                            self._draft.pop()
            self._emit_ui()
            return

        if ch == "\x17":  # Ctrl+W delete word
            with self._lock:
                self._reset_history_cursor()
                cur = "".join(self._draft).rstrip()
                idx = cur.rfind(" ")
                new_s = cur[: idx + 1] if idx >= 0 else ""
                self._draft = [new_s] if new_s else []
            self._emit_ui()
            return

        if ch == "\x15":  # Ctrl+U clear draft
            with self._lock:
                self._reset_history_cursor()
                self._draft.clear()
                self._draft_images.clear()
                self._paste_store.clear()
            self._emit_ui("Draft cleared")
            return

        if ch == "\t":
            with self._lock:
                self._reset_history_cursor()
                cur = "".join(self._draft)
                if cur.lstrip().startswith("/"):
                    from darkwing.cli.ui import match_slash_commands
                    matches = match_slash_commands(cur, limit=1)
                    if matches:
                        self._draft = [matches[0][0]]
                else:
                    self._draft.append(" ")
            self._emit_ui()
            return

        if ch.isprintable():
            with self._lock:
                self._reset_history_cursor()
                self._draft.append(ch)
            self._emit_ui()

    def has_queued(self) -> bool:
        with self._lock:
            return bool(self._queue)

    def pop_queued(self) -> Optional[tuple[str, list[str]]]:
        with self._lock:
            if not self._queue:
                return None
            item = self._queue.popleft()
        self._emit_ui()
        return item

    def drain_remaining(self) -> tuple[list[tuple[str, list[str]]], str, list[Path]]:
        with self._lock:
            rem_q = [*self._queue, *self._post_turn_commands]
            self._queue.clear()
            self._post_turn_commands.clear()
            rem_draft = "".join(self._draft)
            self._draft.clear()
            rem_imgs = list(self._draft_images)
            self._draft_images.clear()
        return rem_q, rem_draft, rem_imgs


def _run_with_cancel_keys(
    agent: DarkwingAgent,
    ui: DarkwingUI,
    prompt: str,
    *,
    image_paths: Optional[list[str]] = None,
    pause_watch: threading.Event,
    pending_turns_out: Optional[deque[tuple[str, list[str]]]] = None,
    leftover_out: Optional[dict[str, object]] = None,
) -> dict:
    """Execute ``agent.run(...)`` with live type-ahead queuing, mid-turn steering, and instant Esc/Ctrl+C cancel."""
    stop_watch = threading.Event()
    notified = {"done": False}

    def _trigger_cancel() -> None:
        if not notified["done"]:
            notified["done"] = True
            ui.end_turn_display()
            ui.warn("Cancelling active turn...")
        agent.cancel()

    def _sigint_handler(_signum: int, _frame: object) -> None:
        _trigger_cancel()

    def _handle_live_slash(cmd_line: str) -> Optional[str]:
        low_c = cmd_line.strip().lower()
        if low_c.startswith("/verbose"):
            rest = low_c[8:].strip()
            if rest == "on":
                ui.verbose_tools = True
            elif rest == "off":
                ui.verbose_tools = False
            else:
                ui.verbose_tools = not ui.verbose_tools
            try:
                update_config_feature("verbose_tools", ui.verbose_tools, home=agent.home)
            except OSError:
                pass
            return f"Verbose: {'ON' if ui.verbose_tools else 'OFF (compact)'} (saved)"
        if low_c.startswith("/think"):
            rest = low_c[6:].strip()
            if rest in ("auto", "adaptive", "off", "none", "0", "low", "high", "on", "deep", "xhigh", "max"):
                norm = normalize_thinking_effort(rest)
                agent.settings.thinking_effort = norm
                agent.settings.enable_thinking = norm in ("low", "high", "xhigh")
                try:
                    update_config_model_setting("thinking_effort", norm, home=agent.home)
                    update_config_model_setting("enable_thinking", agent.settings.enable_thinking, home=agent.home)
                except OSError:
                    pass
                return f"Thinking: {norm.upper()} (saved)"
            cur = str(getattr(agent.settings, "thinking_effort", "auto") or "auto").upper()
            return f"Thinking is {cur} (/think auto|off|low|high|xhigh)"
        if low_c == "/permissions" or low_c.startswith("/permissions ") or low_c == "/perm" or low_c.startswith("/perm "):
            from darkwing.tools.command_guard import normalize_permission_mode, set_permission_mode
            toks = [t for t in cmd_line.split()[1:] if t.lower() not in ("--save", "-s", "save", "default")]
            if toks:
                target_m = normalize_permission_mode(toks[0])
                if target_m is not None:
                    set_permission_mode(target_m)
                    if any(t.lower() in ("--save", "-s", "save", "default") for t in cmd_line.split()[1:]):
                        try:
                            update_config_feature("permissions_mode", target_m, home=agent.home)
                        except OSError:
                            pass
                    return f"Permissions: {target_m.upper()}"
            return f"Permissions: {get_permission_mode().upper()} (/permissions ask|auto|deny)"
        if low_c == "/bg" or low_c.startswith("/bg "):
            tmgr = getattr(agent, "terminal_mgr", None)
            if tmgr is None:
                return "No background jobs"
            parts = cmd_line.split()
            if len(parts) >= 3 and parts[1].lower() in ("kill", "stop"):
                res_bg = json.loads(tmgr.manage_process("kill", job_id=parts[2]))
                return f"Stopped {parts[2]}" if res_bg.get("stopped") else str(res_bg.get("error") or "Unknown job")
            running = tmgr.list_running_jobs(agent.settings.session_id)
            if not running:
                return "No running background jobs"
            summary = ", ".join(f"{j['job_id']} ({j['elapsed_s']}s)" for j in running[:3])
            return f"Running bg: {summary}"
        return None

    initial_history: list[str] = []
    if hasattr(ui, "get_prompt_history"):
        try:
            initial_history = list(ui.get_prompt_history())
        except Exception:
            initial_history = []
    cur_prompt_clean = (prompt or "").strip()
    if cur_prompt_clean and (not initial_history or initial_history[-1] != cur_prompt_clean):
        initial_history.append(cur_prompt_clean)

    ctrl = _TurnInputController(
        on_cancel=_trigger_cancel,
        on_background=agent.request_background_active,
        on_slash_command=_handle_live_slash,
        on_ui_update=lambda d, q, n_img, note: ui.update_typeahead(
            draft=d, queued=q, draft_images=n_img, notice=note
        ),
        paste_image_fn=lambda: grab_clipboard_image(agent.home),
        paste_text_fn=grab_clipboard_text,
        paste_store=getattr(ui, "paste_store", None),
        history=initial_history,
        on_record_history=getattr(ui, "record_prompt_history", None),
    )

    def _key_watcher() -> None:
        try:
            import ctypes
            import ctypes.wintypes as wt
            import msvcrt
        except ImportError:
            return

        class _KeyEventRecord(ctypes.Structure):
            _fields_ = [
                ("bKeyDown", wt.BOOL),
                ("wRepeatCount", wt.WORD),
                ("wVirtualKeyCode", wt.WORD),
                ("wVirtualScanCode", wt.WORD),
                ("UnicodeChar", wt.WCHAR),
                ("dwControlKeyState", wt.DWORD),
            ]

        class _InputEventUnion(ctypes.Union):
            _fields_ = [("KeyEvent", _KeyEventRecord)]

        class _InputRecord(ctypes.Structure):
            _fields_ = [("EventType", wt.WORD), ("_pad", wt.WORD), ("Event", _InputEventUnion)]

        _k32 = getattr(ctypes, "windll", None)
        _k32 = getattr(_k32, "kernel32", None) if _k32 is not None else None
        _h_in = _k32.GetStdHandle(-10) if _k32 is not None else None
        _modifier_vks = {0x10, 0x11, 0x12, 0x14, 0x5B, 0x5C, 0x90, 0x91}

        def _peek_win32_key_info() -> tuple[Optional[bool], Optional[str]]:
            """Inspect head Win32 KEY_EVENT for extended scan-code status and layout-independent Alt+V/Alt+X."""
            if _k32 is None or not _h_in:
                return None, None
            try:
                buf = (_InputRecord * 64)()
                n_read = wt.DWORD(0)
                if not _k32.PeekConsoleInputW(_h_in, buf, 64, ctypes.byref(n_read)):
                    return None, None
                for i in range(n_read.value):
                    if buf[i].EventType == 1 and buf[i].Event.KeyEvent.bKeyDown:
                        ke = buf[i].Event.KeyEvent
                        if ke.wVirtualKeyCode in _modifier_vks:
                            continue
                        alt_held = bool(ke.dwControlKeyState & 0x0003) and not bool(ke.dwControlKeyState & 0x000C)
                        alt_act: Optional[str] = None
                        if alt_held:
                            if ke.wVirtualKeyCode == 0x56:  # VK_V
                                alt_act = "alt_v"
                            elif ke.wVirtualKeyCode == 0x58:  # VK_X
                                alt_act = "alt_x"
                        return (ke.UnicodeChar == "\x00"), alt_act
            except Exception:
                return None, None
            return None, None

        def _peek_next() -> Optional[str]:
            deadline = time.monotonic() + 0.018
            while time.monotonic() < deadline and not stop_watch.is_set():
                if msvcrt.kbhit():
                    return msvcrt.getwch()
                time.sleep(0.002)
            return None

        def _feed_raw_key(raw_ch: str, is_ext: Optional[bool], alt_act: Optional[str] = None) -> None:
            # Windows UCRT bug: msvcrt.kbhit() does NOT check _getwch()'s internal wide pushback
            # buffer (wchbuf), so calling kbhit() after a '\x00'/'\xe0' extended-key prefix returns 0
            # and leaks the scan code ('H'=Up, 'P'=Down, '/'=Alt+V, '-'=Alt+X) into the next keypress!
            # Reading the scan code immediately via msvcrt.getwch() pops wchbuf in 0ms without blocking.
            if not ctrl._in_bracketed_paste and raw_ch in ("\x00", "\xe0") and (raw_ch == "\x00" or is_ext is not False):
                scan = msvcrt.getwch()
                if alt_act == "alt_v":
                    ctrl.feed_char("\x1b", peek_next=lambda: "v")
                    return
                if alt_act == "alt_x":
                    ctrl.feed_char("\x1b", peek_next=lambda: "x")
                    return
                ctrl.feed_char(raw_ch, peek_next=lambda _s=scan: _s, is_extended_prefix=True)
                return
            if not ctrl._in_bracketed_paste and alt_act == "alt_v":
                ctrl.feed_char("\x1b", peek_next=lambda: "v")
                return
            if not ctrl._in_bracketed_paste and alt_act == "alt_x":
                ctrl.feed_char("\x1b", peek_next=lambda: "x")
                return
            ctrl.feed_char(raw_ch, peek_next=_peek_next, is_extended_prefix=(is_ext is not False))

        while not stop_watch.is_set():
            if pause_watch.is_set():
                stop_watch.wait(0.05)
                continue
            try:
                if msvcrt.kbhit():
                    is_ext, alt_act = _peek_win32_key_info()
                    ch = msvcrt.getwch()
                    # Exclude Win32 extended scan-code prefixes (\x00, \xe0) BEFORE isprintable()
                    # because "\xe0".isprintable() is True (Unicode 'à')!
                    is_ext_prefix = (ch in ("\x00", "\xe0") and (ch == "\x00" or is_ext is not False)) or bool(alt_act)
                    if (
                        not ctrl._in_bracketed_paste
                        and not is_ext_prefix
                        and (ch.isprintable() or ch == "\t")
                        and msvcrt.kbhit()
                    ):
                        burst = [ch]
                        idle_deadline = time.monotonic() + 0.012
                        while len(burst) < 200_000 and not stop_watch.is_set():
                            if msvcrt.kbhit():
                                nxt_ext, nxt_alt = _peek_win32_key_info()
                                nxt_c = msvcrt.getwch()
                                if nxt_c == "\x03":
                                    ctrl.feed_char(nxt_c, peek_next=_peek_next)
                                    return
                                nxt_is_ext_prefix = (
                                    nxt_c in ("\x00", "\xe0") and (nxt_c == "\x00" or nxt_ext is not False)
                                ) or bool(nxt_alt)
                                if not nxt_is_ext_prefix and (nxt_c.isprintable() or nxt_c in ("\r", "\n", "\t")):
                                    burst.append(nxt_c)
                                    idle_deadline = time.monotonic() + 0.012
                                    continue
                                if len(burst) >= 16:
                                    ctrl.feed_paste("".join(burst))
                                else:
                                    for bch in burst:
                                        ctrl.feed_char(bch, peek_next=_peek_next, is_extended_prefix=False)
                                burst.clear()
                                _feed_raw_key(nxt_c, nxt_ext, nxt_alt)
                                break
                            if len(burst) >= 16 and time.monotonic() < idle_deadline:
                                time.sleep(0.002)
                                continue
                            break
                        if burst:
                            joined = "".join(burst)
                            # Preserve short typing + trailing Enter (`ok\r`) as real submission;
                            # treat as unframed paste only for >=16 chars or embedded newlines with text after them.
                            stripped_end = joined.rstrip("\r\n")
                            has_embedded_nl = ("\n" in stripped_end) or ("\r" in stripped_end)
                            if len(burst) >= 16 or has_embedded_nl:
                                ctrl.feed_paste(joined)
                            else:
                                for bch in burst:
                                    ctrl.feed_char(bch, peek_next=_peek_next, is_extended_prefix=False)
                    else:
                        _feed_raw_key(ch, is_ext, alt_act)
                    if ctrl.cancelled:
                        return
                    continue
            except Exception:
                return
            stop_watch.wait(0.02)

    prev_sig = None
    try:
        prev_sig = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _sigint_handler)
    except Exception:
        prev_sig = None

    listen = os.name == "nt" and sys.stdin.isatty() and sys.stdout.isatty()
    ui.start_turn_display(typeahead=listen)
    watcher = None
    if listen:
        watcher = threading.Thread(target=_key_watcher, daemon=True)
        watcher.start()
    try:
        return agent.run(
            prompt,
            image_paths=image_paths,
            pop_queued_message=ctrl.pop_queued,
            has_queued_message=ctrl.has_queued,
            on_steer_injected=ui.show_steer_injected,
            on_bg_wait=ui.show_background_wait,
        )
    except KeyboardInterrupt:
        _trigger_cancel()
        return {
            "cancelled": True,
            "final_response": "[Cancelled by user]",
            "elapsed_s": 0,
            "api_calls": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
        }
    finally:
        stop_watch.set()
        if watcher is not None:
            watcher.join(timeout=0.3)
        rem_q, rem_draft, rem_imgs = ctrl.drain_remaining()
        if not ctrl.cancelled:
            if pending_turns_out is not None and rem_q:
                pending_turns_out.extend(rem_q)
            if leftover_out is not None:
                leftover_out["draft"] = rem_draft
                leftover_out["images"] = rem_imgs
        ui.end_turn_display()
        if prev_sig is not None:
            try:
                signal.signal(signal.SIGINT, prev_sig)
            except Exception:
                pass


def _env_on(name: str) -> bool:
    return env_flag(name, default=False)


def _export_conversation_md(agent: DarkwingAgent, target: Optional[str] = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if target:
        p = Path(target).expanduser()
        if not p.is_absolute():
            p = Path(agent.cwd) / p
    else:
        out_dir = agent.home / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"session_{agent.settings.session_id}_{stamp}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Darkwing Session `{agent.settings.session_id}`",
        "",
        f"- **Model:** `{agent.settings.model}` (`{agent.settings.base_url}`)",
        f"- **Workspace:** `{agent.cwd}`",
        f"- **Exported:** `{datetime.now().isoformat(timespec='seconds')}`",
        "",
    ]
    for msg in getattr(agent, "messages", []) or []:
        role = str(msg.get("role") or "")
        if role not in ("user", "assistant"):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            text = "\n".join(
                str(part.get("text") or "[image]") for part in content if isinstance(part, dict)
            )
        else:
            text = str(content or "")
        if not text.strip():
            continue
        hdr = "## User" if role == "user" else "## Darkwing"
        lines.extend([hdr, "", text.strip(), ""])
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def _run_repl(
    agent: DarkwingAgent,
    ui: DarkwingUI,
    *,
    qwen: QwenControl,
    strata: Optional[StrataControl] = None,
    qwen4: Optional[Qwen4Control] = None,
    seppia: Optional[SeppiaControl] = None,
    glimmer: Optional[GlimmerControl] = None,
    pause_watch: threading.Event,
    auto_sharpen: bool = False,
    auto_attach_live: bool = False,
    reasoning_override: Optional[str] = None,
) -> int:
    from darkwing.cli.setup_wizard import quick_connect, run_setup_wizard
    from darkwing.cli.ui import git_dirty_snapshot
    from darkwing.providers import (
        ModelProfile, delete_profile, detected_provider_auth, discover_local_servers,
        get_profile, list_profiles, save_profile, set_active_profile,
    )

    hub = LocalEngineHub(
        seppia=seppia or SeppiaControl(),
        glimmer=glimmer or GlimmerControl(),
        qwen4=qwen4 or Qwen4Control(),
        qwen=qwen,
        strata=strata or StrataControl(),
    )
    last_ctx_tokens = 0
    sharpen_on = auto_sharpen

    cached_engine_key: Optional[str] = None
    qwen4_default_aliases = frozenset({"qwen4", "q4", "35b", "qwen4-35b", "qwen4-35b-a3b"})

    def _resolve_cli_engine(raw_key: str) -> Optional[str]:
        tok = (raw_key or "").strip().lower()
        if tok in qwen4_default_aliases and hub.is_installed("seppia"):
            return "seppia"
        return resolve_engine_key(tok)

    def _refresh_engine_state() -> dict[str, dict]:
        nonlocal cached_engine_key
        sts = hub.statuses()
        cached_engine_key = None
        for key in ENGINE_ORDER:
            if (sts.get(key) or {}).get("state") == "ready":
                cached_engine_key = key
                break
        return sts

    init_statuses = _refresh_engine_state()
    if auto_attach_live and cached_engine_key:
        spec = ENGINE_SPECS[cached_engine_key]
        ctrl = hub.controller(cached_engine_key)
        saved_eff = str(getattr(agent.settings, "thinking_effort", "") or "").strip().lower()
        attach_eff = None if (reasoning_override is not None or saved_eff) else spec.get("thinking_effort")
        agent.switch_backend(
            base_url=f"http://127.0.0.1:{ctrl.port}/v1",
            model=str(spec["model"]),
            context_length=int(spec["context_length"]),
            max_output_tokens=int(spec["max_output_tokens"]),
            thinking_effort=attach_eff,
        )

    def _draw_banner(sts: Optional[dict[str, dict]] = None) -> None:
        cur_sts = sts if sts is not None else _refresh_engine_state()
        from darkwing.runtime.local_qwen import has_managed_local_engines

        cur_catalog = hub.catalog(cur_sts)
        managed_avail = bool(cached_engine_key) or bool(cur_catalog) or has_managed_local_engines(cur_sts)
        ui.render_banner(
            model=agent.settings.model,
            cwd=agent.cwd,
            qwen_state=cur_sts["qwen"].get("state", "off"),
            engine_statuses=cur_sts,
            active_engine=cached_engine_key,
            project_md=agent.project_context.path,
            project_md_created=agent.project_context.created,
            skills_count=len(agent.skills),
            ctx_limit=int(agent.settings.context_length or 131072),
            max_output_tokens=int(agent.settings.max_output_tokens or 0),
            thinking_on=bool(agent.settings.enable_thinking),
            thinking_effort=str(getattr(agent.settings, "thinking_effort", "auto") or "auto"),
            hybrid_on=_env_on("DARKWING_HYBRID_ROUTER"),
            web_on=_env_on("DARKWING_WEB_FETCH"),
            local_only=_env_on("DARKWING_LOCAL_ONLY") or bool(getattr(agent, "_force_local_only", False)),
            managed_engines_available=managed_avail,
            engine_catalog=cur_catalog,
        )

    def _persist_feature(key: str, value: object) -> None:
        home = getattr(agent, "home", None)
        if home is None:
            return
        try:
            update_config_feature(key, value, home=home)
        except OSError:
            pass

    def _persist_model_setting(key: str, value: object) -> None:
        home = getattr(agent, "home", None)
        if home is None:
            return
        try:
            update_config_model_setting(key, value, home=home)
        except OSError:
            pass

    def _set_thinking_effort(mode: str, *, persist: bool = True) -> str:
        norm = normalize_thinking_effort(mode)
        agent.settings.thinking_effort = norm
        agent.settings.enable_thinking = norm in ("low", "high", "xhigh")
        if persist:
            _persist_model_setting("thinking_effort", norm)
            _persist_model_setting("enable_thinking", agent.settings.enable_thinking)
        return norm

    # Wire live Flight Deck keyboard shortcuts
    def _kb_toggle_think() -> str:
        cur = str(getattr(agent.settings, "thinking_effort", "auto") or "auto")
        nxt = _set_thinking_effort(next_thinking_effort(cur))
        return f"Thinking: {nxt.upper()} (saved)"

    def _kb_toggle_verbose() -> str:
        ui.verbose_tools = not ui.verbose_tools
        _persist_feature("verbose_tools", ui.verbose_tools)
        return "Tools: VERBOSE (saved)" if ui.verbose_tools else "Tools: COMPACT (saved)"

    def _kb_inspect_trace() -> None:
        ui.console.print()
        if ui.last_reasoning.strip():
            ui.render_thoughts()
        if ui.last_tool_steps:
            ui.render_trace()
        if not ui.last_reasoning.strip() and not ui.last_tool_steps:
            ui.info("No reasoning or tool trace captured yet.", "dim #64748b")

    def _kb_clear() -> None:
        ui.console.clear()
        _draw_banner()

    ui._on_toggle_think = _kb_toggle_think
    ui._on_toggle_verbose = _kb_toggle_verbose
    ui._on_inspect_trace = _kb_inspect_trace
    ui._on_clear_screen = _kb_clear
    ui._on_paste_image = lambda: grab_clipboard_image(agent.home)
    ui._on_paste_text = grab_clipboard_text
    def _bg_running_jobs() -> list[dict]:
        tmgr = getattr(agent, "terminal_mgr", None)
        return tmgr.list_running_jobs(agent.settings.session_id) if tmgr is not None else []

    ui._bg_jobs_getter = _bg_running_jobs

    _draw_banner(init_statuses)

    def _toolbar():
        # Strictly O(1) in-memory read — NEVER probe sockets/subprocesses on keystrokes!
        undo_depth = int(getattr(agent.undo_mgr, "turn_count", 0) or 0)
        tmgr = getattr(agent, "terminal_mgr", None)
        bg_running = tmgr.active_background_count(agent.settings.session_id) if tmgr is not None else 0
        bg_ready = tmgr.ready_notification_count(agent.settings.session_id) if tmgr is not None else 0
        return ui.build_toolbar(
            model=agent.settings.model,
            qwen_ready=cached_engine_key is not None,
            active_engine=cached_engine_key,
            last_ctx_tokens=last_ctx_tokens,
            ctx_limit=int(agent.settings.context_length or 131072),
            sharpen_on=sharpen_on,
            web_on=_env_on("DARKWING_WEB_FETCH"),
            thinking_on=bool(agent.settings.enable_thinking),
            thinking_effort=str(getattr(agent.settings, "thinking_effort", "auto") or "auto"),
            hybrid_on=_env_on("DARKWING_HYBRID_ROUTER"),
            local_only=_env_on("DARKWING_LOCAL_ONLY") or bool(getattr(agent, "_force_local_only", False)),
            undo_depth=undo_depth,
            bg_running=bg_running,
            bg_ready=bg_ready,
            permissions_mode=get_permission_mode(),
        )

    def _switch_local_engine(target_key: str) -> None:
        nonlocal cached_engine_key
        spec = ENGINE_SPECS[target_key]
        ui.info(f"Switching RTX 3090 to {spec['label']} ({spec['note']})...", "#fbbf24")
        try:
            st = hub.switch_to(target_key, agent=agent)
            sts = _refresh_engine_state()
            cached_engine_key = target_key if st.get("state") == "ready" else cached_engine_key
            # If no chat turns yet, refresh the Flight Deck header cleanly so the top strip lights up live
            if last_ctx_tokens == 0 and sys.stdout.isatty():
                ui.console.clear()
                _draw_banner(sts)
            ui.render_qwen_status(st)
        except Exception as exc:
            _refresh_engine_state()
            ui.error(f"Failed to start {spec['label']}: {exc}")

    pending_turns: deque[tuple[str, list[str]]] = deque()
    next_prompt_default = ""

    try:
        while True:
            queued_images: list[str] = []
            if pending_turns:
                q_line, queued_images = pending_turns.popleft()
                raw = q_line
                ui.info(f"dw > {raw or '[attached image]'}", "#5eead4")
            else:
                try:
                    tmgr = getattr(agent, "terminal_mgr", None)
                    bg_poll = 1.0 if (tmgr is not None and tmgr.active_background_count(agent.settings.session_id) > 0) else None
                    if next_prompt_default and bg_poll is not None:
                        raw = ui.prompt_user(_toolbar, default=next_prompt_default, refresh_interval=bg_poll)
                    elif next_prompt_default:
                        raw = ui.prompt_user(_toolbar, default=next_prompt_default)
                    elif bg_poll is not None:
                        raw = ui.prompt_user(_toolbar, refresh_interval=bg_poll)
                    else:
                        raw = ui.prompt_user(_toolbar)
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                next_prompt_default = ""

            composer_images = ui.pop_pending_images() if hasattr(ui, "pop_pending_images") else []
            pre_attached_images = [*queued_images, *composer_images]

            line = raw.strip()
            if line.startswith("/"):
                from darkwing.cli.ui import resolve_slash_prefix
                expanded_slash = resolve_slash_prefix(line)
                if expanded_slash is not None:
                    line = expanded_slash
            if not line and not pre_attached_images:
                tmgr = getattr(agent, "terminal_mgr", None)
                if tmgr is not None and tmgr.ready_notification_count(agent.settings.session_id) > 0:
                    line = "Review the completed background job output and report the result."
                else:
                    continue

            # Zero-token direct local shell escape: !<command>
            if line.startswith("!"):
                sh_cmd = line[1:].strip()
                if not sh_cmd:
                    ui.info("Usage: !<shell command> (runs directly in workspace without calling the LLM)", "dim #94a3b8")
                    continue
                t0 = time.monotonic()
                try:
                    proc = subprocess.run(
                        sh_cmd,
                        shell=True,
                        cwd=agent.cwd,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                    ui.render_shell_result(sh_cmd, proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0)
                except subprocess.TimeoutExpired:
                    ui.error(f"Shell command timed out after 120s: {sh_cmd}")
                except Exception as exc:
                    ui.error(f"Shell execution failed: {exc}")
                continue

            low = line.lower()
            if low in ("/exit", "/quit", "exit", "quit"):
                break
            if low == "/help":
                ui.render_help()
                continue
            if low == "/clear":
                ui.console.clear()
                _draw_banner()
                continue

            if low in ("/status", "/cockpit"):
                ui.render_cockpit_status(
                    agent=agent,
                    statuses=_refresh_engine_state(),
                    last_ctx_tokens=last_ctx_tokens,
                    sharpen_on=sharpen_on,
                    web_on=_env_on("DARKWING_WEB_FETCH"),
                    hybrid_on=_env_on("DARKWING_HYBRID_ROUTER"),
                    local_only=_env_on("DARKWING_LOCAL_ONLY") or bool(getattr(agent, "_force_local_only", False)),
                    permissions_mode=get_permission_mode(),
                )
                continue

            if low == "/thoughts":
                ui.render_thoughts()
                continue

            if low == "/trace":
                ui.render_trace()
                continue

            if low == "/bg" or low.startswith("/bg "):
                tmgr = getattr(agent, "terminal_mgr", None)
                if tmgr is None:
                    ui.info("No background jobs in this session.", "#94a3b8")
                    continue
                parts = line.split()
                sub = parts[1].lower() if len(parts) > 1 else "list"
                if sub in ("list", "ls"):
                    data = json.loads(tmgr.manage_process("list"))
                    jobs = data.get("jobs") or []
                    if not jobs:
                        ui.info("No background jobs in this session.", "#94a3b8")
                    else:
                        for j in jobs:
                            state = f"done (exit={j.get('exit_code')})" if j.get("done") else "running"
                            color = "#5eead4" if not j.get("done") else ("#94a3b8" if j.get("exit_code") == 0 else "#fbbf24")
                            ui.info(f"  {j['job_id']}  [{state} · {j.get('elapsed_s', 0)}s]  {j.get('command', '')}", color)
                elif sub in ("status", "output", "kill", "stop") and len(parts) >= 3:
                    res_bg = json.loads(tmgr.manage_process(sub, job_id=parts[2]))
                    if res_bg.get("error"):
                        ui.error(str(res_bg["error"]))
                    elif res_bg.get("stopped"):
                        ui.success(f"Stopped background job {parts[2]}.")
                    else:
                        state = f"done (exit={res_bg.get('exit_code')})" if res_bg.get("done") else "running"
                        ui.info(f"{parts[2]} [{state} · {res_bg.get('elapsed_s', 0)}s]", "#5eead4")
                        out_tail = str(res_bg.get("output") or "").strip()
                        if out_tail:
                            ui.console.print(out_tail[-2000:])
                else:
                    ui.info("Usage: /bg | /bg status <job_id> | /bg kill <job_id>", "#94a3b8")
                continue

            # Universal model discovery, cloud/local connect, and saved profiles
            if low == "/setup":
                prof = run_setup_wizard(home=agent.home)
                if prof is not None:
                    mb = prof.to_model_block(home=agent.home)
                    agent.switch_backend(
                        base_url=str(mb["base_url"]),
                        model=str(mb["name"]),
                        provider=prof.provider,
                        protocol=prof.protocol,
                        api_key=str(mb["api_key"]),
                        api_key_env=prof.api_key_env,
                        profile=prof.name,
                        context_length=prof.context_length,
                        max_output_tokens=prof.max_output_tokens,
                        supports_vision=prof.supports_vision,
                        thinking_effort=prof.thinking_effort,
                    )
                    ui.success(f"Switched live session to profile '{prof.name}' ({prof.provider}:{prof.model}).")
                continue

            if low.startswith("/models"):
                ui.info("Scanning local servers and saved profiles...", "#38bdf8")
                discovered = discover_local_servers(timeout=0.6)
                saved_profiles = list_profiles(home=agent.home)
                cloud_auth = detected_provider_auth(home=agent.home)
                if saved_profiles:
                    ui.info("Saved profiles (switch with /use <name>):", "#a78bfa")
                    for pname, prof in saved_profiles.items():
                        mark = "*" if pname == agent.settings.profile else " "
                        ui.info(f"  {mark} {pname:<20} {prof.provider}:{prof.model} ({prof.base_url})", "dim #cbd5e1")
                if discovered:
                    ui.info("Discovered running/installed local models (connect with /connect <provider> <model>):", "#34d399")
                    for m in discovered:
                        badge = "LOADED" if m.loaded else "installed"
                        ui.info(f"    {m.provider:<10} {m.model} [{badge}, {m.context_length // 1024}K ctx] ({m.base_url})", "dim #cbd5e1")
                else:
                    ui.info("No local servers detected on default ports (Ollama :11434, LM Studio :1234, llama.cpp :8080, Strata :8084, vLLM :8000).", "dim #94a3b8")
                ready_cloud = [pid for pid, info in cloud_auth.items() if info.get("configured")]
                if ready_cloud:
                    ui.info(f"Cloud API keys detected: {', '.join(ready_cloud)} (connect with /connect <provider> [model])", "#fbbf24")
                else:
                    ui.info("Connect Claude, GPT, OpenRouter, DeepSeek, Groq, xAI, or Gemini API via /setup or /connect <provider> [model].", "dim #94a3b8")
                continue

            if low.startswith("/connect"):
                parts = line.split()
                if len(parts) < 2:
                    ui.info("Usage: /connect <provider|url> [model]   (e.g. /connect claude, /connect openai gpt-5.4, /connect ollama qwen3:32b)", "dim #94a3b8")
                    continue
                target_prov = parts[1]
                target_model = parts[2] if len(parts) >= 3 else None
                try:
                    prof = quick_connect(target_prov, model=target_model, save=True, home=agent.home)
                    mb = prof.to_model_block(home=agent.home)
                    agent.switch_backend(
                        base_url=str(mb["base_url"]),
                        model=str(mb["name"]),
                        provider=prof.provider,
                        protocol=prof.protocol,
                        api_key=str(mb["api_key"]),
                        api_key_env=prof.api_key_env,
                        profile=prof.name,
                        context_length=prof.context_length,
                        max_output_tokens=prof.max_output_tokens,
                        supports_vision=prof.supports_vision,
                        thinking_effort=prof.thinking_effort,
                    )
                    ui.success(f"Connected & saved profile '{prof.name}' -> {prof.provider}:{prof.model} ({prof.base_url})")
                except Exception as exc:
                    ui.error(f"Connect failed: {exc}")
                continue

            if low.startswith("/profile"):
                parts = line.split()
                sub = parts[1].lower() if len(parts) >= 2 else "list"
                if sub == "list":
                    saved_profiles = list_profiles(home=agent.home)
                    if not saved_profiles:
                        ui.info("No saved profiles yet. Run /setup or /profile save <name>.", "dim #94a3b8")
                    else:
                        for pname, prof in saved_profiles.items():
                            mark = "*" if pname == agent.settings.profile else " "
                            ui.info(f"  {mark} {pname:<20} {prof.provider}:{prof.model} ({prof.base_url})", "dim #cbd5e1")
                elif sub == "save" and len(parts) >= 3:
                    pname = parts[2]
                    prof = ModelProfile(
                        name=pname,
                        provider=agent.settings.provider,
                        protocol=agent.settings.protocol or "openai",
                        model=agent.settings.model,
                        base_url=agent.settings.base_url,
                        api_key_env=agent.settings.api_key_env,
                        context_length=int(agent.settings.context_length or 131072),
                        max_output_tokens=int(agent.settings.max_output_tokens or 0),
                        supports_vision=bool(agent.settings.supports_vision),
                        thinking_effort=str(agent.settings.thinking_effort or "auto"),
                    )
                    saved_p = save_profile(prof, set_active=True, home=agent.home)
                    agent.settings.profile = saved_p.name
                    ui.success(f"Saved active model as profile '{saved_p.name}'.")
                elif sub in ("use", "switch") and len(parts) >= 3:
                    try:
                        prof = set_active_profile(parts[2], home=agent.home)
                        mb = prof.to_model_block(home=agent.home)
                        agent.switch_backend(
                            base_url=str(mb["base_url"]),
                            model=str(mb["name"]),
                            provider=prof.provider,
                            protocol=prof.protocol,
                            api_key=str(mb["api_key"]),
                            api_key_env=prof.api_key_env,
                            profile=prof.name,
                            context_length=prof.context_length,
                            max_output_tokens=prof.max_output_tokens,
                            supports_vision=prof.supports_vision,
                            thinking_effort=prof.thinking_effort,
                        )
                        ui.success(f"Activated profile '{prof.name}' ({prof.provider}:{prof.model}).")
                    except KeyError as exc:
                        ui.error(str(exc))
                elif sub in ("delete", "rm", "remove") and len(parts) >= 3:
                    if delete_profile(parts[2], home=agent.home):
                        ui.success(f"Deleted profile '{parts[2]}'.")
                    else:
                        ui.error(f"Profile not found: {parts[2]!r}")
                else:
                    ui.info("Usage: /profile list | /profile save <name> | /profile use <name> | /profile delete <name>", "dim #94a3b8")
                continue

            # Universal model/engine switcher: /load [name], /unload [name], /use <name|off>
            if low == "/unload" or low.startswith("/unload "):
                target_arg = line[7:].strip().lower()
                if not target_arg or target_arg in ("all", "off"):
                    hub.stop_all()
                    cached_engine_key = None
                    ui.success("All local GPU engines stopped (VRAM freed).")
                else:
                    if target_arg in qwen4_default_aliases:
                        stopped_labels = []
                        for k in ("seppia", "qwen4"):
                            st_k = hub.controller(k).status()
                            if st_k.get("state") in ("ready", "loading", "occupied"):
                                hub.controller(k).stop()
                                stopped_labels.append(str(ENGINE_SPECS[k]["label"]))
                        if not stopped_labels:
                            fallback_k = _resolve_cli_engine(target_arg) or "qwen4"
                            hub.controller(fallback_k).stop()
                            stopped_labels.append(str(ENGINE_SPECS[fallback_k]["label"]))
                        _refresh_engine_state()
                        ui.success(f"{', '.join(stopped_labels)} stopped (VRAM freed).")
                    else:
                        resolved_u = _resolve_cli_engine(target_arg)
                        if resolved_u is not None:
                            hub.controller(resolved_u).stop()
                            _refresh_engine_state()
                            ui.success(f"{ENGINE_SPECS[resolved_u]['label']} stopped (VRAM freed).")
                        else:
                            hub.stop_all()
                            cached_engine_key = None
                            ui.success("All local GPU engines stopped (VRAM freed).")
                continue

            if low.startswith("/load") or low.startswith("/use") or low.startswith("/engine"):
                arg = line.split(None, 1)[1].strip() if len(line.split(None, 1)) > 1 else ""
                arg_low = arg.lower()
                if not arg or arg_low in ("status", "list"):
                    cur_sts = _refresh_engine_state()
                    ui.render_engines(cur_sts, agent.settings.model, catalog=hub.catalog(cur_sts))
                    saved_profiles = list_profiles(home=agent.home)
                    if saved_profiles:
                        ui.info(f"Saved profiles: {', '.join(saved_profiles.keys())} (use /load <profile> or /models)", "dim #94a3b8")
                    continue
                if arg_low in ("off", "unload", "stop", "none"):
                    hub.stop_all()
                    cached_engine_key = None
                    ui.success("All local GPU engines stopped (VRAM freed).")
                    continue
                saved_prof = get_profile(arg, home=agent.home)
                if saved_prof is not None:
                    set_active_profile(saved_prof.name, home=agent.home)
                    mb = saved_prof.to_model_block(home=agent.home)
                    agent.switch_backend(
                        base_url=str(mb["base_url"]),
                        model=str(mb["name"]),
                        provider=saved_prof.provider,
                        protocol=saved_prof.protocol,
                        api_key=str(mb["api_key"]),
                        api_key_env=saved_prof.api_key_env,
                        profile=saved_prof.name,
                        context_length=saved_prof.context_length,
                        max_output_tokens=saved_prof.max_output_tokens,
                        supports_vision=saved_prof.supports_vision,
                        thinking_effort=saved_prof.thinking_effort,
                    )
                    ui.success(f"Switched to saved profile '{saved_prof.name}' -> {saved_prof.provider}:{saved_prof.model} ({saved_prof.base_url})")
                    continue
                resolved = _resolve_cli_engine(arg_low)
                if resolved is None:
                    avail = [item["key"] for item in hub.catalog()]
                    avail_hint = " | ".join(avail) if avail else "<profile>"
                    ui.error(f"Unknown model or profile '{arg}'. Use /models, /setup, or /load {avail_hint}")
                    continue
                _switch_local_engine(resolved)
                continue

            if low.startswith("/glimmer") or low.startswith("/muse"):
                parts_g = line.split(None, 1)
                sub = parts_g[1].strip().lower() if len(parts_g) > 1 else "status"
                if sub == "load":
                    _switch_local_engine("glimmer")
                elif sub in ("unload", "stop"):
                    st = hub.glimmer.stop()
                    _refresh_engine_state()
                    ui.success(f"Muse Glimmer 1.5 30B stopped (state={st.get('state')}, VRAM freed).")
                else:
                    st = hub.glimmer.status()
                    if st.get("state") == "ready":
                        cached_engine_key = "glimmer"
                    ui.render_qwen_status(st)
                continue

            if low.startswith("/qwen4"):
                sub = line[6:].strip().lower() or "status"
                target_q4 = _resolve_cli_engine("qwen4") or "qwen4"
                if sub == "load":
                    _switch_local_engine(target_q4)
                elif sub in ("unload", "stop"):
                    st_s = hub.seppia.stop() if hub.seppia.status().get("state") in ("ready", "loading", "occupied") else None
                    st_q = hub.qwen4.stop() if hub.qwen4.status().get("state") in ("ready", "loading", "occupied") else None
                    st = st_s or st_q or hub.controller(target_q4).stop()
                    _refresh_engine_state()
                    ui.success(f"Qwen4 35B-A3B stopped (state={st.get('state')}, VRAM freed).")
                else:
                    st_q = hub.qwen4.status()
                    if st_q.get("state") == "ready":
                        st = st_q
                        cached_engine_key = "qwen4"
                    else:
                        st = hub.controller(target_q4).status()
                        if st.get("state") == "ready":
                            cached_engine_key = target_q4
                    ui.render_qwen_status(st)
                continue

            if low.startswith("/qwen"):
                sub = line[5:].strip().lower() or "status"
                if sub == "load":
                    _switch_local_engine("qwen")
                elif sub in ("unload", "stop"):
                    hub.stop_all()
                    cached_engine_key = None
                    ui.success("Model stopped (state=off, VRAM freed).")
                else:
                    st = hub.qwen.status()
                    if st.get("state") == "ready":
                        cached_engine_key = "qwen"
                    ui.render_qwen_status(st)
                continue

            if low.startswith("/strata"):
                sub = line[7:].strip().lower() or "status"
                if sub == "load":
                    _switch_local_engine("strata")
                elif sub in ("unload", "stop"):
                    st = hub.strata.stop()
                    _refresh_engine_state()
                    ui.success(f"Strata Flash stopped (state={st.get('state')}, VRAM freed).")
                else:
                    st = hub.strata.status()
                    if st.get("state") == "ready":
                        cached_engine_key = "strata"
                    ui.render_qwen_status(st)
                continue

            if low.startswith("/undo"):
                arg = line[5:].strip()
                parts = arg.split()
                force = "--force" in parts
                num_parts = [p for p in parts if p.isdigit()]
                n = int(num_parts[0]) if num_parts else 1
                res = agent.undo_mgr.undo_turns(n, force=force)
                restored = res.get("restored_files") or []
                removed = res.get("removed_files") or []
                conflicts = res.get("conflicts") or []
                errors = res.get("errors") or []
                if res.get("success"):
                    ui.success(
                        f"Reverted {res['turns_reverted']} turn(s): "
                        f"restored={len(restored)}, removed={len(removed)}"
                    )
                elif res.get("partial"):
                    ui.warn(
                        f"Partial undo: reverted {res['turns_reverted']} full turn(s), "
                        f"restored={len(restored)}, removed={len(removed)}, "
                        f"conflicts={len(conflicts)}, errors={len(errors)}. "
                        "Unreverted entries were kept in undo history."
                    )
                else:
                    ui.error(
                        f"Undo blocked (0 files reverted): conflicts={len(conflicts)}, errors={len(errors)}. "
                        "Your edits were preserved and the turn remains in undo history."
                    )
                for p in restored:
                    ui.info(f"  restored: {p}", "dim #94a3b8")
                for p in removed:
                    ui.info(f"  removed:  {p}", "dim #94a3b8")
                for err in errors:
                    ui.error(f"  {err}")
                continue

            if low.startswith("/diff"):
                r = subprocess.run(["git", "diff"], cwd=agent.cwd, capture_output=True, text=True, check=False)
                ui.render_diff(r.stdout or "")
                continue

            if low == "/compress":
                res = agent.compress_now()
                if res.get("error"):
                    ui.error(res["error"])
                elif res.get("compacted"):
                    ui.success(f"Compacted {res['removed_count']} older messages ({res['summary_chars']:,} char handoff).")
                else:
                    ui.info("Conversation is already compact (nothing to fold).", "dim #94a3b8")
                continue

            if low.startswith("/verify"):
                rest = line[7:].strip().lower()
                if rest == "auto on":
                    os.environ["DARKWING_AUTO_VERIFY"] = "1"
                    _persist_feature("auto_verify", True)
                    ui.success("Automatic fresh-context /verify enabled & saved.")
                    continue
                if rest == "auto off":
                    os.environ["DARKWING_AUTO_VERIFY"] = "0"
                    _persist_feature("auto_verify", False)
                    ui.warn("Automatic fresh-context /verify disabled & saved.")
                    continue
                ui.info("Running fresh-context verifier against on-disk diff & evidence...", "#fbbf24")
                v = agent.verify_last_turn()
                ui.render_verify(v)
                continue

            if low.startswith("/init"):
                force = "--force" in low or "force" in low
                pc = agent.init_project_md(force=force)
                if pc.path is not None:
                    verb = "Refreshed" if force else ("Created" if pc.created else "Loaded existing")
                    ui.success(f"{verb} project context: {pc.path}")
                else:
                    ui.error("Could not create DARKWING.md in this directory.")
                continue

            if low.startswith("/think"):
                rest = line[6:].strip().lower()
                if rest in ("auto", "adaptive"):
                    _set_thinking_effort("auto")
                    ui.success("Thinking set to AUTO (off fast lane → high on code rescue → xhigh on hard logic).")
                elif rest in ("off", "none", "0"):
                    _set_thinking_effort("off")
                    ui.info("Thinking set to OFF (0 think tokens, instant answers).", "dim #94a3b8")
                elif rest == "low":
                    _set_thinking_effort("low")
                    ui.success("Thinking set to LOW (native brief thinking).")
                elif rest in ("high", "on", "deep"):
                    _set_thinking_effort("high")
                    ui.success("Thinking set to HIGH (unclipped native default — coding sweet spot).")
                elif rest in ("xhigh", "max"):
                    _set_thinking_effort("xhigh")
                    ui.success("Thinking set to XHIGH (unclipped max reasoning — logic/audits sweet spot).")
                elif rest == "medium":
                    if is_glimmer_model(agent.settings.model):
                        _set_thinking_effort("medium")
                        ui.success("Thinking set to MEDIUM (native Muse Glimmer strength=32).")
                    else:
                        ui.warn("Qwen4 does not support 'medium' natively (HTTP 400). Use: /think auto | off | low | high | xhigh")
                else:
                    cur = str(getattr(agent.settings, "thinking_effort", "auto") or "auto").upper()
                    ui.info(f"Thinking is currently {cur}. Use /think auto | off | low | high | xhigh (or press Ctrl+T to cycle).")
                continue

            if low.startswith("/verbose"):
                rest = line[8:].strip().lower()
                if rest == "on":
                    ui.verbose_tools = True
                    _persist_feature("verbose_tools", True)
                    ui.success("Verbose mode enabled & saved (F2 to toggle).")
                elif rest == "off":
                    ui.verbose_tools = False
                    _persist_feature("verbose_tools", False)
                    ui.success("Compact mode enabled & saved (F2 to toggle).")
                else:
                    ui.info(f"Verbose mode: {'ON' if ui.verbose_tools else 'OFF (compact)'}. Use /verbose on or /verbose off (or F2).")
                continue

            if low.startswith("/hybrid"):
                rest = line[7:].strip().lower()
                if rest == "on":
                    os.environ["DARKWING_HYBRID_ROUTER"] = "1"
                    _persist_feature("hybrid_router", True)
                    ui.success("Hybrid cloud escalation router enabled & saved (still respects [local-only]).")
                elif rest == "off":
                    os.environ["DARKWING_HYBRID_ROUTER"] = "0"
                    _persist_feature("hybrid_router", False)
                    ui.info("Hybrid router disabled & saved (100% local execution).", "dim #94a3b8")
                else:
                    ui.info(f"Hybrid router is currently {'ON' if _env_on('DARKWING_HYBRID_ROUTER') else 'OFF'}. Use /hybrid on or /hybrid off.")
                continue

            if low.startswith("/local"):
                rest = line[6:].strip().lower()
                if rest in ("on", ""):
                    os.environ["DARKWING_LOCAL_ONLY"] = "1"
                    agent._force_local_only = True
                    ui.success("Strict air-gapped LOCAL-ONLY lock enabled (parent + delegated children).")
                elif rest == "off":
                    os.environ["DARKWING_LOCAL_ONLY"] = "0"
                    agent._force_local_only = False
                    ui.warn("Strict local-only lock released.")
                else:
                    cur = _env_on("DARKWING_LOCAL_ONLY") or bool(getattr(agent, "_force_local_only", False))
                    ui.info(f"Local-only lock: {'ON' if cur else 'OFF'}. Use /local on or /local off.")
                continue

            if low.startswith("/web"):
                rest = line[4:].strip().lower()
                if rest == "on":
                    os.environ["DARKWING_WEB_FETCH"] = "1"
                    _persist_feature("web_fetch", True)
                    ui.success("Opt-in web_search + web_fetch enabled & saved (still blocked under [local-only] or DARKWING_LOCAL_ONLY=1).")
                elif rest == "off":
                    os.environ["DARKWING_WEB_FETCH"] = "0"
                    _persist_feature("web_fetch", False)
                    ui.warn("web_search + web_fetch disabled & saved (air-gapped local mode).")
                else:
                    ui.info(f"web_search + web_fetch is currently {'ON' if _env_on('DARKWING_WEB_FETCH') else 'OFF'}. Use /web on or /web off.")
                continue

            if low == "/permissions" or low.startswith("/permissions ") or low == "/perm" or low.startswith("/perm "):
                from darkwing.tools.command_guard import normalize_permission_mode, set_permission_mode

                tokens = line.split()[1:]
                persist = any(tok.lower() in ("--save", "-s", "save", "default") for tok in tokens)
                mode_tokens = [tok for tok in tokens if tok.lower() not in ("--save", "-s", "save", "default")]
                if not mode_tokens:
                    cur = get_permission_mode()
                    if persist:
                        cfg_p = update_config_feature("permissions_mode", cur, home=agent.home)
                        ui.success(f"Saved permissions={cur.upper()} as default in {cfg_p}")
                    else:
                        desc = {
                            "ask": "prompt [y/N/a] before destructive shell commands (default)",
                            "auto": "auto-approve destructive shell commands without prompting",
                            "deny": "hard-block all destructive shell commands",
                        }[cur]
                        ui.info(
                            f"Permissions: {cur.upper()} — {desc}. "
                            "Use /permissions ask | auto | deny (add --save to persist)."
                        )
                    continue
                target_mode = normalize_permission_mode(mode_tokens[0])
                if target_mode is None:
                    ui.warn(
                        f"Unknown permission mode '{mode_tokens[0]}'. "
                        "Use: /permissions ask | auto | deny (add --save to persist)."
                    )
                    continue
                set_permission_mode(target_mode)
                saved_note = ""
                if persist:
                    cfg_p = update_config_feature("permissions_mode", target_mode, home=agent.home)
                    saved_note = f" (saved to {cfg_p.name})"
                if target_mode == "auto":
                    ui.warn(f"Permissions set to AUTO — destructive shell commands run without prompting{saved_note}.")
                elif target_mode == "deny":
                    ui.success(f"Permissions set to DENY — destructive shell commands are hard-blocked{saved_note}.")
                else:
                    ui.success(f"Permissions set to ASK — prompting before destructive shell commands{saved_note}.")
                continue

            if low == "/new":
                agent.reset_conversation()
                last_ctx_tokens = 0
                ui.last_reasoning = ""
                ui.last_tool_steps = []
                ui.last_turn_meta = {}
                ui.clear_checklist()
                ui.success(f"Started fresh session: {agent.settings.session_id}")
                continue

            if low.startswith("/export"):
                target = line[7:].strip() or None
                try:
                    out_p = _export_conversation_md(agent, target)
                    ui.success(f"Exported transcript -> {out_p}")
                except Exception as exc:
                    ui.error(f"Export failed: {exc}")
                continue

            if low == "/resume" or low.startswith("/resume "):
                import sqlite3
                from darkwing.cli.resume import select
                from darkwing.core.agent import _estimate_tokens

                try:
                    sid = select(ui, agent, line[7:].strip())
                    if not sid:
                        continue
                    row = agent.session_store.get_session(sid)
                    if not row:
                        ui.warn("Session no longer exists. Open /resume again.")
                        continue
                    if row["cwd"] and not Path(row["cwd"]).is_dir():
                        ui.warn(f"Saved workspace unavailable — {row['cwd']}")
                        continue
                    row["preview"] = agent.session_store.resume_summary(sid)
                    if not agent.load_session(sid):
                        ui.warn("Session has no recoverable messages.")
                        continue
                except (OSError, ValueError, sqlite3.Error) as exc:
                    ui.error(f"Could not resume session — {exc}")
                    continue
                last_ctx_tokens = _estimate_tokens(agent.messages, [])
                ui.last_reasoning = ""
                ui.last_tool_steps = []
                ui.last_turn_meta = {}
                ui.clear_checklist()
                if pending_turns or next_prompt_default:
                    pending_turns.clear()
                    next_prompt_default = ""
                    ui.warn("Cleared queued input from the previous workspace.")
                ui.render_resumed(agent, row)
                continue

            pending_skill_prefix = ""
            if low == "/skills":
                agent.reload_skills()
                ui.render_skills(agent.skills)
                continue

            if low == "/skill" or low.startswith("/skill "):
                from darkwing.core.skills import apply_skill_command
                agent.reload_skills()
                sk_name, sk_prefix, user_task, sk_err = apply_skill_command(line, agent.skills)
                if sk_err or not sk_prefix or not user_task:
                    ui.warn(sk_err or "Usage: /skill <name> <task>")
                    continue
                pending_skill_prefix = sk_prefix
                line = user_task
                low = ""
                ui.info(f"Applying skill `{sk_name}` to this turn...", "#38bdf8")

            if low.startswith("/learn"):
                from darkwing.tools.skill_tool import build_learn_prompt
                topic = line[6:].strip()
                has_proj = (Path(agent.cwd) / "DARKWING.md").is_file()
                line = build_learn_prompt(topic, has_project_md=has_proj)
                ui.info("Crystallizing session lessons into reusable skill / memory...", "#38bdf8")

            if low.startswith("/refine"):
                from darkwing.core.trace_refiner import (
                    export_gym_v2_cases,
                    format_refine_report,
                    refine_from_session_store,
                    refine_from_trajectory_dir,
                )
                arg = line[7:].strip()
                do_export = arg.lower().startswith("export")
                target_arg = arg[6:].strip() if do_export else arg
                if target_arg and Path(target_arg).expanduser().exists():
                    report = refine_from_trajectory_dir(target_arg)
                elif agent.session_store is not None:
                    report = refine_from_session_store(agent.session_store, limit=50)
                else:
                    ui.warn("Session store is disabled; pass a trajectory directory: /refine <path>")
                    continue
                from rich.markdown import Markdown
                from rich.panel import Panel
                ui.console.print(Panel(Markdown(format_refine_report(report)), title="Continual Harness /refine", border_style="#38bdf8"))
                if do_export:
                    out_p = agent.home / "evals" / "gym_v2_cases.json"
                    exp = export_gym_v2_cases(report, out_path=out_p)
                    ui.success(f"Exported {exp['total_cases']} Gym v2 case(s) (+{exp['added']} new) -> {exp['path']}")
                continue

            if low == "/memory":
                if agent.memory_store is None:
                    ui.info("Memory disabled.", "dim")
                else:
                    blk = agent.memory_store.format_current_block()
                    if blk:
                        from rich.markdown import Markdown
                        from rich.panel import Panel
                        ui.console.print(Panel(Markdown(blk), title="Persistent Memory", border_style="#1e3a5f"))
                    else:
                        archived = agent.memory_store.archived_count()
                        if archived > 0:
                            ui.info(
                                f"No active memories ({archived} archived note(s) remain on disk in MEMORY_ARCHIVE.md / USER_ARCHIVE.md).",
                                "dim #64748b",
                            )
                        else:
                            ui.info("No active memories.", "dim #64748b")
                continue

            if low.startswith("/model"):
                parts = line.split()
                if len(parts) == 1:
                    ui.info(f"model={agent.settings.model}  │  endpoint={agent.settings.base_url}  │  ctx={agent.settings.context_length:,}  │  max_out={agent.settings.max_output_tokens:,}")
                else:
                    new_model = parts[1]
                    new_url = parts[2] if len(parts) >= 3 else agent.settings.base_url
                    agent.switch_backend(base_url=new_url, model=new_model)
                    ui.success(f"Switched to model={agent.settings.model}  │  {agent.settings.base_url}")
                continue

            if low.startswith("/sharpen"):
                rest = line[8:].strip()
                if rest.lower() == "on":
                    sharpen_on = True
                    _persist_feature("auto_sharpen", True)
                    ui.success("Auto-sharpen enabled & saved.")
                    continue
                if rest.lower() == "off":
                    sharpen_on = False
                    _persist_feature("auto_sharpen", False)
                    ui.warn("Auto-sharpen disabled & saved.")
                    continue
                if rest:
                    line = sharpen_prompt(rest, cwd=agent.cwd, force=True)
                    ui.info(f"Sharpened prompt:\n{line}\n", "dim #94a3b8")
                else:
                    ui.info(f"Auto-sharpen is currently {'ON' if sharpen_on else 'OFF'}.")
                    continue

            images: list[str] = list(pre_attached_images)
            if low.startswith("/paste"):
                clip_path = grab_clipboard_image(agent.home)
                if clip_path is None:
                    ui.error("No image found on clipboard. Take a screenshot (Win+Shift+S) and press Alt+V or try /paste again.")
                    continue
                images.append(str(clip_path))
                line = line[6:].strip() or "Inspect this pasted image and explain what you see."
                ui.success(f"Attached clipboard image: {clip_path.name}")
            elif low.startswith("/image"):
                img_path, prompt = _parse_image_cmd(line[6:])
                if not img_path or not Path(img_path).expanduser().is_file():
                    ui.error(f"Image file not found: {img_path}")
                    continue
                images.append(img_path)
                line = prompt
                ui.success(f"Attached image: {Path(img_path).name}")
            else:
                if not line and images:
                    line = "Inspect this pasted image and explain what you see."
                if "@" in line:
                    line, mentioned = expand_at_mentions(line, agent.cwd)
                    if mentioned:
                        ui.info(f"  @attached: {', '.join(mentioned)}", "dim #38bdf8")
                if sharpen_on:
                    line = sharpen_prompt(line, cwd=agent.cwd, force=False)
            if pending_skill_prefix:
                line = pending_skill_prefix + line

            before_git = git_dirty_snapshot(agent.cwd)
            ui.last_reasoning = ""
            leftover: dict[str, object] = {}
            res = _run_with_cancel_keys(
                agent,
                ui,
                line,
                image_paths=images or None,
                pause_watch=pause_watch,
                pending_turns_out=pending_turns,
                leftover_out=leftover,
            )
            rem_draft = str(leftover.get("draft") or "")
            rem_imgs = leftover.get("images") or []
            if rem_draft:
                next_prompt_default = rem_draft
            if isinstance(rem_imgs, list) and rem_imgs and hasattr(ui, "attach_pending_image"):
                for rip in rem_imgs:
                    ui.attach_pending_image(Path(str(rip)))
            after_git = git_dirty_snapshot(agent.cwd)
            touched = sorted(
                path for path, state in after_git.items() if before_git.get(path) != state
            )
            actual_ctx = int(getattr(agent, "_last_actual_prompt_tokens", 0) or 0)
            if actual_ctx > 0:
                last_ctx_tokens = actual_ctx
            elif res.get("prompt_tokens") and res.get("api_calls"):
                last_ctx_tokens = int(res["prompt_tokens"]) // max(1, int(res["api_calls"]))
            undo_depth = int(getattr(agent.undo_mgr, "turn_count", 0) or 0)
            ui.finish_turn(
                res,
                ctx_limit=int(agent.settings.context_length or 131072),
                touched_files=touched or None,
                undo_depth=undo_depth,
            )
    finally:
        ui.end_turn_display()
    return 0


def _run_review_cli(argv: list[str]) -> int:
    """Run the 2-model, 5-lens cross-model PR & diff reviewer (`darkwing review`)."""
    import json as _json
    from darkwing.core.pr_reviewer import (
        REVIEW_LENSES,
        build_review_clients,
        collect_git_review_context,
        format_review_markdown,
        post_github_pr_review,
        run_cross_model_pr_review,
    )

    parser = argparse.ArgumentParser(
        prog="darkwing review",
        description="Two-model, 5-lens cross-model PR & diff reviewer (correctness, security, tests, DRY, docs + Skeptic verifier)",
    )
    parser.add_argument("--cwd", default=os.getcwd(), help="Git repository directory")
    parser.add_argument("--base", default=None, help="Base git ref to diff against (e.g. main or origin/main)")
    parser.add_argument("--staged", action="store_true", help="Review staged git changes (--cached)")
    parser.add_argument("--pr-title", default="", help="Optional PR title or change summary")
    parser.add_argument("--reviewer-model", default=None, help="Stage-1 specialist lens model (or env DARKWING_REVIEW_MODEL)")
    parser.add_argument("--reviewer-provider", default=None, help="Stage-1 provider ID (or env DARKWING_REVIEW_PROVIDER)")
    parser.add_argument("--base-url", default=None, help="Stage-1 API base URL (or env DARKWING_REVIEW_BASE_URL)")
    parser.add_argument("--api-key", default=None, help="Stage-1 API key (or env DARKWING_REVIEW_API_KEY / OPENROUTER_API_KEY)")
    parser.add_argument("--verifier-model", default=None, help="Stage-2 cross-model Skeptic verifier (or env DARKWING_VERIFIER_MODEL)")
    parser.add_argument("--verifier-provider", default=None, help="Stage-2 provider ID (or env DARKWING_VERIFIER_PROVIDER)")
    parser.add_argument("--verifier-base-url", default=None, help="Stage-2 API base URL (or env DARKWING_VERIFIER_BASE_URL)")
    parser.add_argument("--verifier-api-key", default=None, help="Stage-2 API key (or env DARKWING_VERIFIER_API_KEY)")
    parser.add_argument(
        "--lenses",
        default=",".join(REVIEW_LENSES),
        help=f"Comma-separated lenses to run (default: {','.join(REVIEW_LENSES)})",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON report")
    parser.add_argument("--fail-on-p1", action="store_true", help="Exit with status 1 if any blocking P1 issue is found")
    parser.add_argument("--github-pr", type=int, default=None, help="Post inline review comments to this GitHub PR number")
    parser.add_argument("--repo", default=None, help="GitHub owner/repo slug (default: env GITHUB_REPOSITORY)")
    parser.add_argument("--commit-sha", default=None, help="PR head commit SHA (default: env GITHUB_SHA)")
    parser.add_argument("--github-token", default=None, help="GitHub API token (default: env GITHUB_TOKEN)")
    args = parser.parse_args(argv)

    requested_lenses = [x.strip().lower() for x in args.lenses.split(",") if x.strip()]
    invalid_lenses = [x for x in requested_lenses if x not in REVIEW_LENSES]
    if invalid_lenses:
        print(f"Unknown --lenses value(s): {', '.join(invalid_lenses)} (valid: {', '.join(REVIEW_LENSES)})", file=sys.stderr)
        return 2

    has_cloud_override = any([
        args.base_url,
        args.api_key,
        args.reviewer_provider,
        os.environ.get("DARKWING_REVIEW_BASE_URL"),
        os.environ.get("DARKWING_REVIEW_API_KEY"),
        os.environ.get("OPENROUTER_API_KEY"),
    ])

    cfg_model: dict[str, object] = {}
    if not has_cloud_override:
        try:
            cfg = load_config()
            if isinstance(cfg, dict) and isinstance(cfg.get("model"), dict):
                cfg_model = cfg["model"]
        except Exception:
            cfg_model = {}

    r_provider = args.reviewer_provider or os.environ.get("DARKWING_REVIEW_PROVIDER") or (str(cfg_model.get("provider") or "") or None)
    r_base = args.base_url or os.environ.get("DARKWING_REVIEW_BASE_URL") or (str(cfg_model.get("base_url") or "") or None)
    cfg_key_env = str(cfg_model.get("api_key_env") or "").strip()
    cfg_api_key = (os.environ.get(cfg_key_env) if cfg_key_env else None) or (str(cfg_model.get("api_key") or "") or None)
    r_key = (
        args.api_key
        or os.environ.get("DARKWING_REVIEW_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
        or (cfg_api_key if not has_cloud_override else None)
    )
    r_model = (
        args.reviewer_model
        or os.environ.get("DARKWING_REVIEW_MODEL")
        or (str(cfg_model.get("name") or "") if not has_cloud_override else "")
        or "qwen/qwen3-coder"
    )
    effective_base = r_base or "https://openrouter.ai/api/v1"
    default_verifier = "deepseek/deepseek-chat-v3-0324" if "openrouter.ai" in effective_base.lower() else r_model
    v_model_req = args.verifier_model or os.environ.get("DARKWING_VERIFIER_MODEL") or default_verifier

    try:
        diff_text, files, source_ctx, right_lines = collect_git_review_context(
            args.cwd,
            base_ref=args.base,
            staged=args.staged,
        )
    except Exception as exc:
        print(f"darkwing review failed to collect git diff: {exc}", file=sys.stderr)
        return 2

    r_client, v_client, v_model = build_review_clients(
        reviewer_provider=r_provider,
        reviewer_base_url=r_base,
        reviewer_api_key=r_key,
        reviewer_model=r_model,
        verifier_provider=args.verifier_provider or os.environ.get("DARKWING_VERIFIER_PROVIDER"),
        verifier_base_url=args.verifier_base_url or os.environ.get("DARKWING_VERIFIER_BASE_URL"),
        verifier_api_key=args.verifier_api_key or os.environ.get("DARKWING_VERIFIER_API_KEY"),
        verifier_model=v_model_req,
    )

    report = run_cross_model_pr_review(
        diff_text=diff_text,
        source_context=source_ctx,
        files_reviewed=files,
        diff_right_lines=right_lines,
        reviewer_client=r_client,
        reviewer_model=r_model,
        verifier_client=v_client,
        verifier_model=v_model,
        lenses=requested_lenses or REVIEW_LENSES,
        pr_title=args.pr_title,
    )

    if args.github_pr:
        repo = (args.repo or os.environ.get("GITHUB_REPOSITORY") or "").strip()
        gh_token = (args.github_token or os.environ.get("GITHUB_TOKEN") or "").strip()
        commit_sha = (args.commit_sha or os.environ.get("GITHUB_SHA") or "").strip() or None
        if not repo or not gh_token:
            print("--github-pr requires --repo (or GITHUB_REPOSITORY) and --github-token (or GITHUB_TOKEN)", file=sys.stderr)
            return 2
        try:
            post_github_pr_review(
                repo=repo,
                pr_number=args.github_pr,
                token=gh_token,
                report=report,
                commit_sha=commit_sha,
            )
        except Exception as exc:
            print(f"Failed to post GitHub PR review: {exc}", file=sys.stderr)
            return 2

    if args.as_json:
        print(_json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_review_markdown(report))

    if args.fail_on_p1 and (report.verdict == "REQUEST_CHANGES" or any(f.severity == "P1" for f in report.findings)):
        return 1
    return 0


def _normalize_prompt_argv(raw_argv: list[str]) -> list[str]:
    """Keep leading-dash prompt values (e.g. ``-p "- Fix bug"``) from tripping argparse."""
    out: list[str] = []
    i = 0
    n = len(raw_argv)
    while i < n:
        tok = raw_argv[i]
        if tok == "--":
            out.extend(raw_argv[i:])
            break
        if tok in ("-p", "--prompt", "-q", "--query") and i + 1 < n:
            val = raw_argv[i + 1]
            if val.startswith("-") and val != "-":
                out.append(f"{tok}={val}")
                i += 2
                continue
        out.append(tok)
        i += 1
    return out


def main(argv: Optional[list[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "setup":
        from darkwing.cli.setup_wizard import run_setup_wizard
        save_default_config_if_missing()
        run_setup_wizard()
        return 0
    if raw_argv and raw_argv[0] == "review":
        return _run_review_cli(raw_argv[1:])

    from darkwing import __version__

    parser = argparse.ArgumentParser(
        prog="darkwing",
        usage="darkwing [options] [prompt] | darkwing setup | darkwing review [options]",
        description="Darkwing  /  Coding assistant for local and hosted models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Examples\n  darkwing\n  darkwing -q "Explain @src/main.py"\n  darkwing review --help',
    )
    parser.add_argument("--version", action="version", version=f"Darkwing {__version__}")
    group = parser.add_argument_group("Workspace and prompt")
    group.add_argument("-q", "--query", "-p", "--prompt", dest="query", help="Run a single prompt non-interactively and exit (pass '-' to read from stdin)")
    group.add_argument("--image", action="append", default=[], help="Attach local image path(s) for native vision")
    group.add_argument("--cwd", default=os.getcwd(), help="Working directory")
    group = parser.add_argument_group("Model and generation")
    group.add_argument("--profile", default=None, help="Use a saved model profile from ~/.darkwing/config.yaml")
    group.add_argument("--provider", default=None, help="Provider ID (ollama, lmstudio, llamacpp, strata, anthropic, openai, openrouter, deepseek, groq, xai, gemini, custom-openai)")
    group.add_argument("--model", default=None, help="Override model name (fallback: DARKWING_MODEL)")
    group.add_argument("--base-url", default=None, help="Override OpenAI/Anthropic-compatible base URL (fallback: DARKWING_BASE_URL / OPENAI_BASE_URL)")
    group.add_argument("--api-key", default=None, help="Override API key (fallback: DARKWING_API_KEY / OPENAI_API_KEY)")
    group.add_argument("--reasoning-effort", default=None, help="Override reasoning effort: auto | off | low | medium | high | xhigh | max")
    group.add_argument("--temperature", type=float, default=None, help="Override sampling temperature (fallback: DARKWING_TEMPERATURE)")
    group.add_argument("--context-window", type=int, default=None, help="Override model context window in tokens")
    group.add_argument("--max-output-tokens", type=int, default=None, help="Override max output tokens per call (0 = omit max_tokens for strict-window servers)")
    group.add_argument("--supports-vision", default=None, choices=["true", "false", "1", "0"], help="Explicitly declare whether the target model accepts image inputs")
    group = parser.add_argument_group("Execution")
    group.add_argument("--no-at-expand", action="store_true", help="Disable inline @file prompt expansion in headless mode (fallback: DARKWING_NO_AT_EXPAND=1)")
    group.add_argument("--trajectory-out", default=None, help="Optional JSON file path to save the full headless session transcript and stats")
    group.add_argument("--setup", action="store_true", help="Launch interactive model discovery & provider setup wizard")
    group.add_argument("--engine", default=None, help="Start a managed engine (glimmer, qwen4, qwen35, qwen, flash)")
    group.add_argument("--max-iterations", type=int, default=None, help="Max tool iterations per turn (0 = unlimited, default)")
    group.add_argument("--sharpen", action="store_true", help="Sharpen the prompt before running")
    group.add_argument("--auto-qwen", action="store_true", help="Ensure local Qwen 27B server is running before executing")
    group.add_argument("--auto-qwen4", action="store_true", help="Ensure local Qwen4 35B-A3B (256K) server is running before executing")
    group.add_argument("--no-stream", action="store_true", help="Disable token streaming")
    group = parser.add_argument_group("Web interface")
    group.add_argument("--web", action="store_true", help="Launch the local Darkwing Web UI")
    group.add_argument("--port", type=int, default=8765, help="Port for --web server (default 8765)")
    parser.add_argument("prompt_positional", metavar="prompt", nargs="?", help="Run once. Use -- before a prompt that starts with a dash.")
    args = parser.parse_args(_normalize_prompt_argv(raw_argv))
    if args.query is not None and args.prompt_positional is not None:
        parser.error("Supply the prompt once, either positionally or with -q.")
    if args.query is None:
        args.query = args.prompt_positional
    if args.query == "-":
        args.query = sys.stdin.read()
    if args.query is not None and not args.query.strip():
        parser.error("The prompt is empty. Supply text or omit -q for interactive mode.")
    if args.context_window is not None and args.context_window <= 0:
        parser.error("--context-window must be positive")
    if args.max_output_tokens is not None and args.max_output_tokens < 0:
        parser.error("--max-output-tokens must be zero or positive")
    if not Path(args.cwd).is_dir():
        parser.error(f"Workspace does not exist or is not a directory: {args.cwd}")
    if args.max_iterations is not None and args.max_iterations < 0:
        parser.error("--max-iterations must be zero or positive")

    from darkwing.cli.setup_wizard import run_setup_wizard
    from darkwing.providers import apply_profile_to_config, get_provider_spec, resolve_provider_id

    is_first_run = not (get_darkwing_home() / "config.yaml").exists()
    save_default_config_if_missing()
    if args.setup:
        run_setup_wizard()
        return 0

    requested_engine = resolve_engine_key(args.engine) if args.engine else None
    if args.engine and requested_engine is None:
        print(f"Unknown --engine value: {args.engine!r} (expected glimmer, qwen4, qwen35, qwen, or flash)", file=sys.stderr)
        return 2
    if requested_engine is None:
        if args.auto_qwen4:
            requested_engine = "qwen4"
        elif args.auto_qwen:
            requested_engine = "qwen"

    if args.provider and resolve_provider_id(args.provider) is None:
        print(f"Unknown --provider value: {args.provider!r}", file=sys.stderr)
        return 2

    if (
        is_first_run
        and not args.query
        and not args.web
        and not requested_engine
        and not args.profile
        and not args.provider
        and not args.model
        and not args.base_url
        and getattr(sys.stdin, "isatty", lambda: False)()
    ):
        run_setup_wizard()

    if args.web:
        from darkwing.web.server import run_web_server
        run_web_server(
            cwd=args.cwd,
            port=args.port,
            auto_qwen=args.auto_qwen,
            engine=requested_engine,
            profile=args.profile,
        )
        return 0

    cfg = load_config()
    if args.profile:
        try:
            cfg, _ = apply_profile_to_config(cfg, profile_name=args.profile)
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    # A managed launch knows its actual port, model and media capabilities.
    # Provider catalog defaults are only useful without that launch.
    managed = ENGINE_SPECS.get(requested_engine) if not args.base_url else None
    if managed and not args.provider:
        args.provider = managed["provider"]
    if args.provider:
        spec = get_provider_spec(args.provider, base_url=args.base_url or "", model=args.model or "")
        cfg = dict(cfg)
        m_cfg = dict(cfg.get("model") or {})
        m_cfg["provider"] = spec.id
        m_cfg["protocol"] = spec.protocol
        m_cfg["context_length"] = spec.default_context_length
        m_cfg["max_output_tokens"] = spec.default_max_output_tokens
        m_cfg["supports_vision"] = spec.supports_vision
        if spec.env_vars:
            m_cfg["api_key_env"] = spec.env_vars[0]
        cfg["model"] = m_cfg
        if managed and spec.id == managed["provider"]:
            if not args.profile:
                # Do not carry credentials from an unrelated active cloud profile.
                cfg.pop("active_profile", None)
                m_cfg.update(api_key="local-only", api_key_env="", profile="")
        else:
            if not args.base_url and spec.default_base_url:
                args.base_url = spec.default_base_url
            if not args.model and spec.suggested_models:
                args.model = spec.suggested_models[0]

    # Headless / Harbor metering-proxy env fallbacks (when explicit flags/engine/profile were not passed)
    if not args.base_url and not requested_engine and not args.profile:
        env_url = (os.environ.get("DARKWING_BASE_URL") or (os.environ.get("OPENAI_BASE_URL") if args.query else "") or "").strip()
        if env_url:
            args.base_url = env_url
    if not args.api_key and not requested_engine and not args.profile:
        env_key = (os.environ.get("DARKWING_API_KEY") or (os.environ.get("OPENAI_API_KEY") if args.query else "") or "").strip()
        if env_key:
            args.api_key = env_key
    if not args.model and not requested_engine and not args.profile:
        env_model = (os.environ.get("DARKWING_MODEL") or "").strip()
        if env_model:
            args.model = env_model

    if args.temperature is None:
        raw_env_temp = (os.environ.get("DARKWING_TEMPERATURE") or "").strip()
        if raw_env_temp:
            try:
                args.temperature = float(raw_env_temp)
            except ValueError:
                print(f"Invalid DARKWING_TEMPERATURE value: {raw_env_temp!r}", file=sys.stderr)
                return 2

    # Explicit model-limit & reasoning overrides (Harness Leaderboard / Harbor metering parity)
    if (
        args.reasoning_effort is not None
        or args.temperature is not None
        or args.context_window is not None
        or args.max_output_tokens is not None
        or args.supports_vision is not None
    ):
        cfg = dict(cfg)
        m_cfg = dict(cfg.get("model") or {})
        if args.reasoning_effort is not None:
            norm_eff = normalize_thinking_effort(args.reasoning_effort)
            m_cfg["thinking_effort"] = norm_eff
            m_cfg["enable_thinking"] = norm_eff in ("low", "medium", "high", "xhigh")
        if args.temperature is not None:
            m_cfg["temperature"] = float(args.temperature)
        if args.context_window is not None and args.context_window > 0:
            m_cfg["context_length"] = int(args.context_window)
        if args.max_output_tokens is not None and args.max_output_tokens >= 0:
            m_cfg["max_output_tokens"] = int(args.max_output_tokens)
        if args.supports_vision is not None:
            m_cfg["supports_vision"] = args.supports_vision in ("true", "1")
        cfg["model"] = m_cfg
    qwen = QwenControl()
    qwen4 = Qwen4Control()
    strata = StrataControl()
    glimmer = GlimmerControl()

    launch: dict = {}
    started_ctrl = None
    if requested_engine is not None:
        hub = LocalEngineHub(glimmer=glimmer, qwen4=qwen4, qwen=qwen, strata=strata)
        try:
            launch = hub.switch_to(requested_engine)
        except (OSError, RuntimeError) as exc:
            print(f"Engine startup failed: {exc}", file=sys.stderr)
            return 1
        started_ctrl = hub.controller(requested_engine)
        spec = ENGINE_SPECS[requested_engine]
        if not args.model:
            args.model = str(launch.get("model") or spec["model"])
        if not args.base_url:
            port = getattr(started_ctrl, "port", None) or spec["port"]
            args.base_url = str(launch.get("base_url") or f"http://127.0.0.1:{port}/v1")
        cfg = dict(cfg)
        m_cfg = dict(cfg.get("model") or {})
        engine_ctx = int(launch.get("n_ctx") or spec["context_length"])
        m_cfg["context_length"] = min(engine_ctx, args.context_window or engine_ctx)
        if args.supports_vision is None and args.base_url == launch.get("base_url") and "vision_enabled" in launch:
            m_cfg["supports_vision"] = launch["vision_enabled"]
        if args.reasoning_effort is None and launch.get("thinking_effort") and args.model == launch["model"]:
            m_cfg["thinking_effort"] = launch["thinking_effort"]
            m_cfg["enable_thinking"] = True
        if args.max_output_tokens is None:
            m_cfg["max_output_tokens"] = int(launch.get("max_output_tokens") or spec["max_output_tokens"])
        cfg["model"] = m_cfg

    try:
        return _run_cli_session(args, cfg, qwen, qwen4=qwen4, strata=strata, glimmer=glimmer)
    finally:
        if started_ctrl is not None and launch.get("started_by_call"):
            if hasattr(started_ctrl, "stop_if_started"):
                started_ctrl.stop_if_started(launch)
            else:
                started_ctrl.stop()


def _run_cli_session(
    args: argparse.Namespace,
    cfg: dict,
    qwen: QwenControl,
    *,
    qwen4: Optional[Qwen4Control] = None,
    strata: Optional[StrataControl] = None,
    glimmer: Optional[GlimmerControl] = None,
) -> int:
    if args.query:
        agent_kw = {
            "config": cfg,
            "cwd": args.cwd,
            "model": args.model,
            "base_url": args.base_url,
            "max_iterations": args.max_iterations,
            "auto_init_project_md": False,
        }
        if getattr(args, "provider", None):
            agent_kw["provider"] = args.provider
        if getattr(args, "profile", None):
            agent_kw["profile"] = args.profile
        if getattr(args, "api_key", None):
            agent_kw["api_key"] = args.api_key
        if not getattr(args, "no_stream", False):
            # Keep SSE bytes flowing through remote tunnels (Gradio/Cloudflare) and enable
            # real-time reasoning-loop abort while keeping headless stdout clean.
            agent_kw["on_token"] = lambda _tok: None
        agent = DarkwingAgent(**agent_kw)
        try:
            prompt = args.query
            no_at_expand = bool(getattr(args, "no_at_expand", False)) or env_flag("DARKWING_NO_AT_EXPAND", False)
            if "@" in prompt and not no_at_expand:
                prompt, _ = expand_at_mentions(prompt, agent.cwd)
            if args.sharpen:
                prompt = sharpen_prompt(prompt, cwd=agent.cwd, force=True)
            traj_out = getattr(args, "trajectory_out", None)
            run_kw: dict[str, object] = {"image_paths": args.image or None}
            if traj_out:
                run_kw["trajectory_out"] = traj_out
            res = agent.run(prompt, **run_kw)
            if traj_out:
                from darkwing.core.trajectory import write_trajectory
                finish_reason = (
                    "error"
                    if res.get("error")
                    else "cancelled"
                    if res.get("cancelled")
                    else "max_iterations"
                    if res.get("max_iterations_reached")
                    else "progress_stop"
                    if res.get("progress_stop")
                    else "completed"
                )
                try:
                    write_trajectory(Path(traj_out).expanduser(), agent.settings, res, finish_reason)
                except OSError as exc:
                    print(f"Could not save trajectory: {exc}", file=sys.stderr)
                    print(res.get("final_response") or "")
                    return 1
            for issue in ("session_conflict", "session_save_error", "checkpoint_error"):
                if res.get(issue):
                    print(f"Warning: {issue}: {res[issue]}", file=sys.stderr)
            if res.get("error"):
                print(f"Error: {res['error']}", file=sys.stderr, flush=True)
            print(res.get("final_response") or "")
            return 1 if (res.get("error") or res.get("cancelled") or res.get("max_iterations_reached") or res.get("progress_stop")) else 0
        finally:
            agent.close()

    from darkwing.cli.ui import DarkwingUI

    feats_cfg = cfg.get("features") or {}
    if feats_cfg.get("web_fetch") and "DARKWING_WEB_FETCH" not in os.environ:
        os.environ["DARKWING_WEB_FETCH"] = "1"
    if feats_cfg.get("hybrid_router") and "DARKWING_HYBRID_ROUTER" not in os.environ:
        os.environ["DARKWING_HYBRID_ROUTER"] = "1"
    if feats_cfg.get("auto_verify") and "DARKWING_AUTO_VERIFY" not in os.environ:
        os.environ["DARKWING_AUTO_VERIFY"] = "1"

    ui = DarkwingUI(
        history_path=get_darkwing_home() / "history.txt",
        verbose_tools=bool(feats_cfg.get("verbose_tools", False)),
        cwd_getter=lambda: agent.cwd,
    )
    pause_watch = threading.Event()
    stream_cb = None if args.no_stream else ui.on_token
    confirm_cb = _make_confirm_callback(ui, pause_watch)

    repl_agent_kw = {
        "config": cfg,
        "cwd": args.cwd,
        "model": args.model,
        "base_url": args.base_url,
        "max_iterations": args.max_iterations,
        "auto_init_project_md": True,
        "on_token": stream_cb,
        "on_reasoning": None if args.no_stream else ui.on_reasoning,
        "on_tool_call": ui.show_tool_call,
        "on_tool_result": ui.show_tool_result,
        "on_usage": ui.on_usage,
        "confirm_destructive": confirm_cb,
    }
    if getattr(args, "provider", None):
        repl_agent_kw["provider"] = args.provider
    if getattr(args, "profile", None):
        repl_agent_kw["profile"] = args.profile
    if getattr(args, "api_key", None):
        repl_agent_kw["api_key"] = args.api_key
    agent = DarkwingAgent(**repl_agent_kw)

    try:
        return _run_repl(
            agent,
            ui,
            qwen=qwen,
            qwen4=qwen4,
            strata=strata,
            glimmer=glimmer,
            pause_watch=pause_watch,
            auto_sharpen=bool((cfg.get("features") or {}).get("auto_sharpen", False)),
            reasoning_override=args.reasoning_effort,
            auto_attach_live=not bool(
                args.model or args.base_url or args.engine or args.auto_qwen or args.auto_qwen4
                or getattr(args, "profile", None) or getattr(args, "provider", None) or cfg.get("active_profile")
            ),
        )
    finally:
        agent.close()


if __name__ == "__main__":
    raise SystemExit(main())
