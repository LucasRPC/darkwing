"""Single-file local-only FastAPI Web UI for Darkwing (Ctrl+V & drag-drop Vision, SSE streaming, Qwen control)."""

from __future__ import annotations

import asyncio
import base64
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, AsyncIterator, Iterator, Optional
from uuid import UUID
import webbrowser

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from darkwing import __version__
from darkwing.config import env_flag, get_darkwing_home, load_config
from darkwing.core.agent import DarkwingAgent
from darkwing.core.prompt_sharpen import sharpen_prompt
from darkwing.providers import (
    ModelProfile,
    delete_profile,
    detected_provider_auth,
    discover_local_ggufs,
    discover_local_servers,
    get_active_profile_name,
    get_profile,
    get_provider_spec,
    list_profiles,
    list_providers,
    normalize_profile_name,
    save_credential,
    save_profile,
    set_active_profile,
    test_provider_connection,
)
from darkwing.runtime.adaptive_thinking import normalize_thinking_effort
from darkwing.runtime.local_qwen import (
    LocalEngineHub,
    Qwen4Control,
    QwenControl,
    StrataControl,
    resolve_engine_key,
)


class ChatRequest(BaseModel):
    message: str
    images: list[str] = []  # data:image/...;base64,... strings
    sharpen: bool = False
    client_id: Optional[UUID] = None


class UndoRequest(BaseModel):
    turns: int = 1


class EngineLoadRequest(BaseModel):
    engine: str


class ResumeRequest(BaseModel):
    session_id: str


class ProfileSaveRequest(BaseModel):
    name: str
    provider: str
    model: str
    base_url: str = ""
    protocol: str = ""
    api_key: str = ""
    api_key_env: str = ""
    context_length: Optional[int] = None
    max_output_tokens: Optional[int] = None
    supports_vision: Optional[bool] = None
    thinking_effort: str = "auto"
    notes: str = ""
    activate: bool = True


class ProviderTestRequest(BaseModel):
    provider: str
    base_url: str = ""
    api_key: str = ""
    api_key_env: str = ""
    model: str = ""


_VRAM_CACHE_TTL_S = 5.0
_VRAM_CACHE_LOCK = threading.Lock()
_VRAM_CACHE_AT: float = 0.0
_VRAM_CACHE_VAL: dict[str, Any] = {}


def clear_vram_cache() -> None:
    global _VRAM_CACHE_AT, _VRAM_CACHE_VAL
    with _VRAM_CACHE_LOCK:
        _VRAM_CACHE_AT = 0.0
        _VRAM_CACHE_VAL = {}


def _query_gpu_vram(*, ttl_s: float = _VRAM_CACHE_TTL_S) -> dict[str, Any]:
    global _VRAM_CACHE_AT, _VRAM_CACHE_VAL
    now = time.monotonic()
    with _VRAM_CACHE_LOCK:
        if _VRAM_CACHE_AT > 0.0 and (now - _VRAM_CACHE_AT) < ttl_s:
            return dict(_VRAM_CACHE_VAL)
    result: dict[str, Any] = {}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                result = {
                    "used_mib": int(parts[0]),
                    "total_mib": int(parts[1]),
                    "util_pct": int(parts[2]),
                    "temp_c": int(parts[3]),
                }
    except Exception:
        pass
    with _VRAM_CACHE_LOCK:
        _VRAM_CACHE_AT = time.monotonic()
        _VRAM_CACHE_VAL = dict(result)
    return result


def _save_data_url_images(data_urls: list[str], home: Path) -> list[Path]:
    out: list[Path] = []
    if not data_urls:
        return out
    img_dir = home / "web_uploads"
    img_dir.mkdir(parents=True, exist_ok=True)
    for idx, raw in enumerate(data_urls[:6]):
        if not isinstance(raw, str) or ";base64," not in raw:
            continue
        header, b64 = raw.split(";base64,", 1)
        ext = "png"
        if "jpeg" in header or "jpg" in header:
            ext = "jpg"
        elif "webp" in header:
            ext = "webp"
        try:
            blob = base64.b64decode(b64)
        except Exception:
            continue
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        p = img_dir / f"upload_{stamp}_{idx}.{ext}"
        p.write_bytes(blob)
        out.append(p)
    return out


class _EventStream:
    """One ordered SSE feed. Only adjacent pieces of the same text can share a frame."""

    def __init__(self, *, peer: bool = False) -> None:
        self._peer = peer
        self._pending: deque[dict[str, Any]] = deque()
        self._lock = threading.Lock()
        self._waiting: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None
        self._chars = 0
        self._closed = False

    def _notify_locked(self) -> None:
        if self._waiting:
            loop, event = self._waiting
            self._waiting = None
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                # Event loop already closed during disconnect/shutdown; never crash the caller thread.
                self._closed = True

    def put(self, event: dict[str, Any] | None) -> None:
        with self._lock:
            if self._closed:
                return
            if event is None:
                self._closed = True
                self._notify_locked()
                return
            if event["type"] in ("token", "reasoning"):
                # Never mutate the payload shared with the POST and other tabs.
                text = event["text"]
                tail = self._pending[-1] if self._pending else None
                if (tail and tail["type"] == event["type"] and tail["turn_id"] == event["turn_id"]
                        and self._chars + len(text) <= 8192):
                    tail["text"].append(text)
                    self._chars += len(text)
                    return
                event = {**event, "text": [text]}
                self._chars = len(text)
            if self._peer and len(self._pending) >= 2048:
                # A stalled observer must not block inference or silently show a partial success.
                event = {"type": "error", "message": "Live feed fell behind. Reopen the session for the full reply."}
                self._closed = True
            self._pending.append(event)
            self._notify_locked()

    async def frames(self) -> AsyncIterator[str]:
        # A connected browser should not occupy a worker thread between tokens.
        loop = asyncio.get_running_loop()
        next_frame = 0.0
        previous = None
        while True:
            with self._lock:
                if not self._pending and self._closed:
                    return
                idle = not self._pending
                delay = 0.0
                if idle:
                    delay = 15.0 if self._peer else None
                elif (len(self._pending) == 1 and not self._closed and next_frame
                        and self._pending[0]["type"] == previous):
                    # The first piece is immediate. A tool, usage, error or end
                    # wakes the consumer early. Never hold a lock across yield.
                    delay = next_frame - loop.time()
                if delay is None or delay > 0:
                    ready = asyncio.Event()
                    self._waiting = loop, ready
                    item = None
                else:
                    item = self._pending.popleft()
            if item is None:
                try:
                    async with asyncio.timeout(delay):
                        await ready.wait()
                except TimeoutError:
                    if idle:
                        yield ": keepalive\n\n"
                finally:
                    with self._lock:
                        self._waiting = None
                continue
            previous = item["type"]
            if previous in ("token", "reasoning"):
                item["text"] = "".join(item["text"])
                next_frame = loop.time() + 1 / 60
            else:
                next_frame = 0.0
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"


_INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Darkwing Local UI</title>
<link rel="icon" href="data:,">
<style>
  :root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#3fb950; --red:#f85149; --purple:#bc8cff; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; display:flex; height:100vh; overflow:hidden; }
  aside { width:260px; background:var(--panel); border-right:1px solid var(--border); display:flex; flex-direction:column; padding:12px; gap:10px; }
  main { flex:1; display:flex; flex-direction:column; min-width:0; }
  header { padding:10px 16px; border-bottom:1px solid var(--border); background:var(--panel); display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  .badge { font-size:12px; padding:3px 8px; border-radius:999px; background:#21262d; border:1px solid var(--border); color:var(--muted); }
  .badge.ok { color:var(--green); border-color:#238636; }
  .badge.off { color:var(--red); border-color:#da3633; }
  button { background:#21262d; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; cursor:pointer; font-size:12px; }
  button:hover { border-color:var(--accent); }
  button.primary { background:#1f6feb; border-color:#388bfd; color:#fff; font-weight:600; }
  button.danger { background:#da3633; border-color:#f85149; color:#fff; font-weight:600; }
  #chat { flex:1; overflow-y:auto; padding:18px 22px; display:flex; flex-direction:column; gap:12px; position:relative; }
  .msg { max-width:900px; padding:12px 14px; border-radius:10px; border:1px solid var(--border); white-space:pre-wrap; word-break:break-word; }
  .msg.user { align-self:flex-end; background:#1c2533; border-color:#30435c; }
  .msg.assistant { align-self:flex-start; background:var(--panel); width:100%; }
  .msg img { max-width:320px; max-height:220px; border-radius:6px; margin-bottom:8px; display:block; border:1px solid var(--border); }
  details.reason-box { margin-bottom:6px; border:1px solid #2d2547; background:#141225; border-radius:8px; padding:6px 10px; }
  details.reason-box summary { cursor:pointer; font-size:12px; color:#c4b5fd; font-weight:600; user-select:none; list-style:none; }
  details.reason-box .reason-body { margin-top:6px; font-size:12px; color:#a78bfa; font-style:italic; white-space:pre-wrap; max-height:220px; overflow-y:auto; line-height:1.45; }
  details.tool-drawer { margin-top:4px; border:1px solid var(--border); background:#0f141b; border-radius:8px; padding:5px 10px; }
  details.tool-drawer summary { cursor:pointer; font-size:12px; color:var(--muted); user-select:none; list-style:none; display:flex; align-items:center; gap:8px; }
  details.tool-drawer .tool-list { margin-top:6px; font-family:ui-monospace,Consolas,monospace; font-size:11.5px; color:#cbd5e1; max-height:220px; overflow-y:auto; display:flex; flex-direction:column; gap:3px; }
  .tool-row { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .tool-row.ok .st { color:var(--green); }
  .tool-row.err .st { color:#f0b429; }
  .tool-row.run .st { color:var(--accent); }
  .meta { font-size:11px; color:var(--muted); margin-top:8px; }
  #jumpBtn { position:fixed; right:26px; bottom:96px; z-index:20; display:none; background:#1f6feb; color:#fff; border:1px solid #388bfd; border-radius:999px; padding:6px 12px; font-size:12px; font-weight:600; box-shadow:0 4px 12px rgba(0,0,0,.45); }
  #composer { border-top:1px solid var(--border); background:var(--panel); padding:12px 16px; display:flex; flex-direction:column; gap:8px; }
  #thumbs { display:flex; gap:8px; flex-wrap:wrap; }
  .thumb { position:relative; }
  .thumb img { height:56px; border-radius:6px; border:1px solid var(--accent); }
  .thumb span { position:absolute; top:-6px; right:-6px; background:var(--red); color:#fff; border-radius:50%; width:18px; height:18px; display:flex; align-items:center; justify-content:center; font-size:11px; cursor:pointer; }
  .row { display:flex; gap:8px; align-items:flex-end; }
  textarea { flex:1; min-height:48px; max-height:180px; resize:vertical; background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:10px; font:inherit; }
  textarea:focus { outline:none; border-color:var(--accent); }
  textarea::placeholder { color:#a6b6c9; }
  #engineSelect { border:1px solid var(--border); color:var(--text); background:var(--bg); padding:5px; border-radius:6px; }
  .sess { font-size:12px; padding:7px 8px; border-radius:6px; cursor:pointer; color:var(--muted); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .sess:hover { background:#21262d; color:var(--text); }
  #sessions { flex:1; overflow-y:auto; display:flex; flex-direction:column; gap:4px; }
  .drop-active { outline:2px dashed var(--accent); outline-offset:-6px; }
  .modal-bg { position:fixed; inset:0; background:rgba(0,0,0,.68); display:none; align-items:center; justify-content:center; z-index:40; padding:16px; }
  .modal-bg.open { display:flex; }
  .modal { width:min(760px, 100%); max-height:86vh; overflow-y:auto; background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; display:flex; flex-direction:column; gap:12px; }
  .tabs { display:flex; gap:6px; border-bottom:1px solid var(--border); padding-bottom:8px; }
  .tab-btn.active { background:#1f6feb; border-color:#388bfd; color:#fff; }
  .card-item { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:10px; border:1px solid var(--border); border-radius:8px; background:var(--bg); }
  .field-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
  .field { display:flex; flex-direction:column; gap:4px; font-size:12px; color:var(--muted); }
  .field input, .field select { background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:7px 9px; font:inherit; }
  #menuBtn { display:none; }
  @media (max-width:700px) {
    body { flex-direction:column; height:100dvh; }
    aside { display:none; width:100%; max-height:36dvh; overflow-y:auto; border:0; border-bottom:1px solid var(--border); }
    body.menu-open aside { display:flex; }
    #sessions { flex:none; overflow:visible; }
    #menuBtn { display:inline-block; }
    main, #chat { min-height:0; }
    header, #composer { padding:8px; }
    #cwdBadge { max-width:100%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    #chat { padding:10px; }
    #inp { min-width:0; }
  }
</style>
</head>
<body>
<aside id="sessionMenu">
  <div style="font-weight:700;font-size:16px;color:var(--accent)">Darkwing <span style="font-size:11px;color:var(--muted)" id="ver"></span></div>
  <div style="display:flex;gap:6px;flex-wrap:wrap">
    <button onclick="newSession()">+ New</button>
    <button onclick="undoTurn()">Undo</button>
    <button onclick="verifyLast()">Verify</button>
    <button onclick="initProjectMd()">Init MD</button>
    <button onclick="compressCtx()">Compress</button>
    <button onclick="distillSkill()">Distill Skill</button>
  </div>
  <label style="font-size:12px;color:var(--muted);display:flex;align-items:center;justify-content:space-between;gap:8px">
    <span>Reasoning effort</span>
    <select id="thinkingSelect" onchange="setThinkingEffort(this.value)" style="background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 6px;font:inherit">
      <option value="auto">auto (adaptive)</option>
      <option value="off">off</option>
      <option value="low">low</option>
      <option value="high">high</option>
      <option value="xhigh">xhigh</option>
    </select>
  </label>
  <label style="font-size:12px;color:var(--muted);display:flex;align-items:center;gap:6px">
    <input type="checkbox" id="sharpenChk"/> Auto-sharpen prompts
  </label>
  <label style="font-size:12px;color:var(--muted);display:flex;align-items:center;gap:6px">
    <input type="checkbox" id="webFetchChk" onchange="toggleWebFetch(this.checked)"/> Allow web_fetch docs
  </label>
  <div style="font-size:11px;color:var(--muted);margin-top:4px">RECENT SESSIONS</div>
  <div id="sessions"></div>
</aside>
<main id="dropzone">
  <header>
    <button id="menuBtn" aria-controls="sessionMenu" aria-expanded="false" onclick="setMenu(!document.body.classList.contains('menu-open'))">Sessions &amp; tools</button>
    <span class="badge" id="qwenBadge">Model: checking...</span>
    <span class="badge" id="gpuBadge">GPU: --</span>
    <span class="badge" id="ctxBadge">CTX: 0 / 131k (0%)</span>
    <span class="badge" id="mdBadge">DARKWING.md: --</span>
    <span class="badge" id="cwdBadge">cwd</span>
    <div style="margin-left:auto;display:flex;gap:6px;flex-wrap:wrap;align-items:center">
      <button class="primary" onclick="openProviderModal()">Models &amp; Providers</button>
      <span id="managedEngineBtns" style="display:none;gap:6px;flex-wrap:wrap;align-items:center">
        <select id="engineSelect" aria-label="Local model" style="max-width:220px"></select>
        <button id="engineLoadBtn" onclick="loadSelectedEngine()">Load</button>
        <button id="engineUnloadBtn" onclick="unloadLocalEngines()" style="display:none">Unload</button>
      </span>
    </div>
  </header>
  <div class="modal-bg" id="providerModal" onclick="if(event.target===this) closeProviderModal()">
    <div class="modal">
      <div style="display:flex;align-items:center;justify-content:space-between">
        <div style="font-weight:700;font-size:15px;color:var(--accent)">Universal Model &amp; Provider Hub</div>
        <button onclick="closeProviderModal()">Close</button>
      </div>
      <div class="tabs">
        <button class="tab-btn active" id="tabProfiles" onclick="switchProviderTab('profiles')">Saved Profiles</button>
        <button class="tab-btn" id="tabLocal" onclick="switchProviderTab('local')">Local Auto-Discovery</button>
        <button class="tab-btn" id="tabConnect" onclick="switchProviderTab('connect')">Connect Cloud / Custom</button>
      </div>
      <div id="paneProfiles" style="display:flex;flex-direction:column;gap:8px"></div>
      <div id="paneLocal" style="display:none;flex-direction:column;gap:8px">
        <div style="display:flex;align-items:center;gap:8px">
          <button class="primary" onclick="scanLocalServers()">Scan Local Servers</button>
          <span class="meta" id="scanHint" style="margin:0">Probes Ollama, LM Studio, llama.cpp, Strata, vLLM, KoboldCpp, TabbyAPI</span>
        </div>
        <div id="localList" style="display:flex;flex-direction:column;gap:8px"></div>
      </div>
      <div id="paneConnect" style="display:none;flex-direction:column;gap:10px">
        <div class="field-grid">
          <label class="field">Provider
            <select id="provSelect" onchange="onProviderChange()"></select>
          </label>
          <label class="field">Profile Name
            <input id="profNameInp" placeholder="e.g. claude-sonnet, gpt5, ollama-qwen"/>
          </label>
          <label class="field">Model ID
            <input id="provModelInp" list="provModelList" placeholder="Model ID"/>
            <datalist id="provModelList"></datalist>
          </label>
          <label class="field">Base URL
            <input id="provUrlInp" placeholder="https://api.anthropic.com or http://127.0.0.1:11434/v1"/>
          </label>
          <label class="field">API Key (stored locally in credentials.json, or leave blank for env var)
            <input id="provKeyInp" type="password" placeholder="Optional if env var is set"/>
          </label>
          <label class="field">Context Length
            <input id="provCtxInp" type="number" value="131072"/>
          </label>
        </div>
        <div id="provNote" class="meta" style="margin:0"></div>
        <div style="display:flex;gap:8px;align-items:center">
          <button onclick="testProviderForm()">Test Connection</button>
          <button class="primary" onclick="saveProviderForm()">Save &amp; Switch</button>
          <span id="provFormMsg" class="meta" style="margin:0"></span>
        </div>
      </div>
    </div>
  </div>
  <div id="chat"></div>
  <button id="jumpBtn" onclick="jumpToBottom()">↓ Jump to latest</button>
  <div id="composer">
    <div id="thumbs"></div>
    <div class="row">
      <textarea id="inp" aria-label="Message Darkwing" placeholder="Message Darkwing" title="Enter to send, Shift+Enter for a new line. Paste or drop images."></textarea>
      <input type="file" id="filePicker" accept="image/*" multiple style="display:none"/>
      <button onclick="document.getElementById('filePicker').click()">+ Image</button>
      <button class="danger" id="stopBtn" onclick="cancelTurn()" style="display:none">Stop</button>
      <button class="primary" id="sendBtn" onclick="send()">Send</button>
    </div>
  </div>
</main>
<script>
let pendingImages = [];
let busy = false;
function setMenu(open) {
  document.body.classList.toggle('menu-open', open);
  document.getElementById('menuBtn').setAttribute('aria-expanded', String(open));
}

function renderThumbs() {
  const el = document.getElementById('thumbs');
  el.textContent = '';
  pendingImages.forEach((src, i) => {
    const d = document.createElement('div'); d.className = 'thumb';
    const img = document.createElement('img'); img.src = src;
    const x = document.createElement('span'); x.textContent = '×'; x.onclick = () => removeImg(i);
    d.appendChild(img); d.appendChild(x);
    el.appendChild(d);
  });
}
function removeImg(i) { pendingImages.splice(i, 1); renderThumbs(); }
function addImageFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  const r = new FileReader();
  r.onload = () => { pendingImages.push(r.result); renderThumbs(); };
  r.readAsDataURL(file);
}

document.getElementById('filePicker').addEventListener('change', e => {
  for (const f of e.target.files) addImageFile(f);
  e.target.value = '';
});
document.addEventListener('paste', e => {
  const items = (e.clipboardData || {}).items || [];
  for (const it of items) if (it.type && it.type.startsWith('image/')) addImageFile(it.getAsFile());
});
const dz = document.getElementById('dropzone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drop-active'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drop-active'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('drop-active');
  for (const f of (e.dataTransfer.files || [])) addImageFile(f);
});
document.getElementById('inp').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});

const chatEl = document.getElementById('chat');
const jumpBtn = document.getElementById('jumpBtn');
let userPinnedBottom = true;

function isNearBottom(el, threshold=70) {
  return (el.scrollHeight - el.scrollTop - el.clientHeight) < threshold;
}
chatEl.addEventListener('scroll', () => {
  userPinnedBottom = isNearBottom(chatEl, 80);
  jumpBtn.style.display = userPinnedBottom ? 'none' : 'block';
});
function smartScrollChat() {
  if (userPinnedBottom) chatEl.scrollTop = chatEl.scrollHeight;
}
function jumpToBottom() {
  userPinnedBottom = true;
  chatEl.scrollTop = chatEl.scrollHeight;
  jumpBtn.style.display = 'none';
}

function appendMsg(role, text, images=[]) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  images.forEach(src => { const img = document.createElement('img'); img.src = src; div.appendChild(img); });
  const bodyEl = document.createElement('div'); bodyEl.textContent = text;
  const metaEl = document.createElement('div'); metaEl.className = 'meta';
  div.appendChild(bodyEl);
  if (role === 'assistant') div.appendChild(metaEl);
  chatEl.appendChild(div);
  smartScrollChat();
  return { div, bodyEl, metaEl };
}

function createTurnSession() {
  return {
    activeBubble: null,  // 1 clean assistant bubble per visible message!
    justSawTools: false,
  };
}

function ensureBubble(turn) {
  if (turn.activeBubble) return turn.activeBubble;
  const div = document.createElement('div');
  div.className = 'msg assistant';

  const reasonBox = document.createElement('details');
  reasonBox.className = 'reason-box';
  reasonBox.style.display = 'none';
  reasonBox.open = true;
  const reasonSummary = document.createElement('summary');
  reasonSummary.textContent = 'Thinking...';
  const reasonBody = document.createElement('div');
  reasonBody.className = 'reason-body';
  reasonBox.appendChild(reasonSummary);
  reasonBox.appendChild(reasonBody);
  div.appendChild(reasonBox);

  const toolDrawer = document.createElement('details');
  toolDrawer.className = 'tool-drawer';
  toolDrawer.style.display = 'none';
  const toolSummary = document.createElement('summary');
  const toolList = document.createElement('div');
  toolList.className = 'tool-list';
  toolDrawer.appendChild(toolSummary);
  toolDrawer.appendChild(toolList);
  div.appendChild(toolDrawer);

  const bodyEl = document.createElement('div');
  const metaEl = document.createElement('div'); metaEl.className = 'meta';
  div.appendChild(bodyEl);
  div.appendChild(metaEl);

  chatEl.appendChild(div);
  smartScrollChat();
  turn.activeBubble = {
    div, reasonBox, reasonSummary, reasonBody,
    toolDrawer, toolSummary, toolList,
    bodyEl, metaEl,
    thoughtsCount: 0,
    totalReasonChars: 0,
    toolState: { total: 0, ok: 0, err: 0, lastRow: null },
    hasVisibleMsg: false,
  };
  return turn.activeBubble;
}

function updateBubbleSummary(b, finished=false) {
  const s = b.toolState;
  const parts = [];
  if (b.thoughtsCount) parts.push(`${b.thoughtsCount} thought${b.thoughtsCount === 1 ? '' : 's'}`);
  if (s.total) {
    let t = `${s.total} tool${s.total === 1 ? '' : 's'} (${s.ok} passed`;
    if (s.err) t += ` ${s.err} failed`;
    t += ')';
    parts.push(t);
  }
  const detail = parts.length ? ` · ${parts.join(' · ')}` : '';
  b.reasonSummary.textContent = finished
    ? `Reasoning${detail}  (click to expand)`
    : `Thinking${detail}...`;
  if (s.total) {
    const tp = [`${s.total} tool${s.total === 1 ? '' : 's'}`];
    if (s.ok) tp.push(`${s.ok} passed`);
    if (s.err) tp.push(`${s.err} failed`);
    b.toolSummary.textContent = tp.join(' · ') + '  (click to expand)';
  }
}

function applyStreamEvent(turn, ev) {
  if (!turn) return;
  if (ev.type === 'reasoning') {
    // Only split into a NEW message bubble if the previous bubble already delivered a visible message!
    if (turn.activeBubble && turn.activeBubble.hasVisibleMsg) {
      updateBubbleSummary(turn.activeBubble, true);
      turn.activeBubble.reasonBox.open = false;
      turn.activeBubble = null;
      turn.justSawTools = false;
    }
    const b = ensureBubble(turn);
    if (b.thoughtsCount === 0 || turn.justSawTools) {
      b.thoughtsCount += 1;
      turn.justSawTools = false;
      if (b.thoughtsCount > 1) {
        const sep = document.createElement('div');
        sep.style.cssText = 'border-top:1px solid #2d2547;margin:8px 0 6px;opacity:.6;font-size:11px;font-style:normal;color:#94a3b8;';
        sep.textContent = `— Thought #${b.thoughtsCount} —`;
        b.reasonBody.appendChild(sep);
      }
      const span = document.createElement('span');
      b.reasonBody.appendChild(span);
      b.curReasonSpan = span;
      // Keep DOM lightweight on mega runs (>40 thoughts) by pruning oldest span text
      while (b.reasonBody.childNodes.length > 80) b.reasonBody.removeChild(b.reasonBody.firstChild);
    }
    const pinReason = isNearBottom(b.reasonBody, 45);
    b.reasonBox.style.display = 'block';
    b.totalReasonChars += (ev.text || '').length;
    if (!b.curReasonSpan) {
      b.curReasonSpan = document.createElement('span');
      b.reasonBody.appendChild(b.curReasonSpan);
    }
    b.curReasonSpan.append(ev.text);
    updateBubbleSummary(b, false);
    if (pinReason) b.reasonBody.scrollTop = b.reasonBody.scrollHeight;
  } else if (ev.type === 'token') {
    const b = ensureBubble(turn);
    if (b.reasonBox.style.display === 'block' && b.reasonBox.open) {
      updateBubbleSummary(b, true);
      b.reasonBox.open = false;
    }
    b.hasVisibleMsg = true;
    b.bodyEl.append(ev.text);
  } else if (ev.type === 'tool') {
    if (turn.activeBubble && turn.activeBubble.hasVisibleMsg) {
      updateBubbleSummary(turn.activeBubble, true);
      turn.activeBubble.reasonBox.open = false;
      turn.activeBubble = null;
    }
    const b = ensureBubble(turn);
    turn.justSawTools = true;
    b.toolDrawer.style.display = 'block';
    b.toolState.total += 1;
    const row = document.createElement('div');
    row.className = 'tool-row run';
    const stEl = document.createElement('span');
    stEl.className = 'st';
    stEl.textContent = '▸';
    const nameEl = document.createElement('b');
    nameEl.textContent = ev.name || '';
    row.appendChild(stEl);
    row.appendChild(document.createTextNode(' '));
    row.appendChild(nameEl);
    if (ev.brief) row.appendChild(document.createTextNode(' ' + ev.brief));
    b.toolList.appendChild(row);
    if (isNearBottom(b.toolList, 45)) b.toolList.scrollTop = b.toolList.scrollHeight;
    b.toolState.lastRow = row;
    updateBubbleSummary(b, false);
  } else if (ev.type === 'tool_result') {
    const b = turn.activeBubble;
    if (b) {
      const ok = !!ev.ok;
      if (ok) b.toolState.ok += 1; else b.toolState.err += 1;
      if (b.toolState.lastRow) {
        b.toolState.lastRow.className = 'tool-row ' + (ok ? 'ok' : 'err');
        const span = b.toolState.lastRow.querySelector('.st');
        if (span) span.textContent = ok ? 'OK' : 'ERR';
        if (ev.meta) b.toolState.lastRow.appendChild(document.createTextNode(`  (${ev.meta})`));
      }
      updateBubbleSummary(b, false);
    }
  } else if (ev.type === 'usage') {
    const cb = document.getElementById('ctxBadge');
    if (cb) {
      const pt = ev.prompt_tokens || 0;
      const cl = ev.context_length || 131072;
      const pct = Math.round((100 * pt) / Math.max(1, cl));
      const kv = (pt > 0 && ev.cached_tokens > 0) ? ` · ${Math.round(100 * ev.cached_tokens / pt)}% KV` : '';
      cb.textContent = `CTX: ${(pt/1000).toFixed(1)}k/${Math.round(cl/1000)}k (${pct}%)${kv} · iter ${ev.iteration}`;
      cb.className = 'badge ' + (pct >= 75 ? 'off' : 'ok');
    }
  } else if (ev.type === 'done') {
    const b = ensureBubble(turn);
    if (b.reasonBox.style.display === 'block') {
      updateBubbleSummary(b, true);
      b.reasonBox.open = false;
    }
    if (!b.bodyEl.textContent && ev.final_response) b.bodyEl.textContent = ev.final_response;
    const kv = (ev.prompt_tokens && ev.cached_tokens) ? ` · ${Math.round(100*ev.cached_tokens/ev.prompt_tokens)}% KV` : '';
    b.metaEl.textContent = `${ev.elapsed_s}s · ${ev.api_calls} calls · ${ev.prompt_tokens} tok${kv}`;
    if (ev.session_save_error) b.metaEl.textContent += ' · Session save failed — ' + ev.session_save_error;
  } else if (ev.type === 'error') {
    const b = ensureBubble(turn);
    updateBubbleSummary(b, true);
    b.reasonBox.open = false;
    b.bodyEl.textContent += `\nError: ${ev.message}`;
  }
  smartScrollChat();
}

// Subscribe to live broadcast bus so externally-driven benchmark runs also stream LIVE in this browser tab!
let activeExternalTurn = null;
const clientId = Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2,'0')).join('');
function connectLiveBus() {
  const es = new EventSource('/api/events?client_id=' + clientId);
  es.onmessage = (e) => {
    try {
      const ev = JSON.parse(e.data);
      if (ev.type === 'turn_start') {
        appendMsg('user', ev.message || '[External task]');
        activeExternalTurn = createTurnSession();
        document.getElementById('stopBtn').style.display = 'inline-block';
      } else {
        if (!activeExternalTurn) {
          activeExternalTurn = createTurnSession();
          document.getElementById('stopBtn').style.display = 'inline-block';
        }
        applyStreamEvent(activeExternalTurn, ev);
        if (ev.type === 'done' || ev.type === 'error') {
          activeExternalTurn = null;
          document.getElementById('stopBtn').style.display = 'none';
          refreshStatus();
        }
      }
    } catch (_) {}
  };
  es.onerror = () => { es.close(); setTimeout(connectLiveBus, 2000); };
}
connectLiveBus();

async function send() {
  if (busy) return;
  const inp = document.getElementById('inp');
  const msg = inp.value.trim();
  if (!msg && !pendingImages.length) return;
  busy = true; document.getElementById('sendBtn').disabled = true; document.getElementById('stopBtn').style.display = 'inline-block';
  const imgs = pendingImages.slice();
  pendingImages = []; renderThumbs(); inp.value = '';
  appendMsg('user', msg || '[Image attached]', imgs);
  const turn = createTurnSession();

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ message: msg || 'Inspect this image.', images: imgs, sharpen: document.getElementById('sharpenChk').checked, client_id: clientId })
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop();
      for (const chunk of parts) {
        if (!chunk.startsWith('data: ')) continue;
        const ev = JSON.parse(chunk.slice(6));
        applyStreamEvent(turn, ev);
      }
    }
    refreshStatus();
  } finally {
    busy = false; document.getElementById('sendBtn').disabled = false; document.getElementById('stopBtn').style.display = 'none';
  }
}

async function setThinkingEffort(effort) {
  await fetch('/api/thinking?effort=' + encodeURIComponent(effort || 'auto'), { method: 'POST' });
}

async function cancelTurn() {
  await fetch('/api/cancel', { method: 'POST' });
}
async function initProjectMd() {
  const r = await (await fetch('/api/init', { method: 'POST' })).json();
  appendMsg('assistant', r.path ? `Project context (${r.created ? 'created' : 'loaded'}): ${r.path}` : 'Could not create DARKWING.md here.');
  refreshStatus();
}
async function toggleWebFetch(on) {
  await fetch('/api/web-fetch?enabled=' + (on ? 'true' : 'false'), { method: 'POST' });
}

async function loadSelectedEngine() {
  const sel = document.getElementById('engineSelect');
  const key = sel && sel.value ? sel.value : '';
  if (!key) return;
  const label = (sel.options[sel.selectedIndex] && sel.options[sel.selectedIndex].dataset.label) || key;
  const b = document.getElementById('qwenBadge');
  b.textContent = `${label}: loading...`;
  b.className = 'badge';
  try {
    const r = await fetch('/api/engines/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ engine: key }),
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({ detail: r.statusText }));
      appendMsg('assistant', `[${label} load failed] ${err.detail || r.statusText}`);
    }
  } catch (e) {
    appendMsg('assistant', `[${label} load error] ${e}`);
  }
  refreshStatus();
}
async function unloadLocalEngines() {
  const b = document.getElementById('qwenBadge');
  b.textContent = 'Model: stopping...';
  b.className = 'badge';
  try {
    await fetch('/api/engines/unload', { method: 'POST' });
  } catch (e) {
    appendMsg('assistant', `[Unload error] ${e}`);
  }
  refreshStatus();
}
async function undoTurn() {
  const resp = await fetch('/api/undo', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({turns:1}) });
  const r = await resp.json();
  const errs = r.errors || [];
  const conflicts = r.conflicts || [];
  const prefix = r.success ? 'Undo' : (r.partial ? 'Undo (partial)' : 'Undo blocked');
  const detail = errs.length ? `\n${errs.join('\n')}` : '';
  appendMsg('assistant', `${prefix}: reverted ${r.turns_reverted} turn(s), restored=${(r.restored_files || []).length}, removed=${(r.removed_files || []).length}, conflicts=${conflicts.length}${detail}`);
}
async function compressCtx() {
  const r = await (await fetch('/api/compress', { method:'POST' })).json();
  appendMsg('assistant', `Compaction: ${JSON.stringify(r)}`);
}
async function distillSkill() {
  const bot = appendMsg('assistant', 'Distilling compact SQLite MMU trace into a reusable SKILL.md...');
  const r = await (await fetch('/api/distill-skill', { method:'POST' })).json();
  if (r.ok) {
    bot.bodyEl.textContent = `Distilled skill \`${r.name}\` (${r.elapsed_s}s, digest=${r.digest_chars} chars)\nSaved to: ${r.path}\n\n${r.content}`;
  } else {
    bot.bodyEl.textContent = `Distill Skill failed: ${r.error || JSON.stringify(r)}`;
  }
}
async function verifyLast() {
  const bot = appendMsg('assistant', 'Running fresh-context verifier against real diff & evidence...');
  const r = await (await fetch('/api/verify', { method:'POST' })).json();
  bot.bodyEl.textContent = `[${r.verdict}] (${r.elapsed_s || 0}s | rubric=${r.rubric_source || 'none'})\n\n${r.report || ''}`;
}
async function newSession() {
  setMenu(false);
  await fetch('/api/new', { method:'POST' });
  document.getElementById('chat').innerHTML = '';
  refreshStatus();
}
async function resumeSession(sid) {
  setMenu(false);
  try {
    const resp = await fetch('/api/resume', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({session_id:sid}) });
    const r = await resp.json();
    if (!resp.ok || r.error) {
      appendMsg('assistant', `Resume failed: ${r.detail || r.error || ('HTTP ' + resp.status)}`);
      return;
    }
    document.getElementById('chat').innerHTML = '';
    for (const m of (r.messages || [])) {
      if (m.role === 'user' || m.role === 'assistant') {
        const t = typeof m.content === 'string' ? m.content : (m.content || []).map(x => x.text || '[image]').join(' ');
        if (t) appendMsg(m.role, t);
      }
    }
    refreshStatus();
  } catch (err) {
    appendMsg('assistant', `Resume failed: ${err && err.message ? err.message : String(err)}`);
  }
}
let checkingStatus = false, pendingStatus = false;
async function refreshStatus() {
  if (document.hidden) return;
  if (checkingStatus) { pendingStatus = true; return; }
  checkingStatus = true;
  try {
    const s = await (await fetch('/api/status')).json();
    document.getElementById('ver').textContent = 'v' + s.version;
    document.getElementById('cwdBadge').textContent = s.cwd;
    const qb = document.getElementById('qwenBadge');
    const engines = Array.isArray(s.engines) ? s.engines : [];
    const activeEng = engines.find(e => e.state === 'ready') || engines.find(e => e.state === 'loading');
    const ctxK = Math.round((s.context_length || 65536) / 1024);
    if (activeEng) {
      if (activeEng.state === 'ready') {
        qb.textContent = `${activeEng.short}: ready (${ctxK}k)`;
        qb.className = 'badge ok';
      } else {
        qb.textContent = `${activeEng.short}: loading...`;
        qb.className = 'badge';
      }
    } else if (s.model) {
      const pfx = s.profile ? `${s.profile} · ` : (s.provider ? `${s.provider}: ` : '');
      qb.textContent = `${pfx}${s.model} (${ctxK}k)`;
      qb.className = 'badge ok';
    } else {
      qb.textContent = 'Model: offline';
      qb.className = 'badge off';
    }
    const meb = document.getElementById('managedEngineBtns');
    const sel = document.getElementById('engineSelect');
    const unloadBtn = document.getElementById('engineUnloadBtn');
    if (meb && sel) {
      if (engines.length > 0) {
        const prevVal = sel.value;
        sel.innerHTML = '';
        for (const eng of engines) {
          const opt = document.createElement('option');
          opt.value = eng.key;
          opt.dataset.label = eng.label;
          const dot = eng.state === 'ready' ? '● ' : (eng.state === 'loading' ? '◐ ' : '○ ');
          opt.textContent = `${dot}${eng.label} (${Math.round((eng.context_length || 32768) / 1024)}k)`;
          sel.appendChild(opt);
        }
        if (prevVal && engines.some(e => e.key === prevVal)) sel.value = prevVal;
        else if (activeEng) sel.value = activeEng.key;
        meb.style.display = 'flex';
        if (unloadBtn) unloadBtn.style.display = activeEng ? 'inline-block' : 'none';
      } else {
        meb.style.display = 'none';
      }
    }
    const gb = document.getElementById('gpuBadge');
    if (s.gpu && s.gpu.total_mib) gb.textContent = `VRAM: ${s.gpu.used_mib}/${s.gpu.total_mib} MiB (${s.gpu.temp_c}°C)`;
    const mb = document.getElementById('mdBadge');
    mb.textContent = s.project_md ? `DARKWING.md: active` : `DARKWING.md: none`;
    mb.className = 'badge ' + (s.project_md ? 'ok' : '');
    if (typeof s.web_fetch === 'boolean') document.getElementById('webFetchChk').checked = s.web_fetch;
    const tSel = document.getElementById('thinkingSelect');
    if (tSel && typeof s.thinking_effort === 'string') tSel.value = s.thinking_effort;
    const sl = document.getElementById('sessions');
    sl.innerHTML = '';
    for (const row of (s.sessions || [])) {
      const d = document.createElement('div'); d.className = 'sess';
      d.textContent = row.title || row.session_id;
      d.onclick = () => resumeSession(row.session_id);
      sl.appendChild(d);
    }
  } catch (e) {
  } finally {
    checkingStatus = false;
    if (pendingStatus) { pendingStatus = false; refreshStatus(); }
  }
}
let providerCatalog = [];
let providerAuth = {};
async function openProviderModal() {
  document.getElementById('providerModal').classList.add('open');
  await loadProvidersData();
}
function closeProviderModal() {
  document.getElementById('providerModal').classList.remove('open');
}
function switchProviderTab(tab) {
  ['profiles','local','connect'].forEach(t => {
    document.getElementById('pane' + t[0].toUpperCase() + t.slice(1)).style.display = (t === tab) ? 'flex' : 'none';
    document.getElementById('tab' + t[0].toUpperCase() + t.slice(1)).classList.toggle('active', t === tab);
  });
  if (tab === 'local') scanLocalServers();
}
async function loadProvidersData() {
  const data = await (await fetch('/api/providers')).json();
  providerCatalog = data.providers || [];
  providerAuth = data.cloud_auth || {};
  const pane = document.getElementById('paneProfiles');
  pane.textContent = '';
  const profs = data.profiles || [];
  if (!profs.length) {
    const empty = document.createElement('div');
    empty.className = 'meta';
    empty.textContent = 'No saved profiles yet. Scan local servers or connect Claude / GPT / OpenRouter / Ollama.';
    pane.appendChild(empty);
  } else {
    for (const p of profs) {
      const row = document.createElement('div'); row.className = 'card-item';
      const info = document.createElement('div');
      const title = document.createElement('div');
      title.style.fontWeight = '600';
      title.textContent = (p.name === data.active_profile ? 'Active / ' : '') + p.name + ' — ' + p.provider + ':' + p.model;
      const sub = document.createElement('div'); sub.className = 'meta'; sub.style.margin = '2px 0 0 0';
      sub.textContent = `${p.base_url} · ${Math.round((p.context_length||0)/1024)}k ctx`;
      info.appendChild(title); info.appendChild(sub);
      const btns = document.createElement('div'); btns.style.display = 'flex'; btns.style.gap = '6px';
      const useBtn = document.createElement('button'); useBtn.className = 'primary'; useBtn.textContent = 'Use';
      useBtn.onclick = async () => { await fetch('/api/profiles/' + encodeURIComponent(p.name) + '/activate', {method:'POST'}); closeProviderModal(); refreshStatus(); };
      const delBtn = document.createElement('button'); delBtn.className = 'danger'; delBtn.textContent = 'Delete';
      delBtn.onclick = async () => { await fetch('/api/profiles/' + encodeURIComponent(p.name), {method:'DELETE'}); loadProvidersData(); };
      btns.appendChild(useBtn); btns.appendChild(delBtn);
      row.appendChild(info); row.appendChild(btns);
      pane.appendChild(row);
    }
  }
  const sel = document.getElementById('provSelect');
  sel.textContent = '';
  for (const spec of providerCatalog) {
    const opt = document.createElement('option');
    opt.value = spec.id;
    const auth = providerAuth[spec.id];
    opt.textContent = spec.label + (auth && auth.configured ? ' [key ready]' : '');
    sel.appendChild(opt);
  }
  onProviderChange();
}
function onProviderChange() {
  const pid = document.getElementById('provSelect').value;
  const spec = providerCatalog.find(x => x.id === pid);
  if (!spec) return;
  document.getElementById('provUrlInp').value = spec.default_base_url || '';
  document.getElementById('provCtxInp').value = spec.default_context_length || 131072;
  const dl = document.getElementById('provModelList');
  dl.textContent = '';
  for (const m of (spec.suggested_models || [])) {
    const o = document.createElement('option'); o.value = m; dl.appendChild(o);
  }
  if (spec.suggested_models && spec.suggested_models.length) {
    document.getElementById('provModelInp').value = spec.suggested_models[0];
    document.getElementById('profNameInp').value = `${spec.id}-${spec.suggested_models[0].split('/').pop()}`;
  }
  const auth = providerAuth[spec.id];
  const authNote = auth
    ? (auth.configured
        ? ` Ready (${auth.source}).`
        : (spec.kind === 'subscription' ? ` Status: ${auth.source}.` : ` Needs ${(auth.env_vars||[]).join(' or ')} or API key below.`))
    : '';
  document.getElementById('provNote').textContent = (spec.note || '') + authNote;
}
async function scanLocalServers() {
  const list = document.getElementById('localList');
  list.textContent = 'Scanning...';
  const r = await (await fetch('/api/discover')).json();
  list.textContent = '';
  const items = r.models || [];
  if (!items.length) {
    const d = document.createElement('div'); d.className = 'meta';
    d.textContent = 'No running local servers found. Start Ollama, LM Studio, llama-server, Strata, or vLLM and click Scan again.';
    list.appendChild(d);
    return;
  }
  for (const m of items) {
    const row = document.createElement('div'); row.className = 'card-item';
    const info = document.createElement('div');
    const t = document.createElement('div'); t.style.fontWeight = '600';
    t.textContent = `${m.provider_label}: ${m.model}`;
    const s = document.createElement('div'); s.className = 'meta'; s.style.margin = '2px 0 0 0';
    s.textContent = `${m.base_url} · ${Math.round((m.context_length||0)/1024)}k ctx · ${m.loaded ? 'LOADED' : 'installed'}`;
    info.appendChild(t); info.appendChild(s);
    const btn = document.createElement('button'); btn.className = 'primary'; btn.textContent = 'Use & Save';
    btn.onclick = async () => {
      const pname = `${m.provider}-${m.model.split('/').pop().split(':')[0]}`.toLowerCase().replace(/[^a-z0-9._-]+/g,'-');
      await fetch('/api/profiles', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({ name:pname, provider:m.provider, model:m.model, base_url:m.base_url, context_length:m.context_length, max_output_tokens:m.max_output_tokens, supports_vision:m.supports_vision, activate:true })
      });
      closeProviderModal(); refreshStatus();
    };
    row.appendChild(info); row.appendChild(btn);
    list.appendChild(row);
  }
}
async function testProviderForm() {
  const msg = document.getElementById('provFormMsg');
  msg.textContent = 'Testing...';
  const r = await (await fetch('/api/providers/test', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({
      provider: document.getElementById('provSelect').value,
      base_url: document.getElementById('provUrlInp').value,
      api_key: document.getElementById('provKeyInp').value,
      model: document.getElementById('provModelInp').value,
    })
  })).json();
  if (r.ok && Array.isArray(r.models) && r.models.length) {
    const dl = document.getElementById('provModelList');
    dl.textContent = '';
    for (const m of r.models) { const o = document.createElement('option'); o.value = m; dl.appendChild(o); }
    const cur = document.getElementById('provModelInp').value;
    if (!cur || !r.models.includes(cur)) {
      document.getElementById('provModelInp').value = r.models[0];
      const pid = document.getElementById('provSelect').value;
      document.getElementById('profNameInp').value = `${pid}-${r.models[0].split('/').pop()}`;
    }
  }
  msg.textContent = r.ok ? `OK (${r.elapsed_ms} ms, ${(r.models||[]).length} models)` : `Error: ${r.error}`;
}
async function saveProviderForm() {
  const msg = document.getElementById('provFormMsg');
  const r = await fetch('/api/profiles', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({
      name: document.getElementById('profNameInp').value || document.getElementById('provSelect').value,
      provider: document.getElementById('provSelect').value,
      model: document.getElementById('provModelInp').value,
      base_url: document.getElementById('provUrlInp').value,
      api_key: document.getElementById('provKeyInp').value,
      context_length: parseInt(document.getElementById('provCtxInp').value || '131072', 10),
      activate: true,
    })
  });
  if (!r.ok) { const e = await r.json().catch(()=>({detail:r.statusText})); msg.textContent = e.detail || 'Save failed'; return; }
  document.getElementById('provKeyInp').value = '';
  closeProviderModal(); refreshStatus();
}
refreshStatus();
document.addEventListener('visibilitychange', refreshStatus);
setInterval(refreshStatus, 8000);
</script>
</body>
</html>
"""


def create_app(
    *,
    cwd: Optional[str] = None,
    home: Optional[Path] = None,
    qwen4: Optional[Qwen4Control] = None,
    qwen: Optional[QwenControl] = None,
    strata: Optional[StrataControl] = None,
    agent: Optional[DarkwingAgent] = None,
) -> FastAPI:
    work_cwd = str(Path(cwd or os.getcwd()).resolve())
    dw_home = Path(home) if home is not None else get_darkwing_home()
    hub = LocalEngineHub(qwen4=qwen4, qwen=qwen, strata=strata)
    cfg = load_config(dw_home)
    owned_agent = agent is None
    dw_agent = agent or DarkwingAgent(config=cfg, home=dw_home, cwd=work_cwd, auto_init_project_md=True)
    run_lock = threading.Lock()
    sub_lock = threading.Lock()
    subscribers: dict[_EventStream, Optional[UUID]] = {}

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if owned_agent:
                dw_agent.close()

    app = FastAPI(title="Darkwing Local Web UI", version=__version__, lifespan=_lifespan)
    app.state.agent = dw_agent

    @contextmanager
    def _exclusive_state_mutation() -> Iterator[None]:
        if not run_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Agent is currently running; wait or cancel first.")
        try:
            yield
        finally:
            run_lock.release()

    def _broadcast(ev: dict[str, Any], origin: Optional[UUID]) -> None:
        with sub_lock:
            for sq, client_id in list(subscribers.items()):
                if origin is not None and client_id == origin:
                    continue  # This tab already receives every event on its POST response.
                try:
                    sq.put(ev)
                except Exception:
                    pass

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _INDEX_HTML

    @app.get("/api/events")
    def api_events(client_id: Optional[UUID] = None) -> StreamingResponse:
        sq = _EventStream(peer=True)
        with sub_lock:
            subscribers[sq] = client_id

        async def _gen():
            try:
                async for frame in sq.frames():
                    yield frame
            finally:
                with sub_lock:
                    subscribers.pop(sq, None)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        sessions = dw_agent.session_store.list_sessions(15) if dw_agent.session_store else []
        sts, ports = hub.status_snapshot()
        seppia_status = sts["seppia"]
        glimmer_status = sts["glimmer"]
        q4_status = sts["qwen4"]
        q35_status = sts["qwen35"]
        q_status = sts["qwen"]
        s_status = sts["strata"]
        if all(st.get("state") == "off" for st in sts.values()):
            from darkwing.runtime.llamacpp_guard import is_loopback_listening, parse_loopback_base
            endpoint = parse_loopback_base(dw_agent.settings.base_url)
            if (endpoint and (ports is None or endpoint[1] in ports)
                    and is_loopback_listening(dw_agent.settings.base_url)):
                q_status = {"state": "ready", "owned": False}
        from darkwing.runtime.local_qwen import has_managed_local_engines

        engine_catalog = hub.catalog(sts)
        managed_avail = bool(engine_catalog) or has_managed_local_engines(sts)
        return {
            "version": __version__,
            "cwd": dw_agent.cwd,
            "model": dw_agent.settings.model,
            "provider": dw_agent.settings.provider,
            "protocol": dw_agent.settings.protocol,
            "profile": dw_agent.settings.profile,
            "base_url": dw_agent.settings.base_url,
            "context_length": int(dw_agent.settings.context_length or 65536),
            "session_id": dw_agent.settings.session_id,
            "project_md": str(dw_agent.project_context.path) if dw_agent.project_context.path else None,
            "web_fetch": env_flag("DARKWING_WEB_FETCH", default=False),
            "enable_thinking": bool(dw_agent.settings.enable_thinking),
            "thinking_effort": dw_agent.settings.thinking_effort,
            "managed_engines_available": managed_avail,
            "engines": engine_catalog,
            "seppia": seppia_status,
            "glimmer": glimmer_status,
            "qwen4": q4_status,
            "qwen35": q35_status,
            "qwen": q_status,
            "strata": s_status,
            "gpu": _query_gpu_vram(),
            "sessions": sessions,
        }

    @app.get("/api/providers")
    def api_providers() -> dict[str, Any]:
        profs = list_profiles(home=dw_home)
        return {
            "providers": [p.to_public_dict() for p in list_providers()],
            "cloud_auth": detected_provider_auth(home=dw_home),
            "active_profile": get_active_profile_name(home=dw_home),
            "profiles": [
                {"name": name, **prof.to_config_dict()}
                for name, prof in profs.items()
            ],
            "current": {
                "provider": dw_agent.settings.provider,
                "protocol": dw_agent.settings.protocol,
                "profile": dw_agent.settings.profile,
                "model": dw_agent.settings.model,
                "base_url": dw_agent.settings.base_url,
                "context_length": int(dw_agent.settings.context_length or 131072),
            },
        }

    @app.get("/api/discover")
    def api_discover(include_gguf: bool = False) -> dict[str, Any]:
        models = [m.to_dict() for m in discover_local_servers(timeout=0.6)]
        ggufs = [m.to_dict() for m in discover_local_ggufs()] if include_gguf else []
        return {"models": models, "ggufs": ggufs}

    @app.post("/api/providers/test")
    def api_providers_test(req: ProviderTestRequest) -> dict[str, Any]:
        return test_provider_connection(
            provider=req.provider,
            base_url=req.base_url,
            api_key=req.api_key,
            api_key_env=req.api_key_env,
            model=req.model,
            home=dw_home,
        )

    @app.post("/api/profiles")
    def api_profiles_save(req: ProfileSaveRequest) -> dict[str, Any]:
        if not req.model.strip():
            raise HTTPException(status_code=400, detail="Model ID is required")
        spec = get_provider_spec(req.provider, base_url=req.base_url, model=req.model)
        try:
            pname = normalize_profile_name(req.name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if req.api_key.strip():
            save_credential(f"profile:{pname}", req.api_key.strip(), home=dw_home)
        prof = ModelProfile(
            name=pname,
            provider=spec.id,
            protocol=(req.protocol or spec.protocol or "openai").strip().lower(),
            model=req.model.strip(),
            base_url=(req.base_url or spec.default_base_url).strip().rstrip("/"),
            api_key_env=req.api_key_env.strip() or (spec.env_vars[0] if spec.env_vars else ""),
            context_length=int(req.context_length or spec.default_context_length),
            max_output_tokens=int(req.max_output_tokens or spec.default_max_output_tokens),
            supports_vision=spec.supports_vision if req.supports_vision is None else bool(req.supports_vision),
            thinking_effort=req.thinking_effort or "auto",
            notes=req.notes.strip(),
        )
        saved_prof = save_profile(prof, set_active=req.activate, home=dw_home)
        switched = None
        if req.activate:
            with _exclusive_state_mutation():
                mb = saved_prof.to_model_block(home=dw_home)
                switched = dw_agent.switch_backend(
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
        return {"ok": True, "profile": {"name": saved_prof.name, **saved_prof.to_config_dict()}, "switched": switched}

    @app.post("/api/profiles/{name}/activate")
    def api_profiles_activate(name: str) -> dict[str, Any]:
        with _exclusive_state_mutation():
            try:
                prof = set_active_profile(name, home=dw_home)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            mb = prof.to_model_block(home=dw_home)
            switched = dw_agent.switch_backend(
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
            return {"ok": True, "profile": prof.name, "switched": switched}

    @app.delete("/api/profiles/{name}")
    def api_profiles_delete(name: str) -> dict[str, Any]:
        deleted = delete_profile(name, home=dw_home)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Profile not found: {name}")
        return {"ok": True, "deleted": name}

    @app.post("/api/thinking")
    def api_thinking(enabled: bool = True, effort: Optional[str] = None) -> dict[str, Any]:
        if effort is not None:
            norm = normalize_thinking_effort(effort)
            dw_agent.settings.thinking_effort = norm
            dw_agent.settings.enable_thinking = norm in ("low", "high", "xhigh")
        else:
            dw_agent.settings.enable_thinking = bool(enabled)
            dw_agent.settings.thinking_effort = "high" if enabled else "auto"
        return {
            "enable_thinking": dw_agent.settings.enable_thinking,
            "thinking_effort": dw_agent.settings.thinking_effort,
        }

    def _load_engine(key: str) -> dict[str, Any]:
        try:
            return hub.switch_to(key, agent=dw_agent)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/engines/load")
    def api_engines_load(req: EngineLoadRequest) -> dict[str, Any]:
        return _load_engine(req.engine)

    @app.post("/api/engines/unload")
    def api_engines_unload() -> dict[str, Any]:
        return hub.stop_all()

    @app.post("/api/qwen4/load")
    def api_qwen4_load() -> dict[str, Any]:
        return _load_engine("qwen4")

    @app.post("/api/qwen4/unload")
    def api_qwen4_unload() -> dict[str, Any]:
        return hub.qwen4.stop()

    @app.post("/api/qwen/load")
    def api_qwen_load() -> dict[str, Any]:
        return _load_engine("qwen")

    @app.post("/api/strata/load")
    def api_strata_load() -> dict[str, Any]:
        return _load_engine("strata")

    @app.post("/api/strata/unload")
    def api_strata_unload() -> dict[str, Any]:
        return hub.strata.stop()

    @app.post("/api/model/unload")
    def api_model_unload() -> dict[str, Any]:
        return hub.stop_all()

    @app.post("/api/qwen/unload")
    def api_qwen_unload() -> dict[str, Any]:
        hub.seppia.stop()
        hub.glimmer.stop()
        hub.qwen4.stop()
        hub.strata.stop()
        return hub.qwen.stop()

    @app.post("/api/undo")
    def api_undo(req: UndoRequest) -> dict[str, Any]:
        with _exclusive_state_mutation():
            return dw_agent.undo_mgr.undo_turns(req.turns)

    @app.post("/api/compress")
    def api_compress() -> dict[str, Any]:
        with _exclusive_state_mutation():
            return dw_agent.compress_now()

    @app.post("/api/distill-skill")
    def api_distill_skill(save: bool = True) -> dict[str, Any]:
        with run_lock:
            return dw_agent.distill_skill(save=save)

    @app.post("/api/verify")
    def api_verify() -> dict[str, Any]:
        with run_lock:
            return dw_agent.verify_last_turn()

    @app.post("/api/cancel")
    def api_cancel() -> dict[str, Any]:
        dw_agent.cancel()
        return {"cancelled": True}

    @app.post("/api/init")
    def api_init(force: bool = False) -> dict[str, Any]:
        pc = dw_agent.init_project_md(force=force)
        return {"path": str(pc.path) if pc.path else None, "created": pc.created, "source": pc.source}

    @app.post("/api/web-fetch")
    def api_web_fetch(enabled: bool = False) -> dict[str, Any]:
        os.environ["DARKWING_WEB_FETCH"] = "1" if enabled else "0"
        return {"web_fetch": enabled}

    @app.post("/api/new")
    def api_new() -> dict[str, Any]:
        dw_agent.reset_conversation()
        return {"session_id": dw_agent.settings.session_id}

    @app.post("/api/resume")
    def api_resume(req: ResumeRequest) -> dict[str, Any]:
        with _exclusive_state_mutation():
            ok = dw_agent.load_session(req.session_id)
            if not ok:
                raise HTTPException(status_code=404, detail=f"Session not found: {req.session_id}")
            return {"session_id": req.session_id, "messages": dw_agent.messages}

    @app.post("/api/chat")
    def api_chat(req: ChatRequest) -> StreamingResponse:
        img_paths = _save_data_url_images(req.images, dw_home)
        raw_msg = req.message.strip()
        if raw_msg.lower().startswith("/learn"):
            from darkwing.tools.skill_tool import build_learn_prompt
            prompt = build_learn_prompt(raw_msg[6:].strip())
        else:
            prompt = sharpen_prompt(req.message, cwd=dw_agent.cwd, force=False) if req.sharpen else req.message
        ev_q = _EventStream()
        turn_id = f"t_{datetime.now().strftime('%H%M%S_%f')}"
        start_session_id = dw_agent.settings.session_id

        def _emit(ev: dict[str, Any]) -> None:
            payload = {"turn_id": turn_id, "session_id": start_session_id, **ev}
            ev_q.put(payload)
            _broadcast(payload, req.client_id)

        def _worker() -> None:
            with run_lock:
                prev_tok = dw_agent.on_token
                prev_reason = dw_agent.on_reasoning
                prev_tool = dw_agent.on_tool_call
                prev_res = dw_agent.on_tool_result
                prev_usage = dw_agent.on_usage
                _broadcast({"turn_id": turn_id, "type": "turn_start", "message": prompt}, req.client_id)
                dw_agent.on_token = lambda t: _emit({"type": "token", "text": t})
                dw_agent.on_reasoning = lambda t: _emit({"type": "reasoning", "text": t})
                dw_agent.on_usage = lambda u: _emit({"type": "usage", **u})

                def _tool_cb(name: str, args: dict[str, Any]) -> None:
                    disp_name = name
                    if name == "tool_call":
                        disp_name = str(args.get("name") or "tool_call")
                        inner_args = args.get("arguments")
                        if not isinstance(inner_args, dict):
                            inner_args = {}
                        raw = str(inner_args.get("path") or inner_args.get("command") or inner_args.get("digest") or inner_args.get("query") or "")
                    elif "code" in args:
                        raw = next((ln.strip() for ln in str(args["code"]).splitlines() if ln.strip()), "python")
                    elif name == "fresh_audit":
                        raw = f"strike {args.get('strike', '1/3')} · {args.get('files', '')}"
                    else:
                        raw = str(args.get("path") or args.get("command") or args.get("pattern") or args.get("action") or "")
                    brief = " ".join(raw.replace("\n", " ↵ ").split())[:84]
                    _emit({"type": "tool", "name": disp_name, "brief": brief})

                def _res_cb(name: str, result_str: str) -> None:
                    ok = True
                    meta = ""
                    try:
                        d, _ = json.JSONDecoder().raw_decode(result_str.lstrip())
                        if isinstance(d, dict):
                            if name == "fresh_audit" and "verdict" in d:
                                ok = bool(d.get("passed"))
                                meta = f"{d.get('verdict')} ({d.get('elapsed_s', '')}s)"
                            elif d.get("error") or d.get("blocked") or d.get("cancelled"):
                                ok = False
                                meta = str(d.get("error") or "failed").splitlines()[0][:40]
                            elif "exit_code" in d:
                                rc = d["exit_code"]
                                ok = str(rc) == "0"
                                meta = f"exit={rc}, {d.get('elapsed_s', '')}s"
                            elif d.get("success"):
                                meta = "saved"
                    except Exception:
                        pass
                    _emit({"type": "tool_result", "name": name, "ok": ok, "meta": meta})

                dw_agent.on_tool_call = _tool_cb
                dw_agent.on_tool_result = _res_cb
                try:
                    res = dw_agent.run(prompt, image_paths=img_paths or None)
                    if res.get("error"):
                        _emit({"type": "error", "message": res["error"]})
                    _emit({
                        "type": "done",
                        "final_response": res.get("final_response", ""),
                        "elapsed_s": res.get("elapsed_s", 0),
                        "api_calls": res.get("api_calls", 0),
                        "prompt_tokens": res.get("prompt_tokens", 0),
                        "cached_tokens": res.get("cached_tokens", 0),
                        "session_save_error": res.get("session_save_error") or res.get("session_conflict"),
                    })
                except Exception as exc:
                    _emit({"type": "error", "message": str(exc)})
                finally:
                    dw_agent.on_token = prev_tok
                    dw_agent.on_reasoning = prev_reason
                    dw_agent.on_tool_call = prev_tool
                    dw_agent.on_tool_result = prev_res
                    dw_agent.on_usage = prev_usage
                    ev_q.put(None)

        threading.Thread(target=_worker, daemon=True).start()

        return StreamingResponse(ev_q.frames(), media_type="text/event-stream")

    return app


def run_web_server(
    *,
    cwd: Optional[str] = None,
    port: int = 8765,
    auto_qwen: bool = False,
    engine: Optional[str] = None,
    profile: Optional[str] = None,
) -> None:
    import uvicorn

    qwen4 = Qwen4Control()
    qwen = QwenControl()
    strata = StrataControl()
    hub = LocalEngineHub(qwen4=qwen4, qwen=qwen, strata=strata)

    target = resolve_engine_key(engine) if engine else ("qwen" if auto_qwen else None)
    if engine and target is None:
        raise ValueError(f"Unknown engine: {engine!r} (expected qwen4, qwen, or flash)")

    launch: dict[str, Any] = {}
    started_ctrl = None
    if target is not None:
        launch = hub.switch_to(target)
        started_ctrl = hub.controller(target)
    try:
        app = create_app(cwd=cwd, qwen4=qwen4, qwen=qwen, strata=strata)
        if launch and getattr(app.state, "agent", None) is not None:
            hub.bind_agent(app.state.agent, launch)
        elif profile and getattr(app.state, "agent", None) is not None:
            prof = get_profile(profile)
            if prof is None:
                raise ValueError(f"Saved profile not found: {profile!r}")
            mb = prof.to_model_block()
            app.state.agent.switch_backend(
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
        url = f"http://127.0.0.1:{port}"
        print(f"Darkwing Local Web UI running at {url} (Ctrl+C to stop)")
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    finally:
        if started_ctrl is not None and launch.get("started_by_call"):
            if hasattr(started_ctrl, "stop_if_started"):
                started_ctrl.stop_if_started(launch)
            else:
                started_ctrl.stop()
