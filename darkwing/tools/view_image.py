"""Deferred `view_image` tool for inspecting local images and rendered PDF pages.

Zero mandatory third-party dependencies:
- Reads `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp` natively (uses Pillow to downscale
  oversized images >1600px when installed, otherwise attaches the original file directly).
- Renders `.pdf` pages when PyMuPDF (`pymupdf` / `fitz`) is available, saving a cached PNG
  in Darkwing's scratch dir so `DarkwingAgent` attaches it cleanly through the unified
  multimodal vision pipeline (with automatic HTTP 400 non-vision fallback).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import tempfile
from typing import Any

from darkwing.tools.file_safety import get_read_block_error, resolve_safe_path

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
_MAX_IMAGE_BYTES = 4_000_000
_MAX_DIM = 1600


def _probe_png_size(path: Path) -> tuple[int, int]:
    try:
        with path.open("rb") as fh:
            hdr = fh.read(24)
        if len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", hdr[16:24])
            return int(w), int(h)
    except OSError:
        pass
    return 0, 0


def _out_dir() -> Path:
    d = Path(tempfile.gettempdir()) / "darkwing_view_image"
    d.mkdir(parents=True, exist_ok=True)
    return d


def view_image_tool(
    path: str,
    *,
    cwd: str,
    page: int = 1,
    dpi: int = 150,
) -> str:
    """Inspect a local image or rendered PDF page and return a JSON receipt for multimodal attachment."""
    raw_path = (path or "").strip()
    if not raw_path:
        return json.dumps({"ok": False, "error": "path is required"})
    try:
        resolved = resolve_safe_path(raw_path, cwd)
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)})
    blocked = get_read_block_error(resolved)
    if blocked:
        return json.dumps({"ok": False, "error": blocked})
    if not resolved.is_file():
        return json.dumps({"ok": False, "error": f"File not found: {raw_path}"})

    ext = resolved.suffix.lower()
    safe_page = max(1, int(page or 1))
    safe_dpi = max(72, min(220, int(dpi or 150)))

    if ext == ".pdf":
        try:
            try:
                import pymupdf as fitz  # type: ignore[import-not-found]
            except ImportError:
                import fitz  # type: ignore[import-not-found]
        except ImportError:
            return json.dumps({
                "ok": False,
                "error": "PDF rendering requires PyMuPDF (`pip install pymupdf`). Convert the page to PNG or inspect text via Python.",
            })
        try:
            doc = fitz.open(str(resolved))
            pages = len(doc)
            if pages == 0:
                return json.dumps({"ok": False, "error": "PDF has 0 pages"})
            idx = min(safe_page, pages) - 1
            pix = doc[idx].get_pixmap(dpi=safe_dpi, alpha=False)
            if max(pix.width, pix.height) > _MAX_DIM:
                scale = float(_MAX_DIM) / float(max(pix.width, pix.height))
                pix = doc[idx].get_pixmap(dpi=max(72, int(safe_dpi * scale)), alpha=False)
            raw_bytes = pix.tobytes("png")
            tag = hashlib.sha256(f"{resolved}:{idx}:{safe_dpi}:{resolved.stat().st_mtime_ns}".encode("utf-8")).hexdigest()[:12]
            out_path = _out_dir() / f"{resolved.stem}_{tag}_p{idx + 1}.png"
            out_path.write_bytes(raw_bytes)
            label = f"{raw_path} (page {idx + 1}/{pages}, {pix.width}x{pix.height})"
            return json.dumps({
                "ok": True,
                "path": str(resolved),
                "image_path": str(out_path),
                "label": label,
                "width": pix.width,
                "height": pix.height,
                "page": idx + 1,
                "pages": pages,
                "bytes": len(raw_bytes),
            }, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"PDF render failed: {type(exc).__name__}: {exc}"})

    if ext not in _IMAGE_EXTS:
        return json.dumps({
            "ok": False,
            "error": f"Unsupported format {ext!r}; pass .png, .jpg, .jpeg, .webp, .gif, .bmp, or .pdf",
        })

    size = resolved.stat().st_size
    if size == 0:
        return json.dumps({"ok": False, "error": f"Image file is empty (0 bytes): {raw_path}"})

    image_path = resolved
    w, h = _probe_png_size(resolved) if ext == ".png" else (0, 0)
    try:
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(resolved) as im:
            w, h = im.size
            if max(w, h) > _MAX_DIM or size > 1_200_000:
                copy = im.copy()
                copy.thumbnail((_MAX_DIM, _MAX_DIM))
                w, h = copy.size
                tag = hashlib.sha256(f"{resolved}:{resolved.stat().st_mtime_ns}".encode("utf-8")).hexdigest()[:12]
                out_path = _out_dir() / f"{resolved.stem}_{tag}.jpg"
                copy.convert("RGB").save(out_path, format="JPEG", quality=85)
                image_path = out_path
                size = out_path.stat().st_size
    except Exception:
        pass

    if size > _MAX_IMAGE_BYTES:
        return json.dumps({
            "ok": False,
            "error": f"Image too large ({size:,} bytes > {_MAX_IMAGE_BYTES:,}); resize or install Pillow.",
        })

    dims = f", {w}x{h}" if (w and h) else ""
    result: dict[str, Any] = {
        "ok": True,
        "path": str(resolved),
        "image_path": str(image_path),
        "label": f"{raw_path} ({w}x{h})" if (w and h) else raw_path,
        "width": w,
        "height": h,
        "page": 1,
        "pages": 1,
        "bytes": size,
        "note": f"Attached {raw_path}{dims} ({size:,} bytes) for visual inspection.",
    }
    return json.dumps(result, ensure_ascii=False)
