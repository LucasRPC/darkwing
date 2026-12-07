"""Deferred `view_image` tool for inspecting local images, PDF pages, and videos.

Zero mandatory third-party dependencies:
- When ``supports_vision=True``: attaches `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`
  (downscaled via Pillow if installed) and rendered `.pdf` pages (via PyMuPDF if installed)
  through Darkwing's unified multimodal pipeline.
- When ``supports_vision=False`` (or ``mode`` requests programmatic inspection): activates
  **Code-as-Eyes** deterministic media transduction — never falsely claiming an image was
  attached — returning structured OCR (`tesseract`), 2D grid periodicity + Unicode Braille
  (`⠀`–`⣿`) spatial plates with pixel ROI `crop=[x, y, w, h]`, and video L1 frame-diff
  change-point keyframes (`cv2`/`ffmpeg`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Optional

from darkwing.tools.file_safety import get_read_block_error, resolve_safe_path

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
_VIDEO_EXTS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm"})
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


def _parse_crop(crop: Any) -> Optional[tuple[int, int, int, int]]:
    if crop is None:
        return None
    if isinstance(crop, str):
        parts = [p.strip() for p in crop.replace("x", ",").split(",") if p.strip()]
    elif isinstance(crop, (list, tuple)):
        parts = list(crop)
    else:
        return None
    if len(parts) != 4:
        return None
    try:
        x, y, w, h = (int(float(v)) for v in parts)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return (max(0, x), max(0, y), w, h)


def _run_tesseract_ocr(img_path: Path) -> dict[str, Any]:
    """Run multi-PSM tesseract OCR (plus high-contrast upscaled retry when Pillow is installed)."""
    tess = shutil.which("tesseract")
    if not tess:
        return {"available": False, "text": ""}

    candidates: list[tuple[str, Path]] = [("raw", img_path)]
    try:
        from PIL import Image, ImageOps  # type: ignore[import-not-found]

        with Image.open(img_path) as im:
            gray = ImageOps.grayscale(im)
            gray = ImageOps.autocontrast(gray)
            w, h = gray.size
            if max(w, h) < 1200:
                scale = 2
                gray = gray.resize((w * scale, h * scale))
            # Simple Otsu-like midpoint binary threshold
            hist = gray.histogram()
            total = sum(hist) or 1
            mean_val = sum(i * c for i, c in enumerate(hist)) / total
            bw = gray.point(lambda px: 255 if px >= mean_val else 0, mode="1")
            tag = hashlib.sha256(f"{img_path}:{img_path.stat().st_mtime_ns}:bw".encode("utf-8")).hexdigest()[:10]
            bw_path = _out_dir() / f"{img_path.stem}_{tag}_ocr.png"
            bw.save(bw_path)
            candidates.append(("threshold_2x", bw_path))
    except Exception:
        pass

    best_text = ""
    best_meta: dict[str, Any] = {"available": True, "text": ""}
    for variant, cand_path in candidates:
        for psm in ("6", "11"):
            try:
                proc = subprocess.run(
                    [tess, str(cand_path), "stdout", "--psm", psm],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
            except Exception:
                continue
            if proc.returncode != 0:
                continue
            txt = (proc.stdout or "").strip()
            if len(txt) > len(best_text):
                best_text = txt
                best_meta = {
                    "available": True,
                    "text": txt[:6000],
                    "psm": int(psm),
                    "variant": variant,
                    "chars": len(txt),
                }
    return best_meta


def _detect_grid_period(profile: list[float], min_cells: int = 4, max_cells: int = 16) -> Optional[int]:
    """Detect dominant periodic grid cell count along a 1D gradient projection."""
    n = len(profile)
    if n < 32:
        return None
    mean = sum(profile) / n
    centered = [v - mean for v in profile]
    var = sum(v * v for v in centered)
    if var <= 1e-6:
        return None
    best_cells: Optional[int] = None
    best_score = 0.0
    for cells in range(min_cells, max_cells + 1):
        lag = int(round(n / float(cells)))
        if lag < 4 or lag >= n // 2:
            continue
        cov = sum(centered[i] * centered[i + lag] for i in range(n - lag))
        score = cov / var
        if score > best_score:
            best_score = score
            best_cells = cells
    return best_cells if best_score >= 0.30 else None


def _render_braille_and_stats(
    img_path: Path,
    *,
    cols: int = 56,
    rows: int = 24,
) -> dict[str, Any]:
    """Render a compact Unicode Braille (2x4 subpixel) spatial plate + grid periodicity hints."""
    try:
        from PIL import Image, ImageOps  # type: ignore[import-not-found]
    except ImportError:
        return {"available": False}

    try:
        with Image.open(img_path) as im:
            orig_w, orig_h = im.size
            gray = ImageOps.autocontrast(ImageOps.grayscale(im))
            # Downscale to exact 2*cols x 4*rows subpixels for Unicode Braille (U+2800..U+28FF)
            bw_w = max(8, min(cols * 2, orig_w))
            bw_h = max(8, min(rows * 4, orig_h))
            # Preserve aspect ratio within target grid
            aspect = orig_w / max(1.0, float(orig_h))
            if bw_w / max(1.0, float(bw_h)) > aspect:
                bw_w = max(8, int(round(bw_h * aspect)))
            else:
                bw_h = max(8, int(round(bw_w / max(0.1, aspect))))
            bw_w = max(2, (bw_w // 2) * 2)
            bw_h = max(4, (bw_h // 4) * 4)

            small = gray.resize((bw_w, bw_h))
            px = list(getattr(small, "get_flattened_data", small.getdata)())
            mean_lum = sum(px) / max(1, len(px))
            # Braille dot bit map: (dx, dy) -> bit
            # (0,0)=0x01, (0,1)=0x02, (0,2)=0x04, (1,0)=0x08, (1,1)=0x10, (1,2)=0x20, (0,3)=0x40, (1,3)=0x80
            dot_bits = (
                (0, 0, 0x01), (0, 1, 0x02), (0, 2, 0x04), (0, 3, 0x40),
                (1, 0, 0x08), (1, 1, 0x10), (1, 2, 0x20), (1, 3, 0x80),
            )
            lines: list[str] = []
            for cy in range(0, bw_h, 4):
                row_chars: list[str] = []
                for cx in range(0, bw_w, 2):
                    bits = 0
                    for dx, dy, mask in dot_bits:
                        val = px[(cy + dy) * bw_w + (cx + dx)]
                        if val < mean_lum:
                            bits |= mask
                    row_chars.append(chr(0x2800 + bits))
                lines.append("".join(row_chars))

            # Grid periodicity detection on 128x128 gradient projections
            probe_w, probe_h = min(128, orig_w), min(128, orig_h)
            probe = gray.resize((probe_w, probe_h))
            ppx = list(getattr(probe, "get_flattened_data", probe.getdata)())
            col_grad = [
                sum(abs(ppx[y * probe_w + x] - ppx[y * probe_w + max(0, x - 1)]) for y in range(probe_h))
                for x in range(probe_w)
            ]
            row_grad = [
                sum(abs(ppx[y * probe_w + x] - ppx[max(0, y - 1) * probe_w + x]) for x in range(probe_w))
                for y in range(probe_h)
            ]
            gx = _detect_grid_period(col_grad)
            gy = _detect_grid_period(row_grad)
            out: dict[str, Any] = {
                "available": True,
                "mean_luminance": round(mean_lum, 1),
                "braille_cols": bw_w // 2,
                "braille_rows": bw_h // 4,
                "braille": "\n".join(lines),
            }
            if gx and gy:
                out["detected_grid"] = {"cols": gx, "rows": gy}
            return out
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def _analyze_video_keyframes(
    video_path: Path,
    *,
    max_keyframes: int = 12,
    sample_fps: float = 2.0,
) -> dict[str, Any]:
    """Collapse static video spans into L1 frame-diff transition keyframes + diff bounding boxes."""
    tag = hashlib.sha256(f"{video_path}:{video_path.stat().st_mtime_ns}".encode("utf-8")).hexdigest()[:10]
    kf_dir = _out_dir() / f"vid_{video_path.stem}_{tag}"
    kf_dir.mkdir(parents=True, exist_ok=True)

    # Path 1: OpenCV (fast, exact diff bounding boxes)
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"ok": False, "error": f"Could not open video: {video_path}"}
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        step = max(1, int(round(fps / max(0.25, sample_fps))))

        prev_gray = None
        keyframes: list[dict[str, Any]] = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                t_sec = round(idx / max(1.0, fps), 2)
                if prev_gray is None:
                    out_png = kf_dir / f"kf_{len(keyframes):03d}_t{t_sec:.2f}.png"
                    cv2.imwrite(str(out_png), frame)
                    keyframes.append({"index": 0, "time_s": t_sec, "l1_diff": 0.0, "image_path": str(out_png)})
                    prev_gray = gray
                else:
                    diff = cv2.absdiff(gray, prev_gray)
                    mean_l1 = float(np.mean(diff))
                    if mean_l1 >= 3.5:
                        _, mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
                        ys, xs = np.where(mask > 0)
                        bbox = None
                        if len(xs) > 0 and len(ys) > 0:
                            x0, x1 = int(xs.min()), int(xs.max())
                            y0, y1 = int(ys.min()), int(ys.max())
                            bbox = [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]
                        out_png = kf_dir / f"kf_{len(keyframes):03d}_t{t_sec:.2f}.png"
                        cv2.imwrite(str(out_png), frame)
                        keyframes.append({
                            "index": len(keyframes),
                            "time_s": t_sec,
                            "l1_diff": round(mean_l1, 2),
                            "diff_bbox": bbox,
                            "image_path": str(out_png),
                        })
                        prev_gray = gray
                        if len(keyframes) >= max_keyframes:
                            break
            idx += 1
        cap.release()
        return {
            "ok": True,
            "media_type": "video",
            "path": str(video_path),
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "keyframes": keyframes,
            "note": (
                f"Extracted {len(keyframes)} state-transition keyframe(s) via L1 diff collapse. "
                "Call view_image(path=<keyframe>, crop=[x,y,w,h]) on any diff_bbox to inspect exact changes."
            ),
        }
    except ImportError:
        pass
    except Exception as exc:
        return {"ok": False, "error": f"cv2 video analysis failed: {exc}"}

    # Path 2: ffmpeg scene-change / sampled frames fallback
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {
            "ok": False,
            "error": "Video inspection requires OpenCV (`cv2`) or `ffmpeg` on PATH.",
        }
    pattern = str(kf_dir / "kf_%03d.png")
    try:
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(video_path),
                "-vf", f"select='eq(n,0)+gt(scene,0.08)',fps={sample_fps}",
                "-vsync", "vfr",
                "-frames:v", str(max_keyframes),
                pattern,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except Exception as exc:
        return {"ok": False, "error": f"ffmpeg keyframe extraction failed: {exc}"}

    pngs = sorted(kf_dir.glob("kf_*.png"))
    if not pngs:
        # Retry with uniform 1fps sampling if scene filter emitted nothing
        try:
            subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(video_path),
                    "-vf", "fps=1",
                    "-frames:v", str(max_keyframes),
                    pattern,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            pngs = sorted(kf_dir.glob("kf_*.png"))
        except Exception:
            pass

    keyframes = [{"index": i, "image_path": str(p)} for i, p in enumerate(pngs)]
    return {
        "ok": bool(keyframes),
        "media_type": "video",
        "path": str(video_path),
        "keyframes": keyframes,
        "note": (
            f"Extracted {len(keyframes)} keyframe(s) via ffmpeg into {kf_dir}. "
            "Inspect individual keyframes with view_image(path=..., crop=[x,y,w,h])."
            if keyframes
            else "ffmpeg produced 0 keyframes."
        ),
    }


def view_image_tool(
    path: str,
    *,
    cwd: str,
    page: int = 1,
    dpi: int = 150,
    supports_vision: bool = True,
    crop: Any = None,
    mode: str = "auto",
) -> str:
    """Inspect a local image, rendered PDF page, or video.

    When ``supports_vision=False``, switches automatically to **Code-as-Eyes**
    programmatic inspection (OCR + Unicode Braille spatial plate + grid periodicity
    + video L1 keyframe collapse) instead of claiming an image was attached.
    """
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
    req_mode = (mode or "auto").strip().lower()
    crop_box = _parse_crop(crop)

    if ext in _VIDEO_EXTS or req_mode == "video":
        return json.dumps(_analyze_video_keyframes(resolved), ensure_ascii=False)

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
            pdf_res: dict[str, Any] = {
                "ok": True,
                "path": str(resolved),
                "image_path": str(out_path),
                "label": label,
                "width": pix.width,
                "height": pix.height,
                "page": idx + 1,
                "pages": pages,
                "bytes": len(raw_bytes),
                "vision_attached": bool(supports_vision),
            }
            if not supports_vision:
                pdf_text = doc[idx].get_text("text").strip()
                if pdf_text:
                    pdf_res["extracted_text"] = pdf_text[:6000]
                else:
                    pdf_res["ocr"] = _run_tesseract_ocr(out_path)
                pdf_res["note"] = (
                    "Active model is text-only (vision disabled) — image NOT attached. "
                    "Extracted PDF page text/OCR programmatically above."
                )
            return json.dumps(pdf_res, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"PDF render failed: {type(exc).__name__}: {exc}"})

    if ext not in _IMAGE_EXTS:
        return json.dumps({
            "ok": False,
            "error": (
                f"Unsupported format {ext!r}; pass .png, .jpg, .jpeg, .webp, .gif, .bmp, .pdf, "
                "or video (.mp4, .mkv, .avi, .mov, .webm)."
            ),
        })

    size = resolved.stat().st_size
    if size == 0:
        return json.dumps({"ok": False, "error": f"Image file is empty (0 bytes): {raw_path}"})

    image_path = resolved
    w, h = _probe_png_size(resolved) if ext == ".png" else (0, 0)
    cropped_label = ""
    try:
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(resolved) as im:
            w, h = im.size
            work = im
            if crop_box is not None:
                cx, cy, cw, ch = crop_box
                x0 = min(max(0, cx), max(0, w - 1))
                y0 = min(max(0, cy), max(0, h - 1))
                x1 = min(w, x0 + cw)
                y1 = min(h, y0 + ch)
                if x1 > x0 and y1 > y0:
                    work = im.crop((x0, y0, x1, y1))
                    w, h = work.size
                    tag = hashlib.sha256(
                        f"{resolved}:{x0}:{y0}:{x1}:{y1}:{resolved.stat().st_mtime_ns}".encode("utf-8")
                    ).hexdigest()[:12]
                    out_path = _out_dir() / f"{resolved.stem}_{tag}_crop.png"
                    work.save(out_path, format="PNG")
                    image_path = out_path
                    size = out_path.stat().st_size
                    cropped_label = f" crop=[{x0},{y0},{x1 - x0},{y1 - y0}]"
            if crop_box is None and (max(w, h) > _MAX_DIM or size > 1_200_000):
                copy = work.copy()
                copy.thumbnail((_MAX_DIM, _MAX_DIM))
                w, h = copy.size
                tag = hashlib.sha256(f"{resolved}:{resolved.stat().st_mtime_ns}".encode("utf-8")).hexdigest()[:12]
                out_path = _out_dir() / f"{resolved.stem}_{tag}.jpg"
                copy.convert("RGB").save(out_path, format="JPEG", quality=85)
                image_path = out_path
                size = out_path.stat().st_size
    except Exception:
        pass

    if size > _MAX_IMAGE_BYTES and supports_vision:
        return json.dumps({
            "ok": False,
            "error": f"Image too large ({size:,} bytes > {_MAX_IMAGE_BYTES:,}); resize or install Pillow.",
        })

    dims = f", {w}x{h}" if (w and h) else ""
    result: dict[str, Any] = {
        "ok": True,
        "path": str(resolved),
        "image_path": str(image_path),
        "label": f"{raw_path} ({w}x{h}){cropped_label}" if (w and h) else f"{raw_path}{cropped_label}",
        "width": w,
        "height": h,
        "page": 1,
        "pages": 1,
        "bytes": size,
        "vision_attached": bool(supports_vision),
    }
    if crop_box is not None:
        result["crop"] = list(crop_box)

    if not supports_vision or req_mode in ("ocr", "braille"):
        # Code-as-Eyes deterministic transducer: never claim image was attached to a text-only model!
        if req_mode != "braille":
            ocr_info = _run_tesseract_ocr(image_path)
            if ocr_info.get("available"):
                result["ocr"] = ocr_info
        if req_mode != "ocr":
            spatial = _render_braille_and_stats(image_path)
            if spatial.get("available"):
                result["spatial"] = spatial
        if not supports_vision:
            result["note"] = (
                f"Text-only model (supports_vision=false): raw image NOT attached for {raw_path}{dims}. "
                "Use the programmatic OCR/Braille/grid telemetry above, re-call with `crop=[x,y,w,h]` to zoom "
                "into any region, or inspect exact RGB pixels via Python/PIL."
            )
        else:
            result["note"] = f"Attached {raw_path}{dims} ({size:,} bytes) + programmatic {req_mode} analysis."
    else:
        result["note"] = f"Attached {raw_path}{dims}{cropped_label} ({size:,} bytes) for visual inspection."
    return json.dumps(result, ensure_ascii=False)
