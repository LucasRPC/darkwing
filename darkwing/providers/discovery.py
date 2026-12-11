"""Zero-config local LLM server discovery, GGUF scan, and connection testing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from darkwing.providers.catalog import get_provider_spec
from darkwing.providers.credentials import resolve_api_key


@dataclass(frozen=True)
class DiscoveredModel:
    provider: str
    provider_label: str
    model: str
    base_url: str
    context_length: int
    max_output_tokens: int
    supports_vision: bool
    loaded: bool = True
    source: str = "running"  # "running" | "installed" | "gguf"
    size_gb: float | None = None
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "provider_label": self.provider_label,
            "model": self.model,
            "base_url": self.base_url,
            "context_length": self.context_length,
            "max_output_tokens": self.max_output_tokens,
            "supports_vision": self.supports_vision,
            "loaded": self.loaded,
            "source": self.source,
            "size_gb": self.size_gb,
            "path": self.path,
        }


def _http_get_json(url: str, *, headers: dict[str, str] | None = None, timeout: float = 0.6) -> tuple[int, Any]:
    opener = build_opener(ProxyHandler({}))
    req = Request(url, headers=headers or {}, method="GET")
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            raw = resp.read().decode("utf-8", errors="replace")
            return status, json.loads(raw) if raw.strip() else {}
    except HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        return int(exc.code), {"error": body or str(exc)}
    except (OSError, ValueError, URLError):
        return 0, None


def _http_post_json(url: str, payload: dict[str, Any], *, timeout: float = 0.6) -> tuple[int, Any]:
    opener = build_opener(ProxyHandler({}))
    body = json.dumps(payload).encode("utf-8")
    req = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            raw = resp.read().decode("utf-8", errors="replace")
            return status, json.loads(raw) if raw.strip() else {}
    except (OSError, ValueError, URLError, HTTPError):
        return 0, None


def _extract_props_n_ctx(props: Any) -> int | None:
    if not isinstance(props, dict):
        return None
    for key in ("n_ctx", "context_length"):
        v = props.get(key)
        if isinstance(v, (int, float)) and int(v) > 0:
            return int(v)
    dgs = props.get("default_generation_settings")
    if isinstance(dgs, dict):
        v = dgs.get("n_ctx")
        if isinstance(v, (int, float)) and int(v) > 0:
            return int(v)
    return None


def _probe_ollama(host: str = "127.0.0.1", port: int = 11434, timeout: float = 0.6) -> list[DiscoveredModel]:
    base = f"http://{host}:{port}"
    code, tags = _http_get_json(f"{base}/api/tags", timeout=timeout)
    if code != 200 or not isinstance(tags, dict):
        return []
    models_raw = tags.get("models") or []
    if not isinstance(models_raw, list):
        return []

    ps_code, ps_data = _http_get_json(f"{base}/api/ps", timeout=timeout)
    loaded_names: set[str] = set()
    if ps_code == 200 and isinstance(ps_data, dict):
        for item in ps_data.get("models") or []:
            if isinstance(item, dict) and item.get("name"):
                loaded_names.add(str(item["name"]))

    spec = get_provider_spec("ollama")
    models = []
    for item in models_raw[:40]:
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("model") or "").strip()
            if name:
                models.append((name, item))

    # Fetch independent metadata in bounded batches, preserving server order.
    names = list(dict.fromkeys(name for i, (name, _) in enumerate(models)
                               if i < 6 or name in loaded_names))

    def show_model(name):
        return _http_post_json(f"{base}/api/show", {"name": name}, timeout=min(timeout, 0.5))

    with ThreadPoolExecutor(max_workers=4) as pool:
        details = dict(zip(names, pool.map(show_model, names)))

    out: list[DiscoveredModel] = []
    for name, item in models:
        size_bytes = item.get("size")
        size_gb = round(float(size_bytes) / (1024**3), 2) if isinstance(size_bytes, (int, float)) and size_bytes > 0 else None
        ctx = spec.default_context_length
        vision = any(tok in name.lower() for tok in ("vl", "vision", "llava", "gemma3", "qwen3", "qwen4", "minicpm"))
        if name in details:
            sc, show = details[name]
            if sc == 200 and isinstance(show, dict):
                mi = show.get("model_info") or {}
                if isinstance(mi, dict):
                    for k, v in mi.items():
                        if k.endswith(".context_length") and isinstance(v, (int, float)) and int(v) > 0:
                            ctx = int(v)
                            break
                caps = show.get("capabilities") or []
                if isinstance(caps, list) and caps:
                    vision = "vision" in [str(c).lower() for c in caps]
        out.append(
            DiscoveredModel(
                provider="ollama",
                provider_label=spec.label,
                model=name,
                base_url=f"{base}/v1",
                context_length=ctx,
                max_output_tokens=min(spec.default_max_output_tokens, max(4096, ctx // 4)),
                supports_vision=vision,
                loaded=name in loaded_names,
                source="running" if name in loaded_names else "installed",
                size_gb=size_gb,
            )
        )
    return out


def _probe_lmstudio(host: str = "127.0.0.1", port: int = 1234, timeout: float = 0.6) -> list[DiscoveredModel]:
    base = f"http://{host}:{port}"
    spec = get_provider_spec("lmstudio")
    # Prefer rich /api/v0/models when available
    code, v0 = _http_get_json(f"{base}/api/v0/models", timeout=timeout)
    if code == 200 and isinstance(v0, dict) and isinstance(v0.get("data"), list):
        out: list[DiscoveredModel] = []
        for item in v0["data"][:40]:
            if not isinstance(item, dict):
                continue
            mtype = str(item.get("type") or "").lower()
            if mtype == "embeddings":
                continue
            mid = str(item.get("id") or "").strip()
            if not mid:
                continue
            state = str(item.get("state") or "").lower()
            ctx = int(item.get("loaded_context_length") or item.get("max_context_length") or spec.default_context_length)
            caps = item.get("capabilities") or []
            vision = ("vision" in [str(c).lower() for c in caps]) or mtype == "vlm"
            out.append(
                DiscoveredModel(
                    provider="lmstudio",
                    provider_label=spec.label,
                    model=mid,
                    base_url=f"{base}/v1",
                    context_length=ctx,
                    max_output_tokens=min(spec.default_max_output_tokens, max(4096, ctx // 4)),
                    supports_vision=vision,
                    loaded=(state == "loaded"),
                    source="running" if state == "loaded" else "installed",
                )
            )
        if out:
            return out

    return _probe_openai_local("lmstudio", host, port, timeout=timeout)


def _probe_openai_local(
    provider_id: str,
    host: str,
    port: int,
    *,
    timeout: float = 0.6,
    check_props: bool = False,
) -> list[DiscoveredModel]:
    base = f"http://{host}:{port}"
    code, data = _http_get_json(f"{base}/v1/models", timeout=timeout)
    if code != 200 or not isinstance(data, dict) or not isinstance(data.get("data"), list):
        return []
    spec = get_provider_spec(provider_id)
    props_ctx: int | None = None
    if check_props:
        pc, pdata = _http_get_json(f"{base}/props", timeout=min(timeout, 0.5))
        if pc == 200:
            props_ctx = _extract_props_n_ctx(pdata)

    out: list[DiscoveredModel] = []
    for item in data["data"][:40]:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or "").strip()
        if not mid:
            continue
        ctx = props_ctx or int(item.get("max_model_len") or item.get("context_length") or spec.default_context_length)
        out.append(
            DiscoveredModel(
                provider=spec.id,
                provider_label=spec.label,
                model=mid,
                base_url=f"{base}/v1",
                context_length=ctx,
                max_output_tokens=min(spec.default_max_output_tokens, max(4096, ctx // 4)),
                supports_vision=spec.supports_vision,
                loaded=True,
                source="running",
            )
        )
    return out


DEFAULT_LOCAL_PROBES: tuple[tuple[str, str, int, bool], ...] = (
    ("ollama", "127.0.0.1", 11434, False),
    ("lmstudio", "127.0.0.1", 1234, False),
    ("strata", "127.0.0.1", 8084, True),
    ("llamacpp", "127.0.0.1", 8080, True),
    ("llamacpp", "127.0.0.1", 8082, True),
    ("vllm", "127.0.0.1", 8000, False),
    ("koboldcpp", "127.0.0.1", 5001, False),
    ("tabbyapi", "127.0.0.1", 5000, False),
    ("mlx", "127.0.0.1", 8081, False),
    ("jan", "127.0.0.1", 1337, False),
)


def discover_local_servers(
    *,
    timeout: float = 0.6,
    probes: tuple[tuple[str, str, int, bool], ...] = DEFAULT_LOCAL_PROBES,
) -> list[DiscoveredModel]:
    """Probe all common local LLM servers on loopback in parallel."""

    def _run_probe(entry: tuple[str, str, int, bool]) -> list[DiscoveredModel]:
        pid, host, port, check_props = entry
        if pid == "ollama":
            return _probe_ollama(host, port, timeout=timeout)
        if pid == "lmstudio":
            return _probe_lmstudio(host, port, timeout=timeout)
        return _probe_openai_local(pid, host, port, timeout=timeout, check_props=check_props)

    results: list[DiscoveredModel] = []
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(probes)))) as pool:
        for batch in pool.map(_run_probe, probes):
            results.extend(batch)

    # Deduplicate by (base_url, model), keeping loaded models first
    seen: set[tuple[str, str]] = set()
    unique: list[DiscoveredModel] = []
    results.sort(key=lambda m: (0 if m.loaded else 1, m.provider, m.model.lower()))
    for item in results:
        key = (item.base_url.rstrip("/"), item.model)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def discover_local_ggufs(
    *,
    extra_dirs: list[Path] | None = None,
    max_files: int = 40,
) -> list[DiscoveredModel]:
    """Scan standard user model directories for saved ``.gguf`` checkpoints."""
    home = Path.home()
    roots: list[Path] = []
    env_dir = os.environ.get("DARKWING_MODELS_DIR", "").strip()
    if env_dir:
        roots.append(Path(env_dir).expanduser())
    roots.extend([
        home / ".lmstudio" / "models",
        home / ".cache" / "lm-studio" / "models",
        home / "models",
    ])
    if extra_dirs:
        roots.extend(extra_dirs)

    found: list[DiscoveredModel] = []
    seen_paths: set[str] = set()
    projector_dirs: dict[Path, bool] = {}
    spec = get_provider_spec("llamacpp")

    for root in roots:
        if not root.is_dir():
            continue
        try:
            for p in root.rglob("*.gguf"):
                if len(found) >= max_files:
                    return found
                name_l = p.name.lower()
                # Skip mmproj projectors and non-first split shards (00002-of-...)
                if "mmproj" in name_l or ("-of-" in name_l and "-00001-of-" not in name_l):
                    continue
                resolved = str(p.resolve())
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                try:
                    size_gb = round(p.stat().st_size / (1024**3), 2)
                except OSError:
                    size_gb = None
                if p.parent not in projector_dirs:
                    projector_dirs[p.parent] = any("mmproj" in f.name.lower() for f in p.parent.glob("*.gguf"))
                has_mmproj = projector_dirs[p.parent]
                found.append(
                    DiscoveredModel(
                        provider="llamacpp",
                        provider_label="Saved GGUF File",
                        model=p.stem,
                        base_url=spec.default_base_url,
                        context_length=spec.default_context_length,
                        max_output_tokens=spec.default_max_output_tokens,
                        supports_vision=has_mmproj,
                        loaded=False,
                        source="gguf",
                        size_gb=size_gb,
                        path=resolved,
                    )
                )
        except OSError:
            continue
    return found


def test_provider_connection(
    *,
    provider: str,
    base_url: str = "",
    api_key: str = "",
    api_key_env: str = "",
    model: str = "",
    timeout: float = 8.0,
    home: Path | None = None,
) -> dict[str, Any]:
    """Verify reachability and auth against a local or cloud provider without billing a generation."""
    spec = get_provider_spec(provider, base_url=base_url, model=model)
    if spec.protocol == "codex-app-server":
        from darkwing.providers.codex_app_server import probe_codex_app_server

        res = probe_codex_app_server(timeout=timeout)
        if res.get("ok") and model:
            res["model_found"] = model in (res.get("models") or [])
        return res

    url = (base_url or spec.default_base_url).strip().rstrip("/")
    if not url:
        return {"ok": False, "error": "Base URL is required"}

    secret, source = resolve_api_key(
        provider=spec.id,
        api_key=api_key,
        api_key_env=api_key_env,
        base_url=url,
        model=model,
        home=home,
    )
    if spec.kind == "cloud" and not secret:
        env_hint = " / ".join(spec.env_vars) if spec.env_vars else "API key"
        return {"ok": False, "error": f"No API key configured for {spec.label} (set {env_hint} or enter a key)."}

    t0 = time.perf_counter()
    if spec.protocol == "anthropic":
        models_url = f"{url}/v1/models" if not url.endswith("/v1") else f"{url}/models"
        headers = {
            "x-api-key": secret,
            "anthropic-version": "2023-06-01",
        }
        status, data = _http_get_json(models_url, headers=headers, timeout=timeout)
    else:
        models_url = f"{url}/models" if url.endswith("/v1") or url.endswith("/openai") else f"{url}/v1/models"
        headers = dict(spec.default_headers)
        if secret and secret != "local-only":
            headers["Authorization"] = f"Bearer {secret}"
        status, data = _http_get_json(models_url, headers=headers, timeout=timeout)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    if status == 200 and isinstance(data, dict):
        raw_list = data.get("data") or []
        ids = [str(m.get("id")).strip() for m in raw_list if isinstance(m, dict) and m.get("id")]
        return {
            "ok": True,
            "status": status,
            "elapsed_ms": elapsed_ms,
            "provider": spec.id,
            "protocol": spec.protocol,
            "auth_source": source,
            "models": ids[:100],
            "model_found": (not model) or (model in ids),
        }
    if status == 0:
        return {
            "ok": False,
            "status": 0,
            "elapsed_ms": elapsed_ms,
            "error": f"Could not connect to {models_url} (server offline or unreachable).",
        }
    err_detail = data.get("error") if isinstance(data, dict) else str(data)
    return {
        "ok": False,
        "status": status,
        "elapsed_ms": elapsed_ms,
        "error": f"HTTP {status} from {models_url}: {err_detail}",
    }


test_provider_connection.__test__ = False  # type: ignore[attr-defined]
