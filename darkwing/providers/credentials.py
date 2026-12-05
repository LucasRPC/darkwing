"""Safe API key storage and resolution for Darkwing-Open.

Secrets live either in environment variables (preferred, e.g. ``ANTHROPIC_API_KEY``)
or in ``~/.darkwing/credentials.json`` (never written into ``config.yaml``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

from darkwing.config import get_darkwing_home
from darkwing.providers.catalog import PROVIDER_CATALOG, get_provider_spec

_ENV_REF_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_PLACEHOLDER_KEYS = {"", "local-only", "none", "not-needed", "ollama", "lm-studio"}


def credentials_path(home: Path | None = None) -> Path:
    return (home or get_darkwing_home()) / "credentials.json"


def _load_credentials_map(home: Path | None = None) -> dict[str, str]:
    path = credentials_path(home)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and v.strip()}
    except (OSError, ValueError):
        pass
    return {}


def _save_credentials_map(data: dict[str, str], home: Path | None = None) -> Path:
    path = credentials_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    return path


def save_credential(key_name: str, secret: str, *, home: Path | None = None) -> Path:
    """Persist an API key under ``~/.darkwing/credentials.json``."""
    clean_name = (key_name or "").strip().lower()
    if not clean_name:
        raise ValueError("Credential key name is required")
    data = _load_credentials_map(home)
    val = (secret or "").strip()
    if not val:
        data.pop(clean_name, None)
    else:
        data[clean_name] = val
    return _save_credentials_map(data, home)


def delete_credential(key_name: str, *, home: Path | None = None) -> bool:
    clean_name = (key_name or "").strip().lower()
    data = _load_credentials_map(home)
    if clean_name in data:
        data.pop(clean_name, None)
        _save_credentials_map(data, home)
        return True
    return False


def mask_secret(secret: str | None) -> str:
    s = (secret or "").strip()
    if not s or s.lower() in _PLACEHOLDER_KEYS:
        return ""
    if len(s) <= 8:
        return "****"
    return f"{s[:4]}...{s[-4:]}"


def resolve_api_key(
    *,
    provider: str = "",
    api_key: str | None = None,
    api_key_env: str | None = None,
    profile_name: str | None = None,
    base_url: str = "",
    model: str = "",
    home: Path | None = None,
) -> tuple[str, str]:
    """Return ``(resolved_secret, source_label)``.

    Precedence:
    1. Explicit non-placeholder ``api_key`` (supports ``${ENV_VAR}`` syntax).
    2. Explicit ``api_key_env`` environment variable.
    3. Provider's standard env var(s) (e.g. ``ANTHROPIC_API_KEY``).
    4. Saved ``~/.darkwing/credentials.json`` entry (profile-specific, then provider-wide).
    5. ``"local-only"`` for local providers (or empty string for cloud providers).
    """
    spec = get_provider_spec(provider, base_url=base_url, model=model)

    raw = (api_key or "").strip()
    if raw:
        m = _ENV_REF_RE.match(raw)
        if m:
            env_name = m.group(1)
            val = os.environ.get(env_name, "").strip()
            if val:
                return val, f"env:{env_name}"
        elif raw.lower() not in _PLACEHOLDER_KEYS:
            return raw, "explicit"

    if api_key_env:
        env_name = api_key_env.strip()
        m = _ENV_REF_RE.match(env_name)
        if m:
            env_name = m.group(1)
        val = os.environ.get(env_name, "").strip()
        if val:
            return val, f"env:{env_name}"

    for env_name in spec.env_vars:
        val = os.environ.get(env_name, "").strip()
        if val:
            return val, f"env:{env_name}"

    creds = _load_credentials_map(home)
    if profile_name:
        prof_key = creds.get(f"profile:{profile_name.strip().lower()}")
        if prof_key:
            return prof_key, f"credentials:profile:{profile_name.strip().lower()}"
    prov_key = creds.get(spec.id)
    if prov_key:
        return prov_key, f"credentials:{spec.id}"

    if spec.kind == "local":
        return "local-only", "local"
    if spec.kind == "subscription":
        return "subscription-cli", "codex-cli"
    return "", "missing"


def detected_provider_auth(home: Path | None = None) -> dict[str, dict[str, Any]]:
    """Return non-secret auth status for every cloud and subscription provider in the catalog."""
    creds = _load_credentials_map(home)
    out: dict[str, dict[str, Any]] = {}
    for pid, spec in PROVIDER_CATALOG.items():
        if spec.kind == "subscription" and pid == "codex":
            from darkwing.providers.codex_app_server import check_codex_binary, codex_auth_file_present

            ok, ver_or_msg = check_codex_binary()
            logged_in = ok and codex_auth_file_present()
            out[pid] = {
                "configured": logged_in,
                "installed": ok,
                "source": f"codex-cli v{ver_or_msg}" if logged_in else ("needs `codex login`" if ok else "install @openai/codex"),
                "masked": "",
                "env_vars": [],
            }
            continue
        if spec.kind != "cloud":
            continue
        found_source = ""
        found_masked = ""
        for env_name in spec.env_vars:
            val = os.environ.get(env_name, "").strip()
            if val:
                found_source = f"env:{env_name}"
                found_masked = mask_secret(val)
                break
        if not found_source and pid in creds:
            found_source = f"credentials:{pid}"
            found_masked = mask_secret(creds[pid])
        out[pid] = {
            "configured": bool(found_source),
            "source": found_source or "missing",
            "masked": found_masked,
            "env_vars": list(spec.env_vars),
        }
    return out
