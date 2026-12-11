"""User-saved model profiles stored cleanly in ``~/.darkwing/config.yaml``.

Profiles let anyone save unlimited local or cloud endpoints (Ollama, LM Studio,
llama.cpp, Strata, Claude, GPT, OpenRouter, Gemini API, custom servers) and
switch with ``/use <name>``, ``darkwing --profile <name>``, or the Web UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

from darkwing.config import _dump_yaml_text, get_darkwing_home, load_config
from darkwing.providers.catalog import get_provider_spec, infer_provider
from darkwing.providers.credentials import resolve_api_key

_SAFE_PROFILE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def normalize_profile_name(name: str) -> str:
    cleaned = _SAFE_PROFILE_NAME_RE.sub("-", (name or "").strip()).strip("-.").lower()
    if not cleaned:
        raise ValueError("Profile name must contain at least one letter or digit")
    return cleaned[:48]


@dataclass
class ModelProfile:
    name: str
    provider: str
    model: str
    base_url: str
    protocol: str = "openai"
    api_key_env: str = ""
    context_length: int = 131072
    max_output_tokens: int = 16384
    supports_vision: bool = True
    enable_thinking: bool = False
    thinking_effort: str = "auto"
    launch_command: str = ""
    notes: str = ""
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> "ModelProfile":
        prov_hint = str(raw.get("provider") or "")
        base_url = str(raw.get("base_url") or "").strip()
        model = str(raw.get("model") or raw.get("name") or "").strip()
        prov_id = infer_provider(base_url=base_url, model=model, provider=prov_hint)
        spec = get_provider_spec(prov_id, base_url=base_url, model=model)
        if not base_url:
            base_url = spec.default_base_url
        protocol = str(raw.get("protocol") or spec.protocol or "openai").strip().lower()
        api_key_env = str(raw.get("api_key_env") or "").strip()
        if not api_key_env and spec.env_vars:
            api_key_env = spec.env_vars[0]
        return cls(
            name=name,
            provider=spec.id,
            model=model,
            base_url=base_url,
            protocol=protocol,
            api_key_env=api_key_env,
            context_length=int(raw.get("context_length") or spec.default_context_length),
            max_output_tokens=int(raw["max_output_tokens"] if raw.get("max_output_tokens") is not None
                                  else spec.default_max_output_tokens),
            supports_vision=bool(raw.get("supports_vision", spec.supports_vision)),
            enable_thinking=bool(raw.get("enable_thinking", False)),
            thinking_effort=str(raw.get("thinking_effort") or "auto"),
            launch_command=str(raw.get("launch_command") or ""),
            notes=str(raw.get("notes") or ""),
            extra_body=dict(raw.get("extra_body") or {}),
        )

    def to_config_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "provider": self.provider,
            "protocol": self.protocol,
            "model": self.model,
            "base_url": self.base_url,
            "context_length": int(self.context_length),
            "max_output_tokens": int(self.max_output_tokens),
            "supports_vision": bool(self.supports_vision),
            "enable_thinking": bool(self.enable_thinking),
            "thinking_effort": self.thinking_effort,
        }
        if self.api_key_env:
            out["api_key_env"] = self.api_key_env
        if self.launch_command:
            out["launch_command"] = self.launch_command
        if self.notes:
            out["notes"] = self.notes
        if self.extra_body:
            out["extra_body"] = dict(self.extra_body)
        return out

    def to_model_block(self, *, home: Path | None = None) -> dict[str, Any]:
        """Convert into Darkwing's ``config['model']`` dictionary (without persisting raw secrets)."""
        resolved_key, _ = resolve_api_key(
            provider=self.provider,
            api_key_env=self.api_key_env,
            profile_name=self.name,
            base_url=self.base_url,
            model=self.model,
            home=home,
        )
        block: dict[str, Any] = {
            "name": self.model,
            "provider": self.provider,
            "protocol": self.protocol,
            "base_url": self.base_url,
            "api_key": resolved_key or "local-only",
            "api_key_env": self.api_key_env,
            "profile": self.name,
            "context_length": int(self.context_length),
            "max_output_tokens": int(self.max_output_tokens),
            "supports_vision": bool(self.supports_vision),
            "enable_thinking": bool(self.enable_thinking),
            "thinking_effort": self.thinking_effort,
        }
        if self.extra_body:
            block["extra_body"] = dict(self.extra_body)
        return block


def _config_file_path(home: Path | None = None) -> Path:
    return (home or get_darkwing_home()) / "config.yaml"


def _write_config_atomic(cfg: dict[str, Any], home: Path | None = None) -> Path:
    path = _config_file_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never leak a raw cloud API key into config.yaml
    safe_cfg = dict(cfg)
    model_block = dict(safe_cfg.get("model") or {})
    if model_block:
        prov = infer_provider(
            base_url=str(model_block.get("base_url") or ""),
            model=str(model_block.get("name") or ""),
            provider=str(model_block.get("provider") or ""),
        )
        spec = get_provider_spec(prov)
        if spec.kind != "local":
            env_ref = str(model_block.get("api_key_env") or (spec.env_vars[0] if spec.env_vars else "")).strip()
            model_block["api_key"] = f"${{{env_ref}}}" if env_ref else ""
        safe_cfg["model"] = model_block

    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(_dump_yaml_text(safe_cfg), encoding="utf-8")
    os.replace(tmp, path)
    return path


def list_profiles(cfg: dict[str, Any] | None = None, *, home: Path | None = None) -> dict[str, ModelProfile]:
    data = cfg if cfg is not None else load_config(home, hydrate_profile=False)
    raw_profiles = data.get("profiles") or {}
    out: dict[str, ModelProfile] = {}
    if isinstance(raw_profiles, dict):
        for name, item in raw_profiles.items():
            if isinstance(item, dict) and (item.get("model") or item.get("name")):
                out[str(name)] = ModelProfile.from_dict(str(name), item)
    return out


def get_profile(name: str, cfg: dict[str, Any] | None = None, *, home: Path | None = None) -> ModelProfile | None:
    profiles = list_profiles(cfg, home=home)
    if name in profiles:
        return profiles[name]
    low = (name or "").strip().lower()
    for k, prof in profiles.items():
        if k.lower() == low:
            return prof
    return None


def get_active_profile_name(cfg: dict[str, Any] | None = None, *, home: Path | None = None) -> str:
    data = cfg if cfg is not None else load_config(home, hydrate_profile=False)
    return str(data.get("active_profile") or "").strip()


def save_profile(
    profile: ModelProfile,
    *,
    set_active: bool = True,
    home: Path | None = None,
) -> ModelProfile:
    """Save or update a profile in ``~/.darkwing/config.yaml``."""
    clean_name = normalize_profile_name(profile.name)
    profile.name = clean_name
    cfg = load_config(home, hydrate_profile=False)
    profiles_raw = dict(cfg.get("profiles") or {})
    profiles_raw[clean_name] = profile.to_config_dict()
    cfg["profiles"] = profiles_raw
    if set_active:
        cfg["active_profile"] = clean_name
        cfg["model"] = profile.to_model_block(home=home)
    _write_config_atomic(cfg, home=home)
    return profile


def set_active_profile(name: str, *, home: Path | None = None) -> ModelProfile:
    cfg = load_config(home, hydrate_profile=False)
    prof = get_profile(name, cfg, home=home)
    if prof is None:
        raise KeyError(f"Saved profile not found: {name!r}")
    cfg["active_profile"] = prof.name
    cfg["model"] = prof.to_model_block(home=home)
    _write_config_atomic(cfg, home=home)
    return prof


def delete_profile(name: str, *, home: Path | None = None) -> bool:
    cfg = load_config(home, hydrate_profile=False)
    profiles_raw = dict(cfg.get("profiles") or {})
    target = None
    for k in list(profiles_raw.keys()):
        if k == name or k.lower() == (name or "").strip().lower():
            target = k
            break
    if target is None:
        return False
    profiles_raw.pop(target, None)
    cfg["profiles"] = profiles_raw
    if str(cfg.get("active_profile") or "").lower() == target.lower():
        cfg["active_profile"] = next(iter(profiles_raw.keys()), "")
    _write_config_atomic(cfg, home=home)
    return True


def apply_profile_to_config(
    cfg: dict[str, Any],
    profile_name: str | None = None,
    *,
    home: Path | None = None,
) -> tuple[dict[str, Any], ModelProfile | None]:
    """Return a copy of ``cfg`` with ``profile_name`` (or ``active_profile``) hydrated into ``cfg['model']``."""
    out = dict(cfg)
    target = (profile_name or "").strip() or str(out.get("active_profile") or "").strip()
    if not target:
        return out, None
    prof = get_profile(target, out, home=home)
    if prof is None:
        if profile_name:
            raise KeyError(f"Saved profile not found: {profile_name!r}")
        return out, None
    out["active_profile"] = prof.name
    out["model"] = prof.to_model_block(home=home)
    return out, prof
