"""Configuration and path management for standalone Darkwing."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any

try:
    import yaml as _pyyaml  # type: ignore[import-not-found]
except ImportError:
    _pyyaml = None

try:
    from ruamel.yaml import YAML as _RuamelYAML  # type: ignore[import-not-found]
except ImportError:
    _RuamelYAML = None


def _load_yaml_text(text: str) -> Any:
    if _pyyaml is not None:
        return _pyyaml.safe_load(text)
    if _RuamelYAML is not None:
        y = _RuamelYAML(typ="safe")
        return y.load(text)
    return json.loads(text)


def _dump_yaml_text(data: dict[str, Any]) -> str:
    if _pyyaml is not None:
        return _pyyaml.safe_dump(data, sort_keys=False)
    if _RuamelYAML is not None:
        import io
        y = _RuamelYAML()
        buf = io.StringIO()
        y.dump(data, buf)
        return buf.getvalue()
    return json.dumps(data, indent=2) + "\n"

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_QWEN_PORT = 8082
DEFAULT_QWEN_URL = f"http://127.0.0.1:{DEFAULT_QWEN_PORT}/v1"


def get_darkwing_home() -> Path:
    """Return active Darkwing home directory (``DARKWING_HOME`` or ``~/.darkwing``)."""
    raw = os.environ.get("DARKWING_HOME", "").strip()
    base = Path(raw).expanduser() if raw else (Path.home() / ".darkwing")
    base.mkdir(parents=True, exist_ok=True)
    return base


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def default_config() -> dict[str, Any]:
    return {
        "active_profile": "",
        "profiles": {},
        "model": {
            "name": "huihui",
            "provider": "qwen-local",
            "protocol": "openai",
            "base_url": DEFAULT_QWEN_URL,
            "api_key": "local-only",
            "api_key_env": "",
            "profile": "",
            "context_length": 131072,
            "max_output_tokens": 12288,
            "supports_vision": True,
            "enable_thinking": False,
            "thinking_effort": "auto",
        },
        "compression": {
            "enabled": True,
            "threshold_percent": 0.72,
            "protect_tail_messages": 6,
            "summary_target_ratio": 0.20,
        },
        "memory": {
            "enabled": True,
            "memory_char_limit": 2400,
            "user_char_limit": 1400,
        },
        "features": {
            "adaptive_thinking": True,
            "reactive_wakeup": True,
            "exact_local_admission": True,
            "epoch_archive": True,
            "distill_output": True,
            "post_edit_diagnostics": True,
            "atomic_multi_patch": True,
            "smart_patch_recovery": True,
            "patch_multi_edit": True,
            "symbol_nav": True,
            "fast_win_shell": True,
            "micro_compact": True,
            "mmu_paging": True,
            "host_provenance": True,  # Exp I: <30ms write-time host provenance linker + epistemic auto-audit
            "worktree_subagents": True,
            "turn_undo": True,
            "savepoint_rollback": True,  # Exp L: 0ms ACID 2-strike rollback on broken syntax edits
            "spec_first": True,          # Exp M: Lean spec-first greenfield protocol + deliverable gate
            "hybrid_router": False,  # Strictly opt-in for privacy
            "auto_sharpen": False,   # Opt-in via /sharpen on
            "live_hud": True,
            "prefinish_gate": True,
            "auto_verify": False,    # Opt-in fresh-context post-turn rubric check
            "auto_init_md": True,    # Smart DARKWING.md scaffold in interactive project roots
            "web_fetch": False,      # Strictly opt-in for local privacy
            "verbose_tools": False,  # Persist /verbose on|off (F2) across launches
            "permissions_mode": "ask",  # ask | auto | deny (destructive shell guard)
        },
        "deferred_tools": [
            "code_mode",
            "todo",
            "read_archive",
            "delegate_task",
            "process_manage",
            "speculate",
            "forensic_audit",
            "web_search",
            "web_fetch",
            "save_skill",
        ],
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(home: Path | None = None, *, hydrate_profile: bool = True) -> dict[str, Any]:
    cfg = default_config()
    h = home or get_darkwing_home()
    for fname in ("config.yaml", "config.json"):
        cfg_path = h / fname
        if cfg_path.is_file():
            try:
                raw = cfg_path.read_text(encoding="utf-8")
                loaded = json.loads(raw) if fname.endswith(".json") else _load_yaml_text(raw)
                if isinstance(loaded, dict):
                    cfg = _deep_merge(cfg, loaded)
                    break
            except Exception:
                pass
    if hydrate_profile and cfg.get("active_profile") and isinstance(cfg.get("profiles"), dict):
        try:
            from darkwing.providers.profiles import apply_profile_to_config

            cfg, _ = apply_profile_to_config(cfg, home=h)
        except Exception:
            pass
    return cfg


def save_default_config_if_missing(home: Path | None = None) -> Path:
    h = home or get_darkwing_home()
    cfg_path = h / "config.yaml"
    if not cfg_path.exists():
        cfg_path.write_text(_dump_yaml_text(default_config()), encoding="utf-8")
    return cfg_path


def update_config_feature(key: str, value: Any, home: Path | None = None) -> Path:
    """Persist a single ``features.<key>`` setting to ``config.yaml`` atomically."""
    h = home or get_darkwing_home()
    h.mkdir(parents=True, exist_ok=True)
    cfg_path = h / "config.yaml"
    data: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            loaded = _load_yaml_text(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    if not data:
        data = default_config()
    feats = data.get("features")
    if not isinstance(feats, dict):
        feats = {}
        data["features"] = feats
    feats[key] = value
    tmp = cfg_path.with_suffix(".yaml.tmp")
    tmp.write_text(_dump_yaml_text(data), encoding="utf-8")
    os.replace(tmp, cfg_path)
    return cfg_path


def update_config_model_setting(key: str, value: Any, home: Path | None = None) -> Path:
    """Persist a single ``model.<key>`` setting to ``config.yaml`` atomically."""
    h = home or get_darkwing_home()
    h.mkdir(parents=True, exist_ok=True)
    cfg_path = h / "config.yaml"
    data: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            loaded = _load_yaml_text(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    if not data:
        data = default_config()
    m_cfg = data.get("model")
    if not isinstance(m_cfg, dict):
        m_cfg = {}
        data["model"] = m_cfg
    m_cfg[key] = value
    tmp = cfg_path.with_suffix(".yaml.tmp")
    tmp.write_text(_dump_yaml_text(data), encoding="utf-8")
    os.replace(tmp, cfg_path)
    return cfg_path


@dataclass
class AgentSettings:
    model: str = "huihui"
    provider: str = "qwen-local"
    protocol: str = "openai"
    base_url: str = DEFAULT_QWEN_URL
    api_key: str = "local-only"
    api_key_env: str = ""
    profile: str = ""
    context_length: int = 131072
    max_output_tokens: int = 12288
    supports_vision: bool = True
    enable_thinking: bool = False
    thinking_effort: str = "auto"  # auto | off | low | high | xhigh
    temperature: float | None = None
    max_iterations: int = 0  # 0 = unlimited (loop guard + Esc/Ctrl+C protect against runaway turns)
    quiet: bool = False
    cwd: str = field(default_factory=lambda: os.getenv("TERMINAL_CWD") or os.getcwd())
    session_id: str = ""
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None = None, **overrides: Any) -> "AgentSettings":
        c = cfg if cfg is not None else load_config()
        m = c.get("model") or {}
        raw_max_iter = m.get("max_iterations", c.get("max_iterations", 0))
        cfg_provider = str(m.get("provider") or "qwen-local")
        inst = cls(
            model=str(m.get("name") or "huihui"),
            provider=cfg_provider,
            protocol=str(m.get("protocol") or ""),
            base_url=str(m.get("base_url") or DEFAULT_QWEN_URL),
            api_key=str(m.get("api_key") or "local-only"),
            api_key_env=str(m.get("api_key_env") or ""),
            profile=str(m.get("profile") or c.get("active_profile") or ""),
            context_length=int(m.get("context_length") or 131072),
            max_output_tokens=int(m["max_output_tokens"]) if m.get("max_output_tokens") is not None else 12288,
            supports_vision=bool(m.get("supports_vision", True)),
            enable_thinking=bool(m.get("enable_thinking", False)),
            thinking_effort=str(m.get("thinking_effort") or ("high" if m.get("enable_thinking") else "auto")),
            temperature=float(m["temperature"]) if m.get("temperature") is not None else None,
            max_iterations=int(raw_max_iter) if raw_max_iter is not None else 0,
            extra_body=dict(m.get("extra_body") or {}),
        )
        for k, v in overrides.items():
            if hasattr(inst, k) and v is not None:
                setattr(inst, k, v)

        # If caller explicitly overrode provider (or passed a codex:// base_url) without
        # specifying protocol, never inherit a stale protocol/base_url from local config.
        explicit_provider = overrides.get("provider")
        explicit_protocol = overrides.get("protocol")
        explicit_base_url = overrides.get("base_url")
        provider_changed = (
            explicit_provider is not None
            and str(explicit_provider).strip().lower() != cfg_provider.strip().lower()
        )
        codex_url_override = (
            explicit_base_url is not None
            and str(explicit_base_url).strip().lower().startswith("codex://")
        )
        if (provider_changed or codex_url_override) and explicit_protocol is None:
            from darkwing.providers.catalog import get_provider_spec

            spec = get_provider_spec(
                inst.provider if provider_changed else "",
                base_url=str(explicit_base_url or ""),
                model=inst.model,
            )
            inst.protocol = spec.protocol
            if explicit_base_url is None and spec.default_base_url:
                inst.base_url = spec.default_base_url
            if codex_url_override and explicit_provider is None:
                inst.provider = spec.id
        return inst
