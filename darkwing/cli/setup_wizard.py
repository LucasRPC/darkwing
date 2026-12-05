"""Interactive setup wizard and quick-connect helpers for Darkwing-Open."""

from __future__ import annotations

import getpass
from pathlib import Path
from typing import Any, Callable

from darkwing.providers import (
    ModelProfile,
    detected_provider_auth,
    discover_local_servers,
    get_provider_spec,
    list_profiles,
    list_providers,
    normalize_profile_name,
    resolve_api_key,
    resolve_provider_id,
    save_credential,
    save_profile,
    test_provider_connection,
)


def _default_profile_name(provider: str, model: str) -> str:
    short_model = (model or "model").split("/")[-1].split(":")[0]
    return normalize_profile_name(f"{provider}-{short_model}")


def quick_connect(
    target: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    profile_name: str | None = None,
    save: bool = True,
    home: Path | None = None,
) -> ModelProfile:
    """Resolve a provider alias or URL into a ready-to-use ``ModelProfile``."""
    raw = (target or "").strip()
    if raw.startswith(("http://", "https://")):
        base_url = raw.rstrip("/")
        spec = get_provider_spec(None, base_url=base_url, model=model or "")
    else:
        pid = resolve_provider_id(raw)
        if pid is None:
            known = ", ".join(p.id for p in list_providers())
            raise ValueError(f"Unknown provider {target!r}. Known providers: {known}")
        spec = get_provider_spec(pid)
        base_url = spec.default_base_url

    chosen_model = (model or "").strip()
    if not chosen_model:
        if spec.kind == "local":
            discovered = [m for m in discover_local_servers(timeout=0.6) if m.provider == spec.id or m.base_url.rstrip("/") == base_url]
            if discovered:
                chosen_model = discovered[0].model
        if not chosen_model and spec.suggested_models:
            chosen_model = spec.suggested_models[0]
    if not chosen_model:
        raise ValueError(f"Please specify a model name for {spec.label} (e.g. /connect {spec.id} <model>).")

    pname = normalize_profile_name(profile_name or _default_profile_name(spec.id, chosen_model))
    if api_key and api_key.strip():
        save_credential(f"profile:{pname}", api_key.strip(), home=home)

    prof = ModelProfile(
        name=pname,
        provider=spec.id,
        protocol=spec.protocol,
        model=chosen_model,
        base_url=base_url,
        api_key_env=spec.env_vars[0] if spec.env_vars else "",
        context_length=spec.default_context_length,
        max_output_tokens=spec.default_max_output_tokens,
        supports_vision=spec.supports_vision,
        thinking_effort="auto",
    )
    if save:
        save_profile(prof, set_active=True, home=home)
    return prof


def run_setup_wizard(
    *,
    home: Path | None = None,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] | None = None,
    print_fn: Callable[[str], None] = print,
    discover_fn: Callable[..., list[Any]] = discover_local_servers,
) -> ModelProfile | None:
    """Interactive terminal onboarding wizard for any local or cloud LLM."""
    ask_secret = secret_fn or (lambda prompt: getpass.getpass(prompt))

    print_fn("\n=== Darkwing Universal Model Setup ===")
    print_fn("Scanning local servers (Ollama, LM Studio, llama.cpp, Strata, vLLM, KoboldCpp, TabbyAPI)...")
    local_models = discover_fn(timeout=0.6)
    auth_map = detected_provider_auth(home=home)
    saved = list_profiles(home=home)

    options: list[tuple[str, Any]] = []
    if local_models:
        print_fn("\nDiscovered Local Models:")
        for m in local_models:
            idx = len(options) + 1
            badge = "LOADED" if m.loaded else "installed"
            ctx_k = f"{m.context_length // 1024}K" if m.context_length >= 1024 else str(m.context_length)
            print_fn(f"  [{idx}] {m.provider_label}: {m.model} ({badge}, {ctx_k} ctx, {m.base_url})")
            options.append(("local", m))
    else:
        print_fn("\nNo running local servers detected on default loopback ports.")

    sub_providers = list_providers("subscription")
    if sub_providers:
        print_fn("\nSubscription Bridges (No API Key):")
        for spec in sub_providers:
            idx = len(options) + 1
            auth = auth_map.get(spec.id) or {}
            status = f"READY ({auth.get('source')})" if auth.get("configured") else str(auth.get("source") or "run `codex login`")
            print_fn(f"  [{idx}] {spec.label:<40} — {status}")
            options.append(("subscription", spec))

    print_fn("\nCloud Providers (API Key):")
    for spec in list_providers("cloud"):
        idx = len(options) + 1
        auth = auth_map.get(spec.id) or {}
        status = f"KEY READY ({auth.get('source')})" if auth.get("configured") else f"needs {', '.join(spec.env_vars)}"
        print_fn(f"  [{idx}] {spec.label:<26} — {status}")
        options.append(("cloud", spec))

    print_fn("\nCustom Endpoint:")
    idx_oai = len(options) + 1
    print_fn(f"  [{idx_oai}] Custom OpenAI-Compatible URL (any local, LAN, or cloud /v1 endpoint)")
    options.append(("custom", get_provider_spec("custom-openai")))
    idx_anth = len(options) + 1
    print_fn(f"  [{idx_anth}] Custom Anthropic-Compatible URL")
    options.append(("custom", get_provider_spec("custom-anthropic")))

    if saved:
        print_fn(f"\nExisting saved profiles: {', '.join(saved.keys())}")

    try:
        raw_choice = input_fn(f"\nChoose an option [1-{len(options)}] (or 'q' to cancel): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if not raw_choice or raw_choice.lower() in ("q", "quit", "exit"):
        return None
    if not raw_choice.isdigit() or not (1 <= int(raw_choice) <= len(options)):
        print_fn(f"Invalid selection: {raw_choice!r}")
        return None

    kind, chosen = options[int(raw_choice) - 1]

    if kind == "local":
        m = chosen
        default_name = _default_profile_name(m.provider, m.model)
        pname = input_fn(f"Profile name [{default_name}]: ").strip() or default_name
        prof = ModelProfile(
            name=normalize_profile_name(pname),
            provider=m.provider,
            protocol="openai",
            model=m.model,
            base_url=m.base_url,
            context_length=m.context_length,
            max_output_tokens=m.max_output_tokens,
            supports_vision=m.supports_vision,
            thinking_effort="auto",
        )
        save_profile(prof, set_active=True, home=home)
        print_fn(f"Saved & activated local profile '{prof.name}' -> {prof.model} ({prof.base_url})")
        return prof

    spec = chosen
    if kind == "custom":
        base_url = input_fn(f"Base URL [{spec.default_base_url}]: ").strip() or spec.default_base_url
        model_id = input_fn("Model ID: ").strip()
        if not model_id:
            print_fn("Model ID is required.")
            return None
    else:
        base_url = spec.default_base_url
        if spec.note:
            print_fn(f"\nNote: {spec.note}")
        model_choices = list(spec.suggested_models)
        if spec.protocol == "codex-app-server":
            probe = test_provider_connection(provider=spec.id, home=home)
            if probe.get("ok") and probe.get("models"):
                model_choices = list(probe["models"][:12])
        if model_choices:
            print_fn("Available / suggested models:")
            for i, sm in enumerate(model_choices, 1):
                print_fn(f"  ({i}) {sm}")
        default_model = model_choices[0] if model_choices else ""
        raw_model = input_fn(f"Model number or ID [{default_model}]: ").strip()
        if raw_model.isdigit() and 1 <= int(raw_model) <= len(model_choices):
            model_id = model_choices[int(raw_model) - 1]
        else:
            model_id = raw_model or default_model

    existing_key, existing_src = resolve_api_key(provider=spec.id, base_url=base_url, model=model_id, home=home)
    entered_key = ""
    if spec.kind == "subscription":
        print_fn("Uses your official Codex CLI login (~/.codex/auth.json) — no API key needed.")
    elif existing_key and existing_src != "local":
        print_fn(f"Detected existing API key via {existing_src}.")
        override = input_fn("Press Enter to use existing key, or type 'new' to enter another: ").strip().lower()
        if override == "new":
            entered_key = ask_secret("API Key (stored in ~/.darkwing/credentials.json): ").strip()
    elif spec.kind != "local":
        env_hint = spec.env_vars[0] if spec.env_vars else "API_KEY"
        entered_key = ask_secret(f"Enter API key (or press Enter if you'll export {env_hint}): ").strip()

    default_name = _default_profile_name(spec.id, model_id)
    pname = normalize_profile_name(input_fn(f"Profile name [{default_name}]: ").strip() or default_name)

    if entered_key:
        save_credential(spec.id if spec.kind == "cloud" else f"profile:{pname}", entered_key, home=home)

    prof = ModelProfile(
        name=pname,
        provider=spec.id,
        protocol=spec.protocol,
        model=model_id,
        base_url=base_url.rstrip("/"),
        api_key_env=spec.env_vars[0] if spec.env_vars else "",
        context_length=spec.default_context_length,
        max_output_tokens=spec.default_max_output_tokens,
        supports_vision=spec.supports_vision,
        thinking_effort="auto",
    )

    want_test = input_fn("Test connection now? [Y/n]: ").strip().lower()
    if want_test in ("", "y", "yes"):
        res = test_provider_connection(
            provider=prof.provider,
            base_url=prof.base_url,
            api_key=entered_key,
            api_key_env=prof.api_key_env,
            model=prof.model,
            home=home,
        )
        if res.get("ok"):
            print_fn(f"Connection OK ({res.get('elapsed_ms')} ms, {len(res.get('models') or [])} models visible).")
        else:
            print_fn(f"Connection check warning: {res.get('error')}")

    save_profile(prof, set_active=True, home=home)
    print_fn(f"Saved & activated profile '{prof.name}' -> {prof.provider}:{prof.model}")
    return prof
