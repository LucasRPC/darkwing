"""Harbor & OpenEnv agent adapter for Darkwing (`DarkwingHarborAgent`).

Works in two modes with zero hard dependency on `harbor` or `openenv` for normal Darkwing users:
  1. OpenEnv / TRL AsyncGRPO (`trl-lib/trl-recipes`):
     Receives ``intercept_config`` (``base_url``, ``api_key``, ``model``, and optional ``effort``,
     ``context_window``, ``max_tokens``, ``temperature``, ``max_iterations``, ``web_fetch``) via
     ``openenv.harbor.seams.SEAMS["darkwing"]`` (registered automatically by
     ``register_openenv_seam()``).
  2. Standalone Harbor / Harness Leaderboard:
     ``harbor run --agent-import-path darkwing.integrations.harbor_agent:DarkwingHarborAgent ...``
     Reads ``OPENAI_BASE_URL`` / ``DARKWING_BASE_URL``, ``DARKWING_API_KEY`` / ``HLB_DARKWING_API_KEY`` /
     ``OPENAI_API_KEY``, and ``HLB_*`` limits from environment variables or constructor kwargs.
"""

from __future__ import annotations

import os
import shlex
from typing import Any

DARKWING_REPO_URL = os.environ.get("DARKWING_REPO_URL", "git+https://github.com/LucasRPC/darkwing.git")
DARKWING_VENV_DIR = "$HOME/.darkwing-venv"
DARKWING_HOME_DIR = "/tmp/darkwing-home"
DARKWING_KEY_ENV = "OPENENV_DARKWING_API_KEY"
DARKWING_TRAJECTORY_FILE = "darkwing-trajectory.json"
DARKWING_STDERR_FILE = "darkwing-stderr.txt"
DARKWING_STDOUT_FILE = "darkwing-stdout.txt"

DEFAULT_EFFORT = "high"
DEFAULT_CONTEXT_WINDOW = 65536
DEFAULT_MAX_TOKENS = 32768
DEFAULT_MAX_ITERATIONS = 0

try:
    from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template  # type: ignore[import-not-found]
    from harbor.environments.base import BaseEnvironment  # type: ignore[import-not-found]
    from harbor.models.agent.context import AgentContext  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local unit-test fallback when harbor is not installed

    class BaseInstalledAgent:  # type: ignore[no-redef]
        """Minimal structural shim when `harbor` is not installed locally."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._version: str | None = kwargs.get("version")
            self.model_name: str | None = kwargs.get("model_name")
            self.logs_dir = kwargs.get("logs_dir", "/logs/agent")

        async def ensure_system_dependencies(self, environment: Any, deps: tuple[str, ...]) -> None:
            return None

        async def exec_as_agent(
            self,
            environment: Any,
            *,
            command: str,
            env: dict[str, str] | None = None,
            timeout_sec: int | None = None,
        ) -> Any:
            return await environment.exec(command=command, env=env, timeout_sec=timeout_sec)

    BaseEnvironment = Any  # type: ignore[misc,assignment]
    AgentContext = Any  # type: ignore[misc,assignment]

    def with_prompt_template(fn: Any) -> Any:  # type: ignore[misc]
        return fn


def _normalize_v1_base_url(base_url: str) -> str:
    clean = str(base_url or "").strip().rstrip("/")
    if not clean:
        return ""
    if clean.endswith("/v1"):
        return clean
    return f"{clean}/v1"


def _strip_provider_prefix(model: str) -> str:
    raw = str(model or "").strip()
    if raw.startswith("openai/"):
        return raw[len("openai/"):]
    return raw


def _parse_int(val: Any, default: int) -> int:
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _parse_float_opt(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_bool(val: Any, default: bool) -> bool:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


class DarkwingHarborAgent(BaseInstalledAgent):
    """Headless Darkwing agent wired for Harbor 0.24+, Harness Leaderboard, and OpenEnv RL."""

    def __init__(
        self,
        *args: Any,
        intercept_config: dict[str, Any] | None = None,
        repo_url: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._intercept_config: dict[str, Any] = dict(intercept_config or {})
        self._repo_url = (repo_url or os.environ.get("DARKWING_REPO_URL") or DARKWING_REPO_URL).strip()
        super().__init__(*args, **kwargs)

    @staticmethod
    def name() -> str:
        return "darkwing"

    def get_version_command(self) -> str | None:
        return (
            f'if [ -x "{DARKWING_VENV_DIR}/bin/python" ]; then '
            f'"{DARKWING_VENV_DIR}/bin/python" -c "import darkwing; print(getattr(darkwing, \'__version__\', \'0.1.0\'))"; '
            f'else python3 -c "import darkwing; print(getattr(darkwing, \'__version__\', \'0.1.0\'))"; fi'
        )

    def parse_version(self, stdout: str) -> str:
        lines = [line.strip() for line in (stdout or "").splitlines() if line.strip()]
        return lines[-1] if lines else "0.1.0"

    def _resolve_route(self) -> dict[str, Any]:
        cfg = self._intercept_config
        base_url = _normalize_v1_base_url(
            cfg.get("base_url")
            or os.environ.get("DARKWING_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        )
        api_key = str(
            cfg.get("api_key")
            or os.environ.get("DARKWING_API_KEY")
            or os.environ.get("HLB_DARKWING_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        model = _strip_provider_prefix(
            cfg.get("model")
            or getattr(self, "model_name", None)
            or os.environ.get("DARKWING_MODEL")
            or ""
        )
        missing = [k for k, v in (("base_url", base_url), ("api_key", api_key), ("model", model)) if not v]
        if missing:
            raise ValueError(f"DarkwingHarborAgent missing required route settings: {missing}")

        effort = str(
            cfg.get("effort")
            or os.environ.get("OPENENV_DARKWING_EFFORT")
            or os.environ.get("HLB_REASONING_EFFORT")
            or DEFAULT_EFFORT
        ).strip()
        context_window = _parse_int(
            cfg.get("context_window")
            if cfg.get("context_window") is not None
            else (os.environ.get("OPENENV_DARKWING_CONTEXT_WINDOW") or os.environ.get("HLB_CONTEXT_WINDOW")),
            DEFAULT_CONTEXT_WINDOW,
        )
        max_tokens = _parse_int(
            cfg.get("max_tokens")
            if cfg.get("max_tokens") is not None
            else (os.environ.get("OPENENV_DARKWING_MAX_TOKENS") or os.environ.get("HLB_MAX_OUTPUT_TOKENS")),
            DEFAULT_MAX_TOKENS,
        )
        temperature = _parse_float_opt(
            cfg.get("temperature")
            if cfg.get("temperature") is not None
            else (os.environ.get("OPENENV_DARKWING_TEMPERATURE") or os.environ.get("DARKWING_TEMPERATURE"))
        )
        max_iterations = _parse_int(
            cfg.get("max_iterations")
            if cfg.get("max_iterations") is not None
            else os.environ.get("OPENENV_DARKWING_MAX_ITERATIONS"),
            DEFAULT_MAX_ITERATIONS,
        )
        supports_vision = _parse_bool(
            cfg.get("supports_vision")
            if cfg.get("supports_vision") is not None
            else os.environ.get("SUPPORTS_VISION"),
            False,
        )
        web_fetch = _parse_bool(
            cfg.get("web_fetch")
            if cfg.get("web_fetch") is not None
            else os.environ.get("DARKWING_WEB_FETCH"),
            False,
        )
        return {
            "base_url": base_url,
            "api_key": api_key,
            "model": model,
            "effort": effort,
            "context_window": context_window,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "max_iterations": max_iterations,
            "supports_vision": supports_vision,
            "web_fetch": web_fetch,
        }

    def build_install_command(self) -> str:
        spec = self._repo_url
        if self._version and spec.startswith("git+") and "@" not in spec.rsplit("/", 1)[-1]:
            spec = f"{spec}@{self._version}"
        q_spec = shlex.quote(spec)
        marker = f"{DARKWING_VENV_DIR}/.darkwing-install-spec"
        has_pinned_rev = bool(self._version) or ("@" in spec.rsplit("/", 1)[-1])
        if has_pinned_rev:
            # Never silently reuse a different installed Darkwing revision when a specific ref/version was requested!
            reuse_check = (
                f'if [ -x "{DARKWING_VENV_DIR}/bin/darkwing" ] && [ -f "{marker}" ] && '
                f'[ "$(cat "{marker}")" = {q_spec} ]; then '
                'echo "darkwing: already installed (matching spec)"; exit 0; fi; '
            )
        else:
            reuse_check = (
                f'if [ -x "{DARKWING_VENV_DIR}/bin/darkwing" ] && [ -f "{marker}" ] && '
                f'[ "$(cat "{marker}")" = {q_spec} ]; then '
                'echo "darkwing: already installed (matching spec)"; exit 0; fi; '
                f'if [ ! -f "{marker}" ] && command -v darkwing >/dev/null 2>&1; then '
                'echo "darkwing: already installed"; exit 0; fi; '
            )
        return (
            "set -eu; "
            + reuse_check
            + 'export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/bin:$PATH"; '
            + "if ! command -v uv >/dev/null 2>&1; then "
            + "curl -LsSf https://astral.sh/uv/install.sh | sh; "
            + 'export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; '
            + "fi; "
            + f'if [ ! -x "{DARKWING_VENV_DIR}/bin/python" ]; then '
            + f'uv venv --python 3.12 "{DARKWING_VENV_DIR}"; fi; '
            + f'uv pip install --python "{DARKWING_VENV_DIR}/bin/python" --no-cache --reinstall pillow {q_spec}; '
            + f'printf %s {q_spec} > "{marker}"; '
            + f'"{DARKWING_VENV_DIR}/bin/darkwing" --help >/dev/null'
        )

    def build_run_command(self, instruction: str, logs_dir: str = "/logs/agent") -> tuple[str, dict[str, str]]:
        route = self._resolve_route()
        logs = str(logs_dir or "/logs/agent").rstrip("/")
        cmd_parts = [
            '"$DW_BIN"',
            "--provider", "custom-openai",
            "--base-url", shlex.quote(route["base_url"]),
            "--api-key", f'"${DARKWING_KEY_ENV}"',
            "--model", shlex.quote(route["model"]),
            "--reasoning-effort", shlex.quote(route["effort"]),
            "--context-window", str(route["context_window"]),
            "--max-output-tokens", str(route["max_tokens"]),
            "--supports-vision", "true" if route["supports_vision"] else "false",
            "--max-iterations", str(route["max_iterations"]),
            "--no-at-expand",
            "--trajectory-out", shlex.quote(f"{logs}/{DARKWING_TRAJECTORY_FILE}"),
        ]
        if route["temperature"] is not None:
            cmd_parts.extend(["--temperature", str(route["temperature"])])
        cmd_parts.extend(["--", shlex.quote(instruction)])

        env = {
            DARKWING_KEY_ENV: route["api_key"],
            "DARKWING_HOME": DARKWING_HOME_DIR,
            "DARKWING_WEB_FETCH": "1" if route["web_fetch"] else "0",
            "DARKWING_NO_AT_EXPAND": "1",
            "DARKWING_AUTO_APPROVE": "1",
        }
        if os.environ.get("DARKWING_AUTO_VERIFY"):
            env["DARKWING_AUTO_VERIFY"] = os.environ["DARKWING_AUTO_VERIFY"]
        if os.environ.get("DARKWING_WALL_BUDGET_S"):
            env["DARKWING_WALL_BUDGET_S"] = os.environ["DARKWING_WALL_BUDGET_S"]
        resolve_bin = (
            f'DW_BIN="{DARKWING_VENV_DIR}/bin/darkwing"; '
            '[ -x "$DW_BIN" ] || DW_BIN="$(command -v darkwing)"; '
        )
        command = (
            resolve_bin
            + f'mkdir -p {shlex.quote(logs)} {shlex.quote(DARKWING_HOME_DIR)} && '
            + " ".join(cmd_parts)
            + f" </dev/null 1>{shlex.quote(f'{logs}/{DARKWING_STDOUT_FILE}')} "
            + f"2>{shlex.quote(f'{logs}/{DARKWING_STDERR_FILE}')}"
        )
        return command, env

    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(environment, ("curl", "git"))
        await self.exec_as_agent(environment, command=self.build_install_command())

    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        # Harbor mounts host `self.logs_dir` inside the container at EnvironmentPaths.agent_dir (/logs/agent).
        logs = "/logs/agent"
        command, env = self.build_run_command(instruction, logs_dir=logs)
        try:
            await self.exec_as_agent(environment, command=command, env=env)
        except Exception as err:
            detail = err.args[0] if err.args and isinstance(err.args[0], str) else ""
            try:
                tail = await environment.exec(
                    command=f"tail -c 600 {shlex.quote(f'{logs}/{DARKWING_STDERR_FILE}')} 2>&1 || true",
                    timeout_sec=30,
                )
                reason = " ".join(f"darkwing stderr: {getattr(tail, 'stdout', '') or ''}".split())
                if reason:
                    err.args = (f"{reason} || {detail}",)
            except Exception:
                pass
            raise

    def populate_context_post_run(self, context: AgentContext) -> None:
        # Harbor/OpenEnv capture proxy records exact token IDs, logprobs, and usage.
        return None


def _openenv_darkwing_kwargs(base_url: str, session: str, model: str) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "base_url": base_url,
        "api_key": session,
        "model": model,
        "effort": os.environ.get("OPENENV_DARKWING_EFFORT") or DEFAULT_EFFORT,
        "context_window": _parse_int(os.environ.get("OPENENV_DARKWING_CONTEXT_WINDOW"), DEFAULT_CONTEXT_WINDOW),
        "max_tokens": _parse_int(os.environ.get("OPENENV_DARKWING_MAX_TOKENS"), DEFAULT_MAX_TOKENS),
        "max_iterations": _parse_int(os.environ.get("OPENENV_DARKWING_MAX_ITERATIONS"), DEFAULT_MAX_ITERATIONS),
        "supports_vision": False,
        "web_fetch": False,
    }
    temp = _parse_float_opt(os.environ.get("OPENENV_DARKWING_TEMPERATURE"))
    if temp is not None:
        cfg["temperature"] = temp
    return {"intercept_config": cfg}


def register_openenv_seam() -> bool:
    """Register ``darkwing`` in ``openenv.harbor.seams.SEAMS`` if OpenEnv is installed.

    Returns ``True`` when registered, ``False`` if ``openenv`` is not present in the current env.
    """
    try:
        from openenv.harbor import seams as oe_seams  # type: ignore[import-not-found]
    except ImportError:
        return False

    seams_table = getattr(oe_seams, "SEAMS", None)
    seam_cls = getattr(oe_seams, "Seam", None)
    if not isinstance(seams_table, dict) or seam_cls is None:
        return False

    seams_table["darkwing"] = seam_cls(
        name="darkwing",
        status="untested",
        dialect="openai_chat",
        import_path="darkwing.integrations.harbor_agent:DarkwingHarborAgent",
        kwargs=_openenv_darkwing_kwargs,
        training_kwargs={"intercept_config": {"web_fetch": False, "supports_vision": False}},
        notes=(
            "Darkwing headless CLI routed through OpenEnv capture proxy; effort/limits from "
            "OPENENV_DARKWING_EFFORT, OPENENV_DARKWING_CONTEXT_WINDOW, OPENENV_DARKWING_MAX_TOKENS, "
            "OPENENV_DARKWING_TEMPERATURE."
        ),
    )
    return True
