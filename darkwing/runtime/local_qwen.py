"""User-controlled local Qwen (llamAmpere) supervisor for standalone Darkwing.

Defaults tuned & verified on RTX 3090 24 GB (Ampere sm_86):
- With mmproj vision projector present (GPU-offloaded): `-c 131072 -ctk turbo4 -ctv turbo4 -ub 512 --mmproj <file>`
  (105.0 tok/s text, 1,399 tok/s prefill, 0.73s native GPU vision, ~6.2 GiB free VRAM).
- Without mmproj (`DARKWING_QWEN_NO_MMPROJ=1` or no projector file): `-c 163840 -ctk sjkvarn3 -ctv sjkvarn3 -ub 512`.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

import psutil

from darkwing.config import DEFAULT_QWEN_PORT, get_darkwing_home

LAB_ROOT = Path(__file__).resolve().parents[3]  # Optional parent workspace for managed local runtimes
SERVER_SM86 = LAB_ROOT / "llamAmpere" / "build-sm86" / "bin" / "llama-server.exe"
SERVER_SM89 = LAB_ROOT / "llamAmpere" / "build-sm89" / "bin" / "llama-server.exe"
SERVER = SERVER_SM86 if SERVER_SM86.is_file() else SERVER_SM89
MODEL = (
    Path.home()
    / ".lmstudio"
    / "models"
    / "huihui-ai"
    / "Huihui-Qwen3.8-27B-abliterated-GGUF"
    / "Huihui-Qwen3.8-27B-abliterated-UD-IQ4_XS.gguf"
)
PORT = DEFAULT_QWEN_PORT
QWEN_ALIAS = "huihui"


def _state_root() -> Path:
    return get_darkwing_home() / "qwen-service"


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict:
    try:
        val = json.loads(path.read_text(encoding="utf-8"))
        return val if isinstance(val, dict) else {}
    except (OSError, ValueError):
        return {}


def _listening_ports() -> set[int] | None:
    try:
        return {c.laddr.port for c in psutil.net_connections(kind="tcp")
                if c.status == psutil.CONN_LISTEN and c.laddr}
    except (OSError, psutil.Error, NotImplementedError):
        return None


def _port_busy(port: int) -> bool:
    ports = _listening_ports()
    if ports is not None:
        return port in ports
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _query_served_models(port: int, timeout: float = 1.2) -> list[str] | None:
    """Query `/v1/models` on loopback `port` and return advertised model IDs (None if endpoint unreachable)."""
    try:
        with build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{port}/v1/models", timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            data = json.load(resp)
            if isinstance(data, dict) and isinstance(data.get("data"), list):
                return [str(m.get("id")).strip() for m in data["data"] if isinstance(m, dict) and m.get("id")]
    except (OSError, ValueError, URLError):
        return None
    return None


def _matches_expected_model(served: list[str], expected: str) -> bool:
    exp = (expected or "").strip().lower()
    if not exp:
        return bool(served)
    for mid in served:
        low = mid.strip().lower()
        if low == exp or Path(low).stem == exp:
            return True
    return False


def _configured_qwen_model() -> Path:
    return Path(os.environ.get("DARKWING_QWEN_MODEL", "").strip() or MODEL)


def _healthy(port: int) -> bool:
    if not _port_busy(port):
        return False
    served = _query_served_models(port, timeout=1.0)
    # Older llama-server instances advertise the GGUF path rather than an alias.
    checkpoint = _configured_qwen_model().absolute()
    if not served or not any(mid == QWEN_ALIAS or Path(mid) == checkpoint for mid in served):
        return False
    try:
        with build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
            return json.load(resp).get("status") == "ok"
    except (OSError, ValueError, URLError):
        return False


def _same_process(pid: int, created: float) -> bool:
    try:
        proc = psutil.Process(pid)
        return proc.is_running() and abs(proc.create_time() - created) < 0.05
    except (psutil.Error, TypeError, ValueError):
        return False


def _terminate_tree(pid: int) -> bool:
    """Terminate a process tree and return True only once the root process is confirmed gone."""
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return True
    except psutil.Error:
        return not psutil.pid_exists(pid)
    try:
        children = parent.children(recursive=True)
    except psutil.Error:
        children = []
    for ch in reversed(children):
        try:
            ch.terminate()
        except psutil.Error:
            pass
    try:
        parent.terminate()
    except psutil.NoSuchProcess:
        return True
    except psutil.Error:
        pass
    _, alive = psutil.wait_procs([*children, parent], timeout=5)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass
    if alive:
        _, alive = psutil.wait_procs(alive, timeout=3)
    return not any(p.pid == pid for p in alive) and not psutil.pid_exists(pid)


@contextmanager
def _start_lock(state_root: Path):
    state_root.mkdir(parents=True, exist_ok=True)
    with (state_root / "start.lock").open("a+b") as stream:
        deadline = time.monotonic() + 5.0
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Could not acquire local engine lock.")
                    time.sleep(0.05)
            try:
                yield
            finally:
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Could not acquire local engine lock.")
                    time.sleep(0.05)
            try:
                yield
            finally:
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


def _env_int(name: str, default: int, *, minimum: int = 0) -> str:
    raw = os.environ.get(name, "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= minimum:
                return str(val)
        except ValueError:
            pass
    return str(default)


def find_mmproj(model_path: Path = MODEL) -> Path | None:
    if os.environ.get("DARKWING_QWEN_NO_MMPROJ", "").strip().lower() in ("1", "true", "yes"):
        return None
    override = os.environ.get("DARKWING_QWEN_MMPROJ", "").strip()
    if override:
        p = Path(override)
        return p if p.is_file() else None
    if model_path.parent.is_dir():
        candidates = sorted(model_path.parent.glob("*mmproj*.gguf"))
        if candidates:
            return candidates[0]
    return None


def build_server_command(port: int = PORT) -> list[str]:
    model_path = _configured_qwen_model()
    server_override = os.environ.get("DARKWING_LLAMA_SERVER", "").strip()
    server_path = Path(server_override) if server_override else SERVER

    mmproj = find_mmproj(model_path)
    default_ctx = 131072 if mmproj is not None else 163840
    default_kv = "turbo4" if mmproj is not None else "sjkvarn3"
    ctx = _env_int("DARKWING_QWEN_CTX", default_ctx, minimum=4096)
    batch = _env_int("DARKWING_QWEN_BATCH", 2048, minimum=128)
    ubatch = _env_int("DARKWING_QWEN_UBATCH", 512, minimum=32)
    cache_ram = _env_int("DARKWING_QWEN_CACHE_RAM", 0, minimum=0)
    spec_max = _env_int("DARKWING_QWEN_SPEC_MAX", 6, minimum=1)
    kv_type = os.environ.get("DARKWING_QWEN_KV_TYPE", "").strip() or default_kv
    spec_type = os.environ.get("DARKWING_QWEN_SPEC_TYPE", "").strip() or "draft-mtp-adaptive"

    cmd = [
        str(server_path),
        "-m", str(model_path),
        "--alias", QWEN_ALIAS,
        "-c", ctx,
        "-ngl", "99",
        "-fa", "on",
        "-ctk", kv_type,
        "-ctv", kv_type,
        "-b", batch,
        "-ub", ubatch,
        "-t", "8",
        "--parallel", "1",
        "--fit", "off",
        "--jinja",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--cache-ram", cache_ram,
        "--no-cache-disk",
        "--spec-type", spec_type,
        "--spec-draft-n-max", spec_max,
        "--spec-draft-p-min", "0",
        "--cache-type-s", "q8_0",
        "--spec-draft-window", "8192",
        "--ctx-checkpoints", "24",
        "--checkpoint-min-step", "4096",
        "--no-context-shift",
        "--reasoning", "auto",
        "--reasoning-budget", _env_int("DARKWING_QWEN_REASONING_BUDGET", 1024, minimum=-1),
    ]
    if mmproj is not None:
        cmd.extend(["--mmproj", str(mmproj)])
        if os.environ.get("DARKWING_QWEN_MMPROJ_CPU", "").strip().lower() in ("1", "true", "yes"):
            cmd.append("--no-mmproj-offload")
    return cmd


class _BaseLocalControl:
    """Shared process-ownership supervisor for local RTX 3090 inference servers."""

    backend_name: str = ""
    display_name: str = "Local Server"
    exit_label: str = "Server"
    log_filename: str = "server.log"
    default_timeout: float = 120.0
    poll_interval: float = 0.5
    include_backend_in_status: bool = True

    def __init__(self, port: int, state_root: Path) -> None:
        self.port = int(port)
        self.state_root = state_root

    def _is_healthy(self) -> bool:
        raise NotImplementedError

    def _build_command(self) -> list[str]:
        raise NotImplementedError

    def _validate_command(self, cmd: list[str]) -> str | None:
        raise NotImplementedError

    def _spawn_cwd(self, cmd: list[str]) -> str:
        return str(Path(cmd[0]).parent)

    def _extra_env(self) -> dict[str, str]:
        return {}

    def _enrich_ready(self, out: dict, cmd: list[str]) -> dict:
        return out

    def _status_extra(self) -> dict:
        if self.include_backend_in_status:
            return {"backend": self.backend_name, "port": self.port}
        return {}

    def _active_record(self) -> dict | None:
        rec = _read_json(self.state_root / "active.json")
        pid = rec.get("pid")
        created = rec.get("created")
        if isinstance(pid, int) and isinstance(created, (int, float)) and _same_process(pid, created):
            return rec
        return None

    def status(self, *, listening_ports: set[int] | None = None) -> dict:
        extra = self._status_extra()
        rec = self._active_record()
        if listening_ports is not None and self.port not in listening_ports and rec is None:
            return {"state": "off", "owned": False, **extra}
        if rec is None:
            if self._is_healthy():
                return {"state": "ready", "owned": False, **extra}
            if _port_busy(self.port):
                served = _query_served_models(self.port, timeout=0.6)
                out: dict = {"state": "occupied", "owned": False, **extra}
                if served is not None:
                    out["served_models"] = served
                return out
            return {"state": "off", "owned": False, **extra}
        return {
            "state": "ready" if self._is_healthy() else "loading",
            "owned": True,
            "pid": rec["pid"],
            "instance_id": rec.get("instance_id"),
            **extra,
        }

    def start(self, *, wait: bool = False, timeout: float | None = None) -> dict:
        eff_timeout = self.default_timeout if timeout is None else float(timeout)
        launch = self._start_if_off()
        if not wait or launch["state"] != "loading":
            return launch
        try:
            ready = self.wait_ready(timeout=eff_timeout)
        except BaseException:
            self.stop_if_started(launch)
            raise
        if ready["state"] != "ready":
            self.stop_if_started(launch)
        ready["started_by_call"] = bool(
            launch.get("started_by_call")
            and ready.get("instance_id") == launch["instance_id"]
            and ready["state"] == "ready"
        )
        return ready

    def _start_if_off(self) -> dict:
        with _start_lock(self.state_root):
            cur = self.status()
            if cur["state"] != "off":
                return cur

            cmd = self._build_command()
            err = self._validate_command(cmd)
            if err is not None:
                return {"state": "failed", "owned": False, "detail": err}

            inst_dir = self.state_root / "instances" / uuid4().hex
            inst_dir.mkdir(parents=True, exist_ok=True)
            log_path = inst_dir / self.log_filename

            env = os.environ.copy()
            env["PATH"] = os.pathsep.join((
                str(LAB_ROOT / "cuda" / "bin" / "x64"),
                str(LAB_ROOT / "cuda" / "bin"),
                env.get("PATH", ""),
            ))
            env.update(self._extra_env())

            log_fh = log_path.open("ab")
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=self._spawn_cwd(cmd),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            finally:
                log_fh.close()

            try:
                created = psutil.Process(proc.pid).create_time()
            except psutil.Error:
                return {"state": "failed", "owned": False, "detail": f"{self.exit_label} exited immediately"}

            _atomic_json(
                self.state_root / "active.json",
                {"pid": proc.pid, "created": created, "log": str(log_path), "cmd": cmd, "instance_id": inst_dir.name},
            )
            return {
                "state": "loading",
                "owned": True,
                "pid": proc.pid,
                "instance_id": inst_dir.name,
                "started_by_call": True,
                **self._status_extra(),
            }

    def wait_ready(self, timeout: float | None = None) -> dict:
        eff_timeout = self.default_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + eff_timeout
        while time.monotonic() < deadline:
            st = self.status()
            if st["state"] == "ready":
                return st
            if st["state"] in ("off", "failed"):
                return {"state": "failed", "owned": False, "detail": f"{self.exit_label} exited during startup"}
            time.sleep(self.poll_interval)
        return {"state": "failed", "owned": True, "detail": f"Timed out after {eff_timeout}s ({self.display_name})"}

    def ensure_running(self, *, start_if_stopped: bool = True, timeout: float | None = None) -> dict:
        """Return ready status dict (including ``base_url``), starting the server if requested."""
        eff_timeout = self.default_timeout if timeout is None else float(timeout)
        st = self.status()
        if st["state"] == "off" and start_if_stopped:
            st = self.start(wait=True, timeout=eff_timeout)
        elif st["state"] == "loading":
            st = self.wait_ready(timeout=eff_timeout)
        if st.get("state") != "ready":
            raise RuntimeError(f"{self.display_name} failed to become ready: {st}")
        cmd = self._build_command()
        out = dict(st)
        out.setdefault("started_by_call", False)
        out["base_url"] = f"http://127.0.0.1:{self.port}/v1"
        out["backend"] = self.backend_name
        return self._enrich_ready(out, cmd)

    def stop_if_started(self, launch: dict, timeout: float = 20.0) -> dict:
        """Release only the same process launched by the caller that holds this receipt."""
        instance = launch.get("instance_id")
        if not launch.get("started_by_call") or not instance:
            return self.status()
        return self.stop(timeout=timeout, expected_instance=instance)

    def stop(self, timeout: float = 20.0, *, expected_instance: str | None = None) -> dict:
        with _start_lock(self.state_root):
            rec = self._active_record()
            if expected_instance is not None and (rec is None or rec.get("instance_id") != expected_instance):
                return self.status()
            if rec is not None:
                _terminate_tree(rec["pid"])
            deadline = time.monotonic() + float(timeout)
            while time.monotonic() < deadline:
                proc_alive = rec is not None and _same_process(rec["pid"], rec["created"])
                if not proc_alive and not _port_busy(self.port):
                    break
                time.sleep(0.2)
            proc_still_alive = rec is not None and _same_process(rec["pid"], rec["created"])
            if not proc_still_alive:
                active_path = self.state_root / "active.json"
                try:
                    active_path.unlink(missing_ok=True)
                except OSError:
                    pass
            return self.status()


class QwenControl(_BaseLocalControl):
    """Own and cleanly manage the local llama-server instance."""

    backend_name = "qwen"
    display_name = "Local Qwen"
    exit_label = "llama-server"
    log_filename = "server.log"
    default_timeout = 120.0
    poll_interval = 0.3
    include_backend_in_status = False

    def __init__(self, port: int = PORT, state_root: Path | None = None) -> None:
        super().__init__(port=port, state_root=state_root or _state_root())

    def _is_healthy(self) -> bool:
        return _healthy(self.port)

    def _build_command(self) -> list[str]:
        return build_server_command(self.port)

    def _validate_command(self, cmd: list[str]) -> str | None:
        if not Path(cmd[0]).is_file():
            return f"llama-server not found: {cmd[0]}"
        if not Path(cmd[2]).is_file():
            return f"Model GGUF not found: {cmd[2]}"
        return None

    def _extra_env(self) -> dict[str, str]:
        return {"LLAMA_MTP_DRAFT_COMPUTE_LEAN": "1"}

    def _enrich_ready(self, out: dict, cmd: list[str]) -> dict:
        out["model"] = QWEN_ALIAS
        out["vision_enabled"] = "--mmproj" in cmd
        out["n_ctx"] = int(cmd[cmd.index("-c") + 1]) if "-c" in cmd else 131072
        out["kv_cache"] = cmd[cmd.index("-ctk") + 1] if "-ctk" in cmd else "turbo4"
        return out


STRATA_PORT = int(os.environ.get("DARKWING_STRATA_PORT", "8080") or 8080)
STRATA_MODEL = os.environ.get("DARKWING_STRATA_MODEL", "qwen3.8-flash-next-iq3_xxs").strip() or "qwen3.8-flash-next-iq3_xxs"
STRATA_DIR = LAB_ROOT / "Strata"
STRATA_PYTHON = LAB_ROOT / ".venv" / "Scripts" / "python.exe"
STRATA_SERVER = STRATA_DIR / "serve" / "server.py"
STRATA_CONFIG = STRATA_DIR / "strata-flash-iq3_xxs.json"


def _strata_state_root() -> Path:
    return get_darkwing_home() / "strata-service"


def _strata_healthy(port: int, expected_model: str = STRATA_MODEL) -> bool:
    if not _port_busy(port):
        return False
    served = _query_served_models(port, timeout=1.2)
    if not served or not _matches_expected_model(served, expected_model):
        return False
    return True


def build_strata_command(port: int = STRATA_PORT) -> list[str]:
    py = Path(os.environ.get("DARKWING_STRATA_PYTHON", "").strip() or str(STRATA_PYTHON))
    srv = Path(os.environ.get("DARKWING_STRATA_SERVER", "").strip() or str(STRATA_SERVER))
    cfg = Path(os.environ.get("DARKWING_STRATA_CONFIG", "").strip() or str(STRATA_CONFIG))
    return [
        str(py),
        str(srv),
        "--engine", "strata",
        "--config", str(cfg),
        "--port", str(port),
    ]


class StrataControl(_BaseLocalControl):
    """Own and cleanly manage the local Strata Flash 125B server instance."""

    backend_name = "strata"
    display_name = "Local Strata Flash"
    exit_label = "Strata server"
    log_filename = "strata.log"
    default_timeout = 180.0
    poll_interval = 0.5

    def __init__(self, port: int = STRATA_PORT, state_root: Path | None = None) -> None:
        super().__init__(port=port, state_root=state_root or _strata_state_root())

    def _is_healthy(self) -> bool:
        return _strata_healthy(self.port, expected_model=STRATA_MODEL)

    def _build_command(self) -> list[str]:
        return build_strata_command(self.port)

    def _validate_command(self, cmd: list[str]) -> str | None:
        if not Path(cmd[0]).is_file():
            return f"Strata Python not found: {cmd[0]}"
        if not Path(cmd[1]).is_file():
            return f"Strata server.py not found: {cmd[1]}"
        if len(cmd) > 5 and not Path(cmd[5]).is_file():
            return f"Strata config not found: {cmd[5]}"
        return None

    def _spawn_cwd(self, cmd: list[str]) -> str:
        return str(STRATA_DIR if STRATA_DIR.is_dir() else Path(cmd[1]).parent)

    def _enrich_ready(self, out: dict, cmd: list[str]) -> dict:
        out["model"] = STRATA_MODEL
        out["n_ctx"] = 65536
        cfg_data = _read_json(Path(cmd[5])) if len(cmd) > 5 else {}
        out["vision_enabled"] = bool(isinstance(cfg_data.get("vision"), dict) and cfg_data["vision"].get("mmproj"))
        return out


QWEN4_PORT = int(os.environ.get("DARKWING_QWEN4_PORT", "8084") or 8084)
_QWEN4_V0229_DIR = LAB_ROOT / "Strata-v0.2.29"
_QWEN4_SWIFT_MINIPLUS_CFG = _QWEN4_V0229_DIR / "strata-v0229-swift-miniplus-dflash2.json"
_QWEN4_XS_CFG = _QWEN4_V0229_DIR / "strata-v0229-iq4xs-dflash2.json"
_QWEN4_V0229_DF2_CFG = _QWEN4_V0229_DIR / "strata-v0229-q4kxl-dflash2.json"
_QWEN4_V0229_MTP_CFG = _QWEN4_V0229_DIR / "strata-v0229-q4kxl-mtp1207.json"
_QWEN4_V0228_DIR = LAB_ROOT / "Strata-v0.2.28"
_QWEN4_V0228_Q4KXL_CFG = _QWEN4_V0228_DIR / "strata-qwen4-35b-a3b-abliterated-q4kxl.json"
_QWEN4_V0226_DIR = LAB_ROOT / "Strata-v0.2.26"
_QWEN4_LEGACY_DIR = LAB_ROOT / "Strata-qwen4"
if _QWEN4_SWIFT_MINIPLUS_CFG.is_file():
    QWEN4_DIR = _QWEN4_V0229_DIR
    QWEN4_CONFIG = _QWEN4_SWIFT_MINIPLUS_CFG
elif _QWEN4_XS_CFG.is_file():
    QWEN4_DIR = _QWEN4_V0229_DIR
    QWEN4_CONFIG = _QWEN4_XS_CFG
elif _QWEN4_V0229_DF2_CFG.is_file():
    QWEN4_DIR = _QWEN4_V0229_DIR
    QWEN4_CONFIG = _QWEN4_V0229_DF2_CFG
elif _QWEN4_V0229_MTP_CFG.is_file():
    QWEN4_DIR = _QWEN4_V0229_DIR
    QWEN4_CONFIG = _QWEN4_V0229_MTP_CFG
elif _QWEN4_V0228_Q4KXL_CFG.is_file():
    QWEN4_DIR = _QWEN4_V0228_DIR
    QWEN4_CONFIG = _QWEN4_V0228_Q4KXL_CFG
elif (_QWEN4_V0226_DIR / "strata-qwen4-35b-a3b.json").is_file():
    QWEN4_DIR = _QWEN4_V0226_DIR
    QWEN4_CONFIG = _QWEN4_V0226_DIR / "strata-qwen4-35b-a3b.json"
else:
    QWEN4_DIR = _QWEN4_LEGACY_DIR
    QWEN4_CONFIG = _QWEN4_LEGACY_DIR / "strata-qwen4-35b-a3b.json"

if _config_override := os.environ.get("DARKWING_QWEN4_CONFIG", "").strip():
    QWEN4_CONFIG = Path(_config_override)
_QWEN4_CFG_MODEL = str(_read_json(QWEN4_CONFIG).get("model_name") or "").strip() if QWEN4_CONFIG.is_file() else ""
QWEN4_MODEL = (
    os.environ.get("DARKWING_QWEN4_MODEL", "").strip()
    or _QWEN4_CFG_MODEL
    or "qwen4-35b-a3b-ud-iq4_xs"
)
QWEN4_PYTHON = LAB_ROOT / ".venv" / "Scripts" / "python.exe"
_QWEN4_SERVER_CANDIDATES = (
    QWEN4_DIR / "control" / "serve" / "server.py",
    QWEN4_DIR / "repo" / "terminal" / "serve" / "server.py",
    QWEN4_DIR / "terminal" / "serve" / "server.py",
    _QWEN4_V0226_DIR / "repo" / "terminal" / "serve" / "server.py",
    _QWEN4_LEGACY_DIR / "terminal" / "serve" / "server.py",
)
QWEN4_SERVER = next((p for p in _QWEN4_SERVER_CANDIDATES if p.is_file()), _QWEN4_SERVER_CANDIDATES[0])

# Keep custom servers and non-DFlash2 fallbacks on their own defaults.
QWEN4_PREFIX_TARGET = (
    (QWEN4_MODEL, QWEN4_PORT)
    if QWEN4_CONFIG in (_QWEN4_SWIFT_MINIPLUS_CFG, _QWEN4_XS_CFG, _QWEN4_V0229_DF2_CFG)
    and QWEN4_MODEL == _QWEN4_CFG_MODEL
    and not os.environ.get("DARKWING_QWEN4_SERVER")
    and not os.environ.get("DARKWING_QWEN4_CONFIG")
    else None
)


_TUNED_XS = QWEN4_CONFIG == _QWEN4_XS_CFG and QWEN4_PREFIX_TARGET is not None


def _qwen4_state_root() -> Path:
    return get_darkwing_home() / "qwen4-service"


def _extract_strata_arg(cfg_data: dict, flag: str, default: str) -> str:
    args = cfg_data.get("args")
    if isinstance(args, list):
        for i, tok in enumerate(args):
            if str(tok) == flag and i + 1 < len(args):
                return str(args[i + 1])
    return default


def build_qwen4_command(port: int = QWEN4_PORT) -> list[str]:
    py = Path(os.environ.get("DARKWING_QWEN4_PYTHON", "").strip() or str(QWEN4_PYTHON))
    srv = Path(os.environ.get("DARKWING_QWEN4_SERVER", "").strip() or str(QWEN4_SERVER))
    cfg = Path(os.environ.get("DARKWING_QWEN4_CONFIG", "").strip() or str(QWEN4_CONFIG))
    return [
        str(py),
        str(srv),
        "--engine", "strata",
        "--config", str(cfg),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-api-key",
    ]


class Qwen4Control(_BaseLocalControl):
    """Manage the local Qwen4 server with Strata, INT8 KV and CPU vision."""

    backend_name = "qwen4"
    display_name = "Local Qwen4-35B-A3B"
    exit_label = "Qwen4-35B-A3B server"
    log_filename = "qwen4.log"
    default_timeout = 240.0
    poll_interval = 0.5

    def __init__(self, port: int = QWEN4_PORT, state_root: Path | None = None) -> None:
        super().__init__(port=port, state_root=state_root or _qwen4_state_root())

    def _is_healthy(self) -> bool:
        expected = os.environ.get("DARKWING_QWEN4_MODEL", "").strip() or QWEN4_MODEL
        return _strata_healthy(self.port, expected_model=expected)

    def _build_command(self) -> list[str]:
        return build_qwen4_command(self.port)

    def _validate_command(self, cmd: list[str]) -> str | None:
        if not Path(cmd[0]).is_file():
            return f"Qwen4 Python not found: {cmd[0]}"
        if not Path(cmd[1]).is_file():
            return f"Strata Qwen4 server.py not found: {cmd[1]}"
        if len(cmd) > 5 and not Path(cmd[5]).is_file():
            return f"Qwen4 Strata config not found: {cmd[5]}"
        return None

    def _spawn_cwd(self, cmd: list[str]) -> str:
        return str(Path(cmd[1]).parent)

    def _extra_env(self) -> dict[str, str]:
        srv = Path(os.environ.get("DARKWING_QWEN4_SERVER", "").strip() or str(QWEN4_SERVER))
        term_dir = srv.parent.parent  # .../terminal or .../control
        path_dirs = [str(d) for d in (QWEN4_DIR, QWEN4_DIR / "bin") if d.is_dir()]
        extra: dict[str, str] = {
            "PYTHONPATH": str(term_dir),
            "CUDA_VISIBLE_DEVICES": "0",
            "STRATA_ARENA_RAM_WAIT_S": os.environ.get("STRATA_ARENA_RAM_WAIT_S", "0"),
        }
        if _TUNED_XS:
            # Preallocate enough KV for mixed short/long turns without evicting XS experts.
            extra["STRATA_KV_GROW_INIT"] = os.environ.get("STRATA_KV_GROW_INIT") or "40960"
        if path_dirs:
            extra["PATH"] = os.pathsep.join((*path_dirs, os.environ.get("PATH", "")))
        return extra

    def _enrich_ready(self, out: dict, cmd: list[str]) -> dict:
        cfg_data = _read_json(Path(cmd[5])) if len(cmd) > 5 else {}
        out["model"] = str(cfg_data.get("model_name") or QWEN4_MODEL)
        out["n_ctx"] = int(_extract_strata_arg(cfg_data, "--max-context", "262144") or 262144)
        out["kv_cache"] = _extract_strata_arg(cfg_data, "--kv", "int8")
        out["max_output_tokens"] = ENGINE_SPECS["qwen4"]["max_output_tokens"]
        out["vision_enabled"] = bool(isinstance(cfg_data.get("vision"), dict) and cfg_data["vision"].get("mmproj"))
        return out


SEPPIA_PORT = int(os.environ.get("DARKWING_SEPPIA_PORT", "8085") or 8085)
_SEPPIA_EXE_V081 = LAB_ROOT / "runtimes" / "seppia-v0.8.1" / "bin" / "seppia.exe"
_SEPPIA_EXE_V064 = LAB_ROOT / "runtimes" / "seppia-v0.6.4" / "bin" / "seppia.exe"
SEPPIA_EXE = _SEPPIA_EXE_V081 if _SEPPIA_EXE_V081.is_file() else _SEPPIA_EXE_V064
SEPPIA_MODEL_PATH = (
    LAB_ROOT
    / "models"
    / "Swift-Qwen4-35B-A3B"
    / "Heretic-UD-IQ4_XS"
    / "Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS-00001-of-00002.gguf"
)
SEPPIA_DFLASH2_DIR = LAB_ROOT / "models" / "qwen4-35b-a3b" / "DFlash2-hf"
SEPPIA_MMPROJ = LAB_ROOT / "models" / "qwen4-35b-a3b" / "mmproj-F16.gguf"
SEPPIA_ALIAS = (
    os.environ.get("DARKWING_SEPPIA_MODEL", "").strip()
    or "swift-qwen4-35b-a3b-heretic-ud-iq4_xs"
)


def _resolve_seppia_exe() -> Path:
    env_bin = os.environ.get("DARKWING_SEPPIA_EXE", "").strip()
    if env_bin:
        return Path(env_bin)
    return SEPPIA_EXE


def _resolve_seppia_model() -> Path:
    env_m = os.environ.get("DARKWING_SEPPIA_MODEL_PATH", "").strip()
    if env_m:
        return Path(env_m)
    return SEPPIA_MODEL_PATH


def _resolve_seppia_drafter() -> Path | None:
    env_d = os.environ.get("DARKWING_SEPPIA_DRAFTER_PATH", "").strip()
    p = Path(env_d) if env_d else SEPPIA_DFLASH2_DIR
    return p if p.is_dir() else None


def _resolve_seppia_mmproj() -> Path | None:
    if os.environ.get("DARKWING_SEPPIA_NO_VISION", "").strip().lower() in ("1", "true", "yes"):
        return None
    env_mm = os.environ.get("DARKWING_SEPPIA_MMPROJ_PATH", "").strip()
    p = Path(env_mm) if env_mm else SEPPIA_MMPROJ
    return p if p.is_file() else None


def _is_seppia_legacy_v06(exe: Path) -> bool:
    return "v0.6." in str(exe).lower()


def build_seppia_command(port: int = SEPPIA_PORT) -> list[str]:
    exe = _resolve_seppia_exe()
    mdl = _resolve_seppia_model()
    drafter_dir = _resolve_seppia_drafter()
    mmproj = _resolve_seppia_mmproj()
    legacy = _is_seppia_legacy_v06(exe)
    alias = os.environ.get("DARKWING_SEPPIA_MODEL", SEPPIA_ALIAS).strip() or SEPPIA_ALIAS
    default_ctx = 262144 if legacy else 393216
    ctx = _env_int("DARKWING_SEPPIA_CTX", default_ctx, minimum=16384)
    default_vram = "22gb" if legacy else "auto"
    vram_budget = os.environ.get("DARKWING_SEPPIA_VRAM_BUDGET", default_vram).strip() or default_vram
    kv_host_budget = os.environ.get("DARKWING_SEPPIA_KV_HOST_BUDGET", "1gb").strip() or "1gb"
    default_kv = "int8" if legacy else "seal3"
    kv_fmt = os.environ.get("DARKWING_SEPPIA_KV", default_kv).strip() or default_kv
    vis_fmt = os.environ.get("DARKWING_SEPPIA_VISION_QUANT", "int8").strip() or "int8"
    quant_parts = [f"kv={kv_fmt}"]
    if not legacy and drafter_dir is not None:
        draft_fmt = os.environ.get("DARKWING_SEPPIA_DRAFTER_QUANT", "int8").strip() or "int8"
        quant_parts.append(f"drafter={draft_fmt}")
    if mmproj is not None:
        quant_parts.append(f"vision={vis_fmt}")
    quant_spec = ",".join(quant_parts)
    cmd = [
        str(exe),
        "serve",
        str(mdl),
        "--quant", quant_spec,
        "--embed-host",
        "--vram-budget", vram_budget,
        "--kv-host-budget", kv_host_budget,
        "--ctx", ctx,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--model-id", alias,
    ]
    if not legacy:
        moe_host = os.environ.get("DARKWING_SEPPIA_MOE_HOST_BUDGET", "auto").strip() or "auto"
        ple_io = os.environ.get("DARKWING_SEPPIA_PLE_IO", "mmap").strip() or "mmap"
        cmd.extend(["--moe-host-budget", moe_host, "--ple-io", ple_io])
    if drafter_dir is not None:
        cmd.extend(["--drafter", "dflash2", "--drafter-path", str(drafter_dir)])
    else:
        cmd.extend(["--drafter", "mtp"])
    if mmproj is not None:
        vis_mode = os.environ.get("DARKWING_SEPPIA_VISION_MODE", "dynamic").strip().lower() or "dynamic"
        if legacy or vis_mode == "resident":
            cmd.extend(["--vision", str(mmproj)])
        else:
            cmd.extend(["--vision", vis_mode, "--vision-path", str(mmproj)])
    return cmd


class SeppiaControl(_BaseLocalControl):
    """Manage local Seppia C++20/CUDA Qwen4-35B-A3B (Swift Heretic UD-IQ4_XS + DFlash2 + W4A8 Vision)."""

    backend_name = "seppia"
    display_name = "Seppia Qwen4-35B-A3B (Swift Heretic IQ4_XS)"
    exit_label = "seppia"
    log_filename = "seppia.log"
    default_timeout = 120.0
    poll_interval = 0.4

    def __init__(self, port: int = SEPPIA_PORT, state_root: Path | None = None) -> None:
        super().__init__(port=port, state_root=state_root or (get_darkwing_home() / "seppia-service"))

    def is_installed(self) -> bool:
        return _resolve_seppia_exe().is_file() and _resolve_seppia_model().is_file()

    def _is_healthy(self) -> bool:
        if not _port_busy(self.port):
            return False
        served = _query_served_models(self.port, timeout=1.0)
        if not served:
            return False
        want = os.environ.get("DARKWING_SEPPIA_MODEL", SEPPIA_ALIAS).strip() or SEPPIA_ALIAS
        if not (want in served or any("qwen4" in m.lower() for m in served)):
            return False
        try:
            with build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{self.port}/health", timeout=1.0) as resp:
                return json.load(resp).get("status") == "ok"
        except (OSError, ValueError, URLError):
            return False

    def _build_command(self) -> list[str]:
        return build_seppia_command(self.port)

    def _validate_command(self, cmd: list[str]) -> str | None:
        exe = _resolve_seppia_exe()
        mdl = _resolve_seppia_model()
        if not exe.is_file():
            return f"Seppia binary not found: {exe}"
        if not mdl.is_file():
            return f"Seppia model GGUF not found: {mdl}"
        return None

    def _spawn_cwd(self, cmd: list[str]) -> str:
        return str(Path(cmd[0]).parent)

    def _enrich_ready(self, out: dict, cmd: list[str]) -> dict:
        legacy = _is_seppia_legacy_v06(_resolve_seppia_exe())
        default_ctx = 262144 if legacy else 393216
        default_kv = "int8" if legacy else "seal3"
        out["model"] = os.environ.get("DARKWING_SEPPIA_MODEL", SEPPIA_ALIAS).strip() or SEPPIA_ALIAS
        out["n_ctx"] = int(_env_int("DARKWING_SEPPIA_CTX", default_ctx, minimum=16384))
        out["kv_cache"] = os.environ.get("DARKWING_SEPPIA_KV", default_kv).strip() or default_kv
        out["max_output_tokens"] = ENGINE_SPECS["seppia"]["max_output_tokens"]
        out["vision_enabled"] = _resolve_seppia_mmproj() is not None
        return out


QWEN35_PORT = 8086
QWEN35_ALIAS = "qwen3.5-9b-ud-q4_k_xl"
QWEN35_SERVER = (
    LAB_ROOT
    / "llamAmpere-v0.8.1.2"
    / "llamampere-v0.8.1.2-windows-x86_64-cuda12-server"
    / "llama-server.exe"
)
QWEN35_MODEL = LAB_ROOT / "models" / "qwen3.5-9b" / "Qwen3.5-9B-UD-Q4_K_XL.gguf"
QWEN35_MMPROJ = LAB_ROOT / "models" / "qwen3.5-9b" / "mmproj-F16.gguf"


def _resolve_qwen35_server() -> Path:
    env_bin = os.environ.get("DARKWING_QWEN35_SERVER", "").strip()
    if env_bin:
        return Path(env_bin)
    if QWEN35_SERVER.is_file():
        return QWEN35_SERVER
    return SERVER


def _resolve_qwen35_model() -> Path:
    env_m = os.environ.get("DARKWING_QWEN35_MODEL_PATH", "").strip()
    if env_m:
        return Path(env_m)
    return QWEN35_MODEL


def _resolve_qwen35_mmproj() -> Path | None:
    if os.environ.get("DARKWING_QWEN35_NO_VISION", "").strip().lower() in ("1", "true", "yes"):
        return None
    env_mm = os.environ.get("DARKWING_QWEN35_MMPROJ_PATH", "").strip()
    p = Path(env_mm) if env_mm else QWEN35_MMPROJ
    return p if p.is_file() else None


class Qwen35Control(_BaseLocalControl):
    """Lightweight local Qwen3.5-9B (UD-Q4_K_XL + mmproj-F16, ~8 GB VRAM, 32K q8_0 KV) controller."""

    backend_name = "qwen35"
    display_name = "Qwen3.5-9B (32K + Vision)"
    exit_label = "llama-server (Qwen3.5-9B)"
    log_filename = "llama-qwen35.log"
    default_timeout = 90.0

    def __init__(self, port: int = QWEN35_PORT, state_root: Path | None = None) -> None:
        super().__init__(port, state_root or (get_darkwing_home() / "qwen35-server"))

    def is_installed(self) -> bool:
        return _resolve_qwen35_server().is_file() and _resolve_qwen35_model().is_file()

    def _is_healthy(self) -> bool:
        if not _port_busy(self.port):
            return False
        served = _query_served_models(self.port, timeout=1.0)
        if not served:
            return False
        want = os.environ.get("DARKWING_QWEN35_ALIAS", QWEN35_ALIAS).strip() or QWEN35_ALIAS
        return want in served or any("qwen3.5" in m.lower() for m in served)

    def _build_command(self) -> list[str]:
        srv = _resolve_qwen35_server()
        mdl = _resolve_qwen35_model()
        mmproj = _resolve_qwen35_mmproj()
        alias = os.environ.get("DARKWING_QWEN35_ALIAS", QWEN35_ALIAS).strip() or QWEN35_ALIAS
        ctx = _env_int("DARKWING_QWEN35_CTX", 32768, minimum=4096)
        cmd = [
            str(srv),
            "-m", str(mdl),
            "--alias", alias,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-ngl", "99",
            "-c", ctx,
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-fa", "on",
            "--jinja",
            "-np", "1",
        ]
        if mmproj is not None:
            cmd.extend(["--mmproj", str(mmproj)])
        return cmd

    def _validate_command(self, cmd: list[str]) -> str | None:
        srv = _resolve_qwen35_server()
        mdl = _resolve_qwen35_model()
        if not srv.is_file():
            return f"Missing llama-server binary: {srv}"
        if not mdl.is_file():
            return f"Missing Qwen3.5-9B GGUF: {mdl}"
        return None

    def _enrich_ready(self, out: dict, cmd: list[str]) -> dict:
        out["model"] = os.environ.get("DARKWING_QWEN35_ALIAS", QWEN35_ALIAS).strip() or QWEN35_ALIAS
        out["n_ctx"] = int(_env_int("DARKWING_QWEN35_CTX", 32768, minimum=4096))
        out["kv_cache"] = "q8_0"
        out["max_output_tokens"] = 8192
        out["vision_enabled"] = _resolve_qwen35_mmproj() is not None
        return out


GLIMMER_PORT = int(os.environ.get("DARKWING_GLIMMER_PORT", "8087") or 8087)
GLIMMER_ALIAS = (
    os.environ.get("DARKWING_GLIMMER_MODEL", "").strip()
    or "muse-glimmer-1.5-30b"
)
GLIMMER_SERVER = LAB_ROOT / "runtimes" / "llama-b13519-cuda135" / "llama-server.exe"
GLIMMER_MODEL = (
    LAB_ROOT / "models" / "Muse-Glimmer-1.5-30B" / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
)
GLIMMER_DRAFT = (
    LAB_ROOT / "models" / "Muse-Glimmer-1.5-30B" / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
)
GLIMMER_MMPROJ = (
    LAB_ROOT / "models" / "Muse-Glimmer-1.5-30B" / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
)
GLIMMER_LORA = (
    LAB_ROOT / "models" / "Muse-Glimmer-1.5-30B" / "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"
)


def _resolve_glimmer_server() -> Path:
    env_bin = os.environ.get("DARKWING_GLIMMER_SERVER", "").strip()
    if env_bin:
        return Path(env_bin)
    return GLIMMER_SERVER


def _resolve_glimmer_model() -> Path:
    env_m = os.environ.get("DARKWING_GLIMMER_MODEL_PATH", "").strip()
    if env_m:
        return Path(env_m)
    return GLIMMER_MODEL


def _resolve_glimmer_draft() -> Path | None:
    if os.environ.get("DARKWING_GLIMMER_NO_DRAFT", "").strip().lower() in ("1", "true", "yes"):
        return None
    env_d = os.environ.get("DARKWING_GLIMMER_DRAFT_PATH", "").strip()
    p = Path(env_d) if env_d else GLIMMER_DRAFT
    return p if p.is_file() else None


def _resolve_glimmer_mmproj() -> Path | None:
    if os.environ.get("DARKWING_GLIMMER_NO_VISION", "").strip().lower() in ("1", "true", "yes"):
        return None
    env_mm = os.environ.get("DARKWING_GLIMMER_MMPROJ_PATH", "").strip()
    p = Path(env_mm) if env_mm else GLIMMER_MMPROJ
    return p if p.is_file() else None


def _resolve_glimmer_lora() -> Path | None:
    raw_toggle = os.environ.get("DARKWING_GLIMMER_LORA", "1").strip().lower()
    if raw_toggle in ("0", "false", "no", "off"):
        return None
    env_l = os.environ.get("DARKWING_GLIMMER_LORA_PATH", "").strip()
    p = Path(env_l) if env_l else GLIMMER_LORA
    return p if p.is_file() else None


def build_glimmer_command(port: int = GLIMMER_PORT) -> list[str]:
    """Build verified RTX 3090 command for Meta Muse Glimmer 1.5 30B (QAT INT4 + DFlash-2 + Vision + optional LoRA)."""
    srv = _resolve_glimmer_server()
    mdl = _resolve_glimmer_model()
    draft = _resolve_glimmer_draft()
    mmproj = _resolve_glimmer_mmproj()
    lora = _resolve_glimmer_lora()
    alias = os.environ.get("DARKWING_GLIMMER_MODEL", GLIMMER_ALIAS).strip() or GLIMMER_ALIAS
    ctx = _env_int("DARKWING_GLIMMER_CTX", 131072, minimum=8192)
    kv_type = os.environ.get("DARKWING_GLIMMER_KV", "q8_0").strip() or "q8_0"
    spec_max = _env_int("DARKWING_GLIMMER_SPEC_MAX", 15, minimum=1)
    img_max_tok = _env_int("DARKWING_GLIMMER_IMAGE_MAX_TOKENS", 4096, minimum=256)
    cache_ram = _env_int("DARKWING_GLIMMER_CACHE_RAM", 0, minimum=0)
    cmd = [
        str(srv),
        "-m", str(mdl),
        "--alias", alias,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "999",
        "-c", ctx,
        "-ctk", kv_type,
        "-ctv", kv_type,
        "-fa", "on",
        "--jinja",
        "-np", "1",
        "--cache-ram", cache_ram,
    ]
    if draft is not None:
        cmd.extend([
            "--model-draft", str(draft),
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", spec_max,
            "-ngld", "999",
        ])
    if mmproj is not None:
        cmd.extend(["--mmproj", str(mmproj), "--image-max-tokens", img_max_tok])
        if os.environ.get("DARKWING_GLIMMER_MMPROJ_CPU", "").strip().lower() in ("1", "true", "yes"):
            cmd.append("--no-mmproj-offload")
    if lora is not None:
        cmd.extend(["--lora", str(lora)])
    return cmd


class GlimmerControl(_BaseLocalControl):
    """Manage local Meta Muse Glimmer 1.5 30B (QAT INT4 + DFlash-2 + GPU INT4 Vision + reversible LoRA)."""

    backend_name = "glimmer"
    display_name = "Meta Muse Glimmer 1.5 30B (INT4 + DFlash-2)"
    exit_label = "llama-server (Muse Glimmer 1.5)"
    log_filename = "glimmer.log"
    default_timeout = 120.0
    poll_interval = 0.4

    def __init__(self, port: int = GLIMMER_PORT, state_root: Path | None = None) -> None:
        super().__init__(port=port, state_root=state_root or (get_darkwing_home() / "glimmer-service"))

    def is_installed(self) -> bool:
        return _resolve_glimmer_server().is_file() and _resolve_glimmer_model().is_file()

    def _is_healthy(self) -> bool:
        if not _port_busy(self.port):
            return False
        served = _query_served_models(self.port, timeout=1.0)
        if not served:
            return False
        want = os.environ.get("DARKWING_GLIMMER_MODEL", GLIMMER_ALIAS).strip() or GLIMMER_ALIAS
        if not (want in served or any(("glimmer" in m.lower() or "muse" in m.lower()) for m in served)):
            return False
        try:
            with build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{self.port}/health", timeout=1.0) as resp:
                return json.load(resp).get("status") == "ok"
        except (OSError, ValueError, URLError):
            return False

    def _build_command(self) -> list[str]:
        return build_glimmer_command(self.port)

    def _validate_command(self, cmd: list[str]) -> str | None:
        srv = _resolve_glimmer_server()
        mdl = _resolve_glimmer_model()
        if not srv.is_file():
            return f"Glimmer llama-server not found: {srv}"
        if not mdl.is_file():
            return f"Muse Glimmer 1.5 GGUF not found: {mdl}"
        return None

    def _spawn_cwd(self, cmd: list[str]) -> str:
        return str(Path(cmd[0]).parent)

    def _enrich_ready(self, out: dict, cmd: list[str]) -> dict:
        out["model"] = os.environ.get("DARKWING_GLIMMER_MODEL", GLIMMER_ALIAS).strip() or GLIMMER_ALIAS
        out["n_ctx"] = int(_env_int("DARKWING_GLIMMER_CTX", 131072, minimum=8192))
        out["kv_cache"] = os.environ.get("DARKWING_GLIMMER_KV", "q8_0").strip() or "q8_0"
        out["max_output_tokens"] = ENGINE_SPECS["glimmer"]["max_output_tokens"]
        out["vision_enabled"] = "--mmproj" in cmd
        out["lora_enabled"] = "--lora" in cmd
        return out


ENGINE_SPECS: dict[str, dict[str, object]] = {
    "seppia": {
        "key": "seppia",
        "provider": "seppia",
        "label": "Qwen4 35B · Seppia Swift Heretic",
        "short": "Seppia Qwen4",
        "model": SEPPIA_ALIAS,
        "port": SEPPIA_PORT,
        "context_length": 262144 if _is_seppia_legacy_v06(SEPPIA_EXE) else 393216,
        "max_output_tokens": 32768,
        "thinking_effort": None,
        "kv": "int8" if _is_seppia_legacy_v06(SEPPIA_EXE) else "seal3",
        "speed": "~270–630 tok/s",
        "note": (
            "256K KV · Seppia v0.6.4 DFlash2 · CUDA INT8 Vision · Swift Heretic UD-IQ4_XS + Q8_0 PLE"
            if _is_seppia_legacy_v06(SEPPIA_EXE)
            else "384K seal3 KV · Seppia v0.8.1 DFlash2 · Dynamic INT8 Vision · Swift Heretic UD-IQ4_XS + Q8_0 PLE"
        ),
    },
    "glimmer": {
        "key": "glimmer",
        "provider": "llamacpp",
        "label": "Muse Glimmer 1.5 30B · INT4 + DFlash-2",
        "short": "Glimmer 1.5 30B",
        "model": GLIMMER_ALIAS,
        "port": GLIMMER_PORT,
        "context_length": 131072,
        "max_output_tokens": 32768,
        "thinking_effort": None,
        "kv": "q8_0",
        "speed": "~160–325 tok/s",
        "note": "128K q8_0 KV · llama.cpp b13519 DFlash-2 · GPU INT4 Vision · Reversible LoRA · ~22 GB VRAM",
    },
    "qwen4": {
        "key": "qwen4",
        "provider": "strata",
        "label": "Qwen4 35B-A3B · IQ4_XS" if _TUNED_XS else "Qwen4 35B-A3B · Strata",
        "short": "Strata Qwen4",
        "model": QWEN4_MODEL,
        "port": QWEN4_PORT,
        "context_length": 262144,
        "max_output_tokens": 16384 if _TUNED_XS else 32768,
        "thinking_effort": "xhigh" if _TUNED_XS else None,
        "kv": "int8",
        "speed": "~255–350 tok/s",
        "note": "256K int8 KV · Strata v0.2.29 DFlash2 · Swift MiniPlus V3 · ~18 GB VRAM",
    },
    "qwen35": {
        "key": "qwen35",
        "provider": "llamacpp",
        "label": "Qwen3.5 9B",
        "short": "Qwen3.5 9B",
        "model": QWEN35_ALIAS,
        "port": QWEN35_PORT,
        "context_length": 32768,
        "max_output_tokens": 8192,
        "kv": "q8_0",
        "speed": "~118 tok/s",
        "note": "32K q8_0 KV · ~8 GB VRAM · Native Vision · Gaming-friendly",
    },
    "qwen": {
        "key": "qwen",
        "provider": "llamacpp",
        "label": "Qwen3.8 27B",
        "short": "Qwen 27B",
        "model": QWEN_ALIAS,
        "port": PORT,
        "context_length": 131072,
        "max_output_tokens": 12288,
        "kv": "turbo4",
        "speed": "~72 tok/s",
        "note": "128K turbo4 KV · GPU Vision · Low RAM (~14 GB)",
    },
    "strata": {
        "key": "strata",
        "provider": "strata",
        "label": "Flash-Next 125B",
        "short": "Flash 125B",
        "model": STRATA_MODEL,
        "port": STRATA_PORT,
        "context_length": 65536,
        "max_output_tokens": 12288,
        "kv": "k8v4",
        "speed": "~88–95 tok/s",
        "note": "64K k8v4 KV · 125B MoE · Hard algorithmic ceiling",
    },
}

ENGINE_ALIASES: dict[str, str] = {
    "seppia": "seppia",
    "swift": "seppia",
    "heretic": "seppia",
    "fast": "seppia",
    "glimmer": "glimmer",
    "muse": "glimmer",
    "glimmer15": "glimmer",
    "glimmer-1.5": "glimmer",
    "muse-glimmer": "glimmer",
    "muse-glimmer-1.5": "glimmer",
    "30b": "glimmer",
    "qwen4": "qwen4",
    "q4": "qwen4",
    "35b": "qwen4",
    "qwen4-35b": "qwen4",
    "qwen4-35b-a3b": "qwen4",
    "miniplus": "qwen4",
    "strata-qwen4": "qwen4",
    "qwen35": "qwen35",
    "qwen3.5": "qwen35",
    "qwen3.5-9b": "qwen35",
    "q35": "qwen35",
    "9b": "qwen35",
    "small": "qwen35",
    "light": "qwen35",
    "qwen": "qwen",
    "huihui": "qwen",
    "qwen27": "qwen",
    "27b": "qwen",
    "qwen3.8": "qwen",
    "strata": "strata",
    "flash": "strata",
    "flash125": "strata",
    "125b": "strata",
    "flash-next": "strata",
}

ENGINE_ORDER: tuple[str, ...] = ("seppia", "glimmer", "qwen4", "qwen35", "qwen", "strata")


def resolve_engine_key(name: str) -> str | None:
    return ENGINE_ALIASES.get((name or "").strip().lower())


def has_managed_local_engines(statuses: dict[str, dict] | None = None) -> bool:
    """Return True if any managed local GPU runtime (Seppia/Glimmer/Strata/llamAmpere) is running or installed on disk."""
    if statuses:
        for st in statuses.values():
            if isinstance(st, dict) and st.get("state") in ("ready", "loading"):
                return True
    return any(
        p.is_file()
        for p in (SEPPIA_EXE, GLIMMER_MODEL, QWEN4_CONFIG, QWEN4_SERVER, QWEN35_MODEL, STRATA_CONFIG, STRATA_SERVER, SERVER)
    )


_GPU_SWITCH_LOCK = threading.Lock()


class LocalEngineHub:
    """Single-GPU coordinator over installed local managed runtimes (VRAM mutually exclusive)."""

    def __init__(
        self,
        *,
        seppia: SeppiaControl | None = None,
        glimmer: GlimmerControl | None = None,
        qwen4: Qwen4Control | None = None,
        qwen35: Qwen35Control | None = None,
        qwen: QwenControl | None = None,
        strata: StrataControl | None = None,
        lock_root: Path | None = None,
    ) -> None:
        self.seppia = seppia or SeppiaControl()
        self.glimmer = glimmer or GlimmerControl()
        self.qwen4 = qwen4 or Qwen4Control()
        self.qwen35 = qwen35 or Qwen35Control()
        self.qwen = qwen or QwenControl()
        self.strata = strata or StrataControl()
        self._lock_root = lock_root or (get_darkwing_home() / "gpu-switch")

    def controller(self, key: str) -> _BaseLocalControl:
        resolved = resolve_engine_key(key)
        if resolved == "seppia":
            return self.seppia
        if resolved == "glimmer":
            return self.glimmer
        if resolved == "qwen4":
            return self.qwen4
        if resolved == "qwen35":
            return self.qwen35
        if resolved == "qwen":
            return self.qwen
        if resolved == "strata":
            return self.strata
        raise ValueError(f"Unknown local engine: {key!r} (expected one of: {', '.join(ENGINE_ORDER)})")

    def is_installed(self, key: str) -> bool:
        ctrl = self.controller(key)
        if hasattr(ctrl, "is_installed"):
            try:
                return bool(ctrl.is_installed())
            except Exception:
                return False
        try:
            return ctrl._validate_command(ctrl._build_command()) is None
        except Exception:
            return False

    def statuses(self) -> dict[str, dict]:
        return self.status_snapshot()[0]

    def status_snapshot(self) -> tuple[dict[str, dict], set[int] | None]:
        """Return managed states and the listening ports observed for this refresh only."""
        from concurrent.futures import ThreadPoolExecutor

        ctrls = {k: self.controller(k) for k in ENGINE_ORDER}
        # One snapshot per display refresh. Lifecycle checks remain live.
        ports = _listening_ports()
        with ThreadPoolExecutor(max_workers=len(ENGINE_ORDER)) as ex:
            futs = {
                k: ex.submit(c.status, listening_ports=ports)
                if getattr(c.status, "__func__", None) is _BaseLocalControl.status
                else ex.submit(c.status)
                for k, c in ctrls.items()
            }
            return {k: fut.result() for k, fut in futs.items()}, ports

    def catalog(self, statuses: dict[str, dict] | None = None) -> list[dict[str, object]]:
        """Return only locally installed or currently active managed engines (clean, zero phantom entries)."""
        sts = statuses if statuses is not None else self.statuses()
        items: list[dict[str, object]] = []
        for key in ENGINE_ORDER:
            st = dict(sts.get(key) or {"state": "off"})
            installed = self.is_installed(key)
            if not installed and st.get("state") not in ("ready", "loading"):
                continue
            spec = ENGINE_SPECS[key]
            items.append({
                "key": key,
                "label": str(spec["label"]),
                "short": str(spec["short"]),
                "model": str(st.get("model") or spec["model"]),
                "port": int(getattr(self.controller(key), "port", spec["port"])),
                "context_length": int(st.get("n_ctx") or spec["context_length"]),
                "kv": str(spec["kv"]),
                "speed": str(spec["speed"]),
                "note": str(spec["note"]),
                "state": str(st.get("state") or "off"),
                "owned": bool(st.get("owned", False)),
                "installed": installed,
            })
        return items

    def active_engine(self) -> tuple[str | None, dict | None]:
        sts = self.statuses()
        for key in ENGINE_ORDER:
            if sts[key].get("state") == "ready":
                return key, sts[key]
        for key in ENGINE_ORDER:
            if sts[key].get("state") == "loading":
                return key, sts[key]
        return None, None

    def stop_others(self, keep_key: str) -> None:
        keep = resolve_engine_key(keep_key)
        for key in ENGINE_ORDER:
            if key == keep:
                continue
            ctrl = self.controller(key)
            cur = ctrl.status()
            if cur.get("state") in ("ready", "loading", "occupied"):
                after = ctrl.stop()
                if not isinstance(after, dict):
                    after = ctrl.status()
                state_after = after.get("state")
                if state_after in ("ready", "loading", "occupied"):
                    port = getattr(ctrl, "port", ENGINE_SPECS[key]["port"])
                    owned = bool(after.get("owned", False))
                    owner_hint = "managed server failed to exit" if owned else "externally owned server is still running"
                    raise RuntimeError(
                        f"Cannot switch to {keep}: {key} is still {state_after} on port {port} ({owner_hint}). "
                        "Stop it first to avoid loading two local models into VRAM simultaneously."
                    )

    def switch_to(self, key: str, *, agent=None, timeout: float = 240.0) -> dict:
        resolved = resolve_engine_key(key)
        if resolved is None:
            raise ValueError(f"Unknown engine: {key!r}")
        with _GPU_SWITCH_LOCK, _start_lock(self._lock_root):
            self.stop_others(resolved)
            ctrl = self.controller(resolved)
            st = ctrl.ensure_running(start_if_stopped=True, timeout=timeout)
            spec = ENGINE_SPECS[resolved]
            port = getattr(ctrl, "port", None) or spec["port"]
            base_url = str(st.get("base_url") or f"http://127.0.0.1:{port}/v1")
            model = str(st.get("model") or spec["model"])
            n_ctx = int(st.get("n_ctx") or spec["context_length"])
            max_out = int(st.get("max_output_tokens") or spec["max_output_tokens"])
            effort = spec.get("thinking_effort") if model == spec["model"] else None
            if agent is not None:
                # Avoid carrying the managed XS default into unrelated local engines.
                previous = getattr(agent, "settings", None)
                if (_TUNED_XS and resolved != "qwen4" and getattr(previous, "model", None) == QWEN4_MODEL
                        and getattr(previous, "thinking_effort", None) == "xhigh"):
                    effort = "auto"
            out = dict(st)
            if effort:
                out["thinking_effort"] = effort
            out["engine_key"] = resolved
            out["label"] = spec["label"]
            out["base_url"] = base_url
            out["model"] = model
            out["n_ctx"] = n_ctx
            out["max_output_tokens"] = max_out
            if agent is not None:
                self.bind_agent(agent, out)
            return out

    @staticmethod
    def bind_agent(agent, launch: dict) -> None:
        """Use the running engine's capabilities on interactive and web switches."""
        agent.switch_backend(
            provider=ENGINE_SPECS[launch["engine_key"]]["provider"],
            base_url=launch["base_url"], model=launch["model"],
            context_length=launch["n_ctx"], max_output_tokens=launch["max_output_tokens"],
            thinking_effort=launch.get("thinking_effort"),
            supports_vision=launch.get("vision_enabled"),
        )

    def stop_all(self) -> dict[str, dict]:
        with _GPU_SWITCH_LOCK, _start_lock(self._lock_root):
            return {k: self.controller(k).stop() for k in ENGINE_ORDER}
