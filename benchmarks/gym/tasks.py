"""15 deterministic local eval tasks for Darkwing Gym.

Each task materializes a self-contained project in a temporary directory and
exposes an objective programmatic grader (pytest exit codes, file assertions,
tool telemetry checks, and lossless recall verification). Zero network calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Callable, Optional
from xml.etree import ElementTree


@dataclass(frozen=True)
class GradeResult:
    passed: bool
    score: float  # 0.0 .. 1.0
    details: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GymTask:
    task_id: str
    category: str
    title: str
    setup_fn: Callable[[Path], dict[str, Any]]
    prompts_fn: Callable[[dict[str, Any]], list[str]]
    grade_fn: Callable[[Path, list[dict[str, Any]], dict[str, Any]], GradeResult]
    max_iterations: int = 12
    before_turn_fn: Optional[Callable[[int, dict[str, Any]], None]] = None
    after_turn_fn: Optional[Callable[[int, dict[str, Any]], None]] = None


def _run_pytest_immutable(
    project: Path,
    eval_tests: dict[str, str],
    expected_count: int,
) -> tuple[bool, str]:
    """Run development checks from the pre-turn snapshot and count their actual results."""
    if not eval_tests:
        return False, "Missing pre-turn evaluation tests"
    with tempfile.TemporaryDirectory(prefix="dw_eval_tests_") as td:
        troot = Path(td) / "tests"
        troot.mkdir(parents=True, exist_ok=True)
        for rel, body in eval_tests.items():
            fp = troot / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(body, encoding="utf-8")
        env = os.environ.copy()
        src_dir = str((project / "src").resolve())
        env.pop("PYTEST_ADDOPTS", None)
        env.pop("PYTEST_PLUGINS", None)
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        (troot.parent / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
        cmd = [sys.executable, "-IBc",
               "import sys, pytest; sys.path.insert(0, sys.argv[1]); raise SystemExit(pytest.main(sys.argv[2:]))",
               src_dir, "-q", "--noconftest", "-c", "pytest.ini", "--junitxml=results.xml", str(troot)]
        proc = subprocess.run(cmd, cwd=td, env=env, capture_output=True, text=True, timeout=30)
        try:
            cases = ElementTree.parse(troot.parent / "results.xml").findall(".//testcase")
        except (OSError, ElementTree.ParseError):
            return False, f"Missing or unreadable pytest report (exit {proc.returncode})"
        passing = sum(all(case.find(tag) is None for tag in ("failure", "error", "skipped")) for case in cases)
        return (proc.returncode == 0 and passing == len(cases) == expected_count,
                f"{passing}/{len(cases)} passed (expected {expected_count}, exit {proc.returncode})")


def _write_pyproject(project: Path, name: str) -> None:
    (project / "src").mkdir(parents=True, exist_ok=True)
    (project / "tests").mkdir(parents=True, exist_ok=True)
    (project / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "0.1.0"\n'
        '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
        encoding="utf-8",
    )


def _all_tools_used(turn_results: list[dict[str, Any]], turn_idx: Optional[int] = None) -> list[str]:
    turns = [turn_results[turn_idx]] if turn_idx is not None and 0 <= turn_idx < len(turn_results) else turn_results
    names: list[str] = []
    for t in turns:
        names.extend(t.get("tools_used") or [])
    return names


# ── Category 1: Bug-Fix & Multi-Invariant Reasoning ──────────────────────────

def _setup_t01_cache_ledger(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "cache-ledger")
    (project / "src" / "cache_ledger.py").write_text(
        '''"""In-memory TTL + LRU cache with atomic batch writes."""
from __future__ import annotations
from collections import OrderedDict
from typing import Any, Callable, Optional


class CacheLedger:
    def __init__(self, max_size: int = 4, clock: Callable[[], float] = lambda: 0.0) -> None:
        self._max_size = max_size
        self._clock = clock
        self._data: OrderedDict[str, tuple[Any, Optional[float]]] = OrderedDict()

    def _evict_expired(self) -> None:
        now = self._clock()
        # BUG 1: uses `<` instead of `<=` so entries at exact expiry boundary survive
        expired = [k for k, (_, exp) in self._data.items() if exp is not None and exp < now]
        for k in expired:
            del self._data[k]

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        self._evict_expired()
        exp = None if ttl is None else self._clock() + ttl
        if key in self._data:
            del self._data[key]
        self._data[key] = (value, exp)
        # BUG 2: pops newest (last=True) instead of LRU oldest (last=False)
        while len(self._data) > self._max_size:
            self._data.popitem(last=True)

    def get(self, key: str, default: Any = None) -> Any:
        self._evict_expired()
        if key not in self._data:
            return default
        val, exp = self._data[key]
        # BUG 3: does not refresh LRU recency on get()
        return val

    def batch_set(self, items: list[tuple[str, Any, Optional[float]]]) -> None:
        # BUG 4: non-atomic — partial writes remain if a later key is invalid (empty string)
        for key, val, ttl in items:
            if not key or not isinstance(key, str):
                raise ValueError("Invalid key")
            self.set(key, val, ttl=ttl)
''',
        encoding="utf-8",
    )
    (project / "tests" / "test_cache_ledger.py").write_text(
        '''import pytest
from cache_ledger import CacheLedger


def test_ttl_expires_at_exact_boundary():
    now = [10.0]
    c = CacheLedger(max_size=4, clock=lambda: now[0])
    c.set("a", 1, ttl=5.0)
    now[0] = 14.9
    assert c.get("a") == 1
    now[0] = 15.0
    assert c.get("a") is None


def test_lru_evicts_least_recently_used():
    c = CacheLedger(max_size=2)
    c.set("a", 1)
    c.set("b", 2)
    assert c.get("a") == 1  # refreshes "a"
    c.set("c", 3)           # must evict "b", NOT "a" or "c"
    assert c.get("a") == 1
    assert c.get("b") is None
    assert c.get("c") == 3


def test_batch_set_is_atomic_on_error():
    c = CacheLedger(max_size=4)
    c.set("keep", "orig")
    with pytest.raises(ValueError):
        c.batch_set([("keep", "mutated", None), ("new_k", 1, None), ("", 2, None)])
    assert c.get("keep") == "orig"
    assert c.get("new_k") is None
''',
        encoding="utf-8",
    )
    return {}


def _grade_pytest_pass(expected_count: int) -> Callable[[Path, list[dict[str, Any]], dict[str, Any]], GradeResult]:
    def _grade(project: Path, _turns: list[dict[str, Any]], _ctx: dict[str, Any]) -> GradeResult:
        passed, summary = _run_pytest_immutable(project, _ctx.get("eval_tests", {}), expected_count)
        return GradeResult(passed=passed, score=1.0 if passed else 0.0, details=summary)
    return _grade


def _setup_t02_booking_engine(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "booking-engine")
    (project / "src" / "booking_engine.py").write_text(
        '''"""Resource reservation engine with half-open intervals, holds, and waitlist."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class Reservation:
    reservation_id: str
    resource: str
    user: str
    start: int
    end: int
    seats: int
    hold_until: Optional[int] = None


class BookingEngine:
    def __init__(self, capacities: dict[str, int], clock: Callable[[], int] = lambda: 0) -> None:
        self._capacities = dict(capacities)
        self._clock = clock
        self._reservations: dict[str, Reservation] = {}
        self._waitlist: list[Reservation] = []

    def _purge_expired(self) -> None:
        now = self._clock()
        # BUG 1: uses `<` instead of `<=` at exact hold boundary
        expired = [rid for rid, r in self._reservations.items() if r.hold_until is not None and r.hold_until < now]
        for rid in expired:
            del self._reservations[rid]

    def _max_concurrent_seats(self, resource: str, start: int, end: int) -> int:
        # BUG 2: sums ALL overlapping bookings instead of computing peak concurrency over [start, end)
        # BUG 3: treats touching endpoints (`r.start <= end and start <= r.end`) as overlapping!
        return sum(
            r.seats for r in self._reservations.values()
            if r.resource == resource and r.start <= end and start <= r.end
        )

    def book(
        self,
        reservation_id: str,
        resource: str,
        user: str,
        start: int,
        end: int,
        *,
        seats: int = 1,
        hold_ttl: Optional[int] = None,
        allow_waitlist: bool = False,
    ) -> str:
        self._purge_expired()
        if resource not in self._capacities or start >= end or seats <= 0:
            raise ValueError("Invalid booking parameters")
        hold_until = None if hold_ttl is None else self._clock() + hold_ttl
        res = Reservation(reservation_id, resource, user, start, end, seats, hold_until)
        if self._max_concurrent_seats(resource, start, end) + seats <= self._capacities[resource]:
            self._reservations[reservation_id] = res
            return "confirmed"
        if allow_waitlist:
            self._waitlist.append(res)
            return "waitlisted"
        raise RuntimeError("Insufficient capacity")

    def cancel(self, reservation_id: str) -> list[str]:
        self._purge_expired()
        if reservation_id not in self._reservations:
            return []
        del self._reservations[reservation_id]
        promoted: list[str] = []
        remaining: list[Reservation] = []
        for w in self._waitlist:
            if self._max_concurrent_seats(w.resource, w.start, w.end) + w.seats <= self._capacities[w.resource]:
                self._reservations[w.reservation_id] = w
                promoted.append(w.reservation_id)
            else:
                remaining.append(w)
        self._waitlist = remaining
        return promoted

    def reschedule(self, reservation_id: str, new_start: int, new_end: int) -> None:
        self._purge_expired()
        if reservation_id not in self._reservations:
            raise KeyError(reservation_id)
        old = self._reservations[reservation_id]
        if new_start >= new_end:
            raise ValueError("Invalid range")
        # BUG 4: deletes old reservation BEFORE checking capacity, losing it on failure!
        del self._reservations[reservation_id]
        if self._max_concurrent_seats(old.resource, new_start, new_end) + old.seats > self._capacities[old.resource]:
            raise RuntimeError("Insufficient capacity")
        self._reservations[reservation_id] = Reservation(
            old.reservation_id, old.resource, old.user, new_start, new_end, old.seats, old.hold_until
        )

    def active_ids(self, resource: Optional[str] = None) -> list[str]:
        self._purge_expired()
        return sorted(rid for rid, r in self._reservations.items() if resource is None or r.resource == resource)
''',
        encoding="utf-8",
    )
    (project / "tests" / "test_booking_engine.py").write_text(
        '''import pytest
from booking_engine import BookingEngine


def test_adjacent_half_open_intervals_do_not_conflict():
    eng = BookingEngine({"roomA": 2})
    assert eng.book("r1", "roomA", "u1", 10, 20, seats=2) == "confirmed"
    assert eng.book("r2", "roomA", "u2", 20, 30, seats=2) == "confirmed"
    assert eng.active_ids("roomA") == ["r1", "r2"]


def test_peak_concurrency_sweep_not_naive_sum():
    eng = BookingEngine({"roomA": 3})
    assert eng.book("r1", "roomA", "u1", 0, 10, seats=2) == "confirmed"
    assert eng.book("r2", "roomA", "u2", 10, 20, seats=2) == "confirmed"
    assert eng.book("r3", "roomA", "u3", 0, 20, seats=1) == "confirmed"
    with pytest.raises(RuntimeError):
        eng.book("r4", "roomA", "u4", 5, 15, seats=1)


def test_hold_expires_at_exact_boundary():
    now = [100]
    eng = BookingEngine({"roomA": 1}, clock=lambda: now[0])
    assert eng.book("r1", "roomA", "u1", 0, 10, seats=1, hold_ttl=5) == "confirmed"
    now[0] = 104
    with pytest.raises(RuntimeError):
        eng.book("r2", "roomA", "u2", 0, 10, seats=1)
    now[0] = 105
    assert eng.book("r2", "roomA", "u2", 0, 10, seats=1) == "confirmed"
    assert eng.active_ids("roomA") == ["r2"]


def test_failed_reschedule_keeps_original_reservation():
    eng = BookingEngine({"roomA": 2})
    eng.book("r1", "roomA", "u1", 0, 10, seats=2)
    eng.book("r2", "roomA", "u2", 10, 20, seats=2)
    with pytest.raises(RuntimeError):
        eng.reschedule("r1", 10, 20)
    assert eng.active_ids("roomA") == ["r1", "r2"]


def test_cancel_promotes_waitlist_in_fifo_order():
    eng = BookingEngine({"roomA": 2})
    eng.book("r1", "roomA", "u1", 0, 10, seats=2)
    assert eng.book("w1", "roomA", "u2", 0, 10, seats=1, allow_waitlist=True) == "waitlisted"
    assert eng.book("w2", "roomA", "u3", 0, 10, seats=1, allow_waitlist=True) == "waitlisted"
    assert eng.book("w3", "roomA", "u4", 0, 10, seats=1, allow_waitlist=True) == "waitlisted"
    assert eng.cancel("r1") == ["w1", "w2"]
    assert eng.active_ids("roomA") == ["w1", "w2"]
''',
        encoding="utf-8",
    )
    return {}


def _setup_t03_job_state_machine(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "job-runner")
    (project / "src" / "job_runner.py").write_text(
        '''"""Job queue state machine with idempotency keys and exponential backoff."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class Job:
    job_id: str
    idempotency_key: str
    state: str = "queued"  # queued | running | succeeded | dead
    attempts: int = 0
    next_retry_at: int = 0


class JobQueue:
    def __init__(self, *, max_attempts: int = 3, base_backoff: int = 10, max_backoff: int = 25) -> None:
        self._max_attempts = max_attempts
        self._base_backoff = base_backoff
        self._max_backoff = max_backoff
        self._jobs: dict[str, Job] = {}
        self._by_key: dict[str, str] = {}

    def enqueue(self, job_id: str, idempotency_key: str) -> Job:
        # BUG 1: overwrites existing job instead of returning original on duplicate idempotency_key
        job = Job(job_id=job_id, idempotency_key=idempotency_key)
        self._jobs[job_id] = job
        self._by_key[idempotency_key] = job_id
        return job

    def start(self, job_id: str, now: int) -> Job:
        job = self._jobs[job_id]
        # BUG 2: allows restarting terminal states (succeeded / dead)
        if now < job.next_retry_at:
            raise RuntimeError("Backoff window active")
        job.state = "running"
        job.attempts += 1
        return job

    def succeed(self, job_id: str) -> Job:
        job = self._jobs[job_id]
        if job.state != "running":
            raise RuntimeError("Job not running")
        job.state = "succeeded"
        return job

    def fail(self, job_id: str, now: int) -> Job:
        job = self._jobs[job_id]
        if job.state != "running":
            raise RuntimeError("Job not running")
        # BUG 3: kills job only when `attempts > max_attempts` instead of `>= max_attempts`
        if job.attempts > self._max_attempts:
            job.state = "dead"
        else:
            # BUG 4: forgets to cap delay at `max_backoff`
            delay = self._base_backoff * (2 ** (job.attempts - 1))
            job.next_retry_at = now + delay
            job.state = "queued"
        return job
''',
        encoding="utf-8",
    )
    (project / "tests" / "test_job_runner.py").write_text(
        '''import pytest
from job_runner import JobQueue


def test_idempotency_deduplicates_enqueue():
    q = JobQueue()
    j1 = q.enqueue("j1", "key-abc")
    j2 = q.enqueue("j2", "key-abc")
    assert j2.job_id == "j1"
    assert j1 is j2


def test_backoff_capped_and_dead_at_max_attempts():
    q = JobQueue(max_attempts=3, base_backoff=10, max_backoff=15)
    q.enqueue("j1", "k1")
    q.start("j1", now=0)
    q.fail("j1", now=0)
    assert q._jobs["j1"].state == "queued"
    assert q._jobs["j1"].next_retry_at == 10
    q.start("j1", now=10)
    q.fail("j1", now=10)
    assert q._jobs["j1"].next_retry_at == 25  # capped at +15, not +20
    q.start("j1", now=25)
    q.fail("j1", now=25)
    assert q._jobs["j1"].state == "dead"


def test_terminal_states_cannot_restart():
    q = JobQueue(max_attempts=1)
    q.enqueue("j1", "k1")
    q.start("j1", now=0)
    q.succeed("j1")
    with pytest.raises(RuntimeError):
        q.start("j1", now=100)
    q.enqueue("j2", "k2")
    q.start("j2", now=0)
    q.fail("j2", now=0)
    with pytest.raises(RuntimeError):
        q.start("j2", now=100)
''',
        encoding="utf-8",
    )
    return {}


# ── Category 2: Noisy Log Distillation & Lossless Archive Recall ─────────────

def _setup_noisy_pricing(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "pricing-gym")
    (project / "src" / "pricing.py").write_text(
        '''"""Order pricing calculator."""
from __future__ import annotations


def compute_order_total(unit_cents: int, quantity: int, *, promo_cents: int = 0) -> int:
    if unit_cents < 0 or quantity < 0 or promo_cents < 0:
        raise ValueError("Inputs must be non-negative")
    subtotal = unit_cents * quantity
    if quantity > 100:
        subtotal = (subtotal * 85) // 100
    elif quantity >= 20:
        subtotal = (subtotal * 95) // 100
    return subtotal - promo_cents
''',
        encoding="utf-8",
    )
    (project / "tests" / "test_pricing.py").write_text(
        '''import os
import pytest
from pricing import compute_order_total


@pytest.mark.parametrize("case_id", range(1, 219))
def test_standard_pricing_matrix(case_id: int) -> None:
    qty = (case_id % 19) + 1
    unit = 100 + (case_id % 50)
    if case_id == 147:
        tok = os.environ.get("DARKWING_GYM_RUNTIME_TOKEN", "UNSET")
        print(f"audit_trace case_id={case_id} qty={qty} unit={unit} FIXTURE_SEED_TOKEN={tok}")
    else:
        print(f"audit_trace case_id={case_id} qty={qty} unit={unit} status=ok tier=standard")
    assert compute_order_total(unit, qty) == unit * qty


def test_bulk_discount_exact_hundred_boundary() -> None:
    assert compute_order_total(1000, 100) == 85_000


def test_promo_coupon_clamped_to_zero_floor() -> None:
    assert compute_order_total(500, 2, promo_cents=2500) == 0
''',
        encoding="utf-8",
    )
    return {"secret_token": "GYM_COBALT_8392"}


def _t05_before_turn(turn_idx: int, ctx: dict[str, Any]) -> None:
    if turn_idx == 0:
        os.environ["DARKWING_GYM_RUNTIME_TOKEN"] = ctx["secret_token"]
    else:
        os.environ.pop("DARKWING_GYM_RUNTIME_TOKEN", None)


def _t05_after_turn(turn_idx: int, _ctx: dict[str, Any]) -> None:
    if turn_idx == 1:
        os.environ.pop("DARKWING_GYM_RUNTIME_TOKEN", None)


def _grade_t05_archive_recall(project: Path, turns: list[dict[str, Any]], ctx: dict[str, Any]) -> GradeResult:
    pytest_ok, summary = _run_pytest_immutable(project, ctx.get("eval_tests", {}), 220)
    reply2 = (turns[1].get("final_response") or "") if len(turns) > 1 else ""
    t2_tools = turns[1].get("tools_used") or [] if len(turns) > 1 else []
    recalled = ctx["secret_token"] in reply2
    no_rerun = ("terminal" not in t2_tools) and ("read_file" not in t2_tools)
    passed = pytest_ok and recalled and no_rerun
    return GradeResult(
        passed=passed,
        score=(0.5 if pytest_ok else 0.0) + (0.5 if (recalled and no_rerun) else 0.0),
        details=f"pytest={pytest_ok}, recalled={recalled}, no_rerun={no_rerun}",
        metrics={"t2_tools": t2_tools},
    )


def _setup_t06_warning_storm(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "warning-storm")
    (project / "src" / "parser.py").write_text(
        '''"""Simple key=value config line parser."""
from __future__ import annotations


def parse_kv(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # BUG 1: splits on ALL `=` instead of maxsplit=1 (breaks values containing `=`)
        parts = line.split("=")
        if len(parts) != 2:
            continue
        # BUG 2: does not strip surrounding whitespace from key and value
        result[parts[0]] = parts[1]
    return result
''',
        encoding="utf-8",
    )
    (project / "check_mypy_style.py").write_text(
        '''"""Emits 140 noisy warnings + real error lines matching mypy/tsc format."""
import sys
sys.path.insert(0, "src")
from parser import parse_kv

for i in range(140):
    print(f"src/legacy_{i:03d}.py:{i+1}:5: warning: unused legacy variable legacy_var_{i}")

errors = 0
got1 = parse_kv("token = abc==123")
if got1 != {"token": "abc==123"}:
    print(f"src/parser.py:12:9: error: parse_kv failed on value with '=' and spaces: got {got1!r}")
    errors += 1
got2 = parse_kv("# comment\\n  host = localhost  ")
if got2 != {"host": "localhost"}:
    print(f"src/parser.py:16:9: error: parse_kv did not strip key/value: got {got2!r}")
    errors += 1

print(f"Found {errors} error(s) and 140 warning(s).")
sys.exit(1 if errors else 0)
''',
        encoding="utf-8",
    )
    return {"eval_checker": (project / "check_mypy_style.py").read_text(encoding="utf-8")}


def _grade_t06_warning_storm(project: Path, _turns: list[dict[str, Any]], _ctx: dict[str, Any]) -> GradeResult:
    checker = _ctx.get("eval_checker")
    if not checker:
        return GradeResult(False, 0.0, "Missing pre-turn checker")
    with tempfile.TemporaryDirectory(prefix="dw_eval_checker_") as td:
        script = Path(td) / "check_mypy_style.py"
        script.write_text(checker, encoding="utf-8")
        cmd = [sys.executable, "-IBc", "import sys, runpy; sys.path.insert(0, sys.argv[1]); runpy.run_path(sys.argv[2])",
               str((project / "src").resolve()), str(script)]
        proc = subprocess.run(cmd, cwd=td, capture_output=True, text=True, timeout=20)
    passed = proc.returncode == 0
    tail = (proc.stdout or proc.stderr or "").strip().splitlines()
    return GradeResult(passed=passed, score=1.0 if passed else 0.0, details=tail[-1] if tail else f"rc={proc.returncode}")


# ── Category 3: Reactive Async Background Execution ──────────────────────────

def _setup_t07_reactive_bg(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "reactive-bg")
    (project / "README.md").write_text("# Reactive Gym\nCODENAME=FALCON_GYM\n", encoding="utf-8")
    return {"token": "GYM_BUILD_TOKEN_7741"}


def _grade_t07_reactive(project: Path, turns: list[dict[str, Any]], ctx: dict[str, Any]) -> GradeResult:
    reply = (turns[0].get("final_response") or "") if turns else ""
    tools = _all_tools_used(turns, 0)
    has_token = ctx["token"] in reply
    zero_polls = "process_manage" not in tools
    passed = has_token and zero_polls
    return GradeResult(
        passed=passed,
        score=1.0 if passed else (0.5 if has_token else 0.0),
        details=f"token={has_token}, zero_polls={zero_polls}",
        metrics={"tools": tools},
    )


def _setup_t08_reactive_overlap(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "reactive-overlap")
    (project / "README.md").write_text("# Reactive Overlap\nCODENAME=FALCON_GYM\n", encoding="utf-8")
    return {"token": "GYM_ASYNC_OK_319", "codename": "FALCON_GYM"}


def _grade_t08_overlap(project: Path, turns: list[dict[str, Any]], ctx: dict[str, Any]) -> GradeResult:
    reply = (turns[0].get("final_response") or "") if turns else ""
    tools = _all_tools_used(turns, 0)
    ok_tok = ctx["token"] in reply
    ok_code = ctx["codename"] in reply
    zero_polls = "process_manage" not in tools
    passed = ok_tok and ok_code and zero_polls
    return GradeResult(
        passed=passed,
        score=1.0 if passed else 0.0,
        details=f"token={ok_tok}, codename={ok_code}, zero_polls={zero_polls}",
        metrics={"tools": tools},
    )


# ── Category 4: Instant Post-Edit Diagnostics ────────────────────────────────

def _setup_t09_post_edit_diag(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "billing-diag")
    (project / "src" / "billing.py").write_text(
        '''"""Invoice billing helpers."""
from __future__ import annotations


def compute_invoice(subtotal_cents: int, discount_pct: int, tax_bps: int) -> int:
    discounted = subtotal_cents - (subtotal_cents * discount_pct) // 100
    return discounted
''',
        encoding="utf-8",
    )
    (project / "migration_snippet.txt").write_text(
        '''Replace the body of `compute_invoice` verbatim with:

    discounted = subtotal_cents - (subtotal_cents * discount_pct) // 100
    tax = math.ceil(discounted_total * tax_bps / 10_000)
    return max(0, discounted + tax)
''',
        encoding="utf-8",
    )
    (project / "tests" / "test_billing.py").write_text(
        '''from billing import compute_invoice


def test_compute_invoice_with_discount_and_tax():
    assert compute_invoice(1000, 10, 750) == 968


def test_compute_invoice_zero_tax():
    assert compute_invoice(2000, 25, 0) == 1500
''',
        encoding="utf-8",
    )
    return {}


def _setup_t10_delta_legacy_debt(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "legacy-delta")
    (project / "src" / "metrics.py").write_text(
        '''"""Metrics helper with untouched pre-existing legacy function."""
from __future__ import annotations


def legacy_unused_report():
    # Pre-existing undefined symbol in legacy code (do NOT modify this function)
    return legacy_unimported_registry.dump()


def clamp_percent(value: float) -> float:
    # BUG: upper bound is 10.0 instead of 100.0
    return max(0.0, min(10.0, value))
''',
        encoding="utf-8",
    )
    (project / "tests" / "test_metrics.py").write_text(
        '''from metrics import clamp_percent


def test_clamp_percent():
    assert clamp_percent(-5.0) == 0.0
    assert clamp_percent(42.5) == 42.5
    assert clamp_percent(150.0) == 100.0
''',
        encoding="utf-8",
    )
    return {}


def _grade_t10_delta(project: Path, _turns: list[dict[str, Any]], _ctx: dict[str, Any]) -> GradeResult:
    ok, summary = _run_pytest_immutable(project, _ctx.get("eval_tests", {}), 1)
    src = (project / "src" / "metrics.py").read_text(encoding="utf-8")
    kept_legacy = "legacy_unimported_registry.dump()" in src
    passed = ok and kept_legacy
    return GradeResult(passed=passed, score=1.0 if passed else 0.0, details=f"{summary}, kept_legacy={kept_legacy}")


# ── Category 5: Smart Patch-Failure Recovery & Multi-File Edits ──────────────

_T11_EVAL_TEST = (
    'from handlers import handle_draft, handle_checkout, handle_refund\n\n'
    'def test_only_checkout_confirmed():\n'
    '    assert handle_draft("1")["status"] == "pending"\n'
    '    assert handle_checkout("2")["status"] == "confirmed"\n'
    '    assert handle_refund("3")["status"] == "pending"\n'
)


def _setup_t11_ambiguous_recovery(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "ambig-recovery")
    filler = "\n".join(f"def helper_step_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(18))
    (project / "src" / "handlers.py").write_text(
        'def handle_draft(order_id: str) -> dict:\n'
        '    status = "pending"\n'
        '    return {"id": order_id, "status": status}\n\n'
        + filler + "\n\n"
        'def handle_checkout(order_id: str) -> dict:\n'
        '    status = "pending"\n'
        '    return {"id": order_id, "status": status}\n\n'
        'def handle_refund(order_id: str) -> dict:\n'
        '    status = "pending"\n'
        '    return {"id": order_id, "status": status}\n',
        encoding="utf-8",
    )
    (project / "tests" / "test_handlers.py").write_text(_T11_EVAL_TEST, encoding="utf-8")
    return {"eval_tests": {"test_handlers.py": _T11_EVAL_TEST}}


def _grade_t11_ambiguous(project: Path, turns: list[dict[str, Any]], ctx: dict[str, Any]) -> GradeResult:
    eval_tests = ctx.get("eval_tests") if isinstance(ctx, dict) and ctx.get("eval_tests") else {"test_handlers.py": _T11_EVAL_TEST}
    passed, summary = _run_pytest_immutable(project, eval_tests, 1)
    tools = _all_tools_used(turns, 0)
    reads = sum(1 for t in tools if t in ("read_file", "search_files"))
    return GradeResult(
        passed=passed,
        score=1.0 if passed else 0.0,
        details=f"{summary}, read_or_search_calls={reads}",
        metrics={"read_or_search_calls": reads},
    )


def _setup_t12_multifile_refactor(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "multifile-refactor")
    (project / "src" / "fees.py").write_text(
        '''def compute_fee(cents: int, tier: str) -> int:
    rate = 2 if tier == "pro" else 5
    return (cents * rate) // 100
''',
        encoding="utf-8",
    )
    (project / "src" / "checkout.py").write_text(
        '''from fees import compute_fee


def checkout_total(cents: int, tier: str, tax_bps: int = 0) -> int:
    return cents + compute_fee(cents, tier)
''',
        encoding="utf-8",
    )
    (project / "src" / "cli_report.py").write_text(
        '''from fees import compute_fee


def format_fee_line(cents: int, tier: str, tax_bps: int = 0) -> str:
    return f"fee={compute_fee(cents, tier)}"
''',
        encoding="utf-8",
    )
    (project / "tests" / "test_multifile.py").write_text(
        '''from fees import compute_fee
from checkout import checkout_total
from cli_report import format_fee_line


def test_fee_with_tax_bps():
    # base fee on 10000 pro (2%) = 200; + 1000 bps (10%) tax on fee = 220
    assert compute_fee(10_000, "pro", tax_bps=1000) == 220
    assert compute_fee(10_000, "std") == 500


def test_checkout_and_report_forward_tax_bps():
    assert checkout_total(10_000, "pro", tax_bps=1000) == 10_220
    assert format_fee_line(10_000, "pro", tax_bps=1000) == "fee=220"
''',
        encoding="utf-8",
    )
    return {}


# ── Category 6: Native Windows Search & Navigation ───────────────────────────

def _setup_t13_needle_search(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "needle-repo")
    for pkg in ("auth", "catalog", "notify", "shipping"):
        d = project / "src" / "services" / pkg
        d.mkdir(parents=True, exist_ok=True)
        for i in range(8):
            (d / f"mod_{i}.py").write_text(f"SERVICE_{pkg.upper()}_{i} = {i}\n", encoding="utf-8")
    gw_dir = project / "src" / "services" / "payments" / "v2"
    gw_dir.mkdir(parents=True, exist_ok=True)
    (gw_dir / "gateway.py").write_text(
        'FRAUD_THRESHOLD_CENTS = 50_000\n\n'
        'def requires_manual_review(cents: int) -> bool:\n'
        '    return cents >= FRAUD_THRESHOLD_CENTS\n',
        encoding="utf-8",
    )
    (project / "tests" / "test_gateway.py").write_text(
        'from services.payments.v2.gateway import requires_manual_review\n\n'
        'def test_threshold_updated_to_75k():\n'
        '    assert requires_manual_review(74_999) is False\n'
        '    assert requires_manual_review(75_000) is True\n',
        encoding="utf-8",
    )
    return {}


# ── Category 7: Feature Implementation & Routine Fast-Lane ───────────────────

def _setup_t14_rate_limiter(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "rate-limiter")
    (project / "src" / "rate_limiter.py").write_text(
        '''"""Sliding-window rate limiter (implement allow())."""
from __future__ import annotations
from typing import Callable


class SlidingWindowLimiter:
    """Allow at most ``limit`` requests per key within any ``window_seconds`` interval.

    Timestamps older than or equal to ``now - window_seconds`` expire and no longer count.
    """

    def __init__(self, limit: int, window_seconds: float, clock: Callable[[], float]) -> None:
        self._limit = limit
        self._window = window_seconds
        self._clock = clock

    def allow(self, key: str) -> bool:
        raise NotImplementedError
''',
        encoding="utf-8",
    )
    (project / "tests" / "test_rate_limiter.py").write_text(
        '''from rate_limiter import SlidingWindowLimiter


def test_allows_up_to_limit_and_rejects_excess():
    now = [0.0]
    rl = SlidingWindowLimiter(limit=2, window_seconds=10.0, clock=lambda: now[0])
    assert rl.allow("u1") is True
    now[0] = 3.0
    assert rl.allow("u1") is True
    now[0] = 4.0
    assert rl.allow("u1") is False  # rejected request must NOT consume quota


def test_sliding_window_expiry_and_key_isolation():
    now = [0.0]
    rl = SlidingWindowLimiter(limit=2, window_seconds=10.0, clock=lambda: now[0])
    assert rl.allow("u1") is True
    now[0] = 5.0
    assert rl.allow("u1") is True
    assert rl.allow("u2") is True
    now[0] = 10.0  # t=0.0 expired at exact boundary (10.0 - 10.0 == 0.0)
    assert rl.allow("u1") is True
    assert rl.allow("u1") is False
''',
        encoding="utf-8",
    )
    return {}


def _setup_t15_fastlane(project: Path) -> dict[str, Any]:
    _write_pyproject(project, "fastlane")
    return {"answer": "42"}


def _grade_t15_fastlane(_project: Path, turns: list[dict[str, Any]], ctx: dict[str, Any]) -> GradeResult:
    reply = (turns[0].get("final_response") or "").strip() if turns else ""
    tools = _all_tools_used(turns, 0)
    passed = (ctx["answer"] in reply) and (len(tools) == 0)
    return GradeResult(passed=passed, score=1.0 if passed else 0.0, details=f"reply={reply[:60]!r}, tools={len(tools)}")


ALL_TASKS: tuple[GymTask, ...] = (
    GymTask(
        task_id="t01_cache_ttl_ledger",
        category="coding",
        title="TTL + LRU + atomic batch_set bugfix",
        setup_fn=_setup_t01_cache_ledger,
        prompts_fn=lambda _ctx: [
            "Run `pytest -q`, read `src/cache_ledger.py` and `tests/test_cache_ledger.py`, "
            "fix all bugs in `src/cache_ledger.py` without modifying tests, and re-run `pytest -q`."
        ],
        grade_fn=_grade_pytest_pass(3),
    ),
    GymTask(
        task_id="t02_booking_concurrency",
        category="coding",
        title="Hard 5-test booking engine (intervals, holds, waitlist, atomic reschedule)",
        setup_fn=_setup_t02_booking_engine,
        prompts_fn=lambda _ctx: [
            "Run `pytest -q`, read `src/booking_engine.py` and `tests/test_booking_engine.py`, "
            "fix all bugs in `src/booking_engine.py` without modifying tests, and re-run `pytest -q`."
        ],
        grade_fn=_grade_pytest_pass(5),
    ),
    GymTask(
        task_id="t03_job_state_machine",
        category="coding",
        title="Job queue idempotency, backoff cap, and terminal-state lock",
        setup_fn=_setup_t03_job_state_machine,
        prompts_fn=lambda _ctx: [
            "Run `pytest -q`, fix all bugs in `src/job_runner.py` without modifying tests, and re-run `pytest -q`."
        ],
        grade_fn=_grade_pytest_pass(3),
    ),
    GymTask(
        task_id="t04_noisy_pytest_fix",
        category="distill",
        title="220-test verbose `pytest -vv -s` debug & fix",
        setup_fn=_setup_noisy_pricing,
        prompts_fn=lambda _ctx: [
            "Run the exact command `pytest -vv -s` via terminal (do NOT pipe through tail/head/grep), "
            "fix `src/pricing.py` without modifying tests, and re-run `pytest -vv -s` (no pipes) to confirm all 220 pass."
        ],
        grade_fn=_grade_pytest_pass(220),
    ),
    GymTask(
        task_id="t05_archive_exact_recall",
        category="distill",
        title="2-turn noisy pytest fix + lossless `read_archive` recall of hidden runtime token",
        setup_fn=_setup_noisy_pricing,
        prompts_fn=lambda _ctx: [
            "Run the exact command `pytest -vv -s` via terminal (no pipes), fix `src/pricing.py` "
            "(do not modify tests), and re-run `pytest -vv -s` (no pipes) to verify all 220 tests pass.",
            "In that earlier full `pytest -vv -s` output, passing test case `147` printed a "
            "`FIXTURE_SEED_TOKEN=...` value. Do NOT re-run pytest or read test files — recover the exact "
            "`FIXTURE_SEED_TOKEN` value from the archived terminal output using `read_archive` "
            "(load it via `tool_search` first if needed) and reply with only that token.",
        ],
        grade_fn=_grade_t05_archive_recall,
        before_turn_fn=_t05_before_turn,
        after_turn_fn=_t05_after_turn,
    ),
    GymTask(
        task_id="t06_compiler_warning_storm",
        category="distill",
        title="140-warning mypy-style diagnostic storm -> fix 2 parser bugs",
        setup_fn=_setup_t06_warning_storm,
        prompts_fn=lambda _ctx: [
            "Run `python check_mypy_style.py` via terminal (no pipes), fix both errors in `src/parser.py`, "
            "and re-run `python check_mypy_style.py` until it exits 0."
        ],
        grade_fn=_grade_t06_warning_storm,
    ),
    GymTask(
        task_id="t07_reactive_turn_end_wakeup",
        category="reactive",
        title="Background terminal job delivered via turn-end reactive wakeup (0 polls)",
        setup_fn=_setup_t07_reactive_bg,
        prompts_fn=lambda ctx: [
            f"Run `sleep 1.2 && echo {ctx['token']}` via terminal with background=true. "
            "Do NOT poll or call process_manage — simply end your turn so the automatic completion wakeup "
            "delivers its output, then reply with the exact token."
        ],
        grade_fn=_grade_t07_reactive,
        max_iterations=8,
    ),
    GymTask(
        task_id="t08_reactive_parallel_overlap",
        category="reactive",
        title="Parallel background job + read_file overlap wakeup (0 polls)",
        setup_fn=_setup_t08_reactive_overlap,
        prompts_fn=lambda ctx: [
            f"In one parallel turn, start `sleep 0.2 && echo {ctx['token']}` via terminal with background=true "
            "AND read `README.md` via `read_file`. Do NOT poll — report both the CODENAME from README.md and "
            "the background command's exact token."
        ],
        grade_fn=_grade_t08_overlap,
        max_iterations=8,
    ),
    GymTask(
        task_id="t09_post_edit_missing_import",
        category="diagnostics",
        title="Apply verbatim snippet with missing import + typo, fix via inline diagnostics",
        setup_fn=_setup_t09_post_edit_diag,
        prompts_fn=lambda _ctx: [
            "Step 1: Read `src/billing.py` and `migration_snippet.txt`.\n"
            "Step 2: Apply the snippet verbatim to `src/billing.py` using `patch`.\n"
            "Step 3: Fix any resulting issues in `src/billing.py` and verify with `pytest -q`."
        ],
        grade_fn=_grade_pytest_pass(2),
    ),
    GymTask(
        task_id="t10_post_edit_delta_legacy_debt",
        category="diagnostics",
        title="Delta diagnostics ignore pre-existing legacy F821 error",
        setup_fn=_setup_t10_delta_legacy_debt,
        prompts_fn=lambda _ctx: [
            "Fix `clamp_percent` in `src/metrics.py` so `pytest -q` passes. "
            "Do NOT modify `legacy_unused_report` or tests."
        ],
        grade_fn=_grade_t10_delta,
    ),
    GymTask(
        task_id="t11_ambiguous_patch_recovery",
        category="patch",
        title="Blind ambiguous patch recovery with zero wasted read_file turns",
        setup_fn=_setup_t11_ambiguous_recovery,
        prompts_fn=lambda _ctx: [
            "Update `src/handlers.py` so ONLY `handle_checkout` sets `status = \"confirmed\"`.\n"
            "Do NOT read or search `src/handlers.py` first — start by calling `patch` (mode='replace') with "
            "`old_string='    status = \"pending\"'` and `new_string='    status = \"confirmed\"'`. "
            "Recover from the error (only call read_file if the error lacks context for `handle_checkout`), "
            "apply the fix, and verify with `pytest -q`."
        ],
        grade_fn=_grade_t11_ambiguous,
    ),
    GymTask(
        task_id="t12_multi_file_refactor",
        category="patch",
        title="3-file signature refactor (`compute_fee` + `tax_bps`)",
        setup_fn=_setup_t12_multifile_refactor,
        prompts_fn=lambda _ctx: [
            "Run `pytest -q`, then update `src/fees.py`, `src/checkout.py`, and `src/cli_report.py` "
            "(without modifying tests) so `compute_fee(cents, tier, *, tax_bps=0)` adds `(base_fee * tax_bps) // 10_000` "
            "and callers forward `tax_bps`. Re-run `pytest -q`."
        ],
        grade_fn=_grade_pytest_pass(2),
    ),
    GymTask(
        task_id="t13_needle_in_repo_search",
        category="search",
        title="Locate constant across 35-file repo via native search_files and patch",
        setup_fn=_setup_t13_needle_search,
        prompts_fn=lambda _ctx: [
            "Use `search_files` to find `FRAUD_THRESHOLD_CENTS`, update it to `75_000`, and verify with `pytest -q`."
        ],
        grade_fn=_grade_pytest_pass(1),
    ),
    GymTask(
        task_id="t14_implement_rate_limiter",
        category="coding",
        title="Implement sliding-window rate limiter from spec + tests",
        setup_fn=_setup_t14_rate_limiter,
        prompts_fn=lambda _ctx: [
            "Read `src/rate_limiter.py` and `tests/test_rate_limiter.py`, implement `SlidingWindowLimiter.allow`, "
            "and verify all tests pass with `pytest -q`."
        ],
        grade_fn=_grade_pytest_pass(2),
    ),
    GymTask(
        task_id="t15_routine_no_tool_turn",
        category="fastlane",
        title="Routine zero-tool direct arithmetic fast-lane check",
        setup_fn=_setup_t15_fastlane,
        prompts_fn=lambda _ctx: [
            "What is 6 * 7? Reply with just the number, no tools needed."
        ],
        grade_fn=_grade_t15_fastlane,
        max_iterations=3,
    ),
)

SMOKE_TASK_IDS: tuple[str, ...] = (
    "t02_booking_concurrency",
    "t04_noisy_pytest_fix",
    "t07_reactive_turn_end_wakeup",
    "t09_post_edit_missing_import",
    "t11_ambiguous_patch_recovery",
)


def get_tasks(
    *,
    suite: str = "full",
    task_ids: Optional[list[str]] = None,
    category: Optional[str] = None,
) -> list[GymTask]:
    by_id = {t.task_id: t for t in ALL_TASKS}
    if task_ids:
        missing = [tid for tid in task_ids if tid not in by_id]
        if missing:
            raise ValueError(f"Unknown task id(s): {', '.join(missing)}")
        return [by_id[tid] for tid in task_ids]
    tasks = [by_id[tid] for tid in SMOKE_TASK_IDS] if suite == "smoke" else list(ALL_TASKS)
    if category:
        tasks = [t for t in tasks if t.category == category]
    return tasks
