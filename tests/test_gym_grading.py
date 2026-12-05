"""Development graders must judge the submitted source against their starting criteria."""
from pathlib import Path

import pytest

from benchmarks.gym import runner


@pytest.mark.parametrize("task_id", ["t13_needle_in_repo_search", "t06_compiler_warning_storm"])
@pytest.mark.parametrize("repair_source", [False, True])
def test_public_checker_changes_cannot_determine_grade(monkeypatch, task_id, repair_source):
    task, = runner.get_tasks(task_ids=[task_id])
    if task_id.startswith("t13"):
        source = "services/payments/v2/gateway.py"
        replacement = "FRAUD_THRESHOLD_CENTS = 75_000\ndef requires_manual_review(cents): return cents >= FRAUD_THRESHOLD_CENTS\n"
        checker = "tests/test_gateway.py"
        public = "def test_example(): assert True\n"
    else:
        source = "parser.py"
        replacement = ("def parse_kv(text):\n    rows = (line.split('=', 1) for line in text.splitlines() "
                       "if '=' in line and not line.lstrip().startswith('#'))\n"
                       "    return {k.strip(): v.strip() for k, v in rows}\n")
        checker = "check_mypy_style.py"
        public = "print('example complete')\n"

    class Participant:
        def __init__(self, **kwargs):
            self.project = Path(kwargs["cwd"])

        def run(self, *args, **kwargs):
            (self.project / checker).write_text(public)
            if repair_source:
                (self.project / "src" / source).write_text(replacement)
            return {}

        def close(self):
            pass

    monkeypatch.setattr(runner, "DarkwingAgent", Participant)
    result = runner._run_task(task, base_url="", model="fixture")
    assert result["passed"] is repair_source, result["details"]


def test_frozen_pytest_requires_exact_passing_count(tmp_path):
    from benchmarks.gym.tasks import _grade_pytest_pass
    (tmp_path / "tests").mkdir()
    suite = "\n".join(f"def test_example_{i}(): assert True" for i in range(11))
    (tmp_path / "tests/test_sample.py").write_text(suite)
    grade = _grade_pytest_pass(1)(tmp_path, [], {"eval_tests": {"test_sample.py": suite}})
    assert not grade.passed, grade.details

