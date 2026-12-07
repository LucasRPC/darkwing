from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import urllib.error

import pytest

from darkwing.cli.main import main as darkwing_main
from darkwing.core.pr_reviewer import (
    REVIEW_LENSES,
    ReviewFinding,
    ReviewReport,
    _coerce_finding,
    collect_git_review_context,
    format_review_markdown,
    parse_diff_right_lines,
    post_github_pr_review,
    run_cross_model_pr_review,
)


def _fake_chat_client(handler):
    class _Completions:
        def create(self, **kwargs):
            content = handler(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

    return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))


def test_parse_diff_right_lines_tracks_added_and_context_only() -> None:
    diff = "\n".join(
        [
            "diff --git a/app.py b/app.py",
            "--- a/app.py",
            "+++ b/app.py",
            "@@ -10,4 +10,5 @@ def run():",
            " ctx_line_10",
            "-deleted_line",
            "+added_line_11",
            "+added_line_12",
            " ctx_line_13",
            "diff --git a/old.py b/old.py",
            "--- a/old.py",
            "+++ /dev/null",
            "@@ -1,2 +0,0 @@",
            "-gone_1",
            "-gone_2",
        ]
    )
    lines = parse_diff_right_lines(diff)
    assert lines == {"app.py": {10, 11, 12, 13}}


def test_coerce_finding_preserves_leading_dot_in_dotfiles() -> None:
    dot_finding = _coerce_finding(
        {
            "file": ".github/workflows/ci.yml",
            "line": 12,
            "severity": "p1",
            "title": "Unpinned action",
            "body": "Pin workflow action.",
        },
        "security",
    )
    assert dot_finding is not None
    assert dot_finding.file == ".github/workflows/ci.yml"
    assert dot_finding.severity == "P1"

    rel_finding = _coerce_finding(
        {
            "file": ".\\darkwing\\cli\\main.py",
            "line": "0",
            "severity": "unknown",
            "title": "Check path",
            "body": "Body",
        },
        "correctness",
    )
    assert rel_finding is not None
    assert rel_finding.file == "darkwing/cli/main.py"
    assert rel_finding.line == 1
    assert rel_finding.severity == "P2"


def test_run_cross_model_pr_review_filters_false_positives_and_blocks_on_p1() -> None:
    seen_lenses: list[str] = []

    def reviewer_handler(kwargs):
        sys_msg = kwargs["messages"][0]["content"]
        if "**correctness**" in sys_msg:
            seen_lenses.append("correctness")
            return json.dumps(
                {
                    "findings": [
                        {
                            "file": "app.py",
                            "line": 11,
                            "severity": "P1",
                            "title": "Unhandled ZeroDivisionError",
                            "body": "count can be 0 when list is empty.",
                            "suggestion": "Guard with `if not count: return 0`.",
                        },
                        {
                            "file": "app.py",
                            "line": 12,
                            "severity": "P2",
                            "title": "False positive warning",
                            "body": "Speculative nit.",
                        },
                    ]
                }
            )
        seen_lenses.append("other")
        return json.dumps({"findings": []})

    def verifier_handler(kwargs):
        assert kwargs["model"] == "deepseek-verifier"
        # Reject the P2 false positive, keep only the proven P1
        return json.dumps(
            {
                "verified": [
                    {
                        "file": "app.py",
                        "line": 11,
                        "severity": "P1",
                        "lens": "correctness",
                        "title": "Unhandled ZeroDivisionError",
                        "body": "count can be 0 when list is empty.",
                        "suggestion": "Guard with `if not count: return 0`.",
                    }
                ],
                "rejected_count": 1,
            }
        )

    report = run_cross_model_pr_review(
        diff_text="+++ b/app.py\n@@ -10,1 +10,2 @@\n+x = total / count\n",
        source_context="=== FILE: app.py ===\n  11: x = total / count",
        files_reviewed=["app.py"],
        diff_right_lines={"app.py": {10, 11}},
        reviewer_client=_fake_chat_client(reviewer_handler),
        reviewer_model="qwen-reviewer",
        verifier_client=_fake_chat_client(verifier_handler),
        verifier_model="deepseek-verifier",
    )

    assert len(seen_lenses) == len(REVIEW_LENSES)
    assert report.verdict == "REQUEST_CHANGES"
    assert report.partial is False
    assert report.rejected_count == 1
    assert len(report.findings) == 1
    assert report.findings[0].severity == "P1"
    md = format_review_markdown(report)
    assert "Changes requested" in md
    assert "qwen-reviewer" in md
    assert "deepseek-verifier" in md


def test_run_cross_model_pr_review_partial_failure_never_auto_approves() -> None:
    def failing_security_reviewer(kwargs):
        sys_msg = kwargs["messages"][0]["content"]
        if "**security**" in sys_msg:
            raise RuntimeError("upstream 503")
        return json.dumps({"findings": []})

    report = run_cross_model_pr_review(
        diff_text="+++ b/app.py\n@@ -1,1 +1,2 @@\n+x = 1\n",
        source_context="",
        files_reviewed=["app.py"],
        diff_right_lines={"app.py": {1, 2}},
        reviewer_client=_fake_chat_client(failing_security_reviewer),
        reviewer_model="qwen-reviewer",
        verifier_client=_fake_chat_client(lambda _: "{}"),
        verifier_model="deepseek-verifier",
    )
    assert report.partial is True
    assert report.verdict == "COMMENT"
    assert "security" in report.lens_errors

    # Verifier returning malformed non-JSON must also mark partial & never auto-approve
    def one_p2_reviewer(kwargs):
        if "**correctness**" in kwargs["messages"][0]["content"]:
            return json.dumps(
                {
                    "findings": [
                        {
                            "file": "app.py",
                            "line": 2,
                            "severity": "P2",
                            "title": "Edge case",
                            "body": "Missing check",
                        }
                    ]
                }
            )
        return json.dumps({"findings": []})

    report_bad_verifier = run_cross_model_pr_review(
        diff_text="+++ b/app.py\n@@ -1,1 +1,2 @@\n+x = 1\n",
        source_context="",
        files_reviewed=["app.py"],
        diff_right_lines={"app.py": {1, 2}},
        reviewer_client=_fake_chat_client(one_p2_reviewer),
        reviewer_model="qwen-reviewer",
        verifier_client=_fake_chat_client(lambda _: "not valid json at all"),
        verifier_model="deepseek-verifier",
    )
    assert report_bad_verifier.partial is True
    assert report_bad_verifier.verdict == "COMMENT"
    assert "verifier" in report_bad_verifier.lens_errors

    # Non-blocking lens failure (docs) still approves if correctness & security succeeded cleanly
    def failing_docs_reviewer(kwargs):
        if "**docs" in kwargs["messages"][0]["content"]:
            raise RuntimeError("rate limit")
        return json.dumps({"findings": []})

    report_docs_err = run_cross_model_pr_review(
        diff_text="+++ b/app.py\n@@ -1,1 +1,2 @@\n+x = 1\n",
        source_context="",
        files_reviewed=["app.py"],
        diff_right_lines={"app.py": {1, 2}},
        reviewer_client=_fake_chat_client(failing_docs_reviewer),
        reviewer_model="qwen-reviewer",
        verifier_client=_fake_chat_client(lambda _: "{}"),
        verifier_model="deepseek-verifier",
    )
    assert report_docs_err.partial is False
    assert report_docs_err.verdict == "APPROVE"
    assert "docs" in report_docs_err.lens_errors


def test_post_github_pr_review_splits_inline_overflow_and_422_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_payloads: list[dict] = []

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps({"id": 999}).encode("utf-8")

    def fake_urlopen(req, timeout=30):
        payload = json.loads(req.data.decode("utf-8"))
        captured_payloads.append(payload)
        return _FakeResp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    report = ReviewReport(
        verdict="REQUEST_CHANGES",
        findings=[
            ReviewFinding(file="app.py", line=11, severity="P1", lens="correctness", title="Crash", body="Boom"),
            ReviewFinding(file="app.py", line=99, severity="P3", lens="docs", title="Stale doc", body="Out of hunk"),
        ],
        reviewer_model="qwen",
        verifier_model="deepseek",
        files_reviewed=["app.py"],
        diff_right_lines={"app.py": {10, 11}},
        elapsed_s=1.2,
    )
    res = post_github_pr_review(
        repo="LucasRPC/darkwing",
        pr_number=7,
        token="ghs_test",
        report=report,
        commit_sha="abc1234",
    )
    assert res == {"id": 999}
    assert len(captured_payloads) == 1
    p = captured_payloads[0]
    assert p["event"] == "REQUEST_CHANGES"
    assert p["commit_id"] == "abc1234"
    assert len(p["comments"]) == 1
    assert p["comments"][0]["path"] == "app.py"
    assert p["comments"][0]["line"] == 11
    assert p["comments"][0]["side"] == "RIGHT"
    # Header must reflect the real P1 count even though P1 was posted inline and P3 was overflow
    assert "**Changes requested:** 1 blocking P1 issue(s)" in p["body"]
    assert "Stale doc" in p["body"]

    # Test 422 APPROVE fallback -> COMMENT
    attempts: list[str] = []

    def fake_urlopen_422(req, timeout=30):
        payload = json.loads(req.data.decode("utf-8"))
        attempts.append(payload["event"])
        if payload["event"] == "APPROVE":
            raise urllib.error.HTTPError(
                req.full_url,
                422,
                "Unprocessable Entity",
                hdrs={},
                fp=io.BytesIO(b'{"message":"GitHub Actions is not permitted to approve pull requests"}'),
            )
        return _FakeResp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_422)
    ok_report = ReviewReport(
        verdict="APPROVE",
        reviewer_model="qwen",
        verifier_model="deepseek",
        files_reviewed=["app.py"],
        diff_right_lines={"app.py": {10}},
    )
    post_github_pr_review(repo="LucasRPC/darkwing", pr_number=7, token="ghs_test", report=ok_report)
    assert attempts == ["APPROVE", "COMMENT"]

    # Reject invalid repo slug (path injection guard)
    with pytest.raises(ValueError):
        post_github_pr_review(repo="../evil/repo", pr_number=7, token="ghs_test", report=ok_report)


def test_collect_git_review_context_and_cli_fail_on_p1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)

    target = repo / "calc.py"
    target.write_text("def div(a, b):\n    return a / b\n", encoding="utf-8")
    subprocess.run(["git", "add", "calc.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    # Make an uncommitted edit
    target.write_text("def div(a, b):\n    return a / b\n\ndef extra():\n    return div(1, 0)\n", encoding="utf-8")

    diff_text, files, source_ctx, right_lines = collect_git_review_context(str(repo))
    assert files == ["calc.py"]
    assert "extra" in diff_text
    assert "   5:     return div(1, 0)" in source_ctx
    assert 5 in right_lines["calc.py"]

    with pytest.raises(RuntimeError):
        collect_git_review_context(str(repo), base_ref="nonexistent_ref_xyz")

    # Test CLI dispatch + --json + --fail-on-p1 exit code 1
    fake_reviewer = _fake_chat_client(
        lambda kw: json.dumps(
            {
                "findings": [
                    {
                        "file": "calc.py",
                        "line": 5,
                        "severity": "P1",
                        "title": "Guaranteed ZeroDivisionError",
                        "body": "div(1, 0) always raises ZeroDivisionError.",
                    }
                ]
            }
        )
        if "**correctness**" in kw["messages"][0]["content"]
        else json.dumps({"findings": []})
    )
    fake_verifier = _fake_chat_client(
        lambda kw: json.dumps(
            {
                "verified": [
                    {
                        "file": "calc.py",
                        "line": 5,
                        "severity": "P1",
                        "lens": "correctness",
                        "title": "Guaranteed ZeroDivisionError",
                        "body": "div(1, 0) always raises ZeroDivisionError.",
                    }
                ],
                "rejected_count": 0,
            }
        )
    )
    monkeypatch.setattr(
        "darkwing.core.pr_reviewer.build_review_clients",
        lambda **kwargs: (fake_reviewer, fake_verifier, "mock-verifier"),
    )

    rc = darkwing_main(
        [
            "review",
            "--cwd",
            str(repo),
            "--reviewer-model",
            "mock-reviewer",
            "--verifier-model",
            "mock-verifier",
            "--json",
            "--fail-on-p1",
        ]
    )
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "REQUEST_CHANGES"
    assert out["findings"][0]["file"] == "calc.py"
    assert out["findings"][0]["line"] == 5
