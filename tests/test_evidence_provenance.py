"""Offline checks of the verifier, transcript retention and restored session history."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from darkwing.core.agent import DarkwingAgent
from darkwing.core.compactor import compact_conversation
from darkwing.core.sessions import extract_session_digest, latest_exchange
from darkwing.core.verifier import TurnEvidenceTracker, check_fabricated_evidence_claim
from darkwing.tools.archive_tool import read_archive_tool


class EvidenceProvenanceTests(TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "DARKWING_PREFINISH_GATE": "1", "DARKWING_INLINE_ANSWERS": "0",
            "DARKWING_AMBIENT_REPO_MAP": "0", "DARKWING_LOCAL_ONLY": "1",
        })
        env.start()
        self.addCleanup(env.stop)
        tmp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def tracker(self):
        return TurnEvidenceTracker(cwd=str(self.root), user_prompt="What did you check?")

    def agent(self):
        ag = DarkwingAgent(
            model="test-local", base_url="http://127.0.0.1:8085/v1", cwd=str(self.root),
            home=self.root / "home", client=SimpleNamespace(), auto_init_project_md=False,
        )
        self.addCleanup(ag.close)
        return ag

    def test_wrong_or_missing_receipts_cannot_verify_transcript(self):
        for name, receipt in [
            ("read_file", {"content": "hi"}), ("web_fetch", {"error": "offline"}),
            ("read_archive", {"mode": "read", "content": "archive"}),
            ("read_archive", {"mode": "transcript", "error": "unavailable"}),
        ]:
            with self.subTest(receipt=receipt):
                t = self.tracker()
                t.record_tool_result(name, {}, json.dumps(receipt))
                self.assertIsNotNone(check_fabricated_evidence_claim("I searched the transcript.", t))

    def test_real_empty_lookup_is_evidence_of_search(self):
        t = self.tracker()
        raw = read_archive_tool(None, mode="transcript", query="pear", transcript_getter=lambda: ([], 0))
        t.record_tool_result("read_archive", {"mode": "transcript", "query": "pear"}, raw)
        self.assertIsNone(check_fabricated_evidence_claim("I searched the transcript.", t))
        self.assertIsNotNone(check_fabricated_evidence_claim("I searched the transcript. I ran pytest.", t))
        self.assertIsNone(check_fabricated_evidence_claim("I ran pytest.", t))  # one retry only

    def test_search_hit_is_not_a_fetched_document(self):
        t = self.tracker()
        t.record_tool_result("web_search", {}, '{"sources":["ms_learn"],"results":[{"title":"Guide"}]}')
        self.assertIsNone(check_fabricated_evidence_claim("I searched Microsoft Learn.", t))
        self.assertIsNotNone(check_fabricated_evidence_claim("I read Microsoft Learn.", t))
        t = self.tracker()
        t.record_tool_result("web_fetch", {}, '{"url":"https://learn.microsoft.com/en-us/","content":"Guide"}')
        self.assertIsNone(check_fabricated_evidence_claim("I read Microsoft Learn.", t))

    def test_failed_and_disabled_lookups_are_not_results(self):
        for name, receipt in [
            ("web_fetch", '{"error":"disabled"}'),
            ("web_search", '{"results":[],"errors":{"mdn":"timeout"}}'),
            ("web_fetch", 'malformed'), ("read_file", '{"files":[{"error":"no file"}]}'),
        ]:
            with self.subTest(receipt=receipt):
                t = self.tracker()
                t.record_tool_result(name, {}, receipt)
                self.assertIsNotNone(check_fabricated_evidence_claim("I searched the docs.", t))

    def test_test_command_and_command_argument_differ(self):
        t = self.tracker()
        t.record_tool_result("terminal", {"command": "echo pytest"}, '{"exit_code":0}')
        self.assertIsNotNone(check_fabricated_evidence_claim("I ran pytest.", t))
        t = self.tracker()
        t.record_tool_result("terminal", {"command": "python -m pytest -q"}, '{"exit_code":1}')
        self.assertIsNone(check_fabricated_evidence_claim("I ran pytest. It failed.", t))

    def test_command_inside_code_mode(self):
        t = self.tracker()
        t.record_tool_result("code_mode", {}, '{"ok":true,"commands_run":[{"command":"rg pear","exit_code":1}]}')
        self.assertIsNone(check_fabricated_evidence_claim("I ran rg.", t))
        self.assertIsNotNone(check_fabricated_evidence_claim("I ran pytest.", t))

    def test_resume_excludes_synthetic_text_and_rejected_draft(self):
        a = self.agent()
        messages = [
            {"role": "user", "content": "[Compacted session context]\n\n[Semantic progress checklist]\nSummary only"},
            {"role": "user", "content": "Real question\n\n<workspace_files count=\"1\">\nhidden\n</workspace_files>"},
            {"role": "user", "content": "[Background job completed]\noutput from job"},
            {"role": "assistant", "content": "Rejected answer"},
            {"role": "user", "content": "[Evidence Verification Gate]\n- Please check that."},
            {"role": "assistant", "content": "Corrected answer"},
        ]
        a.session_store.save_messages("example", messages, cwd=str(self.root))
        self.assertTrue(a.load_session("example"))
        entries, count = a._get_transcript_snapshot()
        self.assertEqual(count, 1)
        self.assertEqual([(m["role"], m["text"]) for m in entries],
                         [("user", "Real question"), ("assistant", "Corrected answer")])
        self.assertEqual(latest_exchange(a.messages), ("Real question", "Corrected answer"))
        digest, _ = extract_session_digest(a.messages)
        self.assertNotIn("Rejected answer", digest)
        self.assertNotIn("Please check that", digest)

    def test_compactor_output_does_not_become_human_quote(self):
        a = self.agent()
        msgs = [{"role": "user", "content": f"Question {i}"} for i in range(12)]
        result = compact_conversation(msgs, protect_tail=2)
        self.assertTrue(result.compacted)
        a._hydrate_verbatim_from_messages(result.messages)
        entries, count = a._get_transcript_snapshot()
        self.assertEqual(count, 1)
        self.assertEqual([m["text"] for m in entries], ["Question 10", "Question 11"])

    def test_literal_marker_inside_text_survives(self):
        a = self.agent()
        text = "Explain [Compacted conversation summary] in this log."
        a._hydrate_verbatim_from_messages([{"role": "user", "content": text}])
        records, count = a._get_transcript_snapshot()
        self.assertEqual(count, 0)
        self.assertEqual(records[0]["text"], text)

    def test_retention_ids_and_lookup_coverage(self):
        a = self.agent()
        for index in range(502):
            a._record_verbatim_turn("user", f"Event {index}")
        a._record_verbatim_turn("assistant", "x" * 8000 + "missing suffix")
        records, _ = a._get_transcript_snapshot()
        self.assertEqual([r["turn"] for r in records], list(range(4, 504)))
        result = json.loads(read_archive_tool(None, mode="transcript", query="Event", limit=3,
                                              transcript_getter=a._get_transcript_snapshot))
        self.assertTrue(result["has_more"])
        self.assertEqual(result["match_count"], 3)
        self.assertEqual(result["coverage"]["clipped_turns"], 1)
        self.assertIn("warning", result["coverage"])

    def replay(self, *drafts, prompt="What happened earlier?", limit=4, prior=(), strict=True):
        # Stop at the local client boundary. Tool execution and session storage remain real.
        visible, calls = [], []
        ns = SimpleNamespace

        def create(**kwargs):
            calls.append(kwargs)
            text = drafts[len(calls) - 1]
            return iter(ns(choices=[ns(delta=ns(content=part), finish_reason=end)])
                        for part, end in [(text[:4], None), (text[4:], "stop")])

        a = self.agent()
        a._client = ns(chat=ns(completions=ns(create=create)))
        a.on_token = visible.append
        for role, text in prior:
            a._record_verbatim_turn(role, text)
        flags = {"DARKWING_STRICT_EVIDENCE": "1" if strict else "0"}
        with (patch.dict(os.environ, flags),
              patch("darkwing.core.agent.is_loopback_listening", return_value=True),
              patch("darkwing.core.agent.wait_for_slot_idle"),
              patch("darkwing.core.agent.measure_exact_local_context", return_value=None)):
            result = a.run(prompt, max_iterations=limit)
        self.assertFalse(result.get("error"), result.get("error"))
        self.assertEqual(len(calls), len(drafts))
        return result, "".join(visible)

    def test_report_heading_and_stream(self):
        draft = 'GREP OF ALL CONVERSATION FILES:\n"blue folder" appears only in my logs.'
        result, visible = self.replay(draft, "I have no verified search result.")
        self.assertTrue(result["evidence_claim_gate_triggered"])
        self.assertEqual(visible, "I have no verified search result.")
        self.assertEqual(result["final_response"], visible)

    def test_same_bad_claim_cannot_pass_on_retry(self):
        result, visible = self.replay("I ran grep.", "I actually checked the transcript.")
        self.assertTrue(result["evidence_claim_withheld"])
        self.assertEqual(result["final_response"], visible)
        self.assertNotIn("I ran grep", visible)
        self.assertNotIn("I actually checked", visible)

    def test_final_allowed_iteration_withholds_without_retry(self):
        result, visible = self.replay("I searched the transcript.", limit=1)
        self.assertTrue(result["evidence_claim_withheld"])
        self.assertIn("withheld", visible)

    def test_current_prompt_is_not_prior_evidence(self):
        result, visible = self.replay('Your earlier correction: "save the blue folder"',
                                      "There is no earlier match in the available record.",
                                      prompt='Did I earlier say "save the blue folder"?')
        self.assertTrue(result["evidence_claim_gate_triggered"])
        self.assertNotIn("blue folder", visible)

    def test_earlier_confirmation_is_not_first_occurrence(self):
        prior = (("assistant", "Let's use the blue folder."), ("user", "Yes, the blue folder."))
        result, visible = self.replay('You first said "the blue folder".',
                                      'I first said "the blue folder".', prior=prior)
        self.assertFalse(result.get("evidence_claim_withheld"))
        self.assertEqual(visible, 'I first said "the blue folder".')

    def test_quote_attribution_has_to_match_role(self):
        result, visible = self.replay('You wrote earlier: “check the date”',
                                      'I wrote earlier: “check the date”', prior=(("assistant", "check the date"),))
        self.assertTrue(result["evidence_claim_gate_triggered"])
        self.assertEqual(visible, 'I wrote earlier: “check the date”')

    def test_valid_quote_containing_an_action_is_not_a_new_action(self):
        quote = 'You said earlier: "I ran grep."'
        result, visible = self.replay(quote, prior=(("user", "I ran grep."),))
        self.assertFalse(result.get("evidence_claim_gate_triggered"))
        self.assertEqual(visible, quote)

    def test_valid_report_heading_after_real_search(self):
        t = self.tracker()
        t.record_tool_result("terminal", {"command": "rg pear"}, '{"exit_code":0,"output":"pear"}')
        self.assertIsNone(check_fabricated_evidence_claim("Grep results:\npear", t))

    def test_unrelated_negation_cannot_hide_false_claim(self):
        self.assertIsNotNone(check_fabricated_evidence_claim(
            "No context truncation occurred. My context was compacted yesterday.", self.tracker()
        ))

    def test_regular_streaming_preserves_ordinary_replies(self):
        result, visible = self.replay("The total is 34.", strict=False)
        self.assertEqual(visible, "The total is 34.")
        self.assertEqual(result["final_response"], visible)

    def test_search_files_satisfies_repo_grep_but_not_transcript_grep(self):
        t = self.tracker()
        t.record_tool_result("search_files", {"query": "VirtualAlloc"}, '{"matches": [{"path": "a.py", "line": 1}]}')
        self.assertIsNone(check_fabricated_evidence_claim("I grepped the codebase.", t))
        self.assertIsNotNone(check_fabricated_evidence_claim("I grepped the transcript.", t))

    def test_harness_system_event_filtered_from_restored_transcript(self):
        a = self.agent()
        a._hydrate_verbatim_from_messages([
            {"role": "user", "content": "Real question"},
            {"role": "user", "content": "[Harness System Event — Automated background job completed]\njob_id: bg_1"},
            {"role": "assistant", "content": "Real answer"},
        ])
        entries, count = a._get_transcript_snapshot()
        self.assertEqual(count, 0)
        self.assertEqual([(e["role"], e["text"]) for e in entries], [("user", "Real question"), ("assistant", "Real answer")])

    def test_bench_progress_no_user_or_model_text(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        err, out = StringIO(), StringIO()
        with patch.dict(os.environ, {"DARKWING_BENCH_PROGRESS": "1"}), redirect_stderr(err), redirect_stdout(out):
            result, visible = self.replay("I ran grep on DRAFT_CANARY.", "FINAL_CANARY", prompt="USER_CANARY")
        self.assertEqual(visible, "FINAL_CANARY")
        self.assertEqual(result["final_response"], visible)
        self.assertNotIn("[dw-bench]", out.getvalue())
        lines = [s for s in err.getvalue().splitlines() if s.startswith("[dw-bench]")]
        events = " ".join(lines)
        self.assertNotIn("CANARY", events)
        self.assertEqual(events.count("stage=evidence_retry "), 1)
        self.assertEqual(events.count("stage=stream_active "), 2)
        self.assertIn("stage=finished api_calls=2", events)

    def test_bench_progress_off_preserves_output(self):
        from contextlib import redirect_stderr
        from io import StringIO
        err = StringIO()
        with patch.dict(os.environ, {"DARKWING_BENCH_PROGRESS": "0"}), redirect_stderr(err):
            _, visible = self.replay("Plain reply.")
        self.assertEqual(visible, "Plain reply.")
        self.assertNotIn("[dw-bench]", err.getvalue())

    def test_bench_progress_closed_pipe(self):
        from darkwing.core.agent import _bench_event
        with patch.dict(os.environ, {"DARKWING_BENCH_PROGRESS": "1"}), patch("sys.stderr") as err:
            err.write.side_effect = BrokenPipeError()
            _bench_event("finished", api_calls=2)
            err.write.assert_called()
