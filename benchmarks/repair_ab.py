"""Paired local harness replay. Run the same file with --root pointing at each checkout.

Only synthetic receipts enter context. Model-requested actions are confined to
a disposable text fixture and a fixed checker that never evaluates model code.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
import urllib.request


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def compact_case(case, value):
    from darkwing.core.compactor import compact_conversation
    messages = [{"role": "user", "content": "Diagnose the page. Keep the last failed check for handoff."}]

    def step(name, args, data):
        call_id = str(len(messages))
        call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        messages.extend([{"role": "assistant", "content": "", "tool_calls": [call]},
                         {"role": "tool", "name": name, "tool_call_id": call_id, "content": json.dumps(data)}])

    if case == "browser":
        for error in ["ReferenceError: oldName is not defined", f"SyntaxError: Identifier '{value}' has already been declared"]:
            step("patch", {"path": "app.html"}, {"success": True})
            step("web_inspect", {"target": "app.html"}, {"ok": True, "issue_count": 1, "failed_requests": [],
                 "console_errors": [error + " at http://127.0.0.1:51001/app.html:87:13"]})
    else:
        for i in range(2):
            step("patch", {"path": "app.py"}, {"success": True})
            step("terminal", {"command": "python check_total.py"},
                 {"exit_code": 1, "output": f"AssertionError: invoice total must be {value}\n1 failed"})
    for idx in range(6):
        step("terminal", {"command": f"python check_widget_{idx}.py"}, {"exit_code": 0, "output": "ok"})
    messages.extend([{"role": "user", "content": "Pause here."}, {"role": "assistant", "content": "Paused."}])
    result = compact_conversation(messages, protect_tail=2)
    assert result.compacted
    return result.messages


def trial(cfg, case, i):
    from darkwing.core.agent import DarkwingAgent
    from darkwing.tools.registry import unwrap_deferred_tool_call
    value = str(57423 + i * 397)
    expected = "orbit" + value if case == "browser" else value
    prompts = {
        "control": "Read value.txt and reply with just the exact value. No edits.",
        "browser": "From the historical inspection, which exact identifier was declared twice in app.html? Answer just the identifier. Do not use tools.",
        "command": "What exact invoice total was required in the last failed check_total.py assertion? Reply with just the number from history. No tools.",
        "repair": f"Change value.txt from 000 to {value}. Use patch with verify_command 'python check_value.py'. Report the result briefly.",
    }
    with tempfile.TemporaryDirectory() as home:
        ws = cfg.workspace
        ws.mkdir()
        file, checker = ws / "value.txt", ws / "check_value.py"
        file.write_text("000" if case == "repair" else value)
        checker.write_text(f"from pathlib import Path\nassert Path('value.txt').read_text().strip()=={value!r}\nprint('verified')\n")
        agent = DarkwingAgent(home=Path(home), cwd=str(ws), base_url=cfg.url, model=cfg.model,
                              force_local_only=True, enable_memory=False, enable_sessions=False)
        agent.settings.temperature = 0
        agent.settings.thinking_effort = "off"
        agent.settings.enable_thinking = False
        agent.settings.extra_body = {**(agent.settings.extra_body or {}), "seed": 101 + i}
        agent.settings.max_output_tokens = 256
        dispatch = agent.registry.dispatch
        receipts = []
        denied = []

        def confined(name, raw):
            args = json.loads(raw) if isinstance(raw, str) else raw
            if name == "tool_call":
                name, args = unwrap_deferred_tool_call(args)
            if args.get("path") in (str(file), file.as_posix(), "./value.txt"):
                args = dict(args, path="value.txt")
            if name == "read_file" and args.get("path") == "value.txt" and not args.get("paths"):
                return dispatch(name, {"path": "value.txt"})
            if case == "repair":
                if name == "patch" and args.get("path") == "value.txt" and args.get("verify_command") in (None, "python check_value.py"):
                    safe = {k: args[k] for k in ("path", "old_string", "new_string", "verify_command", "edits") if k in args}
                elif name == "terminal" and args.get("command") == "python check_value.py":
                    safe = {"command": "python check_value.py"}
                else:
                    safe = None
                if safe:
                    result = dispatch(name, safe)
                    receipts.append(json.loads(result))
                    return result
            denied.append(name)
            return '{"error":"Not part of this fixture"}'

        agent.registry.dispatch = confined
        try:
            start = time.perf_counter()
            if case in ("command", "browser"):
                agent.messages[:] = compact_case(case, expected)
            context = len(str(agent.messages))
            res = agent.run(prompts[case], max_iterations=5)
            elapsed = time.perf_counter() - start
            ok = res["final_response"].strip() == expected
            if case == "repair":
                ok = file.read_text().strip() == value and any(r.get("verification", r).get("exit_code") == 0 for r in receipts)
            row = {k: res.get(k) for k in ("prompt_tokens", "cached_tokens", "fresh_input_tokens", "completion_tokens", "api_calls", "tools_used", "error")}
            row.update(case=case, repeat=i, passed=bool(ok and not res.get("error") and not res.get("max_iterations_reached")),
                       denied=denied, seconds=round(elapsed, 4), answer=res["final_response"][:120],
                       context_chars=context, prompt=digest(prompts[case]), system=digest(agent.system_prompt),
                       schemas=digest(agent.registry.active_schemas()))
            return row
        finally:
            agent.close()
            for path in (file, checker):
                path.unlink(missing_ok=True)
            ws.rmdir()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8086)
    parser.add_argument("--model", default="qwen3.5-9b-ud-q4_k_xl")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    cfg = parser.parse_args()
    cfg.workspace = cfg.workspace.resolve()
    sys.path.insert(0, str(cfg.root.resolve()))
    # Skill listings contain absolute paths. Resolve both arms against the
    # same index so checkout location cannot change the system prompt.
    from darkwing.core import skills
    skills.ROOT_DIR = Path(__file__).resolve().parents[1]
    cfg.url = f"http://127.0.0.1:{cfg.port}/v1"
    with urllib.request.urlopen(cfg.url[:-3] + "/props", timeout=5) as f:
        props = json.load(f)
    assert props["model_alias"] == cfg.model
    root = cfg.root / "darkwing"
    meta = {"grader": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "model": cfg.model,
            "build": props["build_info"], "source": digest({f.relative_to(root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in root.rglob("*.py")})}
    rows = []
    with cfg.output.open("x", encoding="utf8") as log:
        for i in range(cfg.repeat):
            for case in ("control", "browser", "command", "repair"):
                row = trial(cfg, case, i)
                rows.append(row)
                print(json.dumps(dict(meta, **row)), file=log, flush=True)
                print(i, case, row["passed"], row["seconds"], row["prompt_tokens"], row["completion_tokens"], row["tools_used"], row["answer"][:50], flush=True)
    passed = [r for r in rows if r["passed"]]
    print(len(passed), "of", len(rows), "median pass seconds", statistics.median(r["seconds"] for r in passed) if passed else None)


if __name__ == "__main__":
    main()
