"""Opt-in paired Qwen4 development panel. Attach to an already running local server."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from openai import OpenAI

# Synthetic, public, self-contained questions. Tool requests count as failed attempts.
CASES = {
    "copy": ("Return the word RIVER with no other text.", "RIVER"),
    "extract": ("Extract both values. Return only a JSON object with these exact keys. west: 12, east: 9",
                {"west": 12, "east": 9}),
    "sort": ("Sort the integers in ascending order. Return only a JSON array of integers.\n[10,-2,7,15,3]",
             [-2, 3, 7, 10, 15]),
    "arithmetic": ("Calculate (328 - 26) * 17. Return just an integer.", "5134"),
    "trace": ("What does this Python code print? Return just an integer.\nx=5\nfor j in [2,7,3]: x = (3*x+j)%23\nprint(x)", "16"),
    "closure": ("What does this Python code print? Return just an integer.\nf=[lambda: i for i in range(5)]\nprint(sum(g() for g in f))", "20"),
    "fraction": ("A bag has 3 blue and 5 red balls. Draw two without replacement. What is the probability of exactly one blue? Return only a reduced fraction.", "15/28"),
    "schedule": ("A job takes 4 minutes. B and C start after A and take 7 and 5 minutes. D takes 3 minutes after both. With unlimited workers, find the minimum total minutes. Return just an integer.", "14"),
    "race": ("A race condition occurs with two increments of a shared counter starting at 5. Each thread reads once then writes its read value plus one. Reads and writes are atomic. List all possible final counter values in ascending order. Return only a JSON array of integers.", [6, 7]),
    "deadlock": ("Find every process in a deadlock cycle. The only wait edges are 1->2, 2->3, 3->2, 4->1, 5->5. Include self cycles. Sort ascending. Return only a JSON array of integers.", [2, 3, 5]),
    "debug": ("Find the root cause of this Python failure. Return just an integer. Give the line number that first mutates the caller's list.\n1 def f(items):\n2     tmp = items\n3     tmp.sort()\n4     return tmp[:2]", "3"),
    "state": ("An architecture has three serial stages with service times 2, 5 and 3 ms. Each stage processes one item at a time, with unlimited buffers. Starting empty, how many ms until item 11 finishes if all are ready at time 0? Return just an integer.", "60"),
}
ARMS = ("xhigh", "auto", "high", "direct", "no_tools")


def matches(text, expected):
    if isinstance(expected, str):
        return text.strip() == expected

    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate key")
        return dict(pairs)

    try:
        data = json.loads(text, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return False
    return json.dumps(data, sort_keys=True) == json.dumps(expected, sort_keys=True)


def trial(client, model, workspace, arm, prompt, expected):
    from darkwing.core.agent import DarkwingAgent

    effort = arm if arm in ("auto", "high") else "xhigh"
    if arm == "direct":
        start = perf_counter()
        result = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], temperature=0.3,
            top_p=0.9, max_tokens=16384, extra_body={"top_k": 20, "chat_template_kwargs": {"reasoning_effort": effort}},
        )
        msg = result.choices[0]
        answer = msg.message.content or ""
        tools = len(msg.message.tool_calls or [])
        error = "" if msg.finish_reason == "stop" else msg.finish_reason
        inp, out = result.usage.prompt_tokens, result.usage.completion_tokens
        efforts = [effort]
    else:
        agent = DarkwingAgent(home=workspace.parent, cwd=str(workspace), base_url=str(client.base_url).rstrip("/"),
                              model=model, force_local_only=True, enable_memory=False, enable_sessions=False)
        efforts = []
        start = perf_counter()
        try:
            agent.settings.max_output_tokens = 16384
            agent.settings.context_length = 262144
            agent.settings.thinking_effort = effort
            agent.settings.enable_thinking = effort != "auto"
            agent.registry.dispatch = lambda *a, **kw: '{"error":"tool unavailable in fixture"}'
            create = agent._client.chat.completions.create

            def observe(**kw):
                eb = kw["extra_body"]
                actual = eb["chat_template_kwargs"]["reasoning_effort"]
                efforts.append(actual)
                if (kw["model"], kw["temperature"], kw["top_p"], eb["top_k"], kw["max_tokens"]) != (model, 0.3, 0.9, 20, 16384):
                    raise ValueError("sampling or model mismatch")
                if arm == "no_tools":
                    kw.pop("tools", None)
                    kw.pop("tool_choice", None)
                return create(**kw)

            agent._client.chat.completions.create = observe
            start = perf_counter()
            result = agent.run(prompt, max_iterations=2)
            answer, tools = result["final_response"], len(result["tools_used"])
            error = result.get("error") or ""
            if not efforts or (effort != "auto" and efforts[0] != effort):
                raise ValueError("missing or incorrect native effort")
            inp, out = result["prompt_tokens"], result["completion_tokens"]
        finally:
            elapsed = perf_counter() - start
            agent.close()
    return dict(seconds=perf_counter() - start if arm == "direct" else elapsed, input=inp, output=out,
                efforts=efforts, tools=tools, passed=not error and not tools and matches(answer, expected),
                error=error, answer=answer[:200])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=8084)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    with TemporaryDirectory() as tmp, OpenAI(base_url=f"http://127.0.0.1:{args.port}/v1", api_key="local",
                                             max_retries=0, timeout=180) as client:
        os.environ.update(DARKWING_HOME=tmp, DARKWING_AMBIENT_REPO_MAP="0", DARKWING_EPOCH_ARCHIVE="0",
                          DARKWING_AUTO_VERIFY="0", DARKWING_SPEC_FIRST="0")
        workspace = Path(tmp) / "fixture"
        workspace.mkdir()
        model = client.models.list().data[0].id
        if "qwen4" not in model.lower():
            raise ValueError(f"expected Qwen4, got {model}")
        meta = dict(model=model, grader=sha256(Path(__file__).read_bytes()).hexdigest(),
                    source=sha256(b"".join(p.read_bytes() for p in sorted((root / "darkwing").rglob("*.py")))).hexdigest())
        with args.output.open("x", encoding="utf8") as log:
            for repeat in range(2):
                for i, (case, (prompt, expected)) in enumerate(CASES.items()):
                    cut = i % len(ARMS)
                    arms = ARMS[cut:] + ARMS[:cut]
                    for arm in reversed(arms) if repeat else arms:
                        start = perf_counter()
                        try:
                            row = trial(client, model, workspace, arm, prompt, expected)
                        except Exception as exc:
                            row = dict(passed=False, seconds=perf_counter() - start, error=str(exc)[:200])
                        print(json.dumps(dict(meta, repeat=repeat, case=case, arm=arm, **row)), file=log, flush=True)
                        print(repeat, case, arm, row["passed"], round(row["seconds"], 2), row.get("output"), row["error"], flush=True)
                        if row["error"] and not row.get("efforts"):
                            raise RuntimeError("unmetered attempt, panel incomplete")


if __name__ == "__main__":
    main()
