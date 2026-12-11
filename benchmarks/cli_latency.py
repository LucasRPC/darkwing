"""Offline timings. Run python -m benchmarks.cli_latency from the checkout."""
import json
import statistics
import tempfile
from types import SimpleNamespace
import subprocess
import sys
import time
from pathlib import Path

from darkwing.cli.ui import DarkwingUI, _git_info
from darkwing.runtime.local_qwen import LocalEngineHub


def measure(fn, repeats=7):
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(samples), 3)


def fragmented_call_ms():
    """Measure agent-side assembly with prebuilt deltas and no HTTP or GPU."""
    from darkwing.config import AgentSettings
    from darkwing.core.agent import DarkwingAgent

    def chunk(name, arguments):
        function = SimpleNamespace(name=name, arguments=arguments)
        call = SimpleNamespace(index=0, id="fixture", function=function)
        delta = SimpleNamespace(tool_calls=[call])
        return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

    chunks = [chunk("write_file", '{"content":"')]
    chunks.extend([chunk("", "abcdefgh")] * 20000)
    chunks.append(chunk("", '"}'))
    client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **kw: iter(chunks))))
    with tempfile.TemporaryDirectory() as root:
        settings = AgentSettings(provider="custom-openai", model="fixture",
                                 base_url="https://fixture.invalid/v1")
        agent = DarkwingAgent(settings=settings, client=client, cwd=root, home=Path(root),
                              enable_sessions=False, on_token=lambda text: None)

        def invoke():
            msg, _ = agent._call_model(
                full_messages=[{"role": "user", "content": "fixture"}],
                tools=[], iteration=1, user_text="fixture", force_local_only=True,
            )
            assert len(json.loads(msg["tool_calls"][0]["function"]["arguments"])["content"]) == 160000

        try:
            return measure(invoke)
        finally:
            agent.close()


def main():
    ui = DarkwingUI(history_path=Path("results/benchmark-history"))
    hub = LocalEngineHub()
    print(json.dumps({
        "help_ms": measure(lambda: subprocess.run(
            [sys.executable, "-m", "darkwing.cli.main", "--help"],
            stdout=subprocess.DEVNULL, check=True)),
        "status_ms": measure(hub.statuses),
        "git_ms": measure(lambda: _git_info(".")),
        "toolbar_1000_ms": measure(lambda: [
            ui.build_toolbar(model="sample", last_ctx_tokens=4000, width=90)
            for _ in range(1000)]),
        "tool_args_20000_fragments_ms": fragmented_call_ms(),
    }, indent=2))


if __name__ == "__main__":
    main()
