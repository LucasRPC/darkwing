def test_chat_events_deliver_once_per_tab_and_preserve_anonymous_clients(tmp_path, monkeypatch):
    import asyncio
    import json
    from uuid import uuid4

    from fastapi.testclient import TestClient

    from darkwing.core.agent import DarkwingAgent
    from darkwing.web.server import create_app

    agent = DarkwingAgent(home=tmp_path / "home", cwd=str(tmp_path))
    monkeypatch.setattr(agent, "run", lambda prompt, **kwargs: {"final_response": prompt})
    try:
        app = create_app(agent=agent, home=tmp_path / "home", cwd=str(tmp_path))
        subscribe = next(route.endpoint for route in app.routes if route.path == "/api/events")
        a, b = uuid4(), uuid4()
        streams = [subscribe(client_id=client_id).body_iterator for client_id in (a, b, None)]
        with TestClient(app) as client:
            for origin, message in ((a, "first"), (b, "second"), (None, "legacy")):
                payload = {"message": message}
                if origin:
                    payload["client_id"] = str(origin)
                response = client.post("/api/chat", json=payload)
                assert response.status_code == 200
                assert '"type": "done"' in response.text

        async def collect(stream):
            turns = []
            async for frame in stream:
                assert frame.startswith("data: "), "missing peer turn before SSE keepalive"
                event = json.loads(frame.removeprefix("data: "))
                if event["type"] == "turn_start":
                    turns.append(event["message"])
                if event["type"] == "done" and turns[-1] == "legacy":
                    break
            await stream.aclose()
            return turns

        assert [asyncio.run(collect(stream)) for stream in streams] == [
            ["second", "legacy"], ["first", "legacy"], ["first", "second", "legacy"]
        ]
    finally:
        agent.close()


def test_a_burst_cannot_drop_reasoning_tools_or_completion_in_another_tab():
    import asyncio
    import json
    from darkwing.web.server import _EventStream

    origin, peer = _EventStream(), _EventStream(peer=True)

    def publish(event):
        origin.put(event)
        peer.put(event)
        assert not isinstance(event.get("text"), list)

    for turn in ("1", "2"):
        for kind in ("reasoning", "token"):
            for _ in range(5000):
                publish({"turn_id": turn, "type": kind, "text": "a\u03bb\n"})
        for kind in ("tool", "tool_result", "usage", "done"):
            publish({"turn_id": turn, "type": kind})
    async def decode(feed):
        return [json.loads(f.removeprefix("data: ")) async for f in feed.frames()]

    all_events = []
    for feed in (origin, peer):
        feed.put(None)
        events = asyncio.run(decode(feed))
        assert len(events) < 30
        for turn in ("1", "2"):
            group = [e for e in events if e["turn_id"] == turn]
            assert [e["type"] for e in group[-4:]] == ["tool", "tool_result", "usage", "done"]
            for kind in ("reasoning", "token"):
                assert "".join(e["text"] for e in group if e["type"] == kind) == "a\u03bb\n" * 5000
        all_events.append(events)
    assert all_events[0] == all_events[1]


def test_first_frame_is_immediate_and_overloaded_peer_gets_an_explicit_error():
    import asyncio
    import json
    from darkwing.web.server import _EventStream

    feed = _EventStream(peer=True)
    feed.put({"turn_id": "1", "type": "token", "text": "first"})

    async def collect():
        iterator = feed.frames()
        assert json.loads((await anext(iterator))[6:])["text"] == "first"
        for _ in range(2050):
            feed.put({"turn_id": "1", "type": "tool"})
        feed.put({"turn_id": "1", "type": "done"})
        feed.put(None)
        assert json.loads([frame async for frame in iterator][-1][6:])["type"] == "error"

    asyncio.run(collect())


def test_offline_status_uses_one_port_snapshot_and_rechecks_when_needed(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from fastapi.testclient import TestClient
    from darkwing.core.agent import DarkwingAgent
    from darkwing.runtime import llamacpp_guard, local_qwen
    from darkwing.web import server

    home = tmp_path / "home"
    monkeypatch.setenv("DARKWING_HOME", str(home))
    snapshot = Mock(side_effect=[set(), {19822}, None])
    probe = Mock(side_effect=[True, False])
    agent = DarkwingAgent(home=home, cwd=str(tmp_path), client=object(), model="test",
                          base_url="http://127.0.0.1:19822/v1", enable_memory=False)
    try:
        app = server.create_app(home=home, cwd=str(tmp_path), agent=agent)
        monkeypatch.setattr(local_qwen, "_listening_ports", snapshot)
        monkeypatch.setattr(llamacpp_guard, "is_loopback_listening", probe)
        monkeypatch.setattr(server, "_query_gpu_vram", lambda: {})
        monkeypatch.setattr(local_qwen, "_port_busy", lambda port: False)
        monkeypatch.setattr(local_qwen, "_query_served_models", lambda *a, **kw: None)
        with TestClient(app) as client:
            assert client.get("/api/status").json()["qwen"]["state"] == "off"
            probe.assert_not_called()
            assert client.get("/api/status").json()["qwen"]["state"] == "ready"
            assert client.get("/api/status").json()["qwen"]["state"] == "off"
        assert snapshot.call_count == 3 and probe.call_count == 2
    finally:
        agent.close()


def test_idle_feed_wakes_from_inference_thread_and_cancels_without_keepalive():
    import asyncio
    import json
    import threading
    from darkwing.web.server import _EventStream

    async def run():
        feed = _EventStream(peer=True)
        stream = feed.frames()
        first = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        assert feed._waiting and not first.done()
        producer = threading.Thread(target=feed.put, args=({"type": "token", "turn_id": "t", "text": "ok"},))
        producer.start()
        assert json.loads((await asyncio.wait_for(first, 2))[6:])["text"] == "ok"
        producer.join(2)
        assert not producer.is_alive()
        waiting = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        assert feed._waiting
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        assert waiting.cancelled() and feed._waiting is None
        return feed

    disconnected = asyncio.run(run())
    # The loop has been closed. A late producer cannot schedule into it.
    disconnected.put(None)
