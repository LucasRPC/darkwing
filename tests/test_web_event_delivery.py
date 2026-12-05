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
