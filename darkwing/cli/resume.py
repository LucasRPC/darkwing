"""Keyboard-driven session selection over a snapshot of saved metadata."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time

from rich.cells import cell_len, set_cell_size

from darkwing.tools.file_safety import redact_secrets


def clean(value) -> str:
    text = " ".join(str(value or "").split())
    return "".join(c for c in text if c.isprintable())


def age(timestamp: float) -> str:
    delta = max(0, int(time.time() - timestamp))
    if delta < 60:
        return "now"
    if delta < 3600:
        return f"{delta // 60}m ago"
    if delta < 86400:
        return f"{delta // 3600}h ago"
    return datetime.fromtimestamp(timestamp).strftime("%d %b")


def filter_rows(rows, query):
    words = query.casefold().split()
    if not words:
        return rows
    return [row for row in rows if all(word in row["_search"] for word in words)]


def prepare(rows):
    for row in rows:
        row["title"] = clean(redact_secrets(row["title"])[0]) or "Untitled"
        row["_search"] = " ".join(row.get(k) or "" for k in ("session_id", "cwd", "title", "model")).casefold()
    return rows


def select(ui, agent, query: str) -> str | None:
    store = agent.session_store
    if store is None:
        ui.info("Sessions disabled.")
        return None
    current = agent.settings.session_id
    if query == current:
        ui.info("Already in this session.")
        return None
    if query and store.get_session(query):
        return query
    rows = prepare(store.resume_index(agent.cwd, current))
    if not rows:
        ui.info("No other saved sessions yet.")
        return None
    if query.casefold() == "last":
        matches = [r for r in rows if r["here"]][:1]
    elif query.isdecimal():
        number = int(query) if len(query) < 10 else 0
        matches = [rows[number - 1]] if 0 < number <= len(rows) else []
    else:
        prefix = query.casefold()
        matches = [r for r in rows if r["session_id"].casefold().startswith(prefix)
                   or r["session_id"].casefold().removeprefix("dw_").startswith(prefix)]
        if not matches:
            matches = filter_rows(rows, query)
    if not matches:
        ui.warn("No matching session. Use /resume to browse all workspaces.")
        return None
    if query and len(matches) == 1:
        return matches[0]["session_id"]
    if ui._ptk_session is not None:
        return ui.pick_session(matches)
    if query:
        ui.info(f"{len(matches)} matches. Use a longer ID or a row number.")
    ui.render_sessions(matches[:20], numbers={r["session_id"]: i for i, r in enumerate(rows, 1)})
    return None


def pick(rows, *, input=None, output=None):
    from prompt_toolkit.application import Application, get_app
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import HSplit, Layout, Window
    from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
    from prompt_toolkit.layout.processors import BeforeInput

    if rows and "_search" not in rows[0]:
        prepare(rows)
    selected = 0
    matches = rows
    keys = KeyBindings()

    def search(buffer):
        nonlocal selected, matches
        selected = 0
        matches = filter_rows(rows, buffer.text)

    def move(event):
        nonlocal selected
        delta = {"up": -1, "down": 1, "pageup": -6, "pagedown": 6}[event.key_sequence[0].key.value]
        selected = max(0, min(len(matches) - 1, selected + delta))

    for key in ("up", "down", "pageup", "pagedown"):
        keys.add(key, eager=True)(move)

    @keys.add("enter", eager=True)
    def accept(event):
        if matches:
            event.app.exit(result=matches[selected]["session_id"])

    @keys.add("escape", eager=True)
    @keys.add("c-c", eager=True)
    @keys.add("c-d", eager=True)
    def cancel(event):
        event.app.exit(result=None)

    def render():
        size = get_app().output.get_size()
        width = max(12, size.columns - 2)
        visible = min(7, max(1, size.rows - 8))
        first = max(0, min(selected - visible // 2, len(matches) - visible))
        lines = []
        def line(text, style="#94a3b8"):
            text = clean_line(text, width)
            lines.extend([(style, text), ("", "\n")])

        count = "session" if len(matches) == 1 else "sessions"
        line(f"  {len(matches)} {count}    Up/Down select    Enter resume    Esc cancel")
        if not matches:
            line("  No matches. Try a title, folder, model or ID.")
        for i in range(first, min(len(matches), first + visible)):
            row = matches[i]
            folder = "here" if row.get("here") else clean(Path(row["cwd"]).name)
            label = clean_line(row["title"], max(4, width - 28))
            prefix = " > " if selected == i else "   "
            line(f"{prefix}{age(row['updated_at']):<8} {set_cell_size(label, max(4, width-28))}  {folder}",
                 "bg:#203b43 #a3f4e0 bold" if selected == i else "#cbd5e1")
        if matches:
            row = matches[selected]
            line(f"  {clean(row['session_id'])}   {clean(row['model'])}   {clean(row['cwd'])}", "#82dacf")
            detail = (row.get("preview") or "").splitlines()
            preview = next((s for s in detail if s.startswith(("Last recorded", "Recovery", "Assistant report"))), "")
            line("  " + clean(preview or row["title"]))
        return lines[:-1]

    def clean_line(text, width):
        return text if cell_len(text) <= width else set_cell_size(text, width - 1) + "…"

    field = BufferControl(buffer=Buffer(multiline=False, on_text_changed=search),
                          input_processors=[BeforeInput("  Resume  /  ", "bold #5eead4")])
    layout = Layout(HSplit([Window(field, height=1),
                           Window(FormattedTextControl(render), dont_extend_height=True)]), focused_element=field)
    app = Application(layout=layout, key_bindings=keys, input=input, output=output, erase_when_done=True)
    app.timeoutlen = 0.15
    return app.run()
