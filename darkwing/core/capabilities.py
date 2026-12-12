"""Local, turn-scoped tool choices for unambiguous requests."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from darkwing.core.answer import ReplyConstraint
from darkwing.core.receipts import decode_tool_receipt
from darkwing.tools.registry import SINGLE_FILE_READ, check_schema


def _inline_word(task: str) -> bool:
    """A literal to copy, or a single supplied field with a matching output request."""
    if re.fullmatch(
        r"(?:please )?(?:return|repeat|copy|print) (?:only the word [\w-]+|"
        r"the word [\w-]+ (?:alone|with no other text))[.!]?", task, re.I,
    ):
        return True
    field = re.fullmatch(
        r"(?:please )?(?:identify|extract|find) the (?P<label>[a-z]+(?: [a-z]+){0,2}) "
        r"from the (?:record|text|line) below[.:]\s+"
        r"(?:reply with (?:that|the) (?P<alone>[a-z ]+) alone|return only the (?P<only>[a-z ]+))[.:]\s+"
        r"(?:record(?: \d+)? contains the (?P=label) |(?P=label)\s*[:=]\s*)[\w-]+[.!]?",
        task, re.I,
    )
    if not field:
        return False
    label = field["label"].lower()
    return (field["alone"] or field["only"]).lower() in {label, label.split()[-1]}


def _quantitative(task: str) -> bool:
    """A bounded numerical scenario with its own data and a closed question."""
    # An explicit edge list supplies data even when the question precedes it.
    graph = (
        re.match(r"(?:find|list|count|identify|give)\b", task, re.I)
        and re.search(r"\bedges(?: are|:)\s*\d+", task, re.I)
        and len(re.findall(r"\d+\s*->\s*\d+", task)) >= 2
    )
    if not graph and not re.match(r"(?:an?|there are|of|given|for|if|in|one|two|three|four|five)\b", task, re.I):
        return False
    if re.search(
        r"(?:^|[.!?]\s+)(?:please )?read\b|[/\\@#$\x60]|\w\.[a-z]|\b(?:my|our|your|here|this machine|current|today|latest|live|real.time|"
        r"project|workspace|repo|repository|files?|logs?|source|database|server|browser|online|web|url|api|"
        r"docs?|config|dataset|directory|folder|internet|external|stock|market|price|system|history|"
        r"previous|attached|above|below|actual|local|look up|search|inspect|fetch|"
        r"open|run|execute|check|verify|tests?|terminal|shell|python|script|tool\w*|edit|fix|patch|"
        r"write|save|create|implement|update|(?<!not )change|remove|delete|install|send|download)\b", task, re.I,
    ):
        return False
    if graph:
        return True
    quantities = re.findall(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", task, re.I)
    if len(quantities) < 2:
        return False
    return bool(re.search(
        r"\b(?:how many|how much|what|which)\b[^?]*\?$|"
        r"\b(?:give|list|find) (?:the |all |every )?(?:final|possible|minimum|maximum|total)\b", task, re.I,
    ))


@dataclass
class AnswerScope:
    mode: str
    source: str = ""
    command: str = ""
    observed: bool = False
    exit_code: int | None = None

    @classmethod
    def select(cls, tracker):
        prompt = tracker.user_prompt
        if tracker.prompt_file_deliverables:
            return None
        task = ""
        if len(prompt) <= 768:
            task = ReplyConstraint.task_text(prompt) if tracker.reply_constraint else prompt.strip()
        # Only expose a command already explicitly requested by the user.
        check = re.fullmatch(
            r"(?:please )?run (pytest(?: -q)?|npm test|cargo test|go test|python [\w-]+\.py)"
            r" and report (?:the |its )?exit code[.!]?", task, re.I,
        )
        if check and tracker.reply_constraint and tracker.reply_constraint.kind == "integer":
            return cls("verify", command=check[1])
        if tracker.prompt_cmd_deliverables:
            return None
        if task and not tracker.reply_constraint and _inline_word(task):
            return cls("answer")
        if tracker.reply_constraint and tracker.reply_constraint.kind == "identifier":
            # Formatting alone says nothing about where a symbol must be looked up.
            return None
        inline = ReplyConstraint.for_inline_input(prompt, tracker.reply_constraint)
        if inline:
            tracker.reply_constraint = inline
            return cls("answer")
        if tracker.reply_constraint:
            if source := ReplyConstraint.file_input(prompt):
                return cls("read", source=source)
            if _quantitative(task):
                return cls("answer")
        if re.fullmatch(
            r"(?:please )?(?:find (?:the )?(?:value of|references to|definition of|usages of) [\w.]+ "
            r"in (?:the |this )?(?:workspace|repo|project|codebase)|"
            r"search (?:the |this )?(?:workspace|repo|project|codebase) for (?:the symbol )?[\w.]+)"
            r"[.?]?(?: do not (?:edit|modify) (?:any )?files\.?)?", task, re.I,
        ):
            return cls("inspect")
        return None

    def schemas(self, registry):
        if self.mode == "answer":
            return []
        if self.source:
            return [SINGLE_FILE_READ]
        if self.command:
            return [check_schema(self.command)]
        names = {"read_file", "search_files"}
        return [t for t in registry.active_schemas() if t["function"]["name"] in names]

    def validate(self, message, tools, cwd):
        """Validate the whole batch before recording or dispatching any call."""
        calls = message.get("tool_calls") or []
        if "<tool_call>" in str(message.get("content")).lower():
            raise RuntimeError("Unavailable text tool call. No action was taken.")
        allowed = {t["function"]["name"] for t in tools}
        for tc in calls:
            fn = tc.get("function") or {}
            if fn.get("name") not in allowed:
                raise RuntimeError("The model requested an unavailable tool. No action was taken.")
            if self.source:
                args = json.loads(fn["arguments"])
                if (set(args) != {"path"} or not isinstance(args["path"], str)
                        or Path(cwd) / args["path"] != Path(cwd) / self.source):
                    raise RuntimeError(f"Expected a single read of {self.source}. No action was taken.")
                fn["arguments"] = json.dumps({"path": self.source})
            if self.command and (len(calls) != 1 or self.observed or json.loads(fn["arguments"]) != {"command": self.command}):
                raise RuntimeError("Expected only the requested check. No action was taken.")

    def observe(self, result, cwd):
        receipt = decode_tool_receipt(result)
        if not receipt or receipt.get("error") or receipt.get("blocked"):
            return
        if self.source:
            self.observed |= (
                "content" in receipt and not receipt.get("truncated") and receipt.get("start_line") == 1
                and Path(receipt.get("path") or "") == (Path(cwd) / self.source).resolve()
            )
        elif self.command:
            if type(receipt.get("exit_code")) is int:
                self.exit_code = receipt["exit_code"]
                self.observed = True
        else:
            self.observed = True
