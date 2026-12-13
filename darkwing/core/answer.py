"""Conservative checks for explicit, single-value replies. Never execute model text."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

_DIRECTIVE = re.compile(
    r"(?:^|(?<=[.!?\n]))[ \t]*(?:please\s+)?(?:(?:return|output|give|print|respond with|answer(?: with)?)\s+"
    r"(?:(?:only|just)\s+)?(?:the |an? )?)?(?:raw |valid )?"
    r"(?P<kind>json(?: object| array(?: of integers)?)?|identifier|integer|(?:reduced )?fraction(?: a/b)?)"
    r"(?: only)?(?:, no (?:markdown|units|explanation|prose))?(?:[.!](?=\s|$)|(?=[ \t]*(?:\n|$)))", re.I)
_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)")
_FRACTION = re.compile(r"(-?[0-9]+)/([1-9][0-9]*)")
_EXPRESSION = re.compile(r"(?:what is |calculate |compute |evaluate )?([0-9()+*/ \t-]+)[.?!]?", re.I)
_FENCED = re.compile(r"(?:^|\n)\x60{3}(?:json)?[ \t]*\n(.*?)\n\x60{3}$", re.S | re.I)


def arithmetic(expr: str):
    """Bounded exact arithmetic. Only signed integers, parentheses and four operations."""
    if len(expr) > 160 or not re.fullmatch(r"[0-9()+*/ \t-]+", expr) or not re.search(r"\d", expr):
        return None
    import ast
    from fractions import Fraction

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            x = value(node.operand)
            return -x if isinstance(node.op, ast.USub) else x
        if isinstance(node, ast.BinOp):
            a, b = value(node.left), value(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
        raise ValueError

    try:
        return value(ast.parse(expr.strip(), mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


_EQUATION = re.compile(r"([0-9()+*/ \t-]{3,160})\s*=\s*(-?[0-9]{1,48})[.]?")


def stalled_calculation(tail: str) -> bool:
    """Only repeated, provably wrong arithmetic counts. A correction resets the run."""
    if "=" not in tail or tail.count("=") < 3:
        return False
    last = ""
    expected = None
    repeats = 0
    for line in tail.splitlines():
        m = _EQUATION.fullmatch(line.strip())
        if not m:
            continue
        lhs = re.sub(r"\s*([-+*/()])\s*", r"\1", m[1].strip())
        if lhs != last:
            last, repeats = lhs, 0
            expected = arithmetic(lhs)
        if expected is None or expected == int(m[2]):
            repeats = 0
        else:
            repeats += 1
    return repeats >= 3


def _integer_heading(text: str) -> str | None:
    """Only trim prose when a standalone bold answer, an equality and the conclusion agree."""
    if len(text) > 2048:
        return None
    match = re.fullmatch(r"\*\*(-?[0-9]{1,48})\*\*\r?\n\r?\n([^\r\n]+)", text)
    if not match or not _INTEGER.fullmatch(match[1]):
        return None
    value, body = match.groups()
    body = body.replace(f"**{value}**", value)
    if "**" in body or re.search(
        r"\b(?:not|no|wrong|incorrect|failed|unverified|unsure|maybe|perhaps|actually|instead|"
        r"correction|cannot|unable|either|or|but|however|uncertain|approximately)\b|\?", body, re.I,
    ):
        return None
    # Match whole signed values only. An intermediate count or decimal suffix is insufficient.
    if not re.search(r"(?:^|\s)" + value + r"\.?$", body):
        return None
    results = re.findall(r"(?<![=<>!])=\s*(-?\d+)(?=\. |\.?$)", body)
    labels = re.findall(r"\b(?:answer|result|total)\s*(?:is|:)\s*(-?\d+)", body, re.I)
    return value if results and all(n == value for n in results + labels) else None


def _reject_constant(value):
    raise ValueError(value)


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return result


@dataclass(frozen=True)
class ReplyConstraint:
    kind: str
    expected: str | None = None

    @classmethod
    def parse(cls, prompt: str) -> ReplyConstraint | None:
        # Only an explicit output instruction can delay normal streaming.
        lower = prompt.lower()
        if "only" not in lower and "just" not in lower:
            if len(prompt) <= 180 and lower.startswith(("calculate ", "compute ", "evaluate ", "what is ")):
                expr = _EXPRESSION.fullmatch(prompt.strip())
                if expr and re.search(r"\d\s*[-+*/]", expr[1]):
                    value = arithmetic(expr[1])
                    if value is not None:
                        return cls("calculation", str(value))
            return None
        matches = [m for m in _DIRECTIVE.finditer(prompt) if re.search(r"\b(?:only|just)\b", m[0], re.I)]
        if len(matches) != 1 or prompt.count("```", 0, matches[0].start()) % 2:
            return None
        m = matches[0]
        kind = m["kind"].lower()
        if kind.startswith("json") or kind == "identifier":
            return cls(kind)
        kind = "integer" if kind == "integer" else "fraction"
        task = (prompt[:m.start()] + prompt[m.end():]).strip()
        expr = _EXPRESSION.fullmatch(task) if len(task) <= 180 else None
        if expr and re.search(r"\d\s*[-+*/]", expr[1]):
            answer = arithmetic(expr[1])
            if answer is not None and (kind == "fraction" or answer.denominator == 1):
                return cls(kind, str(answer) if kind == "integer" else f"{answer.numerator}/{answer.denominator}")
        return cls(kind)

    @staticmethod
    def task_text(prompt: str) -> str:
        # A filename ending in ".json." also matches the bare JSON directive.
        return _DIRECTIVE.sub(lambda m: "" if re.search(r"\b(?:only|just)\b", m[0], re.I) else m[0], prompt).strip()

    @staticmethod
    def file_input(prompt: str) -> str | None:
        """Recognize a single data source for a constrained reply. In-place sorts are ambiguous."""
        if len(prompt) > 512:
            return None
        task = ReplyConstraint.task_text(prompt)
        match = re.fullmatch(
            r"(?:please\s+)?(?:read|(?P<operation>sum|count|average|sort|order|reverse)\s+(?:the\s+)?"
            r"(?:numbers|integers|values|items|entries|rows|array|list)\s+(?P<relation>from|in))"
            r"\s+(?P<quote>\x60?)(?P<path>(?:[\w-]+[\\/])*[\w.-]+\.(?:json|csv|tsv|txt))(?P=quote)"
            r"(?:\s+in (?:ascending|descending) order| and return (?:the )?(?:largest|smallest|first|last) "
            r"(?:number|integer|value|item)| and return the value it contains|\.\s+do not modify it)?[.!]?", task, re.I,
        )
        if not match:
            return None
        if (match["relation"] or "").lower() == "in" and match["operation"].lower() in {"sort", "order", "reverse"}:
            return None
        return match["path"]

    @classmethod
    def for_inline_input(cls, prompt: str, constraint: ReplyConstraint | None) -> ReplyConstraint | None:
        """Require a complete expression, literal collection or local code trace, never format alone."""
        if constraint and constraint.expected is not None:
            return constraint
        if len(prompt) > 2048:
            return None
        if not constraint:
            # Only the inline path understands a qualified JSON keys directive.
            prompt, count = re.subn(r"(?<=json object) with (?:these |the following )?(?:exact )?keys\b",
                                    "", prompt, flags=re.I)
            if not count or not (constraint := cls.parse(prompt)):
                return None
        task = _DIRECTIVE.sub("", prompt, count=1).strip()
        if re.fullmatch(
            r"(?:please\s+)?(?:sort|order|reverse|sum|count|average)\s+"
            r"(?:(?:the|these|following|below|numbers|integers|values|in|ascending|descending|order|"
            r"from|smallest|largest|to|list|array)\b[\s.:,]*)*\[\s*-?\d+(?:\s*,\s*-?\d+)*\s*\][.!]?",
            task, re.I,
        ):
            return constraint
        if constraint.kind.startswith("json") and re.fullmatch(
            r"(?:extract|convert|format)(?: (?:the|both|these|following|key|values|pairs|fields))*[.:\s]+"
            r"\w+\s*:\s*-?\d+(?:\s*,\s*\w+\s*:\s*-?\d+)+[.]?", task, re.I,
        ):
            return constraint
        # Parse the snippet without executing it. Unknown names may require workspace context.
        trace = re.fullmatch(r"what (?:does|will) (?:this|the following) (?:python )?(?:code|snippet) print\?"
                             r"\s*\n(.+)", task, re.I | re.S)
        if not trace or "#" in trace[1]:
            return None
        import ast
        try:
            tree = ast.parse(trace[1])
        except (SyntaxError, ValueError, RecursionError):
            return None
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        builtins = {"print", "range", "sum", "len", "min", "max", "sorted", "enumerate"}
        if not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
                   for n in ast.walk(tree)):
            return None
        return constraint if all(
            not isinstance(n, (ast.Import, ast.ImportFrom, ast.Attribute))
            and (not isinstance(n, ast.Name) or n.id in names or n.id in builtins)
            for n in ast.walk(tree)
        ) else None

    def check(self, text: str) -> tuple[str, str]:
        """Extract a single unambiguous final value, preserving failures for inspection."""
        if not text or len(text) > 131072:
            return text, "invalid"
        candidate = text
        if self.kind == "identifier":
            match = re.fullmatch(r"(\x60?)([a-zA-Z_$][a-zA-Z0-9_$]*)\1", text)
            if not match:
                return text, "invalid"
            return match[2], "normalized" if match[1] else "valid"
        if self.kind == "calculation":
            # Without a format request, never strip prose or change a rounded decimal.
            if not (_INTEGER.fullmatch(text) or _FRACTION.fullmatch(text)):
                return text, "unchecked"
            actual = arithmetic(text)
            if actual is None:
                return text, "unchecked"
            if str(actual) == self.expected:
                return text, "verified"
            # Never silently forge/overwrite a wrong model calculation; surface the mismatch honestly.
            return text, "mismatch"
        if self.kind.startswith("json"):
            if text.count("```") == 2 and (m := _FENCED.search(text)):
                if "{" not in text[:m.start()] and "[" not in text[:m.start()]:
                    candidate = m[1].strip()
            elif not text.startswith(("{", "[")) and "\n" in text:
                # Prose followed by exactly one complete JSON structure.
                prefix, _, last = text.rpartition("\n")
                if last.startswith(("{", "[")) and not any(c in prefix for c in "{["):
                    candidate = last
            try:
                parsed = json.loads(candidate, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
            except (ValueError, RecursionError):
                return text, "invalid"
            if self.kind == "json object" and not isinstance(parsed, dict):
                return text, "invalid"
            if "array" in self.kind and not isinstance(parsed, list):
                return text, "invalid"
            if self.kind.endswith("of integers") and any(type(i) is not int for i in parsed):
                return text, "invalid"
        else:
            if self.kind == "integer" and self.expected is None and text.startswith("**"):
                if (value := _integer_heading(text)) is not None:
                    return value, "normalized"
            before, _, candidate = text.rpartition("\n")
            candidate = candidate.strip()
            if re.search(r"\b(?:i cannot|i can't|unable to|failed|unverified|not sure|no results)\b", before.lower()):
                return text, "ambiguous"
            # A list of potential answers is not a single final answer.
            if before and re.search(r"(?m)^[ \t]*(?:\*\*)?-?[0-9]+(?:/[0-9]+)?(?:\*\*)?[ \t]*$", before):
                return text, "ambiguous"
            if candidate.startswith("**") and candidate.endswith("**"):
                candidate = candidate[2:-2].strip()
            if self.kind == "integer":
                if not _INTEGER.fullmatch(candidate):
                    return text, "invalid"
            else:
                m = _FRACTION.fullmatch(candidate)
                if not m or len(candidate) > 160:
                    return text, "invalid"
                from fractions import Fraction
                ratio = Fraction(int(m[1]), int(m[2]))
                candidate = f"{ratio.numerator}/{ratio.denominator}"
            if self.expected is not None:
                return candidate, "verified" if candidate == self.expected else "mismatch"
        return candidate, "valid" if candidate == text else "normalized"
