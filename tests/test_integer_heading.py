"""A repeated integer may identify one answer even when prose follows it."""
import pytest

from darkwing.core.answer import ReplyConstraint
from darkwing.core.verifier import TurnEvidenceTracker


@pytest.mark.parametrize(("text", "want"), [
    ("**24**\n\nTotal = 6 * 4 = **24**.", "24"),
    ("**-7**\n\nBalance = -7. Starting from 2, subtracting 9 leaves -7.", "-7"),
    ("**0**\r\n\r\nDifference = 0.", "0"),
])
def test_confirmed_integer_heading(text, want):
    tracker = TurnEvidenceTracker(".", "Return just an integer.")
    assert tracker.checked_reply(text, complete=False) == text
    assert tracker.checked_reply(text) == want
    assert tracker.reply_status == "normalized"
    assert TurnEvidenceTracker(".", "Explain the result.").checked_reply(text) == text


@pytest.mark.parametrize("text", [
    "**7**\n\nGuess = 7. Actually, the answer is 8.",
    "**7**\n\nTotal = 8. The count starts at 7.",
    "**7**\n\nTotal = 7. I am not sure it is 7.",
    "**7**\n\nThe wrong answer = 7.",
    "**7**\n\nTotal = 7. The answer is 8, not 7.",
    "**7**\n\nTotal = 7. Maybe 7.",
    "**7**\n\nTotal = 7. The result is **8** or 7.",
    "**7**\n\nTotal = 7. Remaining adjustment = -7.",
    "**7**\n\nTotal = 7. Ending value 1.7.",
    "**7**\n\nTotal = 7. Ending value 1/7.",
    "**7**\n\nTotal = 7. Ending value 17.",
    "**7**\n\nTotal = 7. Ending value -7.",
    "**7**\n\nTotal >= 7.",
    "**7**\n\nTotal = 7.5",
    "**7**\n\nTotal = 7, or maybe 8.\n\n7",
    "**7**\n\n7",
    "**7**\n\nTotal = 7. Result: 9. Starting point 7.",
    "**7**\n\nInterim = 7. Total = 9. Starting point 7.",
    "**7**\n\nEstimate = 7. Approximately 7.",
    "7\n8",
])
def test_ambiguous_heading_is_left_visible(text):
    assert ReplyConstraint("integer").check(text)[0] == text
