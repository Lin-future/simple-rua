"""Receipt lint (contract notes_for_implementers: 'Receipts state execution facts and measurements only').

Forbidden in any reason or measured entry: task words (ok, success, failed, misplaced, correct, wrong), advice (try,
use, should, instead), and true/false for a task relation (on, in, open, closed).  Also: budgets are never shown
(no steps / turns left anywhere).  `lint(text)` returns the list of violations of one formatted receipt; the tool
server records them in its trace (`info.lint`) and the tests fail on any.
"""

from __future__ import annotations

import re

TASK_WORDS = ("ok", "okay", "success", "successful", "successfully", "failed", "failure", "fail", "misplaced",
              "correct", "correctly", "incorrect", "wrong")
ADVICE_WORDS = ("try", "use", "should", "instead")
RELATIONS = ("on", "in", "open", "closed", "inside", "opened")
_WORD = re.compile(r"\b(" + "|".join(TASK_WORDS + ADVICE_WORDS) + r")\b", re.IGNORECASE)
_REL_BOOL = re.compile(r"\b(" + "|".join(RELATIONS) + r")\s*[=:]\s*(true|false|yes|no)\b", re.IGNORECASE)
_BOOL_REL = re.compile(r"\b(is|are|not)\s+(on|in|inside)\s+(the\s+)?(target|goal)\b", re.IGNORECASE)
_BUDGET = re.compile(r"\b(steps?|turns?)\s+(left|remaining)\b|\bbudget\s+(left|remaining)\b|\b\d+\s+(steps|turns)\s+left\b",
                     re.IGNORECASE)
_ALLOWED = ("STEP_BUDGET", "the step budget ran out", "the hidden step budget")


def lint(text: str) -> list[str]:
    """Violations in the first line (reason / summary) and the measured / unobserved lines of one receipt.

    Rows of perception tools (labels from the detector) and hand lines are data, not prose; detector labels can be
    any word, so rows are not linted for task words, only for budgets."""
    out: list[str] = []
    lines = str(text).splitlines()
    if not lines:
        return out
    prose = [lines[0]] + [ln for ln in lines[1:] if ln.startswith(("measured:", "unobserved:", "chosen:"))]
    for ln in prose:
        body = ln.split(": ", 1)[1] if ln.startswith(("measured:", "unobserved:", "chosen:")) else ln
        if " -> " in body:  # '{tool} -> {CODE}: reason'
            body = body.split(": ", 1)[1] if ": " in body else body
        for m in _WORD.finditer(body):
            out.append(f"forbidden word {m.group(1)!r} in: {ln}")
        for m in _REL_BOOL.finditer(body):
            out.append(f"true/false for a relation ({m.group(0)!r}) in: {ln}")
        for m in _BOOL_REL.finditer(body):
            out.append(f"relation verdict ({m.group(0)!r}) in: {ln}")
    for ln in lines:
        scrub = ln
        for a in _ALLOWED:
            scrub = scrub.replace(a, "")
        for m in _BUDGET.finditer(scrub):
            out.append(f"budget shown ({m.group(0)!r}) in: {ln}")
    return out
