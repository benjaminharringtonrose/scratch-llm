"""The calculator Scratch calls for arithmetic. src/llm/calculator.ts is the app's copy; `npm run check`
compares the two.

The model writes an expression between << and >>, like "Add them: <<156 + 289>>". When it writes >>, the
runtime (the app, eval.py) evaluates the expression and puts " = 445" into the reply, and the model goes on
from there. The model never has to work out a sum itself, only which sum to do.

In training (sft.py), the inserted result is not a target: the model learns to call the calculator, not
to guess what it returns.

Arithmetic is IEEE double, like JavaScript, so the app and Python agree: + - and x/*/× and ÷//, parentheses,
unary minus. A result is an integer when it is one, otherwise rounded to 4 decimal places. Division by
zero, a result past 1e15, or anything that is not arithmetic gives None, and nothing is inserted.
"""

from __future__ import annotations

import math
import re

import numpy as np

OPEN, CLOSE = "<<", ">>"
FENCE = "```"
ARITHMETIC = re.compile(r"^[\d\s.,+\-×x*÷/()]+$")
TOKEN = re.compile(r"\s*(\d+(?:\.\d+)?|[-+×x*÷/()])")
LIMIT = 1e15


class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens: list[str] = []
        position = 0
        while position < len(text):
            match = TOKEN.match(text, position)
            if not match:
                if text[position:].strip():
                    raise ValueError(text)
                break
            self.tokens.append(match.group(1))
            position = match.end()
        self.index = 0

    def peek(self) -> str | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self) -> str:
        token = self.peek()
        if token is None:
            raise ValueError("end")
        self.index += 1
        return token

    def expression(self) -> float:
        value = self.term()
        while self.peek() in ("+", "-"):
            value = value + self.term() if self.take() == "+" else value - self.term()
        return value

    def term(self) -> float:
        value = self.factor()
        while self.peek() in ("×", "x", "*", "÷", "/"):
            op = self.take()
            right = self.factor()
            if op in ("÷", "/"):
                if right == 0:
                    raise ZeroDivisionError
                value = value / right
            else:
                value = value * right
        return value

    def factor(self) -> float:
        token = self.take()
        if token == "-":
            return -self.factor()
        if token == "(":
            value = self.expression()
            if self.take() != ")":
                raise ValueError(")")
            return value
        if token[0].isdigit():
            return float(token)
        raise ValueError(token)


def evaluate(expression: str) -> str | None:
    """The value of an arithmetic expression as text, or None."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expression)
    if not ARITHMETIC.match(text) or not re.search(r"\d", text):
        return None
    try:
        parser = _Parser(text)
        value = parser.expression()
        if parser.peek() is not None:
            return None
    except (ValueError, ZeroDivisionError):
        return None
    if not math.isfinite(value) or abs(value) >= LIMIT:
        return None
    rounded = math.copysign(math.floor(abs(value) * 1e4 + 0.5) / 1e4, value)
    if rounded == int(rounded):
        return str(int(rounded))
    return repr(rounded)


def result_text(value: str) -> str:
    return f" = {value}"


def find_call(text: str) -> str | None:
    """The expression of a call the text has just closed with >>, outside code blocks, or None."""
    if not text.endswith(CLOSE) or text.count(FENCE) % 2 == 1:
        return None
    start = text.rfind(OPEN, 0, len(text) - len(CLOSE))
    if start < 0:
        return None
    inner = text[start + len(OPEN) : -len(CLOSE)]
    # Calls are written "<<156 + 289>>"; a space after << is code ("a << 2 >> 1") or prose.
    if CLOSE in inner or not ARITHMETIC.match(inner) or inner[:1].isspace():
        return None
    return inner


def call_result(text: str) -> str | None:
    """What to insert after text, when text has just closed a calculator call."""
    expression = find_call(text)
    value = evaluate(expression) if expression is not None else None
    return result_text(value) if value is not None else None


class ResultMask:
    """Marks inserted results (" = 445" after >>) so SFT does not train the model to predict them."""

    def __init__(self, tokenizer) -> None:  # noqa: ANN001 - text.Tokenizer
        size = len(tokenizer)
        pieces = [tokenizer.decode([token]) for token in range(size)]
        self.close = np.array(tokenizer.encode(CLOSE))
        self.equals = {token for token, piece in enumerate(pieces) if piece == " ="}
        self.minus = {token for token, piece in enumerate(pieces) if piece in (" -", "-")}
        self.point = {token for token, piece in enumerate(pieces) if piece == "."}
        self.digit = np.array([re.fullmatch(r" ?\d", piece) is not None for piece in pieces])

    def apply(self, inputs: np.ndarray, targets: np.ndarray) -> None:
        """targets[i] is the token after inputs[i]. Sets -1 on the targets of " = [-]digits[.digits]"
        right after every >>."""
        end = len(targets)
        for start in np.flatnonzero(np.isin(inputs, self.close)):
            i = int(start)
            if i >= end or targets[i] not in self.equals:
                continue
            targets[i] = -1
            i += 1
            if i < end and targets[i] in self.minus:
                targets[i] = -1
                i += 1
            while i < end and targets[i] >= 0 and self.digit[targets[i]]:
                targets[i] = -1
                i += 1
            if i + 1 < end and targets[i] in self.point and targets[i + 1] >= 0 and self.digit[targets[i + 1]]:
                targets[i] = -1
                i += 1
                while i < end and targets[i] >= 0 and self.digit[targets[i]]:
                    targets[i] = -1
                    i += 1
