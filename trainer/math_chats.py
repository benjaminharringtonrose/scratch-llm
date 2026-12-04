"""Math conversations for the `math` source, where every calculation is a calculator call.

Pretraining text has almost no worked arithmetic, and a short SFT run taught the model the look of
column-by-column working but not the digits (it wrote "23 + 48 = 28"). So Scratch does not compute: it
writes the calculation as <<156 + 289>>, and the runtime inserts " = 445" (calculator.py, and
src/llm/calculator.ts in the app). These conversations teach it to set up the right calculation:

- plain arithmetic in many phrasings, with words ("times", "take away") turned into + - × ÷
- longer expressions, decimals, percentages, and averages
- one- and two-step word problems, and follow-ups ("now add 7") that build on the last answer
- a few things that need no calculator (even or odd, which number is bigger)

The results after each call are written in, as the runtime would, but sft.py leaves them out of the
loss. Questions in evalset/math.json are never generated (by exact text and by operands).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path

import calculator

ROOT = Path(__file__).resolve().parent
Turns = list[tuple[str, str]]

NAMES = [
    "Sam", "Mia", "Leo", "Ava", "Noah", "Zoe", "Omar", "Lily", "Ben", "Emma", "Ravi", "Chloe", "Jack", "Nora",
    "Theo", "Ivy", "Kai", "Ruby", "Max", "Ella", "Finn", "Maya", "Eli", "Rosa", "Jin", "Lucy", "Amir", "Hana",
]
ITEMS = [
    "apples", "stickers", "marbles", "books", "cookies", "pencils", "cards", "shells", "stamps", "balloons",
    "toy cars", "crayons", "eggs", "flowers", "coins", "blocks", "candies", "beads", "rocks", "oranges",
]
CONTAINERS = ["boxes", "bags", "jars", "baskets", "packs", "rows", "shelves", "trays"]
PRICED = ["pen", "notebook", "ticket", "sandwich", "toy", "cupcake", "comic", "plant", "ball", "game"]

OPS = {
    "+": ["{a} + {b}", "{a} plus {b}", "{a}+{b}", "the sum of {a} and {b}", "{a} and {b} added together"],
    "-": ["{a} - {b}", "{a} minus {b}", "{a}-{b}", "{a} take away {b}", "{b} subtracted from {a}"],
    "*": ["{a} × {b}", "{a} * {b}", "{a} x {b}", "{a} times {b}", "{a} multiplied by {b}", "{a}*{b}",
          "the product of {a} and {b}"],
    "/": ["{a} ÷ {b}", "{a} / {b}", "{a} divided by {b}", "{a}/{b}"],
}
VERB = {"+": "add {a} and {b}", "-": "subtract {b} from {a}", "*": "multiply {a} by {b}", "/": "divide {a} by {b}"}
SYMBOL = {"+": "+", "-": "-", "*": "×", "/": "÷"}
ASK = [
    "What is {e}?", "What's {e}?", "what is {e}", "whats {e}", "Calculate {e}.", "Can you work out {e}?",
    "{e} = ?", "{e}=?", "Solve {e}.", "What does {e} equal?", "How much is {e}?", "Quick question: what is {e}?",
    "Please tell me {e}.", "{e}", "What is {e} equal to?", "Help me with {e}.",
]
ASK_VERB = ["Can you {v}?", "Please {v}.", "{v}.", "How do I {v}?", "Could you {v} for me?"]


def held_out() -> tuple[set[str], set[tuple[str, int, int]]]:
    path = ROOT / "evalset" / "math.json"
    if not path.exists():
        return set(), set()
    cases = json.loads(path.read_text())["questions"]
    texts = {case["question"].strip().lower() for case in cases}
    keys = {(case["key"][0], case["key"][1], case["key"][2]) for case in cases if case.get("key")}
    return texts, keys


HELD_TEXTS, HELD_KEYS = held_out()


def call(expression: str) -> tuple[str, str]:
    """A calculator call as the runtime completes it ("<<2 × 3>> = 6"), and its value."""
    value = calculator.evaluate(expression)
    if value is None:
        raise ValueError(expression)
    return f"<<{expression}>>{calculator.result_text(value)}", value


def calc(op: str, a: float, b: float) -> tuple[str, str]:
    return call(f"{a} {SYMBOL[op]} {b}")


def operands(rng: random.Random) -> tuple[str, int, int]:
    if rng.random() < 0.25:  # small facts
        op = rng.choice("+-*/")
        if op in "+*":
            return op, rng.randint(0, 12), rng.randint(0, 12)
        if op == "-":
            a = rng.randint(0, 20)
            return op, a, rng.randint(0, a)
        b = rng.randint(1, 12)
        return op, b * rng.randint(0, 12), b
    op = rng.choice("+-*/")
    n = rng.choice([2, 2, 3, 3, 3, 4, 4, 5])
    if op == "+":
        return op, rng.randint(10, 10**n - 1), rng.randint(1, 10 ** rng.randint(1, n) - 1)
    if op == "-":
        a = rng.randint(10, 10**n - 1)
        return op, a, rng.randint(1, a) if rng.random() < 0.9 else rng.randint(a + 1, a + 500)
    if op == "*":
        return op, rng.randint(2, 10 ** min(n, 3) - 1), rng.randint(2, 99 if rng.random() < 0.6 else 9)
    b = rng.randint(2, 25)
    return op, (b * rng.randint(2, 400) if rng.random() < 0.75 else rng.randint(10, 9999)), b


def fresh_operands(rng: random.Random) -> tuple[str, int, int]:
    """Operands that are not an eval question (either order for + and x)."""
    while True:
        op, a, b = operands(rng)
        if (op, a, b) not in HELD_KEYS and not (op in "+*" and (op, b, a) in HELD_KEYS):
            return op, a, b


def ask(op: str, a: float, b: float, rng: random.Random) -> str:
    if rng.random() < 0.15:
        return rng.choice(ASK_VERB).format(v=VERB[op].format(a=a, b=b)).capitalize()
    return rng.choice(ASK).format(e=rng.choice(OPS[op]).format(a=a, b=b))


def answer(work: str, value: str, rng: random.Random) -> str:
    return rng.choice([f"{work}.", f"{work}.", f"Let me calculate: {work}.", f"{work}, so the answer is {value}.",
                       f"Using the calculator: {work}. The answer is {value}."])


def arithmetic(rng: random.Random) -> Turns:
    op, a, b = fresh_operands(rng)
    work, value = calc(op, a, b)
    return [(ask(op, a, b, rng), answer(work, value, rng))]


def decimals(rng: random.Random) -> Turns:
    op = rng.choice("+-*/")
    a = round(rng.uniform(0.1, 200), rng.choice([1, 2]))
    b = round(rng.uniform(0.1, 50), 1) if op != "/" else rng.choice([2, 4, 5, 10, 0.5, 2.5])
    work, value = calc(op, a, b)
    return [(ask(op, a, b, rng), answer(work, value, rng))]


def expression(rng: random.Random) -> Turns:
    kind = rng.randrange(4)
    a, b, c = rng.randint(2, 60), rng.randint(2, 60), rng.randint(2, 12)
    if kind == 0:
        text = f"({a} + {b}) × {c}"
    elif kind == 1:
        text = f"{a} + {b} × {c}"
    elif kind == 2:
        text = f"{a * c} ÷ {c} - {b}" if rng.random() < 0.5 else f"{a} × {c} - {b}"
    else:
        text = f"{a} + {b} + {c}" if rng.random() < 0.5 else f"{a} - {b} + {c}"
    question = rng.choice(["What is {e}?", "Calculate {e}.", "{e} = ?", "Work out {e}."]).format(e=text)
    work, value = call(text)
    return [(question, answer(work, value, rng))]


def percent_or_average(rng: random.Random) -> Turns:
    if rng.random() < 0.5:
        p = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80, 90])
        n = rng.choice([20, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300, 500, 1000, rng.randint(10, 999)])
        work, value = call(f"{p} ÷ 100 × {n}")
        question = rng.choice([f"What is {p}% of {n}?", f"What's {p} percent of {n}?", f"Find {p}% of {n}."])
        return [(question, f"{p}% of {n} is {p}/100 of it: {work}. So {p}% of {n} is {value}.")]
    numbers = [rng.randint(1, 100) for _ in range(rng.randint(2, 5))]
    listed = ", ".join(map(str, numbers[:-1])) + f" and {numbers[-1]}"
    work, value = call(f"({' + '.join(map(str, numbers))}) ÷ {len(numbers)}")
    question = rng.choice([f"What is the average of {listed}?", f"Find the mean of {listed}."])
    return [(question, f"Add them up and divide by how many there are ({len(numbers)}): {work}. "
                       f"The average is {value}.")]


def word_problem(rng: random.Random) -> Turns:
    name, other = rng.sample(NAMES, 2)
    item = rng.choice(ITEMS)
    kind = rng.randrange(9)
    hi = 500 if rng.random() < 0.3 else 40
    if kind == 0:
        a, b = rng.randint(2, hi), rng.randint(2, hi)
        q = rng.choice([f"{name} has {a} {item} and gets {b} more. How many {item} does {name} have now?",
                        f"{name} had {a} {item}. {other} gave {name} {b} more. How many {item} does {name} have?",
                        f"There are {a} {item} in one box and {b} in another. How many {item} are there altogether?"])
        work, v = calc("+", a, b)
        return [(q, f"Add them: {work}. There are {v} {item} in total.")]
    if kind == 1:
        a = rng.randint(5, hi)
        b = rng.randint(1, a)
        q = rng.choice([f"{name} has {a} {item} and gives {b} to {other}. How many {item} does {name} have left?",
                        f"{name} had {a} {item} and lost {b}. How many does {name} have now?",
                        f"There were {a} {item}. {name} used {b} of them. How many {item} are left?"])
        work, v = calc("-", a, b)
        return [(q, f"Subtract: {work}. {v} {item} are left.")]
    if kind == 2:
        a, b = rng.randint(2, 40), rng.randint(2, 24)
        box = rng.choice(CONTAINERS)
        q = rng.choice([f"There are {a} {box} with {b} {item} in each. How many {item} are there?",
                        f"{name} buys {a} {box} of {item}. Each has {b} {item}. How many {item} does {name} have?"])
        work, v = calc("*", a, b)
        return [(q, f"Multiply the number of {box} by how many are in each: {work}. There are {v} {item}.")]
    if kind == 3:
        b, each = rng.randint(2, 12), rng.randint(2, 60)
        q = rng.choice([f"{name} shares {b * each} {item} equally among {b} friends. How many does each friend get?",
                        f"{b * each} {item} are split into {b} equal groups. How many {item} are in each group?"])
        work, v = calc("/", b * each, b)
        return [(q, f"Divide: {work}. Each one gets {v} {item}.")]
    if kind == 4:
        thing = rng.choice(PRICED)
        price = rng.randint(1, 90) if rng.random() < 0.6 else round(rng.uniform(0.5, 30), 2)
        n = rng.randint(2, 12)
        q = rng.choice([f"A {thing} costs ${price}. How much do {n} {thing}s cost?",
                        f"{name} buys {n} {thing}s at ${price} each. How much does {name} spend?"])
        work, v = calc("*", price, n)
        return [(q, f"Multiply the price by how many: {work}. The total is ${v}.")]
    if kind == 5:
        thing = rng.choice(PRICED)
        price = rng.randint(1, 99)
        paid = rng.choice([p for p in (5, 10, 20, 50, 100) if p > price])
        q = f"{name} buys a {thing} for ${price} and pays with ${paid}. How much change does {name} get?"
        work, v = calc("-", paid, price)
        return [(q, f"Subtract the price from what was paid: {work}. The change is ${v}.")]
    if kind == 6:
        a, b = rng.randint(2, hi), rng.randint(2, hi)
        if a == b:
            b += 1
        who = name if a > b else other
        q = f"{name} has {a} {item} and {other} has {b}. How many more does {who} have?"
        work, v = calc("-", max(a, b), min(a, b))
        return [(q, f"Find the difference: {work}. {who} has {v} more {item}.")]
    if kind == 7:  # two steps: give some to several friends
        each, friends = rng.randint(2, 9), rng.randint(2, 8)
        start = each * friends + rng.randint(0, 40)
        first, given = calc("*", each, friends)
        second, v = calc("-", start, int(given))
        q = f"{name} has {start} {item} and gives {each} to each of {friends} friends. How many {item} are left?"
        return [(q, f"First, find how many are given away: {first}. Then subtract that from what {name} started "
                    f"with: {second}. {name} has {v} {item} left.")]
    t1, t2 = rng.sample(PRICED, 2)
    p1, p2, n = rng.randint(1, 20), rng.randint(1, 40), rng.randint(2, 9)
    first, cost = calc("*", n, p1)
    second, v = calc("+", int(cost), p2)
    q = f"{name} buys {n} {t1}s at ${p1} each and one {t2} for ${p2}. How much is that in total?"
    return [(q, f"The {t1}s cost {first}. Then add the {t2}: {second}. The total is ${v}.")]


def follow_up(rng: random.Random) -> Turns:
    op, a, b = fresh_operands(rng)
    work, value = calc(op, a, b)
    first = (ask(op, a, b, rng), answer(work, value, rng))
    if "." in value or value.startswith("-"):
        return [first]
    op2 = rng.choice("+-*/")
    c = rng.randint(2, 9) if op2 in "*/" else rng.randint(1, 500)
    q2 = {"+": [f"Now add {c}.", f"And plus {c}?", f"What if you add {c} to that?", f"Add {c} to the answer."],
          "-": [f"Now subtract {c}.", f"And minus {c}?", f"Take away {c} from that.", f"What is that minus {c}?"],
          "*": [f"Now multiply that by {c}.", f"And times {c}?", f"What is that times {c}?",
                f"Multiply the answer by {c}."],
          "/": [f"Now divide that by {c}.", f"And divided by {c}?", f"Split that into {c} equal parts."]}[op2]
    work2, value2 = calc(op2, int(value), c)
    return [first, (rng.choice(q2), answer(work2, value2, rng))]


def small_facts(rng: random.Random) -> Turns:
    kind = rng.randrange(5)
    n = rng.randint(0, 9999 if rng.random() < 0.5 else 100)
    if kind == 0:
        parity = "even" if n % 2 == 0 else "odd"
        return [(rng.choice([f"Is {n} even or odd?", f"Is {n} an even number?", f"is {n} odd"]),
                 f"{n} is {parity}, because its last digit, {n % 10}, is {parity}.")]
    if kind == 1:
        work, v = calc("+", n, 1)
        return [(rng.choice([f"What comes after {n}?", f"What number is after {n}?", f"What is one more than {n}?"]),
                 f"{work}, so {v} comes after {n}.")]
    if kind == 2:
        m = rng.randint(0, 9999)
        if m == n:
            m += 1
        q = rng.choice([f"Which is bigger, {n} or {m}?", f"Which number is larger: {n} or {m}?"])
        why = ("it has more digits" if len(str(n)) != len(str(m))
               else "they have the same number of digits, and it is larger at the first digit that differs")
        return [(q, f"{max(n, m)} is bigger, because {why}.")]
    if kind == 3:
        k = rng.randint(1, 500)
        if rng.random() < 0.5:
            work, v = calc("/", 2 * k, 2)
            return [(f"What is half of {2 * k}?", f"Half means dividing by 2: {work}. Half of {2 * k} is {v}.")]
        work, v = calc("*", k, 2)
        return [(f"What is double {k}?", f"Double means multiplying by 2: {work}. Double {k} is {v}.")]
    table = rng.randint(2, 12)
    rows = "\n".join(calc("*", table, i)[0] for i in range(1, 11))
    return [(rng.choice([f"What is the {table} times table?", f"Can you list the {table} times table?",
                         f"Show me the times table for {table}."]), f"Here is the {table} times table:\n\n{rows}")]


KINDS: list[tuple[float, Callable[[random.Random], Turns]]] = [
    (0.35, arithmetic), (0.06, decimals), (0.08, expression), (0.07, percent_or_average),
    (0.26, word_problem), (0.1, follow_up), (0.08, small_facts),
]


def math_conversations(count: int = 200_000, seed: int = 0) -> list[Turns]:
    rng = random.Random(seed)
    weights = [w for w, _ in KINDS]
    makers = [m for _, m in KINDS]
    rows: list[Turns] = []
    while len(rows) < count:
        turns = rng.choices(makers, weights)[0](rng)
        if not any(user.strip().lower() in HELD_TEXTS for user, _ in turns):
            rows.append(turns)
    return rows


if __name__ == "__main__":
    for turns in math_conversations(14, seed=1):
        for user, bot in turns:
            print(f"USER: {user}\nBOT: {bot}\n")
        print("-" * 40)
