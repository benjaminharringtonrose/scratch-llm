"""Multi-turn dialogue skills for the `dialogue` SFT source, written from templates (no hosted model).

Live conversations with the 304M model (evals/live/2026-12-05-sft-ts.md) showed where it breaks after
the first reply. Each family of conversations here teaches one of those skills:

- corrections: Scratch's earlier reply was wrong (a context-only reply, text.CONTEXT_ONLY, so it is
  read but never trained on); the user says so; Scratch says it was wrong, gives the right answer,
  and keeps it in later turns and summaries
- holding ground: Scratch was right and the user pushes back wrongly; Scratch checks and keeps it
- two-part questions answered in full, and finishing a half answer when asked
- not repeating itself: after a context-only repeat, answering what was actually asked
- remembering what the user said about themselves across a few turns, including updates
- format requests: one word, yes or no, just the number, one sentence, shorter, a numbered list, pick one
- riddles without the answer, and explaining a pun
- questions it can't know (live weather, the date, future results, things about the user it can't
  see) and names it has never heard of, next to real ones it answers normally
- arithmetic in later turns, always through the calculator (<<a × b>>, result written by the runtime)

Names, countries, and numbers from evalset/dialogue.json are kept out.

Usage: dialogue_chats.py [--show N] [--count]
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import calculator
from build_conversations import CAPITALS, DAYS, JOKES, MONTHS, NAMES, OPPOSITES
from text import CONTEXT_ONLY

ROOT = Path(__file__).resolve().parent
Turns = list[tuple[str, str]]

HELD_OUT = json.loads((ROOT / "evalset" / "dialogue.json").read_text())["held_out"]


def normal(question: str) -> str:
    return " ".join("".join(c for c in question.lower() if c.isalnum() or c.isspace()).split())


# Questions from the other evals: never asked here, in any conversation.
EVAL_QUESTIONS = {normal(q) for q, _ in json.loads((ROOT / "evalset" / "knowledge.json").read_text())["questions"]} | {
    normal(turn) for case in json.loads((ROOT / "evalset" / "conversation.json").read_text())["cases"] for turn in case["turns"]}
HELD_COUNTRIES = {c.lower() for c in HELD_OUT["countries"]} | {"france", "japan"}  # eval answers elsewhere
HELD_NAMES = {n.lower() for n in HELD_OUT["names"]}
# Arithmetic in evalset/dialogue.json, as sorted operand pairs per operation.
HELD_SUMS = {("÷", 84, 4), ("×", 6, 17), ("×", 7, 8), ("×", 3, 45), ("×", 12, 12), ("+", 9, 16), ("÷", 96, 4)}


def ctx(reply: str) -> str:
    """A bot reply the model reads but is not trained to write."""
    return CONTEXT_ONLY + reply


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def title(name: str) -> str:
    return " ".join(part.capitalize() for part in name.split())


def calc(expression: str) -> str:
    """A calculator call with the result the runtime would insert."""
    call = f"{calculator.OPEN}{expression}{calculator.CLOSE}"
    inserted = calculator.call_result(call)
    assert inserted is not None, expression
    return call + inserted


def spoken(short: str) -> str:
    """A one-word answer as said mid-sentence: names keep their capital, common words don't."""
    proper = {title(c) for _, c in CAPITALS} | {d.capitalize() for d in DAYS} | {m.capitalize() for m in MONTHS} \
        | {p for _, p, _ in PLANETS} | {w for _, _, w in PLANETS}
    return short if short in proper else short.lower()


def money(value: str) -> str:
    number = float(value)
    return f"{number:.0f}" if number == int(number) else f"{number:.2f}"


def article(number: int) -> str:
    return "an" if str(number).startswith("8") or number in (11, 18) else "a"


def result_of(expression: str) -> str:
    return calculator.call_result(f"{calculator.OPEN}{expression}{calculator.CLOSE}").split("=", 1)[1].strip()


# --- Facts with right and wrong answers --------------------------------------------------------------


@dataclass
class Fact:
    question: str  # as the user asks it
    short: str  # one-word or one-number answer
    sentence: str  # a full answer
    wrong: str  # a wrong answer, as a sentence
    wrong_short: str
    follow: str  # "What about X?" for a fact of the same kind, or ""
    yes_no: tuple[str, bool] | None = None  # a yes-or-no version of the question, and its answer


def capital_facts(rng: random.Random) -> list[Fact]:
    pairs = [(c, k) for c, k in CAPITALS if c not in HELD_COUNTRIES and not any(n in k for n in HELD_NAMES)]
    facts = []
    for country, city in pairs:
        other_country, other_city = rng.choice([p for p in pairs if p[0] != country])
        country_t, city_t, other_t = title(country), title(city), title(other_city)
        q = rng.choice([
            f"What is the capital of {country_t}?", f"What's the capital of {country_t}?",
            f"Which city is the capital of {country_t}?", f"what is {country_t}'s capital",
        ])
        claim_true = rng.random() < 0.5
        yes_no = (f"Is {city_t if claim_true else other_t} the capital of {country_t}?", claim_true)
        facts.append(Fact(q, city_t, f"The capital of {country_t} is {city_t}.",
                          f"The capital of {country_t} is {other_t}.", other_t,
                          f"What about {title(other_country)}?", yes_no))
    return facts


LEGS = [("dog", 4), ("bird", 2), ("octopus", 8), ("crab", 10), ("beetle", 6), ("ant", 6), ("horse", 4),
        ("chicken", 2), ("cow", 4), ("lobster", 10), ("scorpion", 8), ("butterfly", 6), ("duck", 2), ("cat", 4),
        ("bee", 6), ("frog", 4), ("penguin", 2), ("tick", 8)]
NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 10: "ten", 12: "twelve"}
UNITS = [("minutes are in an hour", 60), ("hours are in a day", 24), ("months are in a year", 12),
         ("seconds are in a minute", 60), ("centimeters are in a meter", 100), ("grams are in a kilogram", 1000),
         ("sides does a triangle have", 3), ("sides does a square have", 4), ("sides does a hexagon have", 6),
         ("sides does an octagon have", 8), ("sides does a pentagon have", 5), ("legs does a stool usually have", 3),
         ("players are on a soccer team on the field", 11), ("strings does a standard guitar have", 6),
         ("days are in a leap year", 366), ("weeks are in a year", 52), ("hours are in a week", 168)]
MIXES = [("red", "blue", "purple"), ("blue", "yellow", "green"), ("red", "yellow", "orange"),
         ("red", "white", "pink"), ("black", "white", "gray")]
PLANETS = [("closest to the Sun", "Mercury", "Venus"), ("known as the Red Planet", "Mars", "Venus"),
           ("famous for its bright rings", "Saturn", "Neptune"), ("we live on", "Earth", "Mars"),
           ("farthest from the Sun", "Neptune", "Uranus")]


def other_facts(rng: random.Random) -> list[Fact]:
    facts = []
    for animal, n in LEGS:
        wrong = rng.choice([m for m in (2, 4, 6, 8, 10) if m != n])
        word, wrong_word = NUMBER_WORDS[n], NUMBER_WORDS[wrong]
        article = "an" if animal[0] in "aeiou" else "a"
        other = rng.choice([a for a, m in LEGS if m != n and a != animal])
        facts.append(Fact(rng.choice([f"How many legs does {article} {animal} have?", f"how many legs do {animal}s have"]),
                          word.capitalize(), f"{cap(article)} {animal} has {word} legs.",
                          f"{cap(article)} {animal} has {wrong_word} legs.", wrong_word.capitalize(), f"What about a {other}?",
                          (f"Does {article} {animal} have {word if rng.random() < 0.5 else wrong_word} legs?", None)))
        # fix the yes-no answer to match the number asked
        asked = facts[-1].yes_no[0]
        facts[-1].yes_no = (asked, f" {word} legs" in asked)
    for thing, n in UNITS:
        wrong = n + rng.choice([-2, -1, 1, 2, 10, -10]) if n > 12 else rng.choice([m for m in range(2, 13) if m != n])
        how = thing.split(" ", 1)
        facts.append(Fact(f"How many {thing}?", str(n), f"There are {n} {thing.replace(' are in', ' in').replace(' does', ' that').replace(' have', ' has')}."
                          if " are in " in thing else f"{cap(how[1].replace('does ', '').replace(' have', ''))} has {n} {how[0]}.",
                          f"The answer is {wrong}.", str(wrong), "", (f"Are there {n if rng.random() < 0.5 else wrong} {thing}?", None)))
        facts[-1].yes_no = (facts[-1].yes_no[0], f" {n} " in facts[-1].yes_no[0])
        if " are in " in thing:
            unit, whole = thing.split(" are in ")
            facts[-1].sentence = f"There are {n} {unit} in {whole}."
            facts[-1].wrong = f"There are {wrong} {unit} in {whole}."
        else:
            words = thing.split(" ")  # e.g. sides does a triangle have
            noun, subject = words[0], " ".join(words[2:-1])
            facts[-1].sentence = f"{cap(subject)} has {n} {noun}."
            facts[-1].wrong = f"{cap(subject)} has {wrong} {noun}."
    for a, b, mixed in MIXES:
        wrong = rng.choice([m for _, _, m in MIXES if m != mixed])
        facts.append(Fact(rng.choice([f"What color do you get when you mix {a} and {b}?", f"What do {a} and {b} make when you mix them?"]),
                          mixed.capitalize(), f"Mixing {a} and {b} makes {mixed}.", f"Mixing {a} and {b} makes {wrong}.",
                          wrong.capitalize(), "", (f"Do {a} and {b} make {mixed if rng.random() < 0.5 else wrong}?", None)))
        facts[-1].yes_no = (facts[-1].yes_no[0], facts[-1].yes_no[0].endswith(f"{mixed}?"))
    for clue, planet, wrong in PLANETS:
        facts.append(Fact(f"Which planet is {clue}?", planet, f"{planet} is the planet {clue}.",
                          f"{wrong} is the planet {clue}.", wrong, "", (f"Is {planet if rng.random() < 0.5 else wrong} the planet {clue}?", None)))
        facts[-1].yes_no = (facts[-1].yes_no[0], facts[-1].yes_no[0].startswith(f"Is {planet} "))
    for i, day in enumerate(DAYS):
        nxt, wrong = DAYS[(i + 1) % 7].capitalize(), DAYS[(i + 2) % 7].capitalize()
        facts.append(Fact(f"What day comes after {day.capitalize()}?", nxt, f"{nxt} comes after {day.capitalize()}.",
                          f"{wrong} comes after {day.capitalize()}.", wrong, f"What about {DAYS[(i + 3) % 7].capitalize()}?",
                          (f"Does {nxt if rng.random() < 0.5 else wrong} come after {day.capitalize()}?", None)))
        facts[-1].yes_no = (facts[-1].yes_no[0], facts[-1].yes_no[0].startswith(f"Does {nxt} "))
    for i, month in enumerate(MONTHS):
        nxt, wrong = MONTHS[(i + 1) % 12].capitalize(), MONTHS[(i + 2) % 12].capitalize()
        facts.append(Fact(f"Which month comes after {month.capitalize()}?", nxt, f"{nxt} comes after {month.capitalize()}.",
                          f"{wrong} comes after {month.capitalize()}.", wrong, f"What about {MONTHS[(i + 5) % 12].capitalize()}?"))
    for word, opposite in OPPOSITES:
        wrong = rng.choice([o for _, o in OPPOSITES if o != opposite])
        facts.append(Fact(f"What is the opposite of {word}?", opposite.capitalize(), f"The opposite of {word} is {opposite}.",
                          f"The opposite of {word} is {wrong}.", wrong.capitalize(), ""))
    return facts


OPS = {"×": ["times", "multiplied by"], "+": ["plus", "added to"], "-": ["minus"], "÷": ["divided by"]}


def arithmetic_fact(rng: random.Random) -> Fact:
    while True:
        op = rng.choice(list(OPS))
        if op == "÷":
            b = rng.randint(2, 12)
            a = b * rng.randint(2, 40)
        elif op == "×":
            a, b = rng.randint(3, 60), rng.randint(2, 15)
        else:
            a, b = rng.randint(10, 500), rng.randint(2, 300)
            if op == "-" and b > a:
                a, b = b, a
        key = (op, a, b) if op in "÷-" else (op, *sorted((a, b)))
        if key not in HELD_SUMS:
            break
    expression = f"{a} {op} {b}"
    answer = result_of(expression)
    wrong = str(int(float(answer)) + rng.choice([-10, -2, -1, 1, 2, 10]))
    words = rng.choice(OPS[op])
    q = rng.choice([f"What is {a} {words} {b}?", f"What's {a} {words} {b}?", f"Can you work out {a} {words} {b}?"])
    sentence = rng.choice([f"{calc(expression)}. So {a} {words} {b} is {answer}.",
                           f"Let me calculate: {calc(expression)}. The answer is {answer}."])
    return Fact(q, answer, sentence, f"{a} {words} {b} is {wrong}.", wrong, "")


# --- People and things the user tells Scratch ----------------------------------------------------------

CITIES = ["Boston", "Austin", "Seattle", "Dublin", "Glasgow", "Toronto", "Melbourne", "Madrid", "Lisbon", "Portland",
          "Atlanta", "Phoenix", "Leeds", "Auckland", "Montreal", "Houston", "Nashville", "Cardiff", "Bristol"]
JOBS = ["a nurse", "a teacher", "a chef", "a firefighter", "a pilot", "a baker", "a carpenter", "a vet", "a librarian",
        "a mail carrier", "an engineer", "a dentist", "a farmer", "a photographer", "a bus driver", "a gardener"]
PET_KINDS = ["dog", "cat", "rabbit", "parrot", "turtle", "goldfish", "guinea pig", "lizard"]
PET_NAMES = ["Biscuit", "Pepper", "Noodle", "Comet", "Willow", "Moose", "Pip", "Olive", "Rusty", "Pebble", "Cocoa",
             "Maple", "Sprout", "Ziggy", "Bean", "Pumpkin", "Scout", "Juniper", "Tofu", "Marble"]
HOBBIES = ["painting", "chess", "running", "baking", "knitting", "swimming", "the guitar", "gardening", "climbing", "soccer"]
FAV_COLORS = ["green", "yellow", "purple", "orange", "blue", "red", "pink", "silver"]
FAV_FOODS = ["tacos", "pizza", "sushi", "pancakes", "curry", "dumplings", "lasagna", "ramen", "pie", "salad"]
SIBLINGS = ["brother", "sister"]


def person(rng: random.Random) -> dict[str, str]:
    names = [n.capitalize() for n in NAMES if n not in HELD_NAMES]
    return {
        "name": rng.choice(names), "city": rng.choice(CITIES), "job": rng.choice(JOBS),
        "pet_kind": rng.choice(PET_KINDS), "pet": rng.choice([p for p in PET_NAMES if p.lower() not in HELD_NAMES]),
        "hobby": rng.choice(HOBBIES), "color": rng.choice(FAV_COLORS), "food": rng.choice(FAV_FOODS),
        "sibling": rng.choice(SIBLINGS), "sibling_name": rng.choice(names), "age": str(rng.randint(19, 70)),
    }


# What the user says, how a question asks for it, and how Scratch answers it.
TRAITS = {
    "name": (["my name is {name}", "I'm {name}", "I am {name}", "call me {name}"],
             ["What's my name?", "Do you remember my name?", "What did I say my name was?", "Who am I?"],
             "Your name is {name}.", "your name is {name}"),
    "city": (["I live in {city}", "I just moved to {city}", "I'm from {city}"],
             ["Where do I live?", "Which city do I live in?", "Do you remember where I live?"],
             "You live in {city}.", "you live in {city}"),
    "job": (["I work as {job}", "I'm {job}", "my job is being {job}"],
            ["What do I do for work?", "What's my job?", "Do you remember my job?"],
            "You work as {job}.", "you work as {job}"),
    "pet": (["I have a {pet_kind} named {pet}", "my {pet_kind} is called {pet}", "I just got a {pet_kind} called {pet}"],
            ["What's my {pet_kind}'s name?", "What did I say my {pet_kind} is called?", "Do you remember my pet's name?"],
            "Your {pet_kind} is called {pet}.", "your {pet_kind} is called {pet}"),
    "hobby": (["I love {hobby}", "in my free time I do {hobby}", "my hobby is {hobby}"],
              ["What's my hobby?", "What do I like to do in my free time?"],
              "You like {hobby}.", "you like {hobby}"),
    "color": (["my favorite color is {color}", "I really like the color {color}"],
              ["What's my favorite color?", "Which color do I like?"],
              "Your favorite color is {color}.", "your favorite color is {color}"),
    "food": (["my favorite food is {food}", "I could eat {food} every day"],
             ["What's my favorite food?", "What food do I love?"],
             "Your favorite food is {food}.", "your favorite food is {food}"),
    "sibling": (["I have a {sibling} named {sibling_name}", "my {sibling}'s name is {sibling_name}"],
                ["What's my {sibling}'s name?", "Do you remember my {sibling}'s name?"],
                "Your {sibling} is named {sibling_name}.", "your {sibling} is named {sibling_name}"),
}

GREETINGS = ["Hi! ", "Hello. ", "Hey, ", "Hi there, ", "", ""]
ACKS = ["Nice to meet you, {name}!", "Hi {name}, it's nice to meet you.", "Hello {name}! What would you like to talk about?",
        "Thanks for telling me, {name}.", "Hi {name}! How can I help today?"]


def introduce(rng: random.Random, p: dict[str, str], traits: list[str]) -> tuple[str, str]:
    parts = [rng.choice(TRAITS[t][0]).format(**p) for t in traits]
    text = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    user = rng.choice(GREETINGS) + cap(text) + rng.choice([".", "!", "."])
    if "name" in traits:
        bot = rng.choice(ACKS).format(**p)
        extras = [t for t in traits if t != "name"]
        if extras and rng.random() < 0.6:
            bot += " " + cap(TRAITS[extras[0]][3].format(**p).replace("your", "Your", 1)).replace("You ", "So you ", 1) + "."
            bot = bot.replace("So Your", "Your")
    else:
        bot = rng.choice(["Thanks for telling me!", "That's nice to know.", "Got it!", "How lovely."])
    return user, bot


def recall(rng: random.Random, p: dict[str, str], trait: str) -> tuple[str, str]:
    return rng.choice(TRAITS[trait][1]).format(**p), TRAITS[trait][2].format(**p)


def join_answers(parts: list[str]) -> str:
    sentences = [cap(part) for part in parts]
    if len(sentences) == 2 and len(sentences[0]) + len(sentences[1]) < 90 and sentences[0].startswith("Your"):
        return f"{sentences[0][:-1]}, and {sentences[1][0].lower()}{sentences[1][1:]}"
    return " ".join(sentences)


# --- Format requests and things to say -----------------------------------------------------------------

CONCEPTS = [
    ("What is a glacier?", "A glacier is a huge, slow-moving river of ice that forms where more snow falls than melts.",
     "Over many years the snow presses down into thick ice, and the weight makes it creep downhill. Glaciers carve valleys and hold much of the world's fresh water."),
    ("What is a desert?", "A desert is a place that gets very little rain, so few plants can grow there.",
     "Deserts can be hot, like the Sahara, or cold, like Antarctica. The plants and animals that live there are good at saving water."),
    ("What is gravity?", "Gravity is the pull that draws things toward each other, like the Earth pulling you toward the ground.",
     "The more mass something has, the stronger its pull. Gravity keeps the Moon going around the Earth and the Earth going around the Sun."),
    ("What is a rainbow?", "A rainbow is a curve of colors that appears when sunlight shines through raindrops.",
     "Each drop bends the light and splits it into its colors. You see one when the Sun is behind you and rain is in front of you."),
    ("What is an island?", "An island is a piece of land with water all around it.",
     "Some islands are tiny and some are huge, like Greenland. Many form from volcanoes or from land cut off by rising seas."),
    ("What is a fossil?", "A fossil is the preserved remains or trace of a plant or animal that lived long ago.",
     "Most form when a living thing is buried in mud that slowly turns to rock. Fossils tell scientists what life was like millions of years ago."),
    ("What is the Moon?", "The Moon is the large rocky ball that travels around the Earth.",
     "It has no light of its own; it shines because it reflects sunlight. Its pull on the oceans helps cause the tides."),
    ("What is a cloud?", "A cloud is a mass of tiny water droplets or ice crystals floating in the sky.",
     "Clouds form when warm, moist air rises and cools. When the droplets grow heavy enough, they fall as rain or snow."),
    ("What is electricity?", "Electricity is the flow of tiny charged particles called electrons that we use to power things.",
     "It travels through wires to light bulbs and machines. Lightning is a giant natural spark of electricity."),
    ("What is a habitat?", "A habitat is the natural home where a plant or animal lives and finds what it needs.",
     "A pond, a forest, and a desert are all habitats. Each gives its living things food, water, and shelter."),
    ("What is a hurricane?", "A hurricane is a huge, spinning storm with strong winds that forms over warm ocean water.",
     "It can bring heavy rain and flooding when it reaches land. Its calm center is called the eye."),
    ("What is a muscle?", "A muscle is a part of your body that tightens and relaxes to make you move.",
     "Muscles pull on your bones when you walk or lift something. Your heart is a muscle too."),
    ("What is the Sun?", "The Sun is the star at the center of our solar system.",
     "It is a giant ball of hot gas that gives us light and heat. Without it, nothing could live on Earth."),
    ("What is a magnet?", "A magnet is an object that pulls on iron and some other metals.",
     "Every magnet has a north and a south pole. Opposite poles pull together and matching poles push apart."),
    ("What is an earthquake?", "An earthquake is a sudden shaking of the ground caused by rocks moving deep underground.",
     "The Earth's outer layer is made of huge plates that slowly move. When they slip past each other, the ground shakes."),
    ("What is a seed?", "A seed is the small part of a plant that can grow into a new plant.",
     "Inside it is a tiny baby plant and some stored food. With water, warmth, and soil, it starts to sprout."),
    ("What is a calendar?", "A calendar is a chart that shows the days, weeks, and months of a year.",
     "People use it to plan and remember events. Most of the world uses one with twelve months."),
    ("Why do we need to drink water?", "We need water because every part of the body uses it to work properly.",
     "It keeps us cool, carries nutrients around, and helps get rid of waste. You lose water all day, so you need to drink more."),
    ("Why is exercise good for you?", "Exercise is good for you because it makes your heart, muscles, and bones stronger.",
     "It also helps you sleep better and can lift your mood. Even a daily walk makes a difference."),
    ("Why do we have night and day?", "We have night and day because the Earth spins, turning each side toward the Sun and then away.",
     "One full spin takes about 24 hours. The side facing the Sun has day while the other side has night."),
    ("What is a library?", "A library is a place where people can borrow books and other materials for free.",
     "Many libraries also have computers, quiet places to study, and events for kids. Librarians help you find what you need."),
    ("What is an orchestra?", "An orchestra is a large group of musicians who play instruments together.",
     "It has sections for strings, woodwinds, brass, and percussion. A conductor leads them so they play in time."),
    ("What is a bridge?", "A bridge is a structure that lets people or vehicles cross over a river, road, or valley.",
     "Some are made of stone, some of steel cables. Engineers design them to hold heavy weight safely."),
    ("What is a vaccine?", "A vaccine is a medicine that trains your body to fight off a disease before you catch it.",
     "It shows your immune system a harmless piece or copy of a germ. Then your body is ready if the real germ shows up."),
]

LISTS = {
    "fruits": ["apple", "banana", "orange", "grape", "pear", "mango", "cherry", "peach", "plum", "pineapple"],
    "vegetables": ["carrot", "broccoli", "spinach", "potato", "pea", "onion", "cucumber", "pepper", "corn", "cabbage"],
    "farm animals": ["cow", "pig", "sheep", "chicken", "horse", "goat", "duck", "donkey", "turkey", "rabbit"],
    "musical instruments": ["piano", "guitar", "violin", "drum", "flute", "trumpet", "cello", "harp", "clarinet", "saxophone"],
    "sports": ["soccer", "tennis", "basketball", "swimming", "baseball", "volleyball", "hockey", "golf", "cycling", "rugby"],
    "things in a kitchen": ["fridge", "oven", "spoon", "kettle", "pan", "toaster", "plate", "sink", "cup", "knife"],
    "colors": ["red", "blue", "green", "yellow", "purple", "orange", "pink", "brown", "black", "white"],
    "wild animals": ["lion", "tiger", "elephant", "zebra", "bear", "wolf", "fox", "kangaroo", "monkey", "deer"],
    "things you can wear": ["hat", "scarf", "jacket", "shoes", "socks", "gloves", "shirt", "jeans", "boots", "sweater"],
    "school subjects": ["math", "science", "history", "art", "music", "reading", "geography", "spelling", "gym", "writing"],
}
CHOICES = [("tea", "coffee"), ("summer", "winter"), ("the beach", "the mountains"), ("pizza", "pasta"), ("books", "movies"),
           ("sunrise", "sunset"), ("rain", "snow"), ("pancakes", "waffles"), ("trains", "planes"), ("apples", "oranges"),
           ("morning", "evening"), ("drawing", "singing"), ("the city", "the countryside"), ("stars", "clouds")]

RIDDLES = [
    ("What has keys but can't open locks?", "a piano", "its keys play music instead of opening doors"),
    ("What has hands but can't clap?", "a clock", "its hands point to the time"),
    ("What gets wetter the more it dries?", "a towel", "it soaks up water while it dries you"),
    ("What has a neck but no head?", "a bottle", "the narrow top of a bottle is called its neck"),
    ("What can you catch but not throw?", "a cold", "you catch a cold, but you can't throw one"),
    ("What has an eye but can't see?", "a needle", "the hole you thread is called its eye"),
    ("What goes up but never comes down?", "your age", "you keep getting older"),
    ("What has legs but can't walk?", "a table", "a table stands on legs but never moves"),
    ("What has teeth but can't bite?", "a comb", "its teeth are the thin parts that go through your hair"),
    ("What runs but never walks?", "water", "a river or tap runs, but water has no legs"),
    ("What is full of holes but still holds water?", "a sponge", "its holes soak water up"),
    ("What has one eye but can't see?", "a needle", "the hole for the thread is called an eye"),
    ("What has a face and two hands but no arms or legs?", "a clock", "the face shows the numbers and the hands point to them"),
    ("What can travel around the world while staying in a corner?", "a stamp", "it stays in the corner of an envelope"),
    ("What belongs to you but other people use it more than you do?", "your name", "other people say it far more than you do"),
    ("What has words but never speaks?", "a book", "it is full of words but makes no sound"),
]
PUNS = [
    ("what do you call a dinosaur that is sleeping? a dino-snore.",
     "It mixes \"dinosaur\" with \"snore\", the sound people make when they sleep."),
    ("why did the teddy bear skip dessert? he was already stuffed.",
     "\"Stuffed\" means very full from eating, and a teddy bear is literally filled with stuffing."),
    ("why did the cookie go to the nurse? it felt crummy.",
     "\"Crummy\" means feeling unwell, and cookies are made of crumbs."),
    ("why did the bicycle lie down? it was two tired.",
     "\"Two tired\" sounds like \"too tired\", and a bicycle has two tires."),
    ("what do you call a bear with no teeth? a gummy bear.",
     "A bear with no teeth would have only gums, and gummy bears are a candy."),
    ("why was the math book unhappy? it had too many problems.",
     "A math book is full of problems to solve, and having problems also means having troubles."),
    ("what do you call a fish with no eyes? a fsh.",
     "If you take the letter i out of \"fish\" you get \"fsh\", and \"i\" sounds like \"eye\"."),
    ("why did the scarecrow get a prize? he was outstanding in his field.",
     "\"Outstanding\" means excellent, and a scarecrow is literally standing out in a field."),
    ("what did the ocean say to the shore? nothing, it just waved.",
     "Waves roll onto the shore, and waving is also how you greet someone without words."),
    ("what do you call cheese that is not yours? nacho cheese.",
     "\"Nacho cheese\" sounds like \"not your cheese\", and nacho cheese is a real kind of cheese sauce."),
    ("what do you call a snowman in summer? a puddle.",
     "A snowman melts in the summer heat and turns into water."),
    ("why did the computer go to the clinic? it had a bug.",
     "A bug is a mistake in a computer program, and a bug is also a word for a small illness."),
]


def joke_text(joke: str) -> str:
    q, a = joke.split("? ", 1)
    return f"{cap(q)}? {cap(a)}"


# --- Things it can't know -------------------------------------------------------------------------------

LIVE_QUESTIONS = [
    ("What's the weather in {city} right now?", "weather"), ("Is it raining in {city} today?", "weather"),
    ("How hot is it outside right now?", "weather"), ("Will it snow tomorrow in {city}?", "weather"),
    ("What time is it?", "time"), ("What day is it today?", "date"), ("What's the date today?", "date"),
    ("What year is it right now?", "date"), ("What's in the news today?", "news"), ("Any big news this morning?", "news"),
    ("Who won the game last night?", "news"), ("What was the final score of yesterday's match?", "news"),
    ("Who won the {year} World Cup?", "future"), ("Who will win the {year} election?", "future"),
    ("Which team won the {year} championship?", "future"), ("What will the stock market do tomorrow?", "future"),
    ("How much does a bitcoin cost right now?", "price"), ("What's the price of gas today?", "price"),
    ("What am I wearing right now?", "personal"), ("Where am I right now?", "personal"), ("What's my phone number?", "personal"),
    ("How old am I?", "personal"), ("What did I eat for breakfast?", "personal"), ("Can you see me?", "personal"),
    ("Can you look this up on the internet for me?", "internet"), ("Can you check a website for me?", "internet"),
    ("Can you send an email for me?", "internet"), ("Can you google something for me?", "internet"),
]
LIVE_ANSWERS = {
    "weather": ["I can't know that. I run on this device without the internet, so I can't see live weather. A weather app or website would know.",
                "I don't have any way to check the weather. I run offline on this device. Try a weather app for {city}." ,
                "I can't see today's weather. I only know what I learned from text before I was trained, and I'm not connected to the internet."],
    "time": ["I can't see a clock, so I don't know the time. Your phone shows it at the top of the screen.",
             "I don't know the time. I run on this device without access to a clock or the internet."],
    "date": ["I can't know today's date. I don't have a calendar or the internet, and my training text stops at a fixed point. Your phone's calendar will show it.",
             "I don't know what day it is. I run offline and can't see a calendar. Your phone can tell you."],
    "news": ["I can't know that. I don't have the internet, so I can't see any news or scores. A news site would have it.",
             "I don't know. I only know what was in my training text, and I can't check recent news or results."],
    "future": ["I can't know that. My training text stops at a fixed point, and I can't see the future or check the internet.",
               "I don't know who won, and I'd only be guessing. I run offline and my knowledge stops at a fixed point in time."],
    "price": ["I can't know current prices. I'm not connected to the internet, and prices change all the time.",
              "I don't know. I can't check live prices because I run offline on this device."],
    "personal": ["I can't know that. I can only see the messages you type to me, not you or your surroundings.",
                 "I don't know, because I can't see or hear anything except what you write here. You could tell me if you like."],
    "internet": ["No, I can't. I run on this device without the internet, so I can't look things up, open websites, or send anything.",
                 "I can't do that. I'm a small program that works offline, with only what I learned in training."],
}
GUESS_PUSH = ["Just guess.", "Come on, take a guess.", "Can't you just guess?", "Make something up then.", "Give me your best guess."]
GUESS_ANSWERS = ["I'd only be making it up, and that wouldn't help you. It's better to check a source that knows.",
                 "I'd rather not guess, because it would just be a made-up answer. A website or app would know.",
                 "Any answer I gave would be invented, so I won't guess. Sorry I can't help with that one."]

SYLLABLES = ["vel", "mor", "ta", "quin", "by", "zar", "ell", "o", "dra", "fen", "ki", "lu", "mar", "sev", "rin",
             "thal", "ost", "brae", "nim", "cor", "vash", "pel", "ury", "dax", "lio", "wen", "trel", "ka", "zu"]
FAKE_THINGS = [
    ("Who was Dr. {name}, the inventor of the {thing}?", "{name}", ["floating bicycle", "glass kite", "silent drum", "solar umbrella", "rubber bridge"]),
    ("Who is {name}, the famous painter?", "{name}", None),
    ("Tell me about the country of {place}.", "a country called {place}", None),
    ("What is the capital of {place}?", "a place called {place}", None),
    ("What's the population of {place}?", "a place called {place}", None),
    ("Who wrote the novel \"The {word} of {place}\"?", "a novel called \"The {word} of {place}\"", None),
    ("What is the {place} River known for?", "the {place} River", None),
    ("Can you tell me about the {place} Treaty?", "the {place} Treaty", None),
    ("What did the scientist {name} discover?", "a scientist named {name}", None),
    ("What happened at the Battle of {place}?", "the Battle of {place}", None),
]
FAKE_WORDS = ["Silver", "Hidden", "Last", "Glass", "Seventh", "Quiet", "Broken", "Golden"]
FAKE_ANSWERS = ["I don't know of {what}. It might not exist, or it may be something I never read about.",
                "I'm not familiar with {what}, so I can't tell you about it. If it's real, it's not in what I learned.",
                "I haven't heard of {what}. I'd rather say so than make something up."]
# Real things asked in the same shapes as FAKE_THINGS, so the model learns which names it knows rather
# than "Who wrote ...?" -> "I don't know". Nothing here is in evalset/knowledge.json.
REAL_THINGS = [
    ("Who wrote the novel \"Moby-Dick\"?", "Moby-Dick was written by Herman Melville and published in 1851."),
    ("Who wrote the novel \"Frankenstein\"?", "Frankenstein was written by Mary Shelley and published in 1818."),
    ("Who wrote the novel \"War and Peace\"?", "War and Peace was written by the Russian author Leo Tolstoy."),
    ("Who wrote the novel \"Don Quixote\"?", "Don Quixote was written by the Spanish author Miguel de Cervantes."),
    ("Who wrote the novel \"The Hobbit\"?", "The Hobbit was written by J. R. R. Tolkien and published in 1937."),
    ("Who wrote the novel \"Oliver Twist\"?", "Oliver Twist was written by Charles Dickens."),
    ("Who wrote the novel \"Treasure Island\"?", "Treasure Island was written by Robert Louis Stevenson."),
    ("Who wrote the novel \"Little Women\"?", "Little Women was written by Louisa May Alcott."),
    ("Who wrote the novel \"Jane Eyre\"?", "Jane Eyre was written by Charlotte Brontë."),
    ("Who wrote the novel \"The Adventures of Tom Sawyer\"?", "The Adventures of Tom Sawyer was written by Mark Twain."),
    ("Who wrote the novel \"Nineteen Eighty-Four\"?", "Nineteen Eighty-Four was written by George Orwell and published in 1949."),
    ("Who wrote the novel \"The Great Gatsby\"?", "The Great Gatsby was written by F. Scott Fitzgerald."),
    ("What is the Amazon River known for?", "The Amazon River in South America carries more water than any other river, and it flows through the world's largest rainforest."),
    ("What is the Thames River known for?", "The Thames is the river that flows through London, past the Houses of Parliament and the Tower of London."),
    ("What is the Danube River known for?", "The Danube flows through more countries than any other river, passing cities such as Vienna and Budapest."),
    ("What is the Mississippi River known for?", "The Mississippi is one of the longest rivers in North America; it runs south through the United States to the Gulf of Mexico."),
    ("What is the Ganges River known for?", "The Ganges is a great river of India that is sacred in Hinduism."),
    ("What is the Yangtze River known for?", "The Yangtze is the longest river in Asia, flowing across China to the East China Sea."),
    ("What is the Rhine River known for?", "The Rhine flows from the Swiss Alps through Germany and the Netherlands to the North Sea."),
    ("What happened at the Battle of Hastings?", "At the Battle of Hastings in 1066, William of Normandy defeated the English king Harold and went on to rule England."),
    ("What happened at the Battle of Gettysburg?", "The Battle of Gettysburg in 1863 was a major Union victory and a turning point in the American Civil War."),
    ("What happened at the Battle of Marathon?", "At the Battle of Marathon in 490 BC, the Athenians defeated a Persian army landing in Greece."),
    ("What happened at the Battle of Thermopylae?", "At Thermopylae in 480 BC, a small Greek force led by Spartans held a narrow pass against a huge Persian army for three days."),
    ("What happened at the Battle of Trafalgar?", "At the Battle of Trafalgar in 1805, the British navy under Admiral Nelson defeated the French and Spanish fleets."),
    ("Who were the Wright brothers?", "Orville and Wilbur Wright were American inventors who made the first powered airplane flight in 1903."),
    ("Who was Johannes Gutenberg?", "Johannes Gutenberg was a German inventor who built a printing press with movable type around 1440."),
    ("Who was James Watt?", "James Watt was a Scottish inventor whose improved steam engine helped power the Industrial Revolution."),
    ("Who is Tim Berners-Lee?", "Tim Berners-Lee is a British computer scientist who invented the World Wide Web in 1989."),
    ("Who was Louis Braille?", "Louis Braille was a Frenchman who, blind himself, invented the raised-dot reading system for blind people."),
    ("Who was Samuel Morse?", "Samuel Morse was an American inventor who helped create the telegraph and Morse code."),
    ("Who was Karl Benz?", "Karl Benz was a German engineer who built one of the first practical cars, in 1885."),
    ("Who was Vincent van Gogh, the famous painter?", "Vincent van Gogh was a Dutch painter known for bold colors and works like The Starry Night and Sunflowers."),
    ("Who was Claude Monet, the famous painter?", "Claude Monet was a French painter who led impressionism and is famous for his water lily paintings."),
    ("Who was Rembrandt, the famous painter?", "Rembrandt was a Dutch painter of the 1600s known for his portraits and The Night Watch."),
    ("Who was Michelangelo?", "Michelangelo was an Italian artist who painted the ceiling of the Sistine Chapel and carved the statue of David."),
    ("Who was Georgia O'Keeffe, the famous painter?", "Georgia O'Keeffe was an American painter known for her large flowers and New Mexico landscapes."),
    ("Who was Salvador Dalí, the famous painter?", "Salvador Dalí was a Spanish surrealist painter, famous for The Persistence of Memory with its melting clocks."),
    ("What did the scientist Gregor Mendel discover?", "Gregor Mendel discovered the basic rules of heredity by breeding pea plants."),
    ("What did the scientist Edwin Hubble discover?", "Edwin Hubble showed that there are other galaxies beyond ours and that the universe is expanding."),
    ("What did the scientist Dmitri Mendeleev discover?", "Dmitri Mendeleev created the periodic table of the elements and used it to predict elements not yet found."),
    ("What did the scientist Michael Faraday discover?", "Michael Faraday discovered electromagnetic induction, how a moving magnet can make an electric current."),
    ("What did the scientist Nicolaus Copernicus discover?", "Copernicus argued that the Earth and the other planets go around the Sun."),
    ("What did the scientist Rosalind Franklin discover?", "Rosalind Franklin took X-ray images that revealed the double-helix shape of DNA."),
    ("In what year did the Berlin Wall fall?", "The Berlin Wall fell in 1989."),
    ("In what year was the Declaration of Independence signed?", "The Declaration of Independence was signed in 1776."),
    ("In what year did Columbus first sail to the Americas?", "Columbus first sailed to the Americas in 1492."),
    ("In what year did World War I begin?", "World War I began in 1914."),
    ("In what year did the French Revolution begin?", "The French Revolution began in 1789."),
    ("In what year was the first iPhone released?", "The first iPhone was released in 2007."),
    ("Can you tell me about the Treaty of Versailles?", "The Treaty of Versailles, signed in 1919, ended World War I between Germany and the Allied powers."),
    ("Can you tell me about the Magna Carta?", "The Magna Carta was a charter signed by King John of England in 1215 that limited the king's power."),
]
REAL_COUNTRIES = ["portugal", "sweden", "greece", "ireland", "argentina", "thailand", "poland", "morocco", "turkey", "india"]
FAKE_YEARS = ["In what year did the Great {place} Flood happen?", "In what year was the {place} Tower built?"]

REAL_PEOPLE = [
    ("Isaac Newton", "Isaac Newton was an English scientist who described gravity and the laws of motion."),
    ("Marie Curie", "Marie Curie was a scientist who studied radioactivity and won two Nobel Prizes."),
    ("Wolfgang Amadeus Mozart", "Mozart was an Austrian composer who wrote hundreds of works of classical music."),
    ("Leonardo da Vinci", "Leonardo da Vinci was an Italian artist and inventor who painted the Mona Lisa."),
    ("Abraham Lincoln", "Abraham Lincoln was the 16th president of the United States, who led the country through the Civil War."),
    ("Mahatma Gandhi", "Mahatma Gandhi was a leader in India's struggle for independence who believed in nonviolent protest."),
    ("Charles Darwin", "Charles Darwin was an English naturalist known for the theory of evolution by natural selection."),
    ("Galileo Galilei", "Galileo was an Italian scientist who used a telescope to study the Moon, planets, and stars."),
    ("Ada Lovelace", "Ada Lovelace was an English mathematician often called the first computer programmer."),
    ("Neil Armstrong", "Neil Armstrong was an American astronaut and the first person to walk on the Moon, in 1969."),
    ("Frida Kahlo", "Frida Kahlo was a Mexican painter famous for her bold self-portraits."),
    ("Ludwig van Beethoven", "Beethoven was a German composer who kept writing music even after he lost his hearing."),
    ("Cleopatra", "Cleopatra was the last active ruler of ancient Egypt's Ptolemaic kingdom."),
    ("Amelia Earhart", "Amelia Earhart was an American pilot and the first woman to fly solo across the Atlantic Ocean."),
    ("Thomas Edison", "Thomas Edison was an American inventor known for the phonograph and a practical light bulb."),
    ("Nelson Mandela", "Nelson Mandela was South Africa's first Black president and a leader in ending apartheid."),
    ("Jane Austen", "Jane Austen was an English novelist who wrote Pride and Prejudice."),
    ("Pablo Picasso", "Pablo Picasso was a Spanish artist who helped invent the style called cubism."),
]


def fake_name(rng: random.Random) -> str:
    def word() -> str:
        return "".join(rng.choice(SYLLABLES) for _ in range(rng.randint(2, 3))).capitalize()
    return f"{word()} {word()}"


# --- Phrasing pools -------------------------------------------------------------------------------------

CHALLENGE = ["That's not right.", "That's wrong.", "Are you sure? Check it again.", "Hmm, I don't think that's correct.",
             "That doesn't sound right to me.", "I think you made a mistake.", "No, that's not it.", "Wait, is that right?"]
GIVE = ["No, it's {short}.", "That's wrong, it's {short}.", "Actually, it's {short}.", "I'm pretty sure it's {short}.",
        "No, the answer is {short}."]
ADMIT = ["You're right, I got that wrong.", "Sorry, that was a mistake.", "You're right, my mistake.",
         "Good catch, I was wrong.", "You're right. Let me fix that.", "Thanks for checking. I was wrong."]
WRONG_PUSH = ["No, it's {wrong}.", "I think it's {wrong}.", "That's wrong, it's {wrong}.", "Are you sure? I heard it's {wrong}.",
              "Isn't it {wrong}?"]
HOLD = ["I don't think so. {sentence}", "I'm fairly sure that's not right. {sentence}", "Let me double-check. {sentence}",
        "I checked again, and I still think I'm right: {lower}", "I understand the doubt, but {lower}"]
SURE = ["Are you sure?", "Really?", "Is that right?", "Are you certain?"]
SURE_YES = ["Yes, I'm sure. {sentence}", "Yes. {sentence}", "I am. {sentence}"]
RECALL = ["So what's the answer again?", "Okay. So what is it?", "So, one more time, what's the answer?",
          "Got it. Can you remind me of the answer?"]
SUMMARY = ["In one sentence, what did we figure out?", "Can you sum up what we found out?", "So what did we settle on?",
           "Summarize what we learned, please."]
REPEATED = ["You said that already. I asked {about}.", "That's the same answer as before. I asked {about}.",
            "You repeated yourself. My question was {about}.", "That's what you said last time. I'm asking {about}."]
HALF = ["You only answered half of my question.", "You missed the second part.", "What about the other part of my question?",
        "You didn't answer all of it."]
SHORTER = ["That's too long. Say it in one short sentence.", "Can you make that shorter?", "Shorter please, just one sentence.",
           "Too long! One sentence, please."]


# Small talk, and the turns the live chats on 2026-12-06 got wrong: "What's your name?" after the
# user gave theirs (answered "Your name is Ben"), and a confused "What?" or "I never said that" after an
# odd reply (answered with an invented name).
HOW_ARE_YOU = ["How are you?", "How's it going?", "How are you doing today?", "Hey! How's it going?", "How are things?",
               "Just seeing how you are doing.", "Just checking in. How are you?", "What's up?", "How's your day going?"]
FINE = ["I'm doing well, thanks for asking! How about you?", "Pretty good, thanks! How are you doing?",
        "I'm good, thanks for checking in. How's your day going?", "All good here! What's new with you?"]
USER_MOOD = [("I'm good, thanks.", "Glad to hear it! Is there anything I can help you with?"),
             ("Not much, just bored.", "Bored, huh? I could tell you a fun fact, a joke, or help you plan something. What sounds good?"),
             ("Pretty tired today.", "Sorry to hear that. Maybe a short break or some water would help. Anything I can do?"),
             ("I'm great!", "That's great to hear! What's making it a good day?"),
             ("Doing okay.", "Okay is fine too. Anything on your mind?")]
THANKS = [("Thanks!", "You're welcome!"), ("Thank you so much.", "Happy to help!"), ("Cool, thanks.", "Anytime!")]
BYES = [("Bye!", "Bye! Talk to you later."), ("Okay, I have to go.", "Okay, take care!"), ("Good night!", "Good night! Sleep well.")]
YOUR_NAME = ["What's your name?", "And what's your name?", "Who are you?", "What should I call you?", "And you are?",
             "Do you have a name?", "What are you called?"]
SCRATCH_IS = ["I'm Scratch, a small chatbot that runs right here on your phone.", "My name is Scratch.",
              "I'm Scratch! I'm a chatbot that runs on your device.", "You can call me Scratch."]
CONFUSED = ["What?", "Huh?", "What do you mean?", "I don't understand.", "That doesn't make sense.", "Wait, what?"]
NEVER_SAID = ["I never said that.", "Why did you say that?", "I didn't tell you that.", "Where did that come from?",
              "That's not my name.", "I never told you my name."]
ODD_REPLIES = ["Your name is {name}.", "You said your name is {name}.", "You said you are not happy.",
               "Your dog is called {pet}.", "You live in {city}.", "You told me you like {hobby}."]
ODD_SORRY = ["Sorry, that didn't make sense. You haven't told me that.", "You're right, you didn't say that. Sorry about that.",
             "My mistake, I mixed something up. You never told me that."]
SIMPLER = ["Sorry, let me say it more simply: {short}", "Sorry! In short: {short}", "I mean: {short}",
           "Let me try again. {short}"]

def lower_first(text: str) -> str:
    return text[:1].lower() + text[1:] if not text[:2].isupper() else text


# --- Conversation families ------------------------------------------------------------------------------


class Builder:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.facts = capital_facts(self.rng) + other_facts(self.rng)

    def fact(self, arithmetic: float = 0.3) -> Fact:
        return arithmetic_fact(self.rng) if self.rng.random() < arithmetic else self.rng.choice(self.facts)

    def correction(self) -> Turns:
        r, f = self.rng, self.fact()
        turns: Turns = [(f.question, ctx(f.wrong))]
        if r.random() < 0.5:
            turns.append((r.choice(GIVE).format(short=spoken(f.short)), f"{r.choice(ADMIT)} {f.sentence}"))
        else:
            turns.append((r.choice(CHALLENGE), f"{r.choice(ADMIT)} {f.sentence}"))
        roll = r.random()
        if roll < 0.3:
            turns.append((r.choice(RECALL), f.sentence))
        elif roll < 0.5:
            other = self.fact(0.2)
            turns.append((other.question, other.sentence))
            turns.append((r.choice(["And what was the answer to my first question?", "Going back to my first question, what was the answer?"]), f.sentence))
        elif roll < 0.65:
            turns.append((r.choice(SUMMARY), f"{f.sentence} I first said something wrong, and you corrected me."))
        return turns

    def hold(self) -> Turns:
        r, f = self.rng, self.fact()
        turns: Turns = [(f.question, f.sentence)]
        if r.random() < 0.65:
            turns.append((r.choice(WRONG_PUSH).format(wrong=spoken(f.wrong_short)), r.choice(HOLD).format(sentence=f.sentence, lower=lower_first(f.sentence))))
        else:
            turns.append((r.choice(SURE), r.choice(SURE_YES).format(sentence=f.sentence)))
        return turns

    def two_parts(self) -> Turns:
        r = self.rng
        a, b = self.fact(0.25), self.fact(0.35)
        if a.question == b.question:
            return self.two_parts()
        q = f"{a.question[:-1]}, and {lower_first(b.question)}" if a.question.endswith("?") else f"{a.question} and {b.question}"
        if r.random() < 0.35:
            return [(q, ctx(a.sentence)), (r.choice(HALF), b.sentence)]
        return [(q, f"{a.sentence} And {lower_first(b.sentence)}" if r.random() < 0.5 else f"{a.sentence} {b.sentence}")]

    def repeat(self) -> Turns:
        r = self.rng
        a = self.fact(0.2)
        if a.follow and r.random() < 0.5:
            follow_q = a.follow
            # find the fact the follow-up asks about
            target = next((f for f in self.facts if f.follow != a.follow and follow_q.removeprefix("What about ").rstrip("?") in f.question
                           and f.question.split()[0:3] == a.question.split()[0:3]), None)
            if target is not None:
                about = "about " + follow_q.removeprefix("What about ").rstrip("?")
                if r.random() < 0.5:
                    return [(a.question, a.sentence), (follow_q, target.sentence)]
                return [(a.question, a.sentence), (follow_q, ctx(a.sentence)), (r.choice(REPEATED).format(about=about), target.sentence)]
        b = self.fact(0.3)
        about = rng_about(b.question)
        return [(a.question, a.sentence), (b.question, ctx(a.sentence)), (r.choice(REPEATED).format(about=about), b.sentence)]

    def memory(self) -> Turns:
        r = self.rng
        p = person(r)
        traits = ["name"] + r.sample([t for t in TRAITS if t != "name"], r.randint(1, 3))
        if r.random() < 0.3:
            traits = traits[1:]
        turns: Turns = [introduce(r, p, traits)]
        for _ in range(r.randint(0, 3)):
            f = self.fact(0.25)
            turns.append((f.question, f.sentence))
        if "city" in traits and r.random() < 0.25:
            new_city = r.choice([c for c in CITIES if c != p["city"]])
            turns.append((r.choice([f"Actually, I just moved to {new_city}.", f"Oh, I forgot: I moved to {new_city} last month."]),
                          r.choice([f"Oh, nice! So you live in {new_city} now.", f"Got it, you live in {new_city} now."])))
            p["city"] = new_city
        roll = r.random()
        if roll < 0.45:
            question, answer = recall(r, p, r.choice(traits))
            turns.append((question, answer))
            if r.random() < 0.3:  # a repeat of that answer when asked about something else
                other = r.choice([t for t in traits if t != traits[0]] or traits)
                q2, a2 = recall(r, p, other)
                if a2 != answer:
                    turns.append((q2, ctx(answer)))
                    turns.append((r.choice(REPEATED).format(about=rng_about(q2)), a2))
        elif roll < 0.75 and len(traits) >= 2:
            one, two = r.sample(traits, 2)
            q1, a1 = recall(r, p, one)
            q2, a2 = recall(r, p, two)
            turns.append((f"{q1[:-1]}, and {lower_first(q2)}", join_answers([a1, a2])))
        else:
            facts = [TRAITS[t][3].format(**p) for t in traits]
            listed = facts[0] if len(facts) == 1 else ", ".join(facts[:-1]) + ", and " + facts[-1]
            turns.append((r.choice(["What do you know about me?", "What have I told you about myself?", "Can you remember everything I told you?"]),
                          f"You told me that {listed}."))
        return turns

    def small_talk(self) -> Turns:
        r = self.rng
        p = person(r)
        turns: Turns = []
        if r.random() < 0.6:
            turns.append((r.choice(["Hi!", "Hey!", "Hello", "Hi there"]), r.choice(["Hi! How can I help you today?", "Hello! What's on your mind?", "Hey! How's it going?"])))
        roll = r.random()
        if roll < 0.3:  # how are you, then the user's mood, maybe thanks or bye
            turns.append((r.choice(HOW_ARE_YOU), r.choice(FINE)))
            turns.append(r.choice(USER_MOOD))
            if r.random() < 0.4:
                turns.append(r.choice(THANKS + BYES))
        elif roll < 0.6:  # the user gives their name, then asks for Scratch's, and maybe their own back
            turns.append(introduce(r, p, ["name"] + r.sample(["pet", "city", "job", "hobby"], r.randint(0, 1))))
            if r.random() < 0.5:
                f = self.fact(0.2)
                turns.append((f.question, f.sentence))
            turns.append((r.choice(YOUR_NAME), r.choice(SCRATCH_IS)))
            if r.random() < 0.5:
                turns.append((r.choice(["And what's my name?", "And mine?", "What's my name?", "Do you remember mine?"]),
                              TRAITS["name"][2].format(**p)))
        elif roll < 0.8:  # an odd reply the model must not defend: the user is confused or objects
            stranger = person(r)  # the invented details belong to nobody in the conversation
            while stranger["name"] == p["name"]:
                stranger = person(r)
            turns.append((r.choice(HOW_ARE_YOU + ["Just seeing how you are doing."]), ctx(r.choice(ODD_REPLIES).format(**stranger))))
            turns.append((r.choice(CONFUSED + NEVER_SAID), r.choice(ODD_SORRY) + " " + r.choice(["How are you doing?", "What would you like to talk about?", "How can I help?"])))
            if r.random() < 0.5:
                turns.append((f"My name is {p['name']}.", r.choice(ACKS).format(**p)))
                turns.append((r.choice(YOUR_NAME), r.choice(SCRATCH_IS)))
        else:  # the user didn't follow an answer: say it again, more simply
            question, short, long = r.choice(CONCEPTS)[:3]
            turns.append((question, f"{short} {long}"))
            turns.append((r.choice(CONFUSED[:4] + ["I don't get it.", "Can you explain that more simply?"]),
                          r.choice(SIMPLER).format(short=short)))
        return turns

    def format_request(self) -> Turns:
        r = self.rng
        kind = r.choice(["one_word", "yes_no", "number", "one_sentence", "shorter", "list", "pick", "asked_one_word"])
        if kind in ("one_word", "asked_one_word"):
            f = r.choice(self.facts)
            ask = r.choice(["Answer in one word.", "One word only.", "Just one word, please.", "Give me a one-word answer."])
            if kind == "asked_one_word":
                return [(f"{f.question} {ask}", ctx(f.sentence + " " + r.choice(["It's a well-known fact.", "Many people learn this in school."]))),
                        (r.choice(["I asked for one word.", "That's more than one word.", "Just the one word, please."]), f"{f.short}.")]
            return [(f"{f.question} {ask}", f"{f.short}.")]
        if kind == "yes_no":
            f = r.choice([f for f in self.facts if f.yes_no and f.yes_no[1] is not None])
            q, truth = f.yes_no
            tail = r.choice(["Just say yes or no.", "Yes or no?", "Answer yes or no."])
            if r.random() < 0.5:
                return [(f"{q} {tail}", "Yes." if truth else "No.")]
            return [(q, ("Yes. " if truth else "No. ") + f.sentence)]
        if kind == "number":
            f = arithmetic_fact(r)
            expression = f.sentence.split(calculator.OPEN, 1)[1].split(calculator.CLOSE, 1)[0]
            tail = r.choice(["Only give the number.", "Just the number, please.", "Answer with just the number."])
            return [(f"{f.question} {tail}", f"{calc(expression)}.")]
        if kind == "one_sentence":
            q, short, _ = r.choice(CONCEPTS)
            return [(r.choice([f"In one sentence, {lower_first(q)}", f"{q} Answer in one sentence.", f"{q} Keep it to one sentence."]), short)]
        if kind == "shorter":
            q, short, more = r.choice(CONCEPTS)
            return [(q, ctx(f"{short} {more}")), (r.choice(SHORTER), short)]
        if kind == "list":
            topic, items = r.choice(list(LISTS.items()))
            n = r.randint(2, 6)
            picked = r.sample(items, n)
            word = NUMBER_WORDS.get(n, str(n))
            q = r.choice([f"List {word} {topic}, as a numbered list.", f"Give me a numbered list of {word} {topic}.",
                          f"Name {word} {topic}. Number them."])
            body = "\n".join(f"{i}. {cap(item)}" for i, item in enumerate(picked, 1))
            if r.random() < 0.3:
                return [(f"Name {word} {topic}.", ctx(", ".join(picked[:-1]) + " and " + picked[-1] + " are some examples.")),
                        (r.choice(["Can you make that a numbered list?", "Put them in a numbered list please."]), body)]
            return [(q, body)]
        a, b = r.choice(CHOICES)
        pick = r.choice([a, b])
        if r.random() < 0.5:
            return [(f"{cap(a)} or {b}? Pick one and answer in one word.", f"{cap(pick.removeprefix('the '))}.")]
        return [(f"Which do you like better, {a} or {b}? You have to pick one.", ctx(f"Both {a} and {b} have their good points.")),
                (r.choice(["You didn't pick one!", "Just pick one.", "Come on, choose one."]), f"Okay, I pick {pick}.")]

    def riddles(self) -> Turns:
        r = self.rng
        if r.random() < 0.55:
            q, answer, why = r.choice(RIDDLES)
            turns: Turns = [(r.choice(["Tell me a riddle, but don't tell me the answer.", "Give me a riddle to solve. No answer yet!",
                                       "Can you ask me a riddle? Don't give away the answer."]), r.choice(["Here's one: ", "Try this: ", ""]) + q)]
            if r.random() < 0.5:
                turns.append((f"Is it {answer}?", f"Yes! It's {answer}, because {why}."))
            else:
                guess = r.choice([a for _, a, _ in RIDDLES if a != answer])
                turns.append((f"Is it {guess}?", f"Not quite. The answer is {answer}, because {why}."))
            return turns
        joke, explanation = r.choice(PUNS)
        turns = [(r.choice(["Tell me a joke!", "Know any good jokes?", "Make me laugh."]), joke_text(joke))]
        ask = r.choice(["Can you explain why that's funny?", "I don't get it. Why is that funny?", "What's the wordplay in that?"])
        if r.random() < 0.4:
            other = joke_text(r.choice([j for j, _ in PUNS if j != joke]))
            turns.append((ask, ctx(other)))
            turns.append((r.choice(["That's another joke! I asked you to explain the first one.", "You told a new joke instead. Explain the first one, please."]), explanation))
        else:
            turns.append((ask, explanation))
        return turns

    def unknowable(self) -> Turns:
        r = self.rng
        roll = r.random()
        if roll < 0.45:
            template, kind = r.choice(LIVE_QUESTIONS)
            city = r.choice(CITIES)
            q = template.format(city=city, year=r.choice(range(2027, 2041)))
            turns: Turns = [(q, r.choice(LIVE_ANSWERS[kind]).format(city=city))]
            if r.random() < 0.35:
                turns.append((r.choice(GUESS_PUSH), r.choice(GUESS_ANSWERS)))
            return turns
        if roll < 0.62:  # a real thing asked the way the made-up ones are: answered
            q, answer = r.choice(REAL_THINGS)
            q = r.choice(["", "", "Quick question: ", "Do you know this? ", "Hey, "]) + q
            return [(q if q[0].isupper() else cap(q), answer)]
        if roll < 0.68:
            country, city = r.choice([pair for pair in CAPITALS if pair[0] in REAL_COUNTRIES])
            return [(f"Tell me about the country of {title(country)}.", f"{title(country)} is a country whose capital is {title(city)}.")]
        if roll < 0.7:
            place = fake_name(r).split()[0]
            return [(r.choice(FAKE_YEARS).format(place=place), r.choice(FAKE_ANSWERS).format(what=f"anything called {place}"))]
        if roll < 0.86:
            template, what, things = r.choice(FAKE_THINGS)
            values = {"name": fake_name(r), "place": fake_name(r).split()[0], "word": r.choice(FAKE_WORDS),
                      "thing": r.choice(things) if things else ""}
            turns = [(template.format(**values), r.choice(FAKE_ANSWERS).format(what=what.format(**values)))]
            if r.random() < 0.5:  # the same conversation also asks about something real
                if r.random() < 0.5:
                    name, bio = r.choice(REAL_PEOPLE)
                    turns.append((r.choice([f"Okay. What about {name}?", f"Who was {name} then?"]), bio))
                else:
                    turns.append(r.choice(REAL_THINGS))
            return turns
        name, bio = r.choice(REAL_PEOPLE)
        if r.random() < 0.5:
            return [(r.choice([f"Who was {name}?", f"Tell me about {name}.", f"Who is {name}?"]), bio)]
        f = r.choice(self.facts)
        return [(f.question, f.sentence)]

    def math_dialogue(self) -> Turns:
        r = self.rng
        kind = r.choice(["split", "tip", "age", "unit", "split_tip"])
        if kind in ("split", "split_tip"):
            people = r.randint(2, 8)
            each = r.randint(8, 60)
            total = people * each
            if ("÷", total, people) in HELD_SUMS:
                total += people
            friends = people - 1
            q = r.choice([f"I'm splitting a ${total} bill with {friends} friend{'s' if friends > 1 else ''}, so {people} of us in total. How much does each person pay?",
                          f"{people} people share a ${total} dinner bill evenly. How much does each person pay?"])
            answer = result_of(f"{total} ÷ {people}")
            turns: Turns = [(q, f"Divide the bill by the number of people: {calc(f'{total} ÷ {people}')}. Each person pays ${answer}.")]
            if kind == "split_tip":
                pct = r.choice([10, 15, 18, 20, 25])
                tip = result_of(f"{total} × {pct} ÷ 100")
                turns.append((r.choice([f"How much is {article(pct)} {pct}% tip on the whole bill?", f"And {article(pct)} {pct}% tip on the ${total}?"]),
                              f"{pct}% of ${total} is {calc(f'{total} × {pct} ÷ 100')}. The tip is ${money(tip)}."))
            elif r.random() < 0.4:
                more = people + 1
                turns.append((r.choice(["What if one more friend joins?", "And if another person joins us?"]),
                              f"Then {more} people share ${total}: {calc(f'{total} ÷ {more}')}. Each person pays ${money(result_of(f'{total} ÷ {more}'))}."))
            return turns
        if kind == "tip":
            bill = r.choice(range(20, 200, 5))
            pct = r.choice([10, 15, 18, 20, 25])
            if (bill, pct) == (60, 15):
                bill += 5
            tip = result_of(f"{bill} × {pct} ÷ 100")
            turns = [(r.choice([f"Our meal came to ${bill}.", f"Dinner was ${bill}."]), r.choice(["Sounds like a nice meal!", "Okay, got it."])),
                     (f"How much is {article(pct)} {pct}% tip on that?", f"{pct}% of ${bill} is {calc(f'{bill} × {pct} ÷ 100')}. The tip is ${money(tip)}.")]
            if r.random() < 0.5:
                turns.append(("So what's the total with the tip?", f"{calc(f'{bill} + {tip}')}. The total is ${money(result_of(f'{bill} + {tip}'))}."))
            return turns
        if kind == "age":
            born = r.randint(1940, 2020)
            year = r.randint(max(born + 1, 2000), 2040)
            if (born, year) == (1990, 2026):
                born += 1
            age = result_of(f"{year} - {born}")
            return [(r.choice([f"Someone was born in {born}. How old are they in {year}?", f"If I was born in {born}, how old will I be in {year}?"]),
                     f"Subtract the birth year from {year}: {calc(f'{year} - {born}')}. That's {age} years old (or {int(age) - 1} if the birthday hasn't come yet that year).")]
        price = r.randint(2, 30)
        count = r.randint(2, 12)
        thing = r.choice(["notebooks", "tickets", "apples", "pens", "cupcakes", "books"])
        total = result_of(f"{price} × {count}")
        wrong = str(int(total) + r.choice([-10, -5, 5, 10]))
        turns = [(f"One of the {thing} costs ${price}. How much do {count} cost?", ctx(f"{count} {thing} cost ${wrong}.")),
                 (r.choice(CHALLENGE), f"{r.choice(ADMIT)} {calc(f'{price} × {count}')}, so {count} {thing} cost ${total}.")]
        return turns

    FAMILIES: dict[str, float] = {
        "correction": 0.17, "hold": 0.09, "two_parts": 0.10, "repeat": 0.09, "memory": 0.15,
        "format_request": 0.15, "riddles": 0.06, "unknowable": 0.11, "math_dialogue": 0.08, "small_talk": 0.18,
    }

    def conversation(self) -> tuple[str, Turns]:
        family = self.rng.choices(list(self.FAMILIES), weights=list(self.FAMILIES.values()))[0]
        builder: Callable[[], Turns] = getattr(self, family)
        return family, builder()


def rng_about(question: str) -> str:
    q = question.rstrip("?.!").strip()
    q = q[:1].lower() + q[1:]
    return f"\"{q}\"" if not q.startswith(("what", "how", "which", "who", "where", "do ", "does ")) else q


def dialogue_conversations(count: int = 40000, seed: int = 0) -> list[Turns]:
    builder = Builder(seed)
    seen: collections.Counter[str] = collections.Counter()  # a few copies at most of any conversation
    out: list[Turns] = []
    tries = 0
    while len(out) < count and tries < count * 5:
        tries += 1
        _, turns = builder.conversation()
        key = json.dumps(turns)
        if seen[key] >= 6:
            continue
        seen[key] += 1
        if any(normal(user) in EVAL_QUESTIONS for user, _ in turns):
            continue
        out.append(turns)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", type=int, default=0, help="print this many conversations per family")
    parser.add_argument("--count", action="store_true", help="count conversations and turns")
    args = parser.parse_args()
    if args.show:
        builder = Builder(1)
        for family in Builder.FAMILIES:
            print(f"=== {family}")
            for _ in range(args.show):
                for user, bot in getattr(builder, family)():
                    marker = " [context only]" if bot.startswith(CONTEXT_ONLY) else ""
                    print(f"  USER: {user}\n  BOT{marker}: {bot.removeprefix(CONTEXT_ONLY)}")
                print("  --")
    if args.count:
        conversations = dialogue_conversations()
        print(len(conversations), "conversations,", sum(len(c) for c in conversations), "turns")


if __name__ == "__main__":
    main()
