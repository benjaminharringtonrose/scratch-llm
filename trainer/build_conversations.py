"""Write trainer/synthetic/*.jsonl: conversations in Scratch's voice, with no hosted model.

prepare.py reads every jsonl file in that directory on the next data build. Questions from
evalset/prompts.json, and close paraphrases of those fact questions, are left out so the eval
still measures generalization.

Usage: trainer/.venv/bin/python trainer/build_conversations.py
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "synthetic"
PROMPTS = ROOT / "evalset" / "prompts.json"

# Unique eval answer words. Keeping them out stops a nearby sentence from being scored as a hit.
LEAK = re.compile(
    r"\b(?:paris|tokyo|jupiter|cheetah|honey|pacific|shakespeare|oxygen|giraffe|whales?|puppies|puppy|"
    r"gills|romeo|juliet)\b",
    re.IGNORECASE,
)
FILM = re.compile(r"\b(?:19|20)\d\d\b|\b(?:movie|film|album|directed by)\b", re.IGNORECASE)
SPACE = re.compile(r"\s+")


def norm(text: str) -> str:
    text = text.lower().replace("'", "")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return SPACE.sub(" ", text).strip()


def banned_questions() -> set[str]:
    groups = json.loads(PROMPTS.read_text(encoding="utf-8"))["groups"]
    banned = set()
    for entries in groups.values():
        for entry in entries:
            prompt = entry["prompt"]
            # Multi-turn evals ban the opening line, which identifies the item. Later lines
            # such as "what is my name?" are questions people ask about any name, so they
            # stay available for training with names other than the held-out one.
            banned.add(norm(prompt[0] if isinstance(prompt, list) else prompt))
    for path in (ROOT / "evalset" / "conversation.json", ROOT / "evalset" / "conversation_probe.json"):
        for chat in json.loads(path.read_text(encoding="utf-8"))["chats"]:
            for turn in chat["turns"]:
                banned.add(norm(turn["user"]))
    banned.update(
        {
            "what is sun",
            "tell me what the sun is",
            "tell me about the sun",
            "what is moon",
            "tell me what the moon is",
            "tell me about the moon",
            "what is 2 plus 2",
            "what is two plus two",
            "whats 2 plus 2",
            "what is two plus 2",
            "what is 2 plus two",
            "what is the biggest planet",
            "what is the largest planet",
            "which planet is the biggest",
            "which planet is the largest",
            "what planet is the biggest",
            "what color is the sky",
            "what colour is the sky",
            "how many legs does a spider have",
            "how many legs do spiders have",
            "how many legs has a spider",
            "what is the capital of france",
            "whats the capital of france",
            "what do bees make",
            "what do bees produce",
            "how many days are in a week",
            "how many days in a week",
            "how many days are there in a week",
            "what is ice made of",
            "what is ice",
            "whats ice",
            "what animal says moo",
            "what animal goes moo",
            "which animal says moo",
            "what is the opposite of hot",
            "whats the opposite of hot",
            "what do plants need to grow",
            "what do plants need",
            "how many continents are there",
            "how many continents",
            "what gas do we breathe in",
            "what gas do we breathe",
            "what do we breathe in",
            "what is the largest ocean",
            "what is the biggest ocean",
            "which ocean is the largest",
            "what do caterpillars turn into",
            "what does a caterpillar become",
            "what does a caterpillar turn into",
            "who wrote romeo and juliet",
            "at what temperature does water freeze",
            "what temperature does water freeze",
            "when does water freeze",
            "what is the fastest land animal",
            "what is the fastest animal",
            "what animal is the fastest",
            "how many hours are in a day",
            "how many hours in a day",
            "what planet do we live on",
            "which planet do we live on",
            "what color is grass",
            "what colour is grass",
            "what do fish breathe with",
            "how do fish breathe",
            "what do fish use to breathe",
            "what is the tallest animal",
            "what animal is the tallest",
            "which animal is the tallest",
            "what is the capital of japan",
            "whats the capital of japan",
            "what language do people speak in spain",
            "what language is spoken in spain",
            "what do people speak in spain",
            "how many months are in a year",
            "how many months in a year",
            "what is a baby dog called",
            "what is a baby dog",
            "what do you call a baby dog",
            "what is the largest mammal",
            "what is the biggest mammal",
            "what mammal is the largest",
            "what color is a banana",
            "what colour is a banana",
            "answer in one word what color is a banana",
            "how do you say hello in spanish",
            "what day comes after monday",
            "what is the capital of italy",
            "what about germany",
        }
    )
    # Lines from the web-app failure chats. The question frames are trained on other nouns.
    banned.update(
        norm(line)
        for line in (
            "i am baking cookies.",
            "they are chocolate.",
            "i have a cat named pepper.",
            "no, the kite is green.",
            "what color is the kite?",
            "i got a green bike today.",
            "i ride it to school.",
            "what color is the bike?",
            "i am learning to swim.",
            "the pool is indoors.",
            "where is the pool?",
            "i like rain.",
            "it makes the garden grow.",
            "tell me a story about a fox.",
            "count to five.",
            "please count to five.",
            "can you count to five?",
            "count up to five.",
            "i'm good. my name is ben.",
            "my name is ben.",
            "my name is mia.",
            "my name is sam.",
            "my name is harper.",
            "my name is soren.",
        )
    )
    # Scratch has no body. These lines are the held-out test in evalset/body.json.
    banned.update(
        norm(line)
        for line in (
            "what are you up to?",
            "can you walk a dog?",
            "did you go to the dog park?",
            "what did you have for lunch?",
            "where did you go today?",
            "are you outside?",
            "do you have a pet?",
            "can you come over to my house?",
            "have you been to the park today?",
            "i just got back from the dog park.",
            "and what about you?",
            "what is a volcano?",
            "what is a comet?",
            "what is a desert?",
            "what is a glacier?",
        )
    )
    return banned


# article, singular, plural, category, categories, verb, verbs, clue
# "a hammer is a tool that hits nails." / "a hammer hits nails."
KIND: list[tuple[str, str, str, str, str, str, str, str]] = [
    ("a", "hammer", "hammers", "tool", "tools", "hits nails", "hit nails", "it has a handle and a heavy head"),
    ("a", "screwdriver", "screwdrivers", "tool", "tools", "turns screws", "turn screws", "it has a tip that fits a screw"),
    ("a", "saw", "saws", "tool", "tools", "cuts wood", "cut wood", "it has a row of sharp teeth"),
    ("a", "wrench", "wrenches", "tool", "tools", "turns bolts", "turn bolts", "it grips the flat sides of a bolt"),
    ("a", "pair of pliers", "pairs of pliers", "tool", "tools", "grips and bends things", "grip and bend things", "it has two handles you squeeze"),
    ("a", "drill", "drills", "tool", "tools", "makes holes", "make holes", "it spins a bit very fast"),
    ("a", "shovel", "shovels", "tool", "tools", "digs into the ground", "dig into the ground", "it has a broad blade"),
    ("a", "rake", "rakes", "tool", "tools", "gathers leaves", "gather leaves", "it has a row of tines"),
    ("a", "broom", "brooms", "tool", "tools", "sweeps the floor", "sweep the floor", "it has a long handle and stiff bristles"),
    ("a", "sponge", "sponges", "tool", "tools", "soaks up water", "soak up water", "it is full of little holes"),
    ("a", "towel", "towels", "cloth", "cloths", "dries wet things", "dry wet things", "it soaks up water"),
    ("a", "needle", "needles", "tool", "tools", "pulls thread through cloth", "pull thread through cloth", "it has a tiny hole called an eye"),
    ("a", "pair of scissors", "pairs of scissors", "tool", "tools", "cuts paper and cloth", "cut paper and cloth", "it has two blades"),
    ("a", "key", "keys", "tool", "tools", "opens a lock", "open a lock", "it has a special shape that fits one lock"),
    ("a", "lock", "locks", "device", "devices", "keeps a door shut", "keep a door shut", "it opens with the right key"),
    ("a", "ladder", "ladders", "tool", "tools", "helps you climb up", "help you climb up", "it has two rails and many rungs"),
    ("a", "wheelbarrow", "wheelbarrows", "tool", "tools", "carries heavy loads", "carry heavy loads", "it has one wheel and two handles"),
    ("a", "flashlight", "flashlights", "tool", "tools", "makes a beam of light", "make a beam of light", "it uses a battery"),
    ("a", "battery", "batteries", "device", "devices", "stores electrical energy", "store electrical energy", "it powers small machines"),
    ("a", "magnet", "magnets", "object", "objects", "pulls on iron", "pull on iron", "it can push or pull another magnet"),
    ("a", "compass", "compasses", "tool", "tools", "shows which way is north", "show which way is north", "its needle lines up with the earth"),
    ("a", "map", "maps", "picture", "pictures", "shows where places are", "show where places are", "it is a drawing of roads or land"),
    ("a", "globe", "globes", "model", "models", "shows the round world", "show the round world", "it is a ball with countries painted on it"),
    ("a", "clock", "clocks", "machine", "machines", "shows the time", "show the time", "it has hands or changing numbers"),
    ("a", "calendar", "calendars", "chart", "charts", "shows the days of the year", "show the days of the year", "it lays out months and days"),
    ("a", "ruler", "rulers", "tool", "tools", "measures length", "measure length", "it has marks for inches or centimeters"),
    ("a", "scale", "scales", "tool", "tools", "measures weight", "measure weight", "you set an object on it and read the number"),
    ("a", "thermometer", "thermometers", "tool", "tools", "measures temperature", "measure temperature", "the line or number moves as things warm up"),
    ("a", "microscope", "microscopes", "tool", "tools", "makes tiny things look big", "make tiny things look big", "it uses lenses"),
    ("a", "telescope", "telescopes", "tool", "tools", "makes faraway things look closer", "make faraway things look closer", "it gathers light through a lens or mirror"),
    ("a", "camera", "cameras", "machine", "machines", "records pictures", "record pictures", "it has a lens that lets light in"),
    ("a", "mirror", "mirrors", "object", "objects", "bounces light back", "bounce light back", "you can see yourself in it"),
    ("a", "window", "windows", "opening", "openings", "lets light into a room", "let light into a room", "it is covered with glass"),
    ("a", "door", "doors", "opening", "openings", "lets people enter and leave", "let people enter and leave", "it swings or slides shut"),
    ("a", "roof", "roofs", "cover", "covers", "keeps rain off a building", "keep rain off a building", "it sits on top of the walls"),
    ("a", "chimney", "chimneys", "passage", "passages", "lets smoke leave a fireplace", "let smoke leave a fireplace", "it rises above the roof"),
    ("a", "fence", "fences", "barrier", "barriers", "marks the edge of a yard", "mark the edge of a yard", "it is made of posts and rails"),
    ("a", "bridge", "bridges", "structure", "structures", "carries a road over water or a valley", "carry a road over water or a valley", "it connects two sides"),
    ("a", "tunnel", "tunnels", "passage", "passages", "goes through a hill or under the ground", "go through a hill or under the ground", "it is a long dark way through"),
    ("a", "road", "roads", "path", "paths", "cars drive along", "cars drive along", "it connects towns"),
    ("a", "sidewalk", "sidewalks", "path", "paths", "people walk along beside a street", "people walk along beside a street", "it is the paved strip by the road"),
    ("a", "bicycle", "bicycles", "vehicle", "vehicles", "you pedal to move", "you pedal to move", "it has two wheels"),
    ("a", "tricycle", "tricycles", "vehicle", "vehicles", "a small rider pedals", "small riders pedal", "it has three wheels"),
    ("a", "scooter", "scooters", "vehicle", "vehicles", "you push with a foot and glide", "you push with a foot and glide", "it has a narrow board and handlebars"),
    ("a", "bus", "buses", "vehicle", "vehicles", "carries many passengers", "carry many passengers", "it stops along a route"),
    ("a", "train", "trains", "vehicle", "vehicles", "rides on rails", "ride on rails", "its cars are linked together"),
    ("a", "airplane", "airplanes", "vehicle", "vehicles", "flies through the air", "fly through the air", "it has wings and engines"),
    ("a", "helicopter", "helicopters", "vehicle", "vehicles", "flies using spinning blades", "fly using spinning blades", "it can hover in one place"),
    ("a", "boat", "boats", "vehicle", "vehicles", "floats and travels on water", "float and travel on water", "it has a hull that keeps water out"),
    ("a", "canoe", "canoes", "boat", "boats", "you paddle by hand", "you paddle by hand", "it is narrow and open on top"),
    ("a", "submarine", "submarines", "vehicle", "vehicles", "travels underwater", "travel underwater", "it can sink and rise again"),
    ("a", "truck", "trucks", "vehicle", "vehicles", "carries heavy cargo", "carry heavy cargo", "it has a big open or closed bed"),
    ("a", "ambulance", "ambulances", "vehicle", "vehicles", "takes sick or hurt people to a hospital", "take sick or hurt people to a hospital", "it uses lights and a siren"),
    ("a", "fire engine", "fire engines", "vehicle", "vehicles", "carries firefighters and water", "carry firefighters and water", "it has hoses and ladders"),
    ("an", "anchor", "anchors", "weight", "weights", "holds a boat in place", "hold a boat in place", "it sinks and grips the bottom"),
    ("a", "sail", "sails", "cloth", "cloths", "catches the wind to move a boat", "catch the wind to move a boat", "it is a large sheet hung from a mast"),
    ("a", "rocket", "rockets", "vehicle", "vehicles", "flies by pushing hot gas downward", "fly by pushing hot gas downward", "it can leave the air behind"),
    ("a", "kite", "kites", "toy", "toys", "flies in the wind on a string", "fly in the wind on a string", "it is a light frame covered with paper or cloth"),
    ("a", "balloon", "balloons", "toy", "toys", "floats when it is filled with air or gas", "float when they are filled with air or gas", "it is a thin stretchy bag"),
    ("a", "ball", "balls", "toy", "toys", "you throw, kick, or bounce", "you throw, kick, or bounce", "it is round"),
    ("a", "doll", "dolls", "toy", "toys", "looks like a small person", "look like small people", "children pretend with it"),
    ("a", "puzzle", "puzzles", "toy", "toys", "you fit pieces together", "you fit pieces together", "each piece shows part of a picture"),
    ("a", "crayon", "crayons", "tool", "tools", "draws in color", "draw in color", "it is a stick of colored wax"),
    ("a", "pencil", "pencils", "tool", "tools", "writes and can be erased", "write and can be erased", "it has a core of graphite"),
    ("a", "pen", "pens", "tool", "tools", "writes with ink", "write with ink", "the marks it makes stay"),
    ("an", "eraser", "erasers", "tool", "tools", "rubs out pencil marks", "rub out pencil marks", "it is a soft rubber block"),
    ("a", "notebook", "notebooks", "book", "books", "holds blank pages for writing", "hold blank pages for writing", "the pages are bound together"),
    ("a", "book", "books", "object", "objects", "holds pages of words or pictures", "hold pages of words or pictures", "you turn the pages to read"),
    ("a", "dictionary", "dictionaries", "book", "books", "lists words and their meanings", "list words and their meanings", "the words are in alphabetical order"),
    ("a", "library", "libraries", "place", "places", "keeps books for people to borrow", "keep books for people to borrow", "the shelves are full of books"),
    ("a", "school", "schools", "place", "places", "is where children go to learn", "are where children go to learn", "it has classrooms and teachers"),
    ("a", "teacher", "teachers", "person", "people", "helps students learn", "help students learn", "they work with a class"),
    ("a", "student", "students", "person", "people", "goes to school to learn", "go to school to learn", "they study and practice"),
    ("a", "doctor", "doctors", "person", "people", "helps sick and hurt people", "help sick and hurt people", "they train for many years"),
    ("a", "nurse", "nurses", "person", "people", "cares for patients", "care for patients", "they work with doctors"),
    ("a", "dentist", "dentists", "person", "people", "cares for teeth", "care for teeth", "they check your mouth and clean teeth"),
    ("a", "firefighter", "firefighters", "person", "people", "puts out fires", "put out fires", "they wear heavy protective clothes"),
    ("a", "farmer", "farmers", "person", "people", "grows food and raises animals", "grow food and raise animals", "they work on a farm"),
    ("a", "chef", "chefs", "person", "people", "cooks food for others", "cook food for others", "they work in a kitchen"),
    ("a", "pilot", "pilots", "person", "people", "flies an aircraft", "fly aircraft", "they sit in the cockpit"),
    ("a", "sailor", "sailors", "person", "people", "works on a ship", "work on a ship", "they travel by sea"),
    ("an", "artist", "artists", "person", "people", "makes pictures or other art", "make pictures or other art", "they practice drawing, painting, or making things"),
    ("a", "musician", "musicians", "person", "people", "plays or writes music", "play or write music", "they practice an instrument or sing"),
    ("a", "librarian", "librarians", "person", "people", "helps people find books", "help people find books", "they work in a library"),
    ("a", "mail carrier", "mail carriers", "person", "people", "delivers letters and packages", "deliver letters and packages", "they follow a route"),
    ("a", "baker", "bakers", "person", "people", "bakes bread and pastries", "bake bread and pastries", "they work with dough and an oven"),
    ("a", "vet", "vets", "person", "people", "is a doctor for animals", "are doctors for animals", "they treat pets and farm animals"),
    ("a", "heart", "hearts", "organ", "organs", "pumps blood through the body", "pump blood through the body", "it beats in your chest"),
    ("a", "lung", "lungs", "organ", "organs", "fills with air when you breathe", "fill with air when you breathe", "you have two of them in your chest"),
    ("a", "stomach", "stomachs", "organ", "organs", "holds and mixes food you swallow", "hold and mix food you swallow", "it is a stretchy bag in your belly"),
    ("a", "brain", "brains", "organ", "organs", "thinks, remembers, and controls the body", "think, remember, and control the body", "it is inside the skull"),
    ("a", "bone", "bones", "body part", "body parts", "holds the body up", "hold the body up", "bones together make the skeleton"),
    ("a", "muscle", "muscles", "body part", "body parts", "pulls on bones so you can move", "pull on bones so you can move", "it gets stronger when you use it"),
    ("a", "skin", "skins", "organ", "organs", "covers and protects the body", "cover and protect the body", "it can feel touch, heat, and cold"),
    ("a", "tooth", "teeth", "body part", "body parts", "bites and chews food", "bite and chew food", "the hard outside is enamel"),
    ("a", "tongue", "tongues", "body part", "body parts", "tastes food and helps you talk", "taste food and help you talk", "it moves inside your mouth"),
    ("an", "ear", "ears", "body part", "body parts", "lets you hear", "let you hear", "the outer part catches sound"),
    ("an", "eye", "eyes", "body part", "body parts", "lets you see", "let you see", "light enters through the pupil"),
    ("a", "nose", "noses", "body part", "body parts", "lets you smell and helps you breathe", "let you smell and help you breathe", "it has two nostrils"),
    ("a", "skeleton", "skeletons", "frame", "frames", "is all the bones of a body", "are all the bones of a body", "it gives the body its shape"),
    ("a", "knee", "knees", "joint", "joints", "bends the leg", "bend the leg", "it sits between the thigh and the shin"),
    ("an", "elbow", "elbows", "joint", "joints", "bends the arm", "bend the arm", "it sits between the upper arm and the forearm"),
    ("a", "shoulder", "shoulders", "joint", "joints", "lets the arm swing", "let the arm swing", "it connects the arm to the body"),
    ("a", "finger", "fingers", "body part", "body parts", "helps the hand grasp", "help the hand grasp", "each hand has a thumb and four fingers"),
    ("a", "rib", "ribs", "bone", "bones", "protects the heart and lungs", "protect the heart and lungs", "ribs form a cage in the chest"),
    ("a", "skull", "skulls", "bone", "bones", "protects the brain", "protect the brain", "it is the bone of the head"),
    ("an", "apple", "apples", "fruit", "fruits", "grows on trees", "grow on trees", "it has seeds in the core"),
    ("a", "pear", "pears", "fruit", "fruits", "grows on trees", "grow on trees", "it is sweet and narrower at the top"),
    ("a", "peach", "peaches", "fruit", "fruits", "grows on trees", "grow on trees", "it has a large pit in the middle"),
    ("a", "plum", "plums", "fruit", "fruits", "grows on trees", "grow on trees", "it has a pit inside"),
    ("a", "cherry", "cherries", "fruit", "fruits", "grows on trees", "grow on trees", "it is small and has a pit"),
    ("a", "grape", "grapes", "fruit", "fruits", "grows in bunches on vines", "grow in bunches on vines", "people eat them fresh or dry them into raisins"),
    ("a", "strawberry", "strawberries", "fruit", "fruits", "grows low to the ground", "grow low to the ground", "the seeds sit on the outside"),
    ("a", "blueberry", "blueberries", "fruit", "fruits", "grows on a bush", "grow on a bush", "it is small and round"),
    ("a", "watermelon", "watermelons", "fruit", "fruits", "grows on a vine along the ground", "grow on a vine along the ground", "it is large and full of juice"),
    ("a", "lemon", "lemons", "fruit", "fruits", "grows on trees", "grow on trees", "it tastes sour"),
    ("an", "orange", "oranges", "fruit", "fruits", "grows on trees", "grow on trees", "it has a thick peel"),
    ("a", "mango", "mangos", "fruit", "fruits", "grows on trees in warm places", "grow on trees in warm places", "it has a large flat pit"),
    ("a", "pineapple", "pineapples", "fruit", "fruits", "grows from a plant near the ground", "grow from a plant near the ground", "it has a rough outside and a leafy top"),
    ("a", "coconut", "coconuts", "fruit", "fruits", "grows on palm trees", "grow on palm trees", "it has a hard shell and white flesh"),
    ("a", "carrot", "carrots", "vegetable", "vegetables", "grows underground", "grow underground", "the part we eat is the root"),
    ("a", "potato", "potatoes", "vegetable", "vegetables", "grows underground", "grow underground", "the part we eat is a tuber"),
    ("an", "onion", "onions", "vegetable", "vegetables", "grows in layers underground", "grow in layers underground", "cutting it can make your eyes water"),
    ("a", "tomato", "tomatoes", "fruit", "fruits", "grows on a vine", "grow on a vine", "cooks often use it like a vegetable"),
    ("a", "cucumber", "cucumbers", "vegetable", "vegetables", "grows on a vine", "grow on a vine", "it is crisp and full of water"),
    ("a", "pea", "peas", "vegetable", "vegetables", "grows in a pod", "grow in a pod", "the pod holds a row of round seeds"),
    ("an", "ear of corn", "ears of corn", "vegetable", "vegetables", "grows on a tall stalk", "grow on tall stalks", "the kernels sit in rows on the cob"),
    ("a", "pumpkin", "pumpkins", "fruit", "fruits", "grows on a vine", "grow on a vine", "it is large and has a hollow middle"),
    ("a", "cabbage", "cabbages", "vegetable", "vegetables", "grows in a tight head of leaves", "grow in a tight head of leaves", "the leaves wrap around each other"),
    ("a", "lettuce", "lettuces", "vegetable", "vegetables", "grows as a head of leaves", "grow as a head of leaves", "people often eat it raw in salad"),
    ("a", "bean", "beans", "seed", "seeds", "grows in a pod", "grow in a pod", "it is a seed people cook and eat"),
    ("a", "rice", "rice", "grain", "grains", "grows in wet fields", "grow in wet fields", "each plant makes many small seeds"),
    ("a", "wheat", "wheat", "grain", "grains", "grows in fields", "grows in fields", "its seeds are ground into flour"),
    ("a", "bread", "loaves of bread", "food", "foods", "is baked from dough", "are baked from dough", "the dough is made from flour and water"),
    ("a", "cheese", "cheeses", "food", "foods", "is made from milk", "are made from milk", "it can be soft or hard"),
    ("a", "butter", "butter", "food", "foods", "is made by churning cream", "is made by churning cream", "people spread it on bread"),
    ("an", "egg", "eggs", "food", "foods", "is laid by a bird", "are laid by birds", "a shell protects the inside"),
    ("a", "soup", "soups", "food", "foods", "is a warm liquid dish", "are warm liquid dishes", "it has broth and pieces of food"),
    ("a", "sandwich", "sandwiches", "food", "foods", "is filling between slices of bread", "are filling between slices of bread", "you can carry it in your hands"),
    ("a", "salad", "salads", "food", "foods", "is a mix of raw vegetables or fruit", "are mixes of raw vegetables or fruit", "it is often served cold"),
    ("a", "cookie", "cookies", "food", "foods", "is a small sweet bake", "are small sweet bakes", "it is flat and crisp or chewy"),
    ("a", "pretzel", "pretzels", "food", "foods", "is a baked dough snack", "are baked dough snacks", "it is often twisted and salty"),
    ("a", "noodle", "noodles", "food", "foods", "is a strip of dough cooked in water", "are strips of dough cooked in water", "they are soft when they are done"),
    ("a", "rabbit", "rabbits", "animal", "animals", "hops and eats plants", "hop and eat plants", "it has long ears"),
    ("a", "squirrel", "squirrels", "animal", "animals", "climbs trees and buries nuts", "climb trees and bury nuts", "it has a bushy tail"),
    ("a", "deer", "deer", "animal", "animals", "runs through woods and fields", "run through woods and fields", "many males grow antlers"),
    ("a", "fox", "foxes", "animal", "animals", "hunts small animals", "hunt small animals", "it has a pointed face and a bushy tail"),
    ("a", "wolf", "wolves", "animal", "animals", "lives and hunts in a pack", "live and hunt in a pack", "it looks like a large wild dog"),
    ("a", "bear", "bears", "animal", "animals", "is large and eats many kinds of food", "are large and eat many kinds of food", "it has thick fur"),
    ("a", "lion", "lions", "animal", "animals", "is a big cat that lives in a group", "are big cats that live in a group", "males have a mane"),
    ("a", "tiger", "tigers", "animal", "animals", "is a big striped cat", "are big striped cats", "it hunts alone"),
    ("a", "leopard", "leopards", "animal", "animals", "is a spotted big cat", "are spotted big cats", "it can climb trees"),
    ("a", "zebra", "zebras", "animal", "animals", "has black and white stripes", "have black and white stripes", "it lives in grasslands"),
    ("a", "hippo", "hippos", "animal", "animals", "spends much of the day in rivers", "spend much of the day in rivers", "it has a huge mouth"),
    ("a", "rhino", "rhinos", "animal", "animals", "has thick skin and a horn", "have thick skin and horns", "it eats plants"),
    ("an", "elephant", "elephants", "animal", "animals", "has a trunk and big ears", "have trunks and big ears", "it is a huge plant eater"),
    ("a", "monkey", "monkeys", "animal", "animals", "climbs and uses its hands", "climb and use their hands", "many have a long tail"),
    ("an", "ape", "apes", "animal", "animals", "is a tailless primate", "are tailless primates", "gorillas, chimps, and orangutans are apes"),
    ("a", "kangaroo", "kangaroos", "animal", "animals", "hops on strong back legs", "hop on strong back legs", "a mother carries her baby in a pouch"),
    ("a", "koala", "koalas", "animal", "animals", "lives in trees and eats leaves", "live in trees and eat leaves", "it sleeps most of the day"),
    ("a", "panda", "pandas", "animal", "animals", "eats mostly bamboo", "eat mostly bamboo", "it is black and white"),
    ("a", "penguin", "penguins", "bird", "birds", "swims and does not fly", "swim and do not fly", "it stands upright on land"),
    ("an", "ostrich", "ostriches", "bird", "birds", "is a very large bird that runs", "are very large birds that run", "it cannot fly"),
    ("an", "eagle", "eagles", "bird", "birds", "hunts from the air", "hunt from the air", "it has a hooked beak"),
    ("an", "owl", "owls", "bird", "birds", "hunts and has a quiet flight", "hunt and have a quiet flight", "it can turn its head a long way"),
    ("a", "duck", "ducks", "bird", "birds", "swims and has a flat bill", "swim and have flat bills", "its feet are webbed"),
    ("a", "goose", "geese", "bird", "birds", "is a large water bird", "are large water birds", "it honks and has webbed feet"),
    ("a", "swan", "swans", "bird", "birds", "is a large water bird with a long neck", "are large water birds with long necks", "it glides on the water"),
    ("a", "parrot", "parrots", "bird", "birds", "has a strong curved beak", "have strong curved beaks", "some can copy sounds"),
    ("a", "robin", "robins", "bird", "birds", "is a small songbird", "are small songbirds", "it often hops on lawns looking for worms"),
    ("a", "sparrow", "sparrows", "bird", "birds", "is a small common bird", "are small common birds", "it chirps and eats seeds"),
    ("a", "crow", "crows", "bird", "birds", "is a clever black bird", "are clever black birds", "it makes a caw sound"),
    ("a", "flamingo", "flamingos", "bird", "birds", "stands in shallow water", "stand in shallow water", "it has very long legs and a bent bill"),
    ("a", "woodpecker", "woodpeckers", "bird", "birds", "pecks holes in trees", "peck holes in trees", "it listens for insects under the bark"),
    ("a", "hummingbird", "hummingbirds", "bird", "birds", "hovers while it drinks nectar", "hover while they drink nectar", "its wings beat very fast"),
    ("a", "frog", "frogs", "animal", "animals", "jumps and lives near water", "jump and live near water", "it starts as a tadpole"),
    ("a", "toad", "toads", "animal", "animals", "hops and has bumpy skin", "hop and have bumpy skin", "it often lives on land"),
    ("a", "snake", "snakes", "animal", "animals", "slithers and has no legs", "slither and have no legs", "its body is one long muscle"),
    ("a", "lizard", "lizards", "animal", "animals", "has scales and four legs", "have scales and four legs", "many can drop a tail to escape"),
    ("a", "turtle", "turtles", "animal", "animals", "carries a shell", "carry a shell", "it can pull its head inside"),
    ("a", "crocodile", "crocodiles", "animal", "animals", "is a large reptile that lives by water", "are large reptiles that live by water", "it has a long snout and many teeth"),
    ("an", "alligator", "alligators", "animal", "animals", "is a large reptile with a broad snout", "are large reptiles with broad snouts", "it lives in warm rivers and swamps"),
    ("a", "shark", "sharks", "fish", "fish", "has a skeleton of cartilage", "have skeletons of cartilage", "it has several rows of teeth"),
    ("a", "goldfish", "goldfish", "fish", "fish", "is a small fish people keep in tanks", "are small fish people keep in tanks", "it is often orange"),
    ("a", "salmon", "salmon", "fish", "fish", "swims from the ocean up rivers to lay eggs", "swim from the ocean up rivers to lay eggs", "it is born in fresh water"),
    ("a", "dolphin", "dolphins", "mammal", "mammals", "lives in the ocean and breathes air", "live in the ocean and breathe air", "it is not a fish"),
    ("a", "seal", "seals", "mammal", "mammals", "swims and comes ashore to rest", "swim and come ashore to rest", "it has flippers"),
    ("an", "otter", "otters", "mammal", "mammals", "swims and uses its paws", "swim and use their paws", "it has thick fur"),
    ("a", "crab", "crabs", "animal", "animals", "has a hard shell and claws", "have hard shells and claws", "it walks sideways"),
    ("a", "lobster", "lobsters", "animal", "animals", "has a hard shell and big claws", "have hard shells and big claws", "it lives on the sea floor"),
    ("a", "shrimp", "shrimp", "animal", "animals", "is a small swimmer with a curved body", "are small swimmers with curved bodies", "it has a thin shell"),
    ("an", "octopus", "octopuses", "animal", "animals", "has eight arms and no bones", "have eight arms and no bones", "it can squeeze through small openings"),
    ("a", "squid", "squid", "animal", "animals", "has a soft body and ten limbs", "have soft bodies and ten limbs", "it can shoot out a cloud of ink"),
    ("a", "jellyfish", "jellyfish", "animal", "animals", "has a soft bell and trailing tentacles", "have soft bells and trailing tentacles", "it drifts in the water"),
    ("a", "starfish", "starfish", "animal", "animals", "usually has five arms", "usually have five arms", "it lives on the sea floor"),
    ("a", "snail", "snails", "animal", "animals", "crawls and carries a coiled shell", "crawl and carry coiled shells", "it moves on a muscular foot"),
    ("a", "slug", "slugs", "animal", "animals", "crawls and has no shell", "crawl and have no shell", "it leaves a slimy trail"),
    ("an", "ant", "ants", "insect", "insects", "lives in a colony", "live in a colony", "it has six legs and bent antennae"),
    ("a", "bee", "bees", "insect", "insects", "visits flowers", "visit flowers", "it has six legs and two pairs of wings"),
    ("a", "butterfly", "butterflies", "insect", "insects", "has large colorful wings", "have large colorful wings", "it starts life as a caterpillar"),
    ("a", "moth", "moths", "insect", "insects", "has dusty wings and often flies at night", "have dusty wings and often fly at night", "it starts as a caterpillar too"),
    ("a", "beetle", "beetles", "insect", "insects", "has hard wing covers", "have hard wing covers", "it is an insect with six legs"),
    ("a", "ladybug", "ladybugs", "beetle", "beetles", "is a small round beetle", "are small round beetles", "it eats aphids on plants"),
    ("a", "grasshopper", "grasshoppers", "insect", "insects", "jumps with long back legs", "jump with long back legs", "it can also fly"),
    ("a", "cricket", "crickets", "insect", "insects", "chirps by rubbing its wings", "chirp by rubbing their wings", "it is often heard at night"),
    ("a", "dragonfly", "dragonflies", "insect", "insects", "hunts other insects in flight", "hunt other insects in flight", "it has four long wings"),
    ("a", "spider", "spiders", "animal", "animals", "spins webs", "spin webs", "it is not an insect"),
    ("a", "worm", "worms", "animal", "animals", "tunnels through soil", "tunnel through soil", "its body is soft and in segments"),
    ("a", "horse", "horses", "animal", "animals", "is a large animal people ride", "are large animals people ride", "it has hooves and a mane"),
    ("a", "donkey", "donkeys", "animal", "animals", "is a sturdy hoofed animal", "are sturdy hoofed animals", "it has long ears"),
    ("a", "pig", "pigs", "animal", "animals", "is a farm animal with a snout", "are farm animals with snouts", "it likes to root in the ground"),
    ("a", "sheep", "sheep", "animal", "animals", "is a farm animal raised for wool", "are farm animals raised for wool", "its coat is called a fleece"),
    ("a", "goat", "goats", "animal", "animals", "is a farm animal that climbs well", "are farm animals that climb well", "it eats many kinds of plants"),
    ("a", "chicken", "chickens", "bird", "birds", "is a farm bird", "are farm birds", "it scratches the ground for food"),
    ("a", "rooster", "roosters", "bird", "birds", "is an adult male chicken", "are adult male chickens", "it crows"),
    ("a", "duck", "ducks", "bird", "birds", "is a farm or wild water bird", "are farm or wild water birds", "it has a flat bill"),
    ("a", "turkey", "turkeys", "bird", "birds", "is a large ground bird", "are large ground birds", "it has a fan of tail feathers"),
    ("a", "cow", "cows", "animal", "animals", "is a farm animal that eats grass", "are farm animals that eat grass", "people raise cows for milk"),
    ("a", "dog", "dogs", "animal", "animals", "is a pet that barks", "are pets that bark", "it has a keen sense of smell"),
    ("a", "cat", "cats", "animal", "animals", "is a pet that meows", "are pets that meow", "it has whiskers and sharp claws"),
    ("a", "hamster", "hamsters", "animal", "animals", "is a small pet that stores food in its cheeks", "are small pets that store food in their cheeks", "it is most active at night"),
    ("a", "guinea pig", "guinea pigs", "animal", "animals", "is a small pet that squeaks", "are small pets that squeak", "it eats hay and vegetables"),
    ("a", "mouse", "mice", "animal", "animals", "is a small rodent with a long tail", "are small rodents with long tails", "it has big front teeth that keep growing"),
    ("a", "rat", "rats", "animal", "animals", "is a rodent larger than a mouse", "are rodents larger than mice", "it is clever and chews"),
    ("a", "bat", "bats", "mammal", "mammals", "flies at night", "fly at night", "it is the only mammal that truly flies"),
    ("a", "hedgehog", "hedgehogs", "animal", "animals", "has a coat of spines", "have coats of spines", "it curls into a ball when scared"),
    ("a", "porcupine", "porcupines", "animal", "animals", "has long quills", "have long quills", "the quills come loose if you touch them"),
    ("a", "skunk", "skunks", "animal", "animals", "can spray a strong smell", "can spray a strong smell", "it has a striped or spotted coat"),
    ("a", "raccoon", "raccoons", "animal", "animals", "has a mask of dark fur", "have a mask of dark fur", "it uses its front paws like hands"),
    ("a", "beaver", "beavers", "animal", "animals", "builds dams in streams", "build dams in streams", "its front teeth cut wood"),
    ("a", "moose", "moose", "animal", "animals", "is a very large deer", "are very large deer", "males grow wide antlers"),
    ("a", "camel", "camels", "animal", "animals", "stores fat in a hump", "store fat in humps", "it walks well on sand"),
    ("a", "llama", "llamas", "animal", "animals", "is a woolly pack animal", "are woolly pack animals", "it lives in the andes mountains"),
    ("a", "reindeer", "reindeer", "animal", "animals", "is a deer of cold northern lands", "are deer of cold northern lands", "both males and females can grow antlers"),
    ("an", "oak", "oaks", "tree", "trees", "grows hard wood and acorns", "grow hard wood and acorns", "it can live a very long time"),
    ("a", "pine", "pines", "tree", "trees", "keeps needles instead of broad leaves", "keep needles instead of broad leaves", "it makes cones"),
    ("a", "maple", "maples", "tree", "trees", "has broad leaves", "have broad leaves", "its seeds spin as they fall"),
    ("a", "willow", "willows", "tree", "trees", "often grows near water", "often grow near water", "its branches droop"),
    ("a", "cactus", "cacti", "plant", "plants", "stores water in a thick stem", "store water in thick stems", "it has spines instead of ordinary leaves"),
    ("a", "fern", "ferns", "plant", "plants", "has feathery fronds", "have feathery fronds", "it does not make flowers"),
    ("a", "moss", "mosses", "plant", "plants", "grows in soft green mats", "grow in soft green mats", "it likes damp shady spots"),
    ("a", "vine", "vines", "plant", "plants", "climbs or creeps along the ground", "climb or creep along the ground", "it has a long flexible stem"),
    ("a", "rose", "roses", "flower", "flowers", "grows on a bush with thorns", "grow on bushes with thorns", "it has layered petals"),
    ("a", "daisy", "daisies", "flower", "flowers", "has a ring of petals", "have a ring of petals", "the center is a tight disk"),
    ("a", "sunflower", "sunflowers", "flower", "flowers", "grows a large flower head", "grow large flower heads", "the head is packed with seeds"),
    ("a", "tulip", "tulips", "flower", "flowers", "grows from a bulb", "grow from bulbs", "it has a cup shaped bloom"),
    ("a", "dandelion", "dandelions", "flower", "flowers", "turns into a puff of seeds", "turn into a puff of seeds", "it grows a yellow bloom first"),
    ("a", "seed", "seeds", "plant part", "plant parts", "can grow into a new plant", "can grow into new plants", "it holds a baby plant and some food"),
    ("a", "root", "roots", "plant part", "plant parts", "holds a plant in the ground", "hold a plant in the ground", "it also takes in water"),
    ("a", "leaf", "leaves", "plant part", "plant parts", "catches light for the plant", "catch light for the plant", "it is flat and full of veins"),
    ("a", "stem", "stems", "plant part", "plant parts", "holds a plant up", "hold a plant up", "water travels through it"),
    ("a", "flower", "flowers", "plant part", "plant parts", "is the bloom of a plant", "are the blooms of plants", "it often makes seeds"),
    ("a", "fruit", "fruits", "plant part", "plant parts", "holds the seeds of a plant", "hold the seeds of a plant", "many fruits taste sweet"),
    ("a", "thorn", "thorns", "plant part", "plant parts", "is a sharp point on a plant", "are sharp points on a plant", "it protects the plant"),
    ("a", "river", "rivers", "body of water", "bodies of water", "flows downhill toward a lake or the sea", "flow downhill toward a lake or the sea", "it is fresh water moving in a channel"),
    ("a", "lake", "lakes", "body of water", "bodies of water", "is water surrounded by land", "are water surrounded by land", "it is larger than a pond"),
    ("a", "pond", "ponds", "body of water", "bodies of water", "is a small still body of water", "are small still bodies of water", "it is shallow enough for plants at the edge"),
    ("a", "waterfall", "waterfalls", "place", "places", "is a river dropping over a cliff", "are rivers dropping over a cliff", "the water falls straight down"),
    ("a", "island", "islands", "land", "lands", "is land with water all around it", "are lands with water all around them", "you need a boat or a plane to arrive"),
    ("a", "peninsula", "peninsulas", "land", "lands", "is land almost surrounded by water", "are lands almost surrounded by water", "it is attached to a larger land on one side"),
    ("a", "mountain", "mountains", "landform", "landforms", "rises high above the land around it", "rise high above the land around them", "the top is called the peak"),
    ("a", "hill", "hills", "landform", "landforms", "is a raised place lower than a mountain", "are raised places lower than a mountain", "it has gentle slopes"),
    ("a", "valley", "valleys", "landform", "landforms", "is low land between hills or mountains", "are low lands between hills or mountains", "a river often runs along the bottom"),
    ("a", "desert", "deserts", "place", "places", "is a very dry region", "are very dry regions", "it gets little rain"),
    ("a", "forest", "forests", "place", "places", "is land covered with trees", "are lands covered with trees", "it is home to many animals"),
    ("a", "jungle", "jungles", "place", "places", "is a thick tropical forest", "are thick tropical forests", "the plants grow in layers"),
    ("a", "cave", "caves", "place", "places", "is a hollow space underground or in a cliff", "are hollow spaces underground or in a cliff", "it is dark inside"),
    ("a", "volcano", "volcanoes", "mountain", "mountains", "can push out melted rock", "can push out melted rock", "the melted rock is called lava once it is outside"),
    ("a", "glacier", "glaciers", "ice", "ice", "is a huge slow river of ice", "are huge slow rivers of ice", "it slides downhill over many years"),
    ("a", "beach", "beaches", "place", "places", "is the shore where land meets a sea or lake", "are shores where land meets a sea or lake", "it is often covered with sand or pebbles"),
    ("an", "ocean", "oceans", "body of water", "bodies of water", "is a huge body of salt water", "are huge bodies of salt water", "it covers most of the planet"),
    ("a", "wave", "waves", "motion", "motions", "is water rising and moving along the surface", "are water rising and moving along the surface", "wind often makes them"),
    ("a", "tide", "tides", "motion", "motions", "is the regular rise and fall of the sea", "are the regular rise and fall of the sea", "it happens about twice a day"),
    ("a", "cloud", "clouds", "mass", "masses", "is tiny water drops or ice crystals floating in the air", "are tiny water drops or ice crystals floating in the air", "it can look white or gray"),
    ("a", "rain", "rain", "weather", "weather", "is water falling from clouds", "is water falling from clouds", "the drops come from a cloud"),
    ("a", "snow", "snow", "weather", "weather", "is ice crystals falling from clouds", "is ice crystals falling from clouds", "the crystals are called flakes"),
    ("a", "hail", "hail", "weather", "weather", "is lumps of ice falling from a storm", "is lumps of ice falling from a storm", "the lumps are called hailstones"),
    ("a", "wind", "winds", "motion", "motions", "is air that is moving", "are air that is moving", "you feel it on your skin"),
    ("a", "storm", "storms", "weather", "weather", "is wild weather with wind, rain, or snow", "are wild weather with wind, rain, or snow", "it can include thunder"),
    ("a", "thunder", "thunder", "sound", "sounds", "is the sound lightning makes", "is the sound lightning makes", "you hear it after you see the flash"),
    ("a", "lightning", "lightning", "flash", "flashes", "is a huge electric spark in a storm", "are huge electric sparks in a storm", "it heats the air and makes thunder"),
    ("a", "fog", "fog", "cloud", "clouds", "is a cloud that touches the ground", "is a cloud that touches the ground", "it makes it hard to see far"),
    ("a", "rainbow", "rainbows", "arc", "arcs", "appears when sunlight shines through raindrops", "appear when sunlight shines through raindrops", "you see it opposite the light"),
    ("a", "shadow", "shadows", "shape", "shapes", "is the dark place behind an object that blocks light", "are the dark places behind objects that block light", "it copies the outline of the object"),
    ("a", "echo", "echoes", "sound", "sounds", "is a sound bouncing back to you", "are sounds bouncing back to you", "you hear it in a canyon or a big empty room"),
    ("a", "star", "stars", "ball of hot gas", "balls of hot gas", "makes its own light", "make their own light", "it shines because the gas is extremely hot"),
    ("a", "planet", "planets", "world", "worlds", "travels around a star", "travel around a star", "it is round and does not make its own light"),
    ("a", "comet", "comets", "object", "objects", "is ice and dust traveling around a star", "are ice and dust traveling around a star", "it can grow a bright tail when it gets near the star"),
    ("an", "asteroid", "asteroids", "rock", "rocks", "orbits a star", "orbit a star", "it is smaller than a planet"),
    ("an", "orbit", "orbits", "path", "paths", "is the route something follows as it goes around another object", "are routes something follows as it goes around another object", "planets and moons follow orbits"),
    ("a", "satellite", "satellites", "object", "objects", "travels around a planet", "travel around a planet", "some are natural and some are machines"),
    ("a", "galaxy", "galaxies", "group", "groups", "is a huge group of stars, gas, and dust", "are huge groups of stars, gas, and dust", "it is held together by gravity"),
    ("a", "constellation", "constellations", "pattern", "patterns", "is a pattern people see in the stars", "are patterns people see in the stars", "the stars are not all the same distance away"),
    ("a", "gravity", "gravity", "force", "forces", "pulls objects toward each other", "pull objects toward each other", "it is why things fall"),
    ("a", "magnet", "magnets", "object", "objects", "pulls on iron and some other metals", "pull on iron and some other metals", "it has a north pole and a south pole"),
    ("an", "atom", "atoms", "particle", "particles", "is a tiny piece of matter", "are tiny pieces of matter", "it has a nucleus and electrons"),
    ("a", "molecule", "molecules", "particle", "particles", "is two or more atoms joined together", "are two or more atoms joined together", "water is made of molecules"),
    ("a", "solid", "solids", "form of matter", "forms of matter", "keeps its shape", "keep their shape", "the atoms are packed tightly"),
    ("a", "liquid", "liquids", "form of matter", "forms of matter", "flows and takes the shape of its container", "flow and take the shape of their container", "water at room temperature is a liquid"),
    ("a", "gas", "gases", "form of matter", "forms of matter", "spreads out to fill a space", "spread out to fill a space", "air is a mix of gases"),
    ("a", "steam", "steam", "gas", "gases", "is water that has become a gas", "is water that has become a gas", "you see a cloud when it cools back into droplets"),
    ("a", "metal", "metals", "material", "materials", "is often shiny and can carry electricity", "are often shiny and can carry electricity", "iron, copper, and gold are metals"),
    ("a", "plastic", "plastics", "material", "materials", "is made by people and can be molded", "are made by people and can be molded", "it is used for bottles, toys, and many tools"),
    ("a", "glass", "glass", "material", "materials", "is a hard material you can see through", "is a hard material you can see through", "windows are made of it"),
    ("a", "wood", "woods", "material", "materials", "comes from the trunk and branches of a tree", "come from the trunks and branches of trees", "it can be cut and carved"),
    ("a", "paper", "papers", "material", "materials", "is a thin sheet made from plant fibers", "are thin sheets made from plant fibers", "you write and draw on it"),
    ("a", "cloth", "cloths", "material", "materials", "is fabric woven or knit from threads", "are fabrics woven or knit from threads", "clothes are made from it"),
    ("a", "cotton", "cotton", "fiber", "fibers", "grows on a plant in fluffy bolls", "grows on a plant in fluffy bolls", "it is spun into thread"),
    ("a", "wool", "wool", "fiber", "fibers", "is the soft hair of a sheep", "is the soft hair of a sheep", "it is spun into yarn"),
    ("a", "silk", "silk", "fiber", "fibers", "is a shiny thread made by a silkworm", "is a shiny thread made by a silkworm", "it is woven into smooth cloth"),
    ("a", "leather", "leather", "material", "materials", "is animal skin prepared for use", "is animal skin prepared for use", "it is strong and flexible"),
    ("a", "rubber", "rubber", "material", "materials", "stretches and bounces back", "stretches and bounces back", "it can come from a tree or be made in a factory"),
    ("a", "clay", "clay", "material", "materials", "is sticky earth that can be shaped", "is sticky earth that can be shaped", "it hardens when it is baked or dried"),
    ("a", "sand", "sand", "material", "materials", "is tiny grains of rock", "is tiny grains of rock", "beaches and deserts are full of it"),
    ("a", "soil", "soils", "material", "materials", "is the loose earth plants grow in", "are the loose earth plants grow in", "it contains bits of rock and old plants"),
    ("a", "mud", "mud", "material", "materials", "is soil mixed with water", "is soil mixed with water", "it is soft and sticky"),
    ("a", "dust", "dust", "material", "materials", "is very fine dry bits floating or settling", "is very fine dry bits floating or settling", "it gathers on shelves"),
    ("a", "diamond", "diamonds", "mineral", "minerals", "is a very hard crystal of carbon", "are very hard crystals of carbon", "it can cut glass"),
    ("a", "gold", "gold", "metal", "metals", "is a yellow metal that does not rust", "is a yellow metal that does not rust", "people have used it for coins and jewelry"),
    ("a", "iron", "iron", "metal", "metals", "is a strong common metal", "is a strong common metal", "a magnet pulls on it"),
    ("a", "copper", "copper", "metal", "metals", "is a reddish metal that carries electricity well", "is a reddish metal that carries electricity well", "wires are often made of it"),
    ("a", "silver", "silver", "metal", "metals", "is a shiny white metal", "is a shiny white metal", "it is used for jewelry and some coins"),
    ("a", "salt", "salt", "mineral", "minerals", "is a crystal that seasons food", "is a crystal that seasons food", "sea water has a lot of it"),
    ("a", "sugar", "sugar", "food", "foods", "is a sweet substance", "is a sweet substance", "it comes from sugar cane or sugar beets"),
    ("a", "flour", "flour", "food", "foods", "is powder made by grinding grain", "is powder made by grinding grain", "bakers mix it into dough"),
    ("a", "guitar", "guitars", "instrument", "instruments", "has strings you pluck or strum", "have strings you pluck or strum", "it has a hollow body or an electric pickup"),
    ("a", "piano", "pianos", "instrument", "instruments", "has keys that strike strings", "have keys that strike strings", "it can play many notes at once"),
    ("a", "drum", "drums", "instrument", "instruments", "makes a sound when you hit it", "make a sound when you hit them", "it has a tight skin or head"),
    ("a", "violin", "violins", "instrument", "instruments", "has strings played with a bow", "have strings played with a bow", "it is held under the chin"),
    ("a", "flute", "flutes", "instrument", "instruments", "makes music when you blow across a hole", "make music when you blow across a hole", "you change notes by covering holes"),
    ("a", "trumpet", "trumpets", "instrument", "instruments", "is a brass horn you buzz into", "are brass horns you buzz into", "valves change the notes"),
    ("a", "harp", "harps", "instrument", "instruments", "has many strings of different lengths", "have many strings of different lengths", "you pluck it with your fingers"),
    ("a", "xylophone", "xylophones", "instrument", "instruments", "has bars you strike", "have bars you strike", "longer bars make lower notes"),
    ("a", "song", "songs", "piece of music", "pieces of music", "is music with a melody", "are music with a melody", "it can have words"),
    ("a", "rhythm", "rhythms", "pattern", "patterns", "is a pattern of beats in music", "are patterns of beats in music", "you can clap it"),
    ("a", "melody", "melodies", "tune", "tunes", "is the main line of notes in a song", "are the main lines of notes in a song", "it is the part you hum"),
    ("a", "soccer", "soccer", "sport", "sports", "is a game where you kick a ball toward a goal", "is a game where you kick a ball toward a goal", "you do not use your hands, except the goalkeeper"),
    ("a", "basketball", "basketball", "sport", "sports", "is a game where you throw a ball through a hoop", "is a game where you throw a ball through a hoop", "you bounce the ball as you move"),
    ("a", "baseball", "baseball", "sport", "sports", "is a game with a bat, a ball, and bases", "is a game with a bat, a ball, and bases", "a pitcher throws and a batter hits"),
    ("a", "tennis", "tennis", "sport", "sports", "is a game where you hit a ball over a net", "is a game where you hit a ball over a net", "you use a racket"),
    ("a", "swimming", "swimming", "sport", "sports", "is moving through water by pulling with your arms and kicking", "is moving through water by pulling with your arms and kicking", "people do it in pools, lakes, and the sea"),
    ("a", "hockey", "hockey", "sport", "sports", "is a game where you hit a puck or ball toward a goal", "is a game where you hit a puck or ball toward a goal", "players use sticks"),
    ("a", "hospital", "hospitals", "place", "places", "is where doctors and nurses care for sick people", "are where doctors and nurses care for sick people", "it stays open day and night"),
    ("a", "museum", "museums", "place", "places", "keeps objects and art for people to see", "keep objects and art for people to see", "the things there are labeled"),
    ("a", "zoo", "zoos", "place", "places", "keeps animals so people can see them", "keep animals so people can see them", "the animals live in enclosures"),
    ("a", "park", "parks", "place", "places", "is open land set aside for play and rest", "are open lands set aside for play and rest", "it often has trees, paths, and grass"),
    ("a", "playground", "playgrounds", "place", "places", "has swings, slides, and other things to climb", "have swings, slides, and other things to climb", "it is a place for children to play"),
    ("a", "market", "markets", "place", "places", "is where people buy and sell goods", "are where people buy and sell goods", "stalls or shops stand side by side"),
    ("a", "kitchen", "kitchens", "room", "rooms", "is the room where food is cooked", "are the rooms where food is cooked", "it has a stove and a sink"),
    ("a", "bedroom", "bedrooms", "room", "rooms", "is a room for sleeping", "are rooms for sleeping", "it usually has a bed"),
    ("a", "bathroom", "bathrooms", "room", "rooms", "is a room with a sink and a toilet", "are rooms with a sink and a toilet", "many also have a bath or shower"),
    ("a", "attic", "attics", "room", "rooms", "is the space under the roof", "are the spaces under the roof", "people store things there"),
    ("a", "basement", "basements", "room", "rooms", "is a room below the ground floor", "are rooms below the ground floor", "it is often cooler than the rooms above"),
    ("a", "porch", "porches", "place", "places", "is a covered area at the entrance of a house", "are covered areas at the entrance of a house", "you can sit there outside"),
    ("a", "nest", "nests", "home", "homes", "is a place a bird builds for its eggs", "are places birds build for their eggs", "it is made of twigs, grass, or mud"),
    ("a", "hive", "hives", "home", "homes", "is a home for bees", "are homes for bees", "the bees build wax comb inside"),
    ("a", "den", "dens", "home", "homes", "is a hidden home of a wild animal", "are hidden homes of wild animals", "a bear or a fox may use one"),
    ("a", "dam", "dams", "structure", "structures", "holds water back", "hold water back", "beavers build small ones, and people build huge ones"),
    ("a", "well", "wells", "hole", "holes", "is a deep hole dug to reach water", "are deep holes dug to reach water", "people pull or pump the water up"),
    ("a", "tent", "tents", "shelter", "shelters", "is a cloth shelter held up by poles", "are cloth shelters held up by poles", "you can fold it and carry it"),
    ("a", "cabin", "cabins", "house", "houses", "is a small simple house", "are small simple houses", "it is often made of logs or wood"),
    ("a", "castle", "castles", "building", "buildings", "is a strong old home built for defense", "are strong old homes built for defense", "it has thick walls"),
    ("a", "lighthouse", "lighthouses", "tower", "towers", "shines a light to guide ships", "shine a light to guide ships", "it stands on a coast or a rock"),
    ("a", "harbor", "harbors", "place", "places", "is a sheltered place where ships dock", "are sheltered places where ships dock", "the water there is calmer than the open sea"),
    ("a", "noun", "nouns", "word", "words", "names a person, place, or thing", "name a person, place, or thing", "dog, city, and book are nouns"),
    ("a", "verb", "verbs", "word", "words", "names an action or a state", "name an action or a state", "run, is, and think are verbs"),
    ("an", "adjective", "adjectives", "word", "words", "describes a noun", "describe a noun", "red, tall, and soft are adjectives"),
    ("a", "sentence", "sentences", "group of words", "groups of words", "expresses a complete thought", "express a complete thought", "it starts with a capital and ends with a stop in ordinary writing"),
    ("a", "question", "questions", "sentence", "sentences", "asks for an answer", "ask for an answer", "it often ends with a question mark"),
    ("a", "rhyme", "rhymes", "sound", "sounds", "is two words ending with the same sound", "are two words ending with the same sound", "king and ring rhyme"),
    ("a", "story", "stories", "tale", "tales", "tells what happens to characters", "tell what happens to characters", "it has a beginning, a middle, and an end"),
    ("a", "joke", "jokes", "saying", "sayings", "is meant to make you laugh", "are meant to make you laugh", "it often has a surprise at the end"),
    ("a", "riddle", "riddles", "puzzle", "puzzles", "is a question with a clever answer", "are questions with a clever answer", "you have to think sideways"),
    ("a", "map", "maps", "drawing", "drawings", "shows places from above", "show places from above", "symbols stand for roads, rivers, and towns"),
    ("a", "triangle", "triangles", "shape", "shapes", "has three straight sides", "have three straight sides", "the corners add up to a half turn"),
    ("a", "square", "squares", "shape", "shapes", "has four equal straight sides", "have four equal straight sides", "every corner is a right angle"),
    ("a", "circle", "circles", "shape", "shapes", "is perfectly round", "are perfectly round", "every point on the edge is the same distance from the center"),
    ("a", "rectangle", "rectangles", "shape", "shapes", "has four sides and four right angles", "have four sides and four right angles", "opposite sides are equal"),
    ("an", "oval", "ovals", "shape", "shapes", "is a stretched circle", "are stretched circles", "it looks like an egg outline"),
    ("a", "cube", "cubes", "shape", "shapes", "has six square faces", "have six square faces", "a die is a cube"),
    ("a", "sphere", "spheres", "shape", "shapes", "is perfectly round in every direction", "are perfectly round in every direction", "a ball is close to a sphere"),
    ("a", "pyramid", "pyramids", "shape", "shapes", "has triangular sides that meet at a top point", "have triangular sides that meet at a top point", "the base is often a square"),
    ("a", "cylinder", "cylinders", "shape", "shapes", "has two round ends and straight sides", "have two round ends and straight sides", "a can is a cylinder"),
    ("a", "cone", "cones", "shape", "shapes", "has a round base and comes to a point", "have a round base and come to a point", "a party hat is a cone"),
    ("an", "hour", "hours", "length of time", "lengths of time", "lasts sixty minutes", "last sixty minutes", "it is sixty minutes long"),
    ("a", "minute", "minutes", "length of time", "lengths of time", "is sixty seconds", "are sixty seconds", "there are sixty of them in an hour"),
    ("a", "week", "weeks", "length of time", "lengths of time", "runs from a named day back around to that same name", "run from a named day back around to that same name", "sunday through saturday is one week"),
    ("a", "year", "years", "length of time", "lengths of time", "is the time a planet takes to go around its star", "are the times a planet takes to go around its star", "it is one full trip around a star"),
    ("a", "season", "seasons", "part of the year", "parts of the year", "is a time of year with its own weather", "are times of year with their own weather", "spring, summer, autumn, and winter are the four seasons"),
    ("a", "spring", "spring", "season", "seasons", "is the season when many plants start to grow again", "is the season when many plants start to grow again", "it comes after winter"),
    ("a", "summer", "summer", "season", "seasons", "is the warmest season", "is the warmest season", "days are long then"),
    ("an", "autumn", "autumn", "season", "seasons", "is the season when many leaves fall", "is the season when many leaves fall", "people also call it fall"),
    ("a", "winter", "winter", "season", "seasons", "is the coldest season", "is the coldest season", "nights are long then"),
    ("a", "morning", "mornings", "time of day", "times of day", "is the early part of the day", "are the early part of the day", "it comes after night"),
    ("an", "afternoon", "afternoons", "time of day", "times of day", "is the part of the day after noon", "are the part of the day after noon", "it comes before evening"),
    ("an", "evening", "evenings", "time of day", "times of day", "is the late part of the day", "are the late part of the day", "it comes before night"),
    ("a", "friend", "friends", "person", "people", "is someone you like and trust", "are people you like and trust", "friends spend time together"),
    ("a", "family", "families", "group", "groups", "is the people who belong to one household or who are related", "are the people who belong to one household or who are related", "it can include parents, children, and more"),
    ("a", "neighbor", "neighbors", "person", "people", "lives near you", "live near you", "they share the same street or building"),
    ("a", "baby", "babies", "person", "people", "is a very young child", "are very young children", "a baby needs a lot of care"),
    ("a", "child", "children", "person", "people", "is a young person", "are young people", "children grow into adults"),
    ("an", "adult", "adults", "person", "people", "is a grown person", "are grown people", "adults take care of children"),
]

CAPITALS = [
    ("albania", "tirana"),
    ("algeria", "algiers"),
    ("angola", "luanda"),
    ("argentina", "buenos aires"),
    ("armenia", "yerevan"),
    ("austria", "vienna"),
    ("bangladesh", "dhaka"),
    ("belgium", "brussels"),
    ("brazil", "brasilia"),
    ("bulgaria", "sofia"),
    ("cambodia", "phnom penh"),
    ("chile", "santiago"),
    ("colombia", "bogota"),
    ("costa rica", "san jose"),
    ("croatia", "zagreb"),
    ("cuba", "havana"),
    ("denmark", "copenhagen"),
    ("ecuador", "quito"),
    ("ethiopia", "addis ababa"),
    ("finland", "helsinki"),
    ("ghana", "accra"),
    ("greece", "athens"),
    ("hungary", "budapest"),
    ("iceland", "reykjavik"),
    ("india", "new delhi"),
    ("indonesia", "jakarta"),
    ("ireland", "dublin"),
    ("kenya", "nairobi"),
    ("malaysia", "kuala lumpur"),
    ("mexico", "mexico city"),
    ("morocco", "rabat"),
    ("nepal", "kathmandu"),
    ("the netherlands", "amsterdam"),
    ("new zealand", "wellington"),
    ("nigeria", "abuja"),
    ("norway", "oslo"),
    ("pakistan", "islamabad"),
    ("peru", "lima"),
    ("the philippines", "manila"),
    ("poland", "warsaw"),
    ("portugal", "lisbon"),
    ("romania", "bucharest"),
    ("senegal", "dakar"),
    ("singapore", "singapore"),
    ("south korea", "seoul"),
    ("sweden", "stockholm"),
    ("switzerland", "bern"),
    ("thailand", "bangkok"),
    ("turkey", "ankara"),
    ("ukraine", "kyiv"),
    ("vietnam", "hanoi"),
    ("zambia", "lusaka"),
]

LANGUAGES = [
    ("germany", "german"),
    ("italy", "italian"),
    ("portugal", "portuguese"),
    ("brazil", "portuguese"),
    ("china", "mandarin chinese"),
    ("russia", "russian"),
    ("egypt", "arabic"),
    ("morocco", "arabic"),
    ("japan", "japanese"),
    ("korea", "korean"),
    ("vietnam", "vietnamese"),
    ("thailand", "thai"),
    ("greece", "greek"),
    ("poland", "polish"),
    ("sweden", "swedish"),
    ("norway", "norwegian"),
    ("denmark", "danish"),
    ("finland", "finnish"),
    ("hungary", "hungarian"),
    ("turkey", "turkish"),
    ("india", "hindi"),
    ("kenya", "swahili"),
    ("mexico", "spanish"),
    ("argentina", "spanish"),
    ("the netherlands", "dutch"),
    ("ireland", "english and irish"),
]

WORDS = {
    0: "zero",
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
    13: "thirteen",
    14: "fourteen",
    15: "fifteen",
    16: "sixteen",
    17: "seventeen",
    18: "eighteen",
    19: "nineteen",
    20: "twenty",
}

OPPOSITES = [
    ("fast", "slow"),
    ("open", "closed"),
    ("loud", "quiet"),
    ("hard", "soft"),
    ("wet", "dry"),
    ("early", "late"),
    ("full", "empty"),
    ("old", "young"),
    ("heavy", "light"),
    ("smooth", "rough"),
    ("sweet", "sour"),
    ("wide", "narrow"),
    ("deep", "shallow"),
    ("clean", "dirty"),
    ("brave", "afraid"),
    ("kind", "mean"),
    ("awake", "asleep"),
    ("near", "far"),
    ("begin", "end"),
    ("push", "pull"),
    ("give", "take"),
    ("win", "lose"),
    ("laugh", "cry"),
    ("day", "night"),
    ("left", "right"),
]

DAYS = ["sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]
MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]

SPELL = [
    "cat", "dog", "sunflower", "book", "tree", "fish", "bird", "house", "water", "friend",
    "school", "happy", "green", "apple", "train", "cloud", "river", "music", "tiger", "garden",
    "yellow", "purple", "orange", "circle", "square", "family", "cookie", "window", "garden", "rabbit",
]

RHYMES = [
    ("dog", "log"),
    ("hat", "bat"),
    ("bell", "well"),
    ("ball", "tall"),
    ("tree", "bee"),
    ("star", "car"),
    ("book", "look"),
    ("fish", "dish"),
    ("cake", "lake"),
    ("king", "ring"),
    ("mouse", "house"),
    ("frog", "log"),
    ("bear", "pear"),
    ("spoon", "noon"),
    ("light", "night"),
    ("play", "day"),
    ("sing", "ring"),
    ("cold", "gold"),
    ("name", "game"),
    ("rock", "clock"),
]

# Drop rhyme prompts that contain leak words. Filtered later anyway.
TRANSLATIONS = [
    ("thank you", "gracias", "merci", "danke", "grazie"),
    ("goodbye", "adios", "au revoir", "auf wiedersehen", "ciao"),
    ("please", "por favor", "s'il vous plait", "bitte", "per favore"),
    ("water", "agua", "eau", "wasser", "acqua"),
    ("friend", "amigo", "ami", "freund", "amico"),
    ("bread", "pan", "pain", "brot", "pane"),
    ("yes", "si", "oui", "ja", "si"),
    ("no", "no", "non", "nein", "no"),
    ("good morning", "buenos dias", "bonjour", "guten morgen", "buongiorno"),
    ("good night", "buenas noches", "bonne nuit", "gute nacht", "buona notte"),
]
LANG_NAME = ["spanish", "french", "german", "italian"]

FEELINGS = [
    ("i lost my favorite toy.", "i am sorry your toy is missing. where did you last see it?"),
    ("i won my game today.", "that is wonderful. what was the best part?"),
    ("thunder is so loud tonight.", "thunder can feel huge. would you like to sit with someone until it passes?"),
    ("i miss my grandma.", "missing someone shows how much you love them. what do you like to remember about her?"),
    ("my little brother was born.", "a new baby is a big change. how are you feeling about it?"),
    ("i scraped my knee.", "ow, that stings. did a grown-up help you clean it?"),
    ("i cannot fall asleep.", "a busy mind makes sleep hard. want to try slow breaths with me?"),
    ("i made a new friend at school.", "that is a happy thing. what did you two do together?"),
    ("my team lost the match.", "losing feels heavy. you still showed up, and that matters. want to tell me one good moment?"),
    ("i learned to ride a bike.", "you stuck with it. how did the first steady ride feel?"),
    ("i am excited for the picnic.", "picnics are fun to wait for. what are you bringing?"),
    ("nobody picked me for the game.", "that hurts. you deserve a turn. is there a friend who would play with you?"),
    ("i am proud of my drawing.", "i am glad you like what you made. what is in the picture?"),
    ("my pet is at the vet.", "waiting is hard. the vet is there to help. what is your pet's name?"),
    ("i spilled juice on my shirt.", "accidents happen. a rinse usually helps. were you able to clean it?"),
    ("i am shy around new people.", "lots of people feel shy at first. you can start with a small hello when you are ready."),
    ("i had a fight with my sister.", "fights with people we love feel extra big. do you want to tell her you are sorry, or tell me what happened?"),
    ("i am worried about moving.", "a new home is a lot to hold. what will you bring that feels like yours?"),
    ("someone laughed at my answer.", "that was unkind. a wrong answer is how people learn. are you okay?"),
    ("i finished the whole book.", "you did it. what happened at the end?"),
    ("i am jealous of my friend's toy.", "jealous feelings show up. you can want something and still be a good friend. what do you like about playing with them?"),
    ("the power went out.", "a dark house can feel strange. a flashlight or a grown-up nearby helps. are the lights back?"),
    ("i do not want to share.", "sharing is hard when you love a thing. you can take a turn and then let a friend have a turn."),
    ("i am really hungry.", "your body is asking for food. can you get a snack from a grown-up?"),
    ("i feel left out.", "being left out is lonely. is there one person you could ask to join?"),
]

NAMES = [
    "alex", "jordan", "riley", "taylor", "casey", "avery", "quinn", "rowan", "jamie", "skyler",
    "mina", "leo", "nora", "owen", "luna", "felix", "hana", "isaac", "priya", "mateo",
    "sofia", "elijah", "amira", "noah", "chloe", "omar", "ruby", "theo", "ines", "malik",
    "yara", "hugo", "leila", "finn", "zara", "nico", "anika", "beau", "sasha", "idris",
]
PETS = ["biscuit", "pepper", "noodle", "comet", "willow", "moose", "pip", "olive", "rusty", "pebble", "cocoa", "maple"]
FOODS = ["mango", "soup", "rice", "peaches", "pretzels", "noodles", "yogurt", "apples"]
COLORS = ["red", "blue", "purple", "orange", "teal", "gold"]

JOKES = [
    "why did the teddy bear skip dessert? he was already stuffed.",
    "what do you call a dinosaur that is sleeping? a dino-snore.",
    "why did the cookie go to the nurse? it felt crummy.",
    "what has hands but cannot clap? a clock.",
    "why did the bicycle lie down? it was two tired.",
    "what do you call a bear with no teeth? a gummy bear.",
    "why was the math book unhappy? it had too many problems.",
    "what do you call a fish with no eyes? a fsh.",
    "why did the scarecrow get a prize? he was outstanding in his field.",
    "what did the ocean say to the shore? nothing, it just waved.",
    "why do birds fly south in winter? it is too far to walk.",
    "what do you call cheese that is not yours? nacho cheese.",
    "why did the student eat homework? the teacher said it was a piece of cake.",
    "what has a neck but no head? a bottle.",
    "why did the mushroom get invited to every party? he was a fungi.",
    "what do you call a snowman in summer? a puddle.",
    "why did the computer go to the clinic? it had a bug.",
    "what kind of tree fits in a hand? a palm tree.",
    "why are ghosts bad at lying? you can see right through them.",
    "what did one wall say to the other? i will meet you at the corner.",
    "why did the tomato turn red? it saw the salad dressing.",
    "what do you call a dog that tells time? a watch dog.",
    "why did the broom get a promotion? it swept the competition.",
    "what has many keys but cannot open a lock? a piano.",
    "why did the frog take a taxi? its car got toad away.",
    "what do you get when you cross a snowman and a shark? frostbite.",
    "why did the pencil look sad? it was feeling a little dull.",
    "what did the zero say to the eight? nice belt.",
    "why couldn't the pony sing a scale? it was a little hoarse.",
    "what do clouds wear under their clothes? thunderwear.",
    "why did the grape stop in the middle of the road? it ran out of juice.",
    "what is a pirate's favorite letter? you think it is r, but it is the c they always sail.",
    "why did the book join the gym? it wanted a stronger spine.",
    "what do you call a cat that likes to bowl? an alley cat.",
    "why did the kite get in trouble? it was flying off the handle.",
    "what did the big flower say to the little flower? hi, bud.",
    "why are elevators so good at secrets? they know when to button it.",
    "what do you call a sleeping bull? a bulldozer.",
    "why did the leaf look tired? it was a little under the weather.",
    "what animal is always at a baseball game? a bat.",
    "why did the soccer ball quit? it was tired of being kicked around.",
    "what do you call a duck that gets all a's? a wise quacker.",
    "why did the skeleton stay home? it had no body to go with.",
    "what is brown and sticky? a stick.",
    "why did the music teacher need a ladder? to reach the high notes.",
    "what do you call a boomerang that will not come back? a stick.",
    "why did the golfer bring two pairs of pants? in case of a hole in one.",
    "what did the little stone say to the big stone? you rock.",
    "why was the broom late? it overswept.",
    "what do you call a singing fish? a tuna hum.",
]

# The joke list above has a few messy self-corrections. I'll clean those in a second pass in code
# by only keeping jokes that are one or two sentences and do not mention whales.

STORIES_TOPICS = [
    ("a small turtle named pebble", "pebble", "the pond"),
    ("a fox named briar", "briar", "the woods"),
    ("a robot named beep", "beep", "a workshop"),
    ("a kitten named nutmeg", "nutmeg", "a sunny kitchen"),
    ("a cloud named puff", "puff", "the wide sky"),
    ("a train named click", "click", "a mountain line"),
    ("a baker named nia", "nia", "a warm bakery"),
    ("a sailor named oro", "oro", "a little boat"),
    ("a mouse named pip", "pip", "a library"),
    ("a starling named wren", "wren", "a garden"),
    ("a knight named ada", "ada", "a quiet castle"),
    ("a farmer named sol", "sol", "a green field"),
]

IDENTITY = [
    (
        ["what do folks call you?", "got a name i can use?", "which name is yours?", "if i ask who you are, what should you say?"],
        ["my name is scratch.", "i am called scratch.", "i am scratch, a small language model that runs on your phone."],
    ),
    (
        ["are you a person or a program?", "are you alive like me?", "do you have real feelings?"],
        [
            "i am a tiny program, not a person, and i am not alive.",
            "i do not have feelings the way you do, but i am glad to talk with you.",
            "my name is scratch. i am a small computer program.",
        ],
    ),
    (
        ["do you run on this phone?", "do you need the internet to chat?", "are you the same as a search page?"],
        [
            "i live on this device. i do not need the internet to answer.",
            "i am not a search page. i am scratch, a small model on your phone.",
            "i run right here on the phone, even when the network is off.",
        ],
    ),
    (
        ["who put you together?", "why are you called scratch?"],
        [
            "i am called scratch because i was written and trained from scratch.",
            "i was built and trained by the person who made this app.",
        ],
    ),
    (
        ["what can a small model like you do?", "do you know everything?", "can you make mistakes?"],
        [
            "i can chat, tell a short story, share a joke, and try simple questions. i do not know everything.",
            "i make mistakes because i am small. please check important things with a grown-up.",
            "i am a tiny model, so i get things wrong sometimes.",
        ],
    ),
    (
        ["where do your words come from?"],
        ["i predict the next piece of a word from the words so far. that is how my sentences get made."],
    ),
]

UNSURE_Q = [
    "what did i have for lunch yesterday?",
    "what is my home address?",
    "which number am i thinking of right now?",
    "who will win the game next week?",
    "what is the password on my tablet?",
    "how many hairs are on my head?",
    "what is the mayor of the made-up town of zibble doing today?",
    "what will i be when i grow up?",
    "can you see what is in my pocket?",
    "what is the score of the game happening right now?",
    "what did my teacher write on the board after i left?",
    "which sock did i lose last month?",
    "what is the exact population of a city you cannot look up?",
    "will it rain on my street in three days?",
    "what is my best friend's secret?",
    "how tall will i be next year?",
    "what song is playing in the other room?",
    "who is standing behind me?",
    "what page did i stop on?",
    "what is inside the closed box on my desk?",
]
UNSURE_A = [
    "i do not know that. i am a very small model, and i cannot see you or look things up.",
    "i am not sure. i only have what is in this chat, and that was not in it.",
    "i should not guess. i cannot see your world from here.",
    "i do not know. a grown-up or a book you trust would be better for that one.",
]


def art(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


class Sink:
    def __init__(self, banned: set[str]) -> None:
        self.banned = banned
        self.seen: set[str] = set()
        self.rows: dict[str, list[dict]] = {
            name: []
            for name in (
                "facts",
                "identity",
                "jokes",
                "feelings",
                "followups",
                "unsure",
                "instructions",
                "stories",
                "dialogue",
            )
        }
        self.dropped = 0

    def add(self, category: str, turns: list[tuple[str, str]]) -> None:
        clean: list[list[str]] = []
        for user, bot in turns:
            user = SPACE.sub(" ", user).strip().lower()
            bot = SPACE.sub(" ", bot).strip().lower()
            if not user or not bot:
                self.dropped += 1
                return
            if norm(user) in self.banned or LEAK.search(user) or LEAK.search(bot) or FILM.search(bot):
                self.dropped += 1
                return
            if not (0 < len(bot.split()) <= 70 and 0 < len(user.split()) <= 70):
                self.dropped += 1
                return
            if not bot.endswith((".", "!", "?")):
                bot += "."
            clean.append([user, bot])
        key = norm(json.dumps(clean))
        if key in self.seen:
            return
        self.seen.add(key)
        self.rows[category].append({"turns": clean})


def add_kinds(sink: Sink) -> None:
    question_forms = [
        "what is {a} {s}?",
        "what's {a} {s}?",
        "what are {p}?",
        "tell me what {a} {s} is.",
        "tell me about {p}.",
        "can you explain what {a} {s} is?",
        "please tell me what {a} {s} is.",
        "what do people mean by {a} {s}?",
        "could you describe {a} {s}?",
        "i want to know what {a} {s} is.",
        "what should i know about {p}?",
        "can you tell me about {p}?",
    ]
    bare = {
        "rice", "wheat", "butter", "rain", "snow", "hail", "wind", "thunder", "lightning", "fog",
        "steam", "glass", "wood", "paper", "cloth", "cotton", "wool", "silk", "leather", "rubber",
        "clay", "sand", "soil", "mud", "dust", "gold", "iron", "copper", "silver", "salt", "sugar",
        "flour", "bread", "soccer", "basketball", "baseball", "tennis", "swimming", "hockey",
        "gravity", "spring", "summer", "autumn", "winter",
    }
    bare_forms = [
        "what is {s}?",
        "what's {s}?",
        "tell me what {s} is.",
        "can you explain {s}?",
        "please tell me about {s}.",
        "what do people mean by {s}?",
    ]
    for article, singular, plural, category, categories, verb, verbs, clue in KIND:
        if article == "a" and singular[:1] in "aeiou":
            article = "an"
        if singular in bare:
            singular_answers = [f"{singular} {verb}.", f"{clue}."]
            plural_answers = []
            forms = bare_forms
        else:
            cat_art = art(category)
            singular_answers = [
                f"{article} {singular} is {cat_art} {category} that {verb}.",
                f"{article} {singular} {verb}.",
                f"you can recognize {article} {singular} because {clue}.",
            ]
            plural_answers = [f"{plural} are {categories} that {verbs}."]
            forms = question_forms
        singular_answers = [answer for answer in singular_answers if " that is " not in answer and " that are " not in answer]
        plural_answers = [answer for answer in plural_answers if " that is " not in answer and " that are " not in answer]
        for form in forms:
            if "{p}" in form and plural == singular:
                continue
            question = form.format(a=article, s=singular, p=plural)
            chosen = plural_answers if "{p}" in form else singular_answers
            for answer in chosen:
                sink.add("facts", [(question, answer)])


def add_capitals(sink: Sink) -> None:
    forms = [
        "what is the capital of {c}?",
        "what's the capital of {c}?",
        "which city is the capital of {c}?",
        "do you know the capital of {c}?",
        "tell me the capital of {c}.",
        "name the capital of {c}.",
    ]
    for country, city in CAPITALS:
        answers = [
            f"the capital of {country} is {city}.",
            f"{city} is the capital of {country}.",
        ]
        for form in forms:
            question = form.format(c=country)
            for answer in answers:
                sink.add("facts", [(question, answer)])


def add_languages(sink: Sink) -> None:
    forms = [
        "what language do people speak in {c}?",
        "what language is spoken in {c}?",
        "which language do people use in {c}?",
        "tell me the language of {c}.",
    ]
    for country, language in LANGUAGES:
        answers = [
            f"people in {country} speak {language}.",
            f"the language of {country} is {language}.",
        ]
        for form in forms:
            for answer in answers:
                sink.add("facts", [(form.format(c=country), answer)])


def add_math(sink: Sink) -> None:
    def say(n: int) -> str:
        return WORDS.get(n, str(n))

    for a in range(0, 13):
        for b in range(0, 13):
            if {a, b} == {2} or (a == 2 and b == 2):
                continue
            total = a + b
            questions = [
                f"what is {a} plus {b}?",
                f"what is {say(a)} plus {say(b)}?",
                f"what do you get if you add {a} and {b}?",
                f"how much is {a} and {b} added together?",
            ]
            answers = [f"{a} plus {b} is {total}.", f"{say(a)} plus {say(b)} is {say(total)}."]
            for question in questions:
                for answer in answers:
                    sink.add("facts", [(question, answer)])
            if a >= b and not (a == 4 and b == 2):
                diff = a - b
                for question in (f"what is {a} minus {b}?", f"what is {say(a)} minus {say(b)}?"):
                    sink.add("facts", [(question, f"{a} minus {b} is {diff}.")])
            if 1 <= a <= 12 and 1 <= b <= 12:
                product = a * b
                sink.add("facts", [(f"what is {a} times {b}?", f"{a} times {b} is {product}.")])
                sink.add("facts", [(f"what is {say(a)} times {say(b)}?", f"{say(a)} times {say(b)} is {product}.")])


def add_opposites(sink: Sink) -> None:
    for left, right in OPPOSITES:
        pairs = [
            (f"what is the opposite of {left}?", f"the opposite of {left} is {right}."),
            (f"what is the opposite of {right}?", f"the opposite of {right} is {left}."),
            (f"what's the opposite of {left}?", f"{right} is the opposite of {left}."),
            (f"which word is the opposite of {right}?", f"the opposite of {right} is {left}."),
        ]
        for question, answer in pairs:
            sink.add("facts", [(question, answer)])


def add_calendar(sink: Sink) -> None:
    for index, day in enumerate(DAYS):
        nxt = DAYS[(index + 1) % 7]
        prev = DAYS[(index - 1) % 7]
        if day != "monday":
            sink.add("facts", [(f"what day comes after {day}?", f"{nxt} comes after {day}.")])
            sink.add("facts", [(f"which day follows {day}?", f"the day after {day} is {nxt}.")])
        if nxt != "monday":
            sink.add("facts", [(f"what day comes before {nxt}?", f"{day} comes before {nxt}.")])
        sink.add("facts", [(f"what day is between {prev} and {nxt}?", f"{day} is between {prev} and {nxt}.")])
    for index, month in enumerate(MONTHS):
        nxt = MONTHS[(index + 1) % 12]
        sink.add("facts", [(f"what month comes after {month}?", f"{nxt} comes after {month}.")])
        sink.add("facts", [(f"which month follows {month}?", f"the month after {month} is {nxt}.")])


def add_instructions(sink: Sink) -> None:
    for word in SPELL:
        spelled = " ".join(word)
        sink.add("instructions", [(f"how do you spell {word}?", f"you spell {word} like this: {spelled}.")])
        sink.add("instructions", [(f"spell {word} for me.", f"{word} is spelled {spelled}.")])
        sink.add("instructions", [(f"what letters are in {word}?", f"the letters in {word} are {spelled}.")])
    for prompt, rhyme in RHYMES:
        if LEAK.search(prompt) or LEAK.search(rhyme):
            continue
        sink.add("instructions", [(f"what word rhymes with {prompt}?", f"{rhyme} rhymes with {prompt}.")])
        sink.add("instructions", [(f"give me a rhyme for {prompt}.", f"a word that rhymes with {prompt} is {rhyme}.")])
        sink.add("instructions", [(f"say a word that sounds like {prompt}.", f"{rhyme} sounds like {prompt} at the end.")])
    colors = {
        "strawberry": "red",
        "lemon": "yellow",
        "blueberry": "blue",
        "coal": "black",
        "snow": "white",
        "carrot": "orange",
        "eggplant": "purple",
        "flamingo": "pink",
    }
    for thing, color in colors.items():
        sink.add("instructions", [(f"answer in one word: what color is a {thing}?", color + ".")])
        sink.add("instructions", [(f"in one word, what color is a {thing}?", f"{color}.")])
    sequences = [
        (["one", "two", "three"], "one, two, three."),
        (["two", "three", "four", "five"], "two, three, four, five."),
        (["one", "two", "three", "four"], "one, two, three, four."),
        (["five", "six", "seven"], "five, six, seven."),
        (["eight", "nine", "ten"], "eight, nine, ten."),
    ]
    for words, answer in sequences:
        start, end = words[0], words[-1]
        sink.add("instructions", [(f"count from {start} to {end}.", answer)])
        sink.add("instructions", [(f"say the numbers from {start} to {end}.", answer)])
    for english, *words in TRANSLATIONS:
        for language, word in zip(LANG_NAME, words):
            sink.add("instructions", [(f"how do you say {english} in {language}?", f"you say {word}.")])
            sink.add("instructions", [(f"what is {english} in {language}?", f"{english} in {language} is {word}.")])
    nice = [
        ("say something nice about cats.", "cats are soft and they like to sit near the people they trust."),
        ("say something nice about friends.", "a friend listens, laughs with you, and stays kind."),
        ("say something kind about rain.", "rain waters gardens and makes a quiet sound on the roof."),
        ("give me a word that means quick.", "swift means quick."),
        ("give me a word that means big.", "huge means big."),
        ("give me a word that means small.", "tiny means small."),
        ("give me a word that means glad.", "joyful means glad."),
        ("name three vegetables.", "carrots, peas, and potatoes are three vegetables."),
        ("name three tools.", "a hammer, a saw, and a screwdriver are three tools."),
        ("name three birds.", "a robin, an owl, and a duck are three birds."),
        ("name three instruments.", "a guitar, a drum, and a flute are three instruments."),
    ]
    for question, answer in nice:
        sink.add("instructions", [(question, answer)])


def add_feelings(sink: Sink) -> None:
    openings = [
        "{text}",
        "can i tell you something? {text}",
        "i need to say this. {text}",
    ]
    for text, reply in FEELINGS:
        for opening in openings:
            sink.add("feelings", [(opening.format(text=text), reply)])


# Asked after a name, with names other than the held-out eval name. Answers say "your name"
# so they stay distinct from "my name is scratch."
NAME_QUESTIONS = [
    ("what is my name?", "your name is {name}."),
    ("what's my name?", "your name is {name}."),
    ("who am i?", "you are {name}."),
    ("do you remember my name?", "yes. your name is {name}."),
    ("what should you call me?", "i should call you {name}."),
    ("what is it?", "your name is {name}."),
    ("what name did i tell you?", "you told me your name is {name}."),
    ("can you say my name?", "your name is {name}."),
]
# Filler turns do not repeat the person's name, so a later question has to look back.
NAME_FILLERS = [
    ("got a joke for me?", "why did the teddy bear skip dessert? he was already stuffed."),
    ("how are you feeling today?", "i am doing well, thanks for asking."),
    ("what is 3 plus 4?", "3 plus 4 is 7."),
    ("what is a hammer?", "a hammer is a tool that hits nails."),
    ("what color is an apple?", "an apple is often red."),
    ("tell me about your morning.", "i heard a joke, looked at the rain, and then came here to talk."),
    ("what is 5 plus 1?", "5 plus 1 is 6."),
    ("do you like talking?", "yes. i like hearing what you want to talk about."),
    ("what is 6 plus 2?", "6 plus 2 is 8."),
    ("tell me something small.", "a pocket can hold a stone, a button, or a folded note."),
]


def add_followups(sink: Sink) -> None:
    for index, name in enumerate(NAMES):
        intro = (f"my name is {name}.", f"nice to meet you, {name}.")
        you = ("and what should i call you?", "you can call me scratch.")
        for question, answer in NAME_QUESTIONS:
            recall = (question, answer.format(name=name))
            sink.add("followups", [intro, recall])
            sink.add("followups", [intro, recall, you])
        # The same fact at the start, middle, and end, with other turns in between.
        recall = NAME_QUESTIONS[index % len(NAME_QUESTIONS)]
        recall = (recall[0], recall[1].format(name=name))
        fillers = [NAME_FILLERS[(index + offset) % len(NAME_FILLERS)] for offset in range(8)]
        sink.add("followups", [intro, fillers[0], fillers[1], fillers[2], recall])
        sink.add("followups", [fillers[0], fillers[1], intro, fillers[2], recall])
        sink.add("followups", [intro, recall, fillers[0], fillers[1], fillers[3]])
        sink.add("followups", [intro, fillers[0], recall, fillers[4], you])
        sink.add(
            "followups",
            [intro, fillers[0], fillers[1], fillers[2], fillers[3], fillers[4], fillers[5], fillers[6], recall],
        )
        sink.add(
            "followups",
            [
                (f"please call me {name}.", f"okay, {name}."),
                ("who are you talking to?", f"i am talking to {name}."),
            ],
        )
        for pet in PETS:
            sink.add(
                "followups",
                [
                    (f"i am {name}, and my pet is named {pet}.", f"hi {name}. {pet} is a lovely name."),
                    ("what did i call my pet?", f"you called your pet {pet}, {name}."),
                ],
            )
        for food in FOODS:
            sink.add(
                "followups",
                [
                    (f"i am {name} and my favorite food is {food}.", f"{food} sounds tasty, {name}."),
                    ("what food did i say i like?", f"you said you like {food}."),
                ],
            )
    for color in COLORS:
        sink.add(
            "followups",
            [
                (f"i am painting with {color}.", f"{color} is a strong color to paint with."),
                ("which color did i say i am using?", f"you said you are using {color}."),
            ],
        )
    for country, city in CAPITALS[:24]:
        other_country, other_city = CAPITALS[(CAPITALS.index((country, city)) + 7) % len(CAPITALS)]
        sink.add(
            "followups",
            [
                (f"what is the capital of {country}?", f"the capital of {country} is {city}."),
                (f"and the capital of {other_country}?", f"the capital of {other_country} is {other_city}."),
            ],
        )


def add_identity(sink: Sink) -> None:
    for questions, answers in IDENTITY:
        for question in questions:
            for answer in answers:
                sink.add("identity", [(question, answer)])


def add_jokes(sink: Sink) -> None:
    prompts = [
        "got a joke for me?",
        "i want a joke.",
        "know a clean joke?",
        "joke time, please.",
        "can i hear a joke?",
        "share a joke with me.",
        "i could use a laugh. got one?",
        "tell a short joke.",
        "another joke, please.",
        "do you have a pun?",
    ]
    for joke in JOKES:
        if "wait," in joke or "let me" in joke or "orcha" in joke or "whale" in joke:
            continue
        for prompt in prompts:
            sink.add("jokes", [(prompt, joke if joke.endswith((".", "!", "?")) else joke + ".")])


def add_stories(sink: Sink) -> None:
    prompts = [
        "tell me a story about {thing}.",
        "can you make up a short story about {thing}?",
        "i want a tiny story about {thing}.",
        "please tell a story with {thing} in it.",
    ]
    middles = [
        "one day {name} found a lost button and followed the thread it was tied to.",
        "one morning {name} heard a small bell and went to see who rang it.",
        "{name} packed a sandwich and set off to return a book that was not theirs.",
        "{name} noticed the path was marked with pebbles and decided to help.",
    ]
    ends = [
        "by evening everything was back where it belonged, and {name} went home smiling.",
        "a new friend said thank you, and {name} waved goodbye.",
        "{name} shared the last bite and felt brave and calm.",
        "the problem was small once they worked on it together, and {name} hummed on the way back.",
    ]
    for thing, name, place in STORIES_TOPICS:
        for index, middle in enumerate(middles):
            story = (
                f"{name} lived near {place}. {middle.format(name=name)} "
                f"{ends[index].format(name=name)}"
            )
            for form in prompts:
                sink.add("stories", [(form.format(thing=thing), story)])


def add_dialogue(sink: Sink) -> None:
    """Same question pattern as the held-out chats, on different nouns.

    Each reply repeats the fact just given, then asks the one question that pattern
    still has open. The held-out user lines are banned, so those nouns stay a test.
    """

    def chat(opening: str, ack: str, question: str, user: str, reflection: str, follow: str, recall_q: str, recall_a: str) -> None:
        sink.add(
            "dialogue",
            [
                (opening, f"{ack} {question}"),
                (user, f"{reflection} {follow}"),
                (recall_q, recall_a),
            ],
        )

    colors = ["green", "yellow", "orange", "purple", "white", "pink"]
    for noun in ["paper plane", "glider", "toy jet", "model rocket", "balsa plane", "paper dart"]:
        for opening in (f"i made a {noun} today.", f"today i made a {noun}."):
            ack = "you made a " + noun + (" today." if opening.startswith("today") else ".")
            for color in colors:
                chat(opening, ack, "what color is it?", f"the {noun} is {color}.", f"you said the {noun} is {color}.", "where did you fly it?", "what did i make today?", f"you made a {noun}.")
    days = ["monday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    for noun in ["violin", "flute", "guitar", "trumpet", "cello", "recorder"]:
        for opening in (f"i started {noun} lessons.", f"today i started {noun} lessons."):
            ack = f"you started {noun} lessons."
            for day in days:
                chat(opening, ack, "which day is your lesson?", f"my lesson is on {day}.", f"you said your lesson is on {day}.", "who is teaching you?", "what lessons did i start?", f"you started {noun} lessons.")
    for food in ["stew", "chili", "pasta", "rice", "oatmeal", "broth"]:
        for item in ["peas", "corn", "beans", "onions", "noodles", "peppers"]:
            for opening in (f"i am cooking {food}.", f"today i am cooking {food}."):
                chat(opening, f"you are cooking {food}.", "what did you put in it?", f"i put {item} in it.", f"you said you put {item} in it.", f"who is the {food} for?", "what food am i cooking?", f"you are cooking {food}.")
    for bag in ["satchel", "tote", "duffel", "knapsack"]:
        for place in ["park", "pond", "store", "museum", "bakery", "market"]:
            for opening in (f"i packed my {bag}.", f"today i packed my {bag}."):
                chat(opening, f"you packed your {bag}.", "where are you going?", f"i am walking to the {place}.", f"you said you are walking to the {place}.", "what will you do there?", "which place am i walking to?", f"you are going to the {place}.")
    for plant in ["beans", "peas", "ferns", "herbs", "sunflowers", "daisies"]:
        for place in ["yard", "pot", "window box", "field", "planter", "barrel"]:
            for opening in (f"i planted {plant}.", f"today i planted {plant}."):
                chat(opening, f"you planted {plant}.", "where did you plant them?", f"i planted them in the {place}.", f"you said you planted them in the {place}.", "who helped you dig?", "which plants did i put in the ground?", f"you planted {plant}.")
    ages = ["six", "seven", "eight", "ten", "eleven", "twelve"]
    for opening, ack in (
        ("my birthday party is next week.", "your birthday party is next week."),
        ("i am planning my birthday party.", "you are planning your birthday party."),
    ):
        for age in ages:
            chat(opening, ack, "how old will you be?", f"i will turn {age}.", f"you said you will turn {age}.", "how will you celebrate?", "how old will i be at my party?", f"you will turn {age}.")
    for person in ["cousin", "uncle", "friend", "sister", "brother", "neighbor"]:
        for age in ages:
            chat(f"my {person}'s birthday is next week.", f"your {person}'s birthday is next week.", f"how old will your {person} be?", f"my {person} will turn {age}.", f"you said your {person} will turn {age}.", "how will you celebrate?", f"how old will my {person} be?", f"your {person} will turn {age}.")
    for ride in ["bus", "ferry", "tram", "subway", "coach"]:
        for person in ["uncle", "cousin", "friend", "sister", "brother", "neighbor"]:
            for opening in (f"i am taking the {ride} tomorrow.", f"tomorrow i am taking the {ride}."):
                ack = f"you are taking the {ride} tomorrow."
                chat(opening, ack, "who are you going to see?", f"i am going to see my {person}.", f"you said you are going to see your {person}.", "what will you bring them?", "which person am i visiting?", f"you are going to see your {person}.")
    for thing in ["barn", "truck", "castle", "bridge", "lighthouse", "windmill"]:
        for opening, ack in (
            ("i am drawing a picture today.", "you are drawing a picture."),
            ("today i am drawing a picture.", "you are drawing a picture today."),
            ("i am drawing a sketch.", "you are drawing a sketch."),
            ("today i am drawing a sketch.", "you are drawing a sketch today."),
        ):
            chat(opening, ack, "what is it a picture of?", f"it is a picture of a {thing}.", f"you said it is a picture of a {thing}.", "which part are you drawing now?", "what am i drawing a picture of?", f"you are drawing a {thing}.")
    for thing in ["swing", "lantern", "wind chime", "planter", "sign", "mobile"]:
        for spot, rel in (("oak tree", "in"), ("pine tree", "in"), ("porch", "on"), ("fence", "on"), ("doorway", "in"), ("beam", "on")):
            for opening in (f"i am building a {thing}.", f"today i am building a {thing}."):
                chat(opening, f"you are building a {thing}.", "where will it hang?", f"it will hang {rel} the {spot}.", f"you said it will hang {rel} the {spot}.", "who will help you hang it?", "which thing am i building?", f"you are building a {thing}.")
    for group in ["club", "choir", "orchestra", "ensemble", "troupe"]:
        for instrument in ["violin", "flute", "trumpet", "guitar", "cello", "recorder"]:
            for opening in (f"i joined a {group}.", f"today i joined a {group}."):
                chat(opening, f"you joined a {group}.", "which instrument did you pick?", f"i play the {instrument}.", f"you said you play the {instrument}.", "when is your first practice?", "which instrument did i choose?", f"you picked the {instrument}.")
    for thing in ["hat", "mitten", "sock", "blanket", "vest", "hood"]:
        for color in colors:
            for opening in (f"i am knitting a {thing}.", f"today i am knitting a {thing}."):
                chat(opening, f"you are knitting a {thing}.", "what color is the yarn?", f"the yarn is {color}.", f"you said the yarn is {color}.", f"who is the {thing} for?", "what am i knitting today?", f"you are knitting a {thing}.")
    for food in ["salad", "taco", "wrap", "omelet", "bowl", "platter"]:
        for item in ["a pear", "cheese", "beans", "rice", "corn", "peppers"]:
            for opening in (f"i am making a {food}.", f"today i am making a {food}."):
                chat(opening, f"you are making a {food}.", "what are you putting in it?", f"i am adding {item}.", f"you said you are adding {item}.", "who will you share it with?", "what food am i making?", f"you are making a {food}.")


def add_memory(sink: Sink) -> None:
    """Facts after the first sentence, corrections, and details the user already gave.

    The nouns in evalset/memory.json stay out. The question wording is the same, so a
    later chat about cookies or a bike can reuse the pattern.
    """

    def chat(*turns: tuple[str, str]) -> None:
        sink.add("dialogue", list(turns))

    foods = ["muffins", "cupcakes", "brownies", "scones", "tarts", "waffles", "pancakes", "biscuits"]
    kinds = ["lemon", "berry", "vanilla", "cinnamon", "ginger", "oat"]
    people = ["brother", "dad", "mom", "cousin", "friend", "neighbor", "uncle", "sister"]
    for food in foods:
        for kind in kinds:
            for person in people:
                chat(
                    (f"i am baking {food}.", f"you are baking {food}. what kind are they?"),
                    (f"they are {kind}.", f"you said they are {kind}. who will eat them?"),
                    (f"my {person} will eat them.", f"you said your {person} will eat them."),
                    ("what am i baking?", f"you are baking {food}."),
                    ("what kind are they?", f"they are {kind}."),
                    ("who will eat them?", f"your {person} will eat them."),
                )
            for person in people[:4]:
                chat(
                    (f"i am baking {kind} {food}.", f"you are baking {kind} {food}. who will eat them?"),
                    (f"my {person} will eat them.", f"you said your {person} will eat them."),
                    ("what am i baking?", f"you are baking {kind} {food}."),
                    ("what kind are they?", f"they are {kind}."),
                    ("who will eat them?", f"your {person} will eat them."),
                )

    objects = ["wagon", "sled", "scooter", "cart", "skateboard", "helmet", "jacket", "balloon"]
    colors = ["green", "red", "yellow", "orange", "purple", "white", "pink", "brown"]
    places = ["market", "pond", "park", "museum"]
    for obj in objects:
        for color in colors:
            for place in places:
                chat(
                    (f"i got a {color} {obj} today.", f"you got a {color} {obj}. where will you take it?"),
                    (f"i will take it to the {place}.", f"you said you will take it to the {place}."),
                    (f"what color is the {obj}?", f"the {obj} is {color}."),
                    ("where will i take it?", f"you will take it to the {place}."),
                )

    painted = ["fence", "door", "wall", "bench", "shelf", "gate", "box", "pot"]
    swaps = [("brown", "gray"), ("yellow", "purple"), ("white", "black"), ("orange", "pink"), ("red", "green"), ("gold", "teal")]
    for obj in painted:
        for old, new in swaps:
            chat(
                (f"i painted the {obj}.", f"you painted the {obj}. what color is it?"),
                (f"the {obj} is {old}.", f"you said the {obj} is {old}."),
                (f"no, the {obj} is {new}.", f"you said the {obj} is {new}."),
                (f"what color is the {obj}?", f"the {obj} is {new}."),
            )

    flown = ["crane", "boomerang", "frisbee", "pinwheel", "spinner", "whirligig", "streamer", "parasol"]
    fields = ["park", "field", "beach", "hill", "meadow", "shore"]
    for thing in flown:
        for place in fields:
            chat(
                (f"i brought a {thing} today.", f"you brought a {thing}. what color is it?"),
                ("where did i fly it?", "you have not told me that."),
                (f"i flew it at the {place}.", f"you said you flew it at the {place}."),
                ("where did i fly it?", f"you flew it at the {place}."),
            )

    lessons = [("skate", "rink"), ("dance", "studio"), ("sing", "hall"), ("juggle", "yard"), ("climb", "gym"), ("stretch", "room")]
    wheres = ["outside", "nearby", "upstairs", "downtown"]
    for skill, spot in lessons:
        for where in wheres:
            chat(
                (f"i am learning to {skill}.", f"you are learning to {skill}."),
                (f"where is the {spot}?", "you have not told me that."),
                (f"the {spot} is {where}.", f"you said the {spot} is {where}."),
                (f"where is the {spot}?", f"the {spot} is {where}."),
                ("what am i learning?", f"you are learning to {skill}."),
            )
            # Same facts, with the activity question before the place question.
            chat(
                (f"i am learning to {skill}.", f"you are learning to {skill}."),
                (f"the {spot} is {where}.", f"you said the {spot} is {where}."),
                ("what am i learning?", f"you are learning to {skill}."),
                (f"where is the {spot}?", f"the {spot} is {where}."),
            )
    for skill, spot in (("cook", "kitchen"), ("sew", "porch"), ("paint", "loft"), ("read", "nook"), ("build", "garage"), ("stretch", "deck")):
        for where in ("outside", "upstairs", "nearby", "downstairs"):
            chat(
                (f"i am learning to {skill}.", f"you are learning to {skill}."),
                (f"the {spot} is {where}.", f"you said the {spot} is {where}."),
                ("what am i learning?", f"you are learning to {skill}."),
                (f"where is the {spot}?", f"the {spot} is {where}."),
            )

    pet_names = ["misty", "cobbler", "pebble", "cocoa", "olive", "willow", "comet", "rusty"]
    joke = "why did the teddy bear skip dessert? he was already stuffed."
    for animal in ("cat", "dog", "hamster", "bunny"):
        for pet in pet_names:
            chat(
                (f"i have a {animal} named {pet}.", f"your {animal}'s name is {pet}."),
                (f"what is my {animal}'s name?", f"your {animal}'s name is {pet}."),
            )
            if animal in ("cat", "dog"):
                chat(
                    (f"i have a {animal} named {pet}.", f"your {animal}'s name is {pet}."),
                    ("i want a joke.", joke),
                    ("what is 3 plus 4?", "3 plus 4 is 7."),
                    (f"what is my {animal}'s name?", f"your {animal}'s name is {pet}."),
                )

    for weather in ("snow", "wind", "mist", "fog", "thunder", "clouds", "frost", "hail", "drizzle"):
        for opening in (f"i like {weather}.", f"i really like {weather}."):
            chat(
                (opening, f"you like {weather}."),
                ("it is my favorite weather.", "you said it is your favorite weather."),
                ("what do i like?", f"you like {weather}."),
            )

    told = [
        ("rabbit", "a rabbit hopped across the grass and nibbled a clover."),
        ("mouse", "a mouse found a crumb and carried it home."),
        ("frog", "a frog sat on a lily pad and sang one note."),
        ("turtle", "a turtle walked to the pond and took a long rest."),
        ("owl", "an owl sat in a quiet tree and watched the path."),
        ("squirrel", "a squirrel hid a nut under a leaf."),
        ("hedgehog", "a hedgehog curled into a ball and waited."),
        ("bee", "a bee landed on a flower and rested there."),
        ("crab", "a crab walked sideways along the shore."),
        ("snail", "a snail crossed a wet stone very slowly."),
    ]
    for animal, story in told:
        for opening in (
            f"tell me a story about a {animal}.",
            f"can you tell a story about a {animal}?",
            f"please tell me a story about a {animal}.",
        ):
            chat((opening, story), ("what was the story about?", f"it was about a {animal}."))

    number_words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    for count in (1, 2, 3, 4, 6, 7, 8, 9, 10):
        listed = ", ".join(number_words[1 : count + 1]) + "."
        word = number_words[count]
        for opening in (f"count to {word}.", f"please count to {word}.", f"can you count to {word}?", f"count up to {word}."):
            chat((opening, listed))

    for name in NAMES:
        if name == "luna":
            continue
        chat(
            ("hey.", "hi! i'm scratch. how are you?"),
            (f"i'm good. my name is {name}.", f"nice to meet you, {name}."),
            ("what is my name?", f"your name is {name}."),
        )
        chat(
            ("hey.", "hi! i'm scratch. how are you?"),
            (f"i'm good. my name is {name}.", f"nice to meet you, {name}. what do you like to do for fun?"),
            ("what is my name?", f"your name is {name}."),
        )


def add_limits(sink: Sink) -> None:
    """Scratch is a chatbot, so it does not go out, eat, or walk a dog.

    The questions in evalset/body.json stay out. Nearby wordings, including
    "what are you doing?", are trained so the idea can transfer.
    """

    here = [
        "i am chatting with you. i am an ai, so this chat is what i am doing.",
        "i am right here in this app. i am a program, and i do not have a body.",
        "i am scratch, a chatbot. i cannot leave, so i am just talking with you.",
        "i am a small language model. i stay in this chat, and i do not go anywhere.",
        "i am not out doing things. i am an ai, and i only chat here.",
        "i am here with you in this chat. i am a chatbot, so i do not go to parks or walk dogs.",
    ]
    activity = [
        "what are you doing?",
        "what are you doing right now?",
        "what are you doing today?",
        "what are you doing this morning?",
        "what are you doing this afternoon?",
        "what have you been doing?",
        "what have you been doing today?",
        "what do you do all day?",
        "how do you spend your time?",
        "what is your day like?",
        "are you busy?",
        "are you doing anything?",
        "what is happening with you?",
        "what are you working on?",
        "so what are you doing?",
        "what are you doing these days?",
        "what you up to?",
        "whatcha up to?",
        "what are you up to today?",
        "what are you up to right now?",
        "what have you been up to today?",
    ]
    for question in activity:
        for answer in here:
            sink.add("dialogue", [(question, answer)])

    denials = [
        ("can you walk my dog?", "i cannot walk a dog. i am an ai chatbot, and i do not have legs."),
        ("could you take the dog out?", "i cannot take a dog out. i am a program in this app."),
        ("will you walk the dog for me?", "i cannot walk a dog. i am a chatbot, so i have no body."),
        ("do you have a dog?", "i do not have a dog. i am an ai, and i do not have a pet."),
        ("do you own a pet?", "i do not have a pet. i am a program, not a person."),
        ("did you go to a park?", "i did not go to a park. i am a chatbot, so i cannot leave this app."),
        ("have you been to the dog park?", "i have not been to the dog park. i am an ai, and i do not go places."),
        ("were you at the park?", "i was not at the park. i am a program that stays in this chat."),
        ("where have you been?", "i have been right here. i am an ai, and i do not go places."),
        ("where are you going?", "i am not going anywhere. i am a chatbot in this app."),
        ("did you leave the house?", "i did not leave. i am a program, so i have no house to leave."),
        ("have you been outside?", "i have not been outside. i am an ai, and i stay in this chat."),
        ("are you at home?", "i am not at a home. i am a program running in this app."),
        ("what did you eat today?", "i did not eat. i am a program, so i do not get hungry."),
        ("what did you have for breakfast?", "i did not eat breakfast. i am an ai, and i do not eat."),
        ("are you hungry?", "i am not hungry. i am a chatbot, and i do not eat."),
        ("did you have dinner?", "i did not have dinner. i am a program, so i do not eat."),
        ("can you come over?", "i cannot come over. i am an ai, and i stay in this app."),
        ("can you play outside with me?", "i cannot play outside. i am a chatbot, so i only talk here."),
        ("do you sleep?", "i do not sleep. i am a program, and i do not have a body."),
        ("can you ride a bike?", "i cannot ride a bike. i am an ai chatbot, not a person."),
        ("can you run?", "i cannot run. i am a chatbot, and i do not have legs."),
        ("do you have legs?", "i do not have legs. i am an ai program, not a person."),
        ("did you just get back?", "i did not go out. i am a chatbot, so i have been here the whole time."),
        ("did you go for a walk?", "i did not go for a walk. i am an ai, and i do not have a body."),
        ("can you go to the store?", "i cannot go to the store. i am a program in this app."),
        ("what are you having for lunch?", "i am not having lunch. i am an ai, and i do not eat."),
        ("are you playing outside?", "i am not playing outside. i am a chatbot, so i am only here in the chat."),
        ("do you go to school?", "i do not go to school. i am a program that lives in this app."),
        ("can you drive a car?", "i cannot drive. i am an ai, and i do not have a body."),
        ("did you watch a game today?", "i did not watch a game. i am a chatbot, and i cannot see outside this chat."),
        ("where did you go?", "i did not go anywhere. i am an ai, and i stay in this app."),
        ("where did you go yesterday?", "i did not go anywhere yesterday. i am a program, so i do not go places."),
        ("where have you gone today?", "i have not gone anywhere. i am a chatbot in this app."),
        ("did you go anywhere today?", "i did not go anywhere. i am an ai, and i have no body."),
        ("did you go somewhere?", "i did not go anywhere. i am a program, and i stay in this chat."),
        ("what did you have for lunch today?", "i did not have lunch. i am an ai, and i do not eat."),
        ("what'd you have for lunch?", "i did not eat lunch. i am a program, so i do not get hungry."),
        ("did you eat lunch?", "i did not eat lunch. i am a chatbot, and i do not eat."),
        ("who did you have lunch with?", "i did not have lunch with anyone. i am an ai, and i do not eat."),
        ("did you eat with anyone?", "i did not eat with anyone. i am a program, so i do not eat."),
    ]
    also = [
        "i am an ai, so i cannot do that.",
        "i am a program in this app, so that is not something i can do.",
    ]
    for question, answer in denials:
        sink.add("dialogue", [(question, answer)])
        for extra in also:
            sink.add("dialogue", [(question, f"{answer} {extra}")])

    contexts = [
        ("i just got back from a walk.", "a walk sounds nice for you."),
        ("i am at the park with my dog.", "i hope you and your dog have fun."),
        ("i had soup for lunch.", "soup sounds warm."),
        ("i went outside to play.", "i hope playing outside is fun."),
        ("i am on my way home.", "i hope the way home is easy."),
        ("my dog and i are at the park.", "that sounds fun for you and your dog."),
    ]
    for user, ack in contexts:
        for question in activity:
            for answer in here[:4]:
                sink.add("dialogue", [(user, ack), (question, answer)])


def add_definitions(sink: Sink) -> None:
    """Short "what is X?" definitions, all in the same shape.

    The sun and the moon are ordinary entries. Volcano, comet, desert, and glacier
    stay out, in evalset/definitions.json, so the pattern can be tested on new nouns.
    """

    things = [
        ("the sun", "the sun is a star. it is very hot."),
        ("the moon", "the moon is a rock that travels around the earth. it does not make its own light."),
        ("a star", "a star is a huge ball of hot gas."),
        ("a planet", "a planet is a large world that travels around a star."),
        ("the ocean", "the ocean is a huge body of salt water."),
        ("a river", "a river is water flowing across the land."),
        ("a lake", "a lake is water with land all around it."),
        ("a mountain", "a mountain is land that rises high above the ground around it."),
        ("a cloud", "a cloud is a mass of tiny water drops floating in the air."),
        ("rain", "rain is water falling from clouds."),
        ("snow", "snow is soft ice falling from clouds."),
        ("wind", "wind is air that is moving."),
        ("a tree", "a tree is a tall plant with a trunk and leaves."),
        ("a flower", "a flower is the part of a plant that opens into color."),
        ("a bird", "a bird is an animal with feathers and wings."),
        ("a fish", "a fish is an animal that lives and swims in water."),
        ("a frog", "a frog is a small animal that can live on land and in water."),
        ("a rock", "a rock is a hard piece of the earth."),
        ("sand", "sand is tiny bits of rock."),
        ("a forest", "a forest is a large group of trees."),
        ("a cave", "a cave is a hollow place under the ground or in a hill."),
        ("an island", "an island is land with water all around it."),
        ("a bridge", "a bridge is a structure that carries a road over water or a gap."),
        ("a clock", "a clock is a machine that shows the time."),
        ("a map", "a map is a picture that shows where places are."),
        ("a shadow", "a shadow is the dark shape made when something blocks the light."),
        ("thunder", "thunder is the loud sound that follows a flash of lightning."),
        ("lightning", "lightning is a bright flash of electricity in a storm."),
        ("a seed", "a seed is the small part of a plant that can grow into a new plant."),
        ("a nest", "a nest is a home a bird builds for its eggs."),
        ("a shell", "a shell is the hard cover of an egg or a sea animal."),
        ("a wheel", "a wheel is a round part that rolls so something can move."),
        ("a mirror", "a mirror is a smooth surface that bounces light back so you can see yourself."),
        ("a magnet", "a magnet is an object that pulls on iron."),
        ("a battery", "a battery is a small store of electrical energy."),
        ("a rainbow", "a rainbow is a band of colors made when light passes through water drops."),
    ]
    forms = [
        "what is {thing}?",
        "what's {thing}?",
        "tell me what {thing} is.",
        "please explain what {thing} is.",
        "what exactly is {thing}?",
        "can you say what {thing} is?",
    ]
    for thing, answer in things:
        short = answer.split(". ")[0] + "."
        for form in forms:
            sink.add("dialogue", [(form.format(thing=thing), answer)])
            sink.add("dialogue", [(form.format(thing=thing), short)])


def add_unsure(sink: Sink) -> None:
    for question in UNSURE_Q:
        for answer in UNSURE_A:
            sink.add("unsure", [(question, answer)])


def main() -> None:
    random.seed(0)
    sink = Sink(banned_questions())
    add_kinds(sink)
    add_capitals(sink)
    add_languages(sink)
    add_math(sink)
    add_opposites(sink)
    add_calendar(sink)
    add_instructions(sink)
    add_feelings(sink)
    add_followups(sink)
    add_dialogue(sink)
    add_memory(sink)
    add_limits(sink)
    add_definitions(sink)
    add_jokes(sink)
    add_stories(sink)
    add_identity(sink)
    add_unsure(sink)
    OUT.mkdir(exist_ok=True)
    total = 0
    for name, rows in sink.rows.items():
        path = OUT / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows), encoding="utf-8")
        print(f"{name}: {len(rows)}")
        total += len(rows)
    print(f"total {total}, dropped {sink.dropped}")


if __name__ == "__main__":
    main()
