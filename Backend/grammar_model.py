"""Local grammar, syntax and semantic correction.

Two layers, both fully local/offline:

1. Deterministic syntax rules (`correct_grammar_rules`) — fast, explainable
   checks for subject-verb agreement, do-support, verb forms after modals /
   "have", a/an, confusable words (their/there/they're, your/you're, its/it's,
   to/too, then/than, ...), number/plural agreement, double comparatives,
   capitalization and punctuation spacing.

2. Neural grammar model (`gec_model.py`, T5-efficient-mini grammar correction)
   used as a *proposer*: its output is accepted only through a conservative
   word-level diff filter (`_accept_model_edits`) and a semantic similarity
   guard (`semantic_model.py`), so it can generalise (e.g. arbitrary noun
   subjects like "My mother cook" -> "My mother cooks") without rewriting
   names, fragments, or changing meaning.
"""
from __future__ import annotations

import difflib
import os
import re
import time
from collections import defaultdict

import correction_model as cm

# ---------------------------------------------------------------------------
# Verb / noun morphology data
# ---------------------------------------------------------------------------

# base: (third-person, past, past participle, -ing form)
IRREGULAR_VERBS: dict[str, tuple[str, str, str, str]] = {
    "be": ("is", "was", "been", "being"),
    "have": ("has", "had", "had", "having"),
    "do": ("does", "did", "done", "doing"),
    "go": ("goes", "went", "gone", "going"),
    "come": ("comes", "came", "come", "coming"),
    "get": ("gets", "got", "gotten", "getting"),
    "make": ("makes", "made", "made", "making"),
    "say": ("says", "said", "said", "saying"),
    "tell": ("tells", "told", "told", "telling"),
    "think": ("thinks", "thought", "thought", "thinking"),
    "know": ("knows", "knew", "known", "knowing"),
    "see": ("sees", "saw", "seen", "seeing"),
    "take": ("takes", "took", "taken", "taking"),
    "give": ("gives", "gave", "given", "giving"),
    "find": ("finds", "found", "found", "finding"),
    "become": ("becomes", "became", "become", "becoming"),
    "leave": ("leaves", "left", "left", "leaving"),
    "feel": ("feels", "felt", "felt", "feeling"),
    "bring": ("brings", "brought", "brought", "bringing"),
    "begin": ("begins", "began", "begun", "beginning"),
    "keep": ("keeps", "kept", "kept", "keeping"),
    "hold": ("holds", "held", "held", "holding"),
    "write": ("writes", "wrote", "written", "writing"),
    "stand": ("stands", "stood", "stood", "standing"),
    "hear": ("hears", "heard", "heard", "hearing"),
    "let": ("lets", "let", "let", "letting"),
    "mean": ("means", "meant", "meant", "meaning"),
    "set": ("sets", "set", "set", "setting"),
    "meet": ("meets", "met", "met", "meeting"),
    "run": ("runs", "ran", "run", "running"),
    "pay": ("pays", "paid", "paid", "paying"),
    "sit": ("sits", "sat", "sat", "sitting"),
    "speak": ("speaks", "spoke", "spoken", "speaking"),
    "lead": ("leads", "led", "led", "leading"),
    "read": ("reads", "read", "read", "reading"),
    "grow": ("grows", "grew", "grown", "growing"),
    "lose": ("loses", "lost", "lost", "losing"),
    "fall": ("falls", "fell", "fallen", "falling"),
    "send": ("sends", "sent", "sent", "sending"),
    "build": ("builds", "built", "built", "building"),
    "understand": ("understands", "understood", "understood", "understanding"),
    "draw": ("draws", "drew", "drawn", "drawing"),
    "break": ("breaks", "broke", "broken", "breaking"),
    "spend": ("spends", "spent", "spent", "spending"),
    "cut": ("cuts", "cut", "cut", "cutting"),
    "rise": ("rises", "rose", "risen", "rising"),
    "drive": ("drives", "drove", "driven", "driving"),
    "buy": ("buys", "bought", "bought", "buying"),
    "wear": ("wears", "wore", "worn", "wearing"),
    "choose": ("chooses", "chose", "chosen", "choosing"),
    "throw": ("throws", "threw", "thrown", "throwing"),
    "catch": ("catches", "caught", "caught", "catching"),
    "deal": ("deals", "dealt", "dealt", "dealing"),
    "win": ("wins", "won", "won", "winning"),
    "forget": ("forgets", "forgot", "forgotten", "forgetting"),
    "sell": ("sells", "sold", "sold", "selling"),
    "fight": ("fights", "fought", "fought", "fighting"),
    "teach": ("teaches", "taught", "taught", "teaching"),
    "eat": ("eats", "ate", "eaten", "eating"),
    "drink": ("drinks", "drank", "drunk", "drinking"),
    "sleep": ("sleeps", "slept", "slept", "sleeping"),
    "wake": ("wakes", "woke", "woken", "waking"),
    "sing": ("sings", "sang", "sung", "singing"),
    "swim": ("swims", "swam", "swum", "swimming"),
    "fly": ("flies", "flew", "flown", "flying"),
    "ride": ("rides", "rode", "ridden", "riding"),
    "ring": ("rings", "rang", "rung", "ringing"),
    "sink": ("sinks", "sank", "sunk", "sinking"),
    "freeze": ("freezes", "froze", "frozen", "freezing"),
    "steal": ("steals", "stole", "stolen", "stealing"),
    "shake": ("shakes", "shook", "shaken", "shaking"),
    "hide": ("hides", "hid", "hidden", "hiding"),
    "bite": ("bites", "bit", "bitten", "biting"),
    "blow": ("blows", "blew", "blown", "blowing"),
    "shine": ("shines", "shone", "shone", "shining"),
    "shoot": ("shoots", "shot", "shot", "shooting"),
    "feed": ("feeds", "fed", "fed", "feeding"),
    "hang": ("hangs", "hung", "hung", "hanging"),
    "dig": ("digs", "dug", "dug", "digging"),
    "stick": ("sticks", "stuck", "stuck", "sticking"),
    "strike": ("strikes", "struck", "struck", "striking"),
    "sweep": ("sweeps", "swept", "swept", "sweeping"),
    "bend": ("bends", "bent", "bent", "bending"),
    "lend": ("lends", "lent", "lent", "lending"),
    "spread": ("spreads", "spread", "spread", "spreading"),
    "hurt": ("hurts", "hurt", "hurt", "hurting"),
    "put": ("puts", "put", "put", "putting"),
    "cost": ("costs", "cost", "cost", "costing"),
    "hit": ("hits", "hit", "hit", "hitting"),
    "shut": ("shuts", "shut", "shut", "shutting"),
    "split": ("splits", "split", "split", "splitting"),
    "upset": ("upsets", "upset", "upset", "upsetting"),
    "keep": ("keeps", "kept", "kept", "keeping"),
}

REGULAR_VERB_BASES = {
    "like", "love", "hate", "want", "need", "play", "work", "study", "learn",
    "talk", "listen", "look", "watch", "walk", "jump", "open", "close", "start",
    "stop", "finish", "help", "call", "ask", "answer", "live", "stay", "move",
    "turn", "try", "use", "show", "follow", "change", "happen", "appear", "seem",
    "remember", "believe", "hope", "wish", "wait", "expect", "decide", "plan",
    "prepare", "continue", "enjoy", "prefer", "agree", "disagree", "allow",
    "offer", "provide", "receive", "join", "share", "care", "worry", "smile",
    "laugh", "cry", "dance", "paint", "cook", "clean", "wash", "travel", "visit",
    "return", "arrive", "reach", "carry", "push", "pull", "drop", "pick", "fix",
    "repair", "dress", "brush", "touch", "smell", "taste", "sound", "matter",
    "belong", "depend", "explain", "describe", "discuss", "repeat", "practice",
    "exercise", "imagine", "create", "invent", "discover", "explore", "collect",
    "count", "add", "subtract", "multiply", "divide", "measure", "compare",
    "match", "order", "sort", "print", "type", "click", "download", "upload",
    "search", "text", "chat", "message", "email", "post", "show", "hate",
    "debug", "code", "write", "submit", "save", "load", "test", "check",
}

ALL_BASE_VERBS = set(IRREGULAR_VERBS) | REGULAR_VERB_BASES

# Forms that are unambiguously a different inflection (not also a common base).
PAST_ONLY = {
    "went", "came", "got", "made", "said", "told", "thought", "knew", "saw",
    "took", "gave", "became", "felt", "brought", "began", "held", "wrote",
    "stood", "heard", "meant", "met", "ran", "paid", "sat", "spoke", "grew",
    "fell", "drew", "broke", "spent", "rose", "drove", "bought", "wore",
    "chose", "threw", "caught", "dealt", "won", "forgot", "sold", "fought",
    "taught", "ate", "drank", "slept", "woke", "sang", "swam", "flew", "rode",
    "rang", "sank", "froze", "stole", "shook", "hid", "bit", "blew", "shone",
    "shot", "fed", "hung", "dug", "stuck", "struck", "swept", "bent", "lent",
}


def _third_person(base: str) -> str:
    if base in IRREGULAR_VERBS:
        return IRREGULAR_VERBS[base][0]
    if base.endswith(("s", "x", "z", "ch", "sh", "o")):
        return base + "es"
    if len(base) > 1 and base.endswith("y") and base[-2] not in "aeiou":
        return base[:-1] + "ies"
    return base + "s"


def _past_form(base: str) -> str:
    if base in IRREGULAR_VERBS:
        return IRREGULAR_VERBS[base][1]
    if base.endswith("e"):
        return base + "d"
    if len(base) > 1 and base.endswith("y") and base[-2] not in "aeiou":
        return base[:-1] + "ied"
    return base + "ed"


def _ing_form(base: str) -> str:
    if base in IRREGULAR_VERBS:
        return IRREGULAR_VERBS[base][3]
    if base.endswith("ie"):
        return base[:-2] + "ying"
    if base.endswith("e") and not base.endswith(("ee", "oe", "ye")):
        return base[:-1] + "ing"
    # CVC doubling for short common verbs (run -> running handled above).
    if len(base) <= 4 and base[-1] not in "wxy" and base[-2] in "aeiou" and base[-3] not in "aeiou":
        return base + base[-1] + "ing"
    return base + "ing"


THIRD_TO_BASE: dict[str, str] = {}
PAST_TO_BASE: dict[str, str] = {}
ING_TO_BASE: dict[str, str] = {}
FORMS_OF: dict[str, set[str]] = defaultdict(set)
PAST_TO_PARTICIPLE: dict[str, str] = {}

for _base, (_third, _past, _part, _ing) in IRREGULAR_VERBS.items():
    THIRD_TO_BASE[_third] = _base
    PAST_TO_BASE[_past] = _base
    ING_TO_BASE[_ing] = _base
    FORMS_OF[_base].update({_third, _past, _part, _ing})
    if _past != _part and _past != _base:
        PAST_TO_PARTICIPLE[_past] = _part

for _b in REGULAR_VERB_BASES:
    _t, _p, _i = _third_person(_b), _past_form(_b), _ing_form(_b)
    THIRD_TO_BASE.setdefault(_t, _b)
    PAST_TO_BASE.setdefault(_p, _b)
    ING_TO_BASE.setdefault(_i, _b)
    FORMS_OF[_b].update({_t, _p, _p, _i})

# Remove base forms that collide with another verb's inflections from maps
# where that would corrupt a valid base sentence.
for _base in ALL_BASE_VERBS:
    THIRD_TO_BASE.pop(_base, None) if _base.endswith("s") and _base in THIRD_TO_BASE and THIRD_TO_BASE[_base] != _base else None

AUX_FORMS = {
    "am", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "done", "doing",
    "have", "has", "had", "having",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "haven't", "hasn't", "hadn't", "can't", "couldn't", "won't", "wouldn't",
    "shouldn't", "mustn't", "mightn't", "am", "are",
}
MODALS = {"can", "could", "will", "would", "shall", "should", "may", "might", "must"}
HAVE_FORMS = {"have", "has", "had", "haven't", "hasn't", "hadn't"}

ACTION_VERBS = {
    "go", "come", "run", "walk", "swim", "play", "work", "study", "read",
    "write", "eat", "drink", "sleep", "talk", "speak", "listen", "watch",
    "help", "make", "take", "give", "get", "sit", "stand", "wait", "jump",
    "dance", "sing", "draw", "cook", "clean", "wash", "drive", "ride", "fly",
    "travel", "visit", "climb", "shop", "buy", "sell", "cry", "laugh", "smile",
    "paint", "build", "cut", "dig", "push", "pull", "carry", "throw", "catch",
}

# ---- noun plurals ---------------------------------------------------------
IRREGULAR_PLURALS = {
    "child": "children", "man": "men", "woman": "women", "person": "people",
    "foot": "feet", "tooth": "teeth", "mouse": "mice", "goose": "geese",
    "sheep": "sheep", "fish": "fish", "deer": "deer", "knife": "knives",
    "leaf": "leaves", "life": "lives", "wife": "wives", "wolf": "wolves",
    "shelf": "shelves", "half": "halves", "potato": "potatoes",
    "tomato": "tomatoes", "hero": "heroes", "echo": "echoes", "city": "cities",
    "baby": "babies", "story": "stories", "family": "families",
    "country": "countries", "lady": "ladies", "party": "parties",
    "study": "studies", "bus": "buses", "box": "boxes", "class": "classes",
    "watch": "watches", "dish": "dishes", "church": "churches",
    "brush": "brushes", "glass": "glasses", "dress": "dresses",
    "quiz": "quizzes", "pencil": "pencils", "photo": "photos",
    "piano": "pianos", "radio": "radios", "zoo": "zoos",
}

COUNTABLE_NOUNS = {
    "dog", "cat", "bird", "horse", "cow", "sheep", "goat", "duck", "frog",
    "snake", "lion", "tiger", "elephant", "monkey", "rabbit", "fish",
    "book", "pen", "pencil", "apple", "orange", "banana", "egg", "potato",
    "tomato", "sandwich", "cookie", "cake", "sweet", "candy",
    "car", "bus", "bike", "bicycle", "train", "plane", "boat", "truck",
    "house", "room", "table", "chair", "desk", "door", "window", "bed",
    "tree", "flower", "garden", "park", "school", "class", "lesson",
    "teacher", "student", "friend", "brother", "sister", "child", "baby",
    "man", "woman", "person", "boy", "girl", "city", "country", "village",
    "river", "mountain", "toy", "game", "ball", "hat", "shoe", "sock",
    "shirt", "dress", "bag", "cup", "plate", "bottle", "phone", "computer",
    "picture", "photo", "page", "word", "sentence", "story", "song", "film",
    "movie", "day", "week", "month", "year", "hour", "minute", "second",
    "dollar", "pound", "euro", "kilometer", "meter", "kilo", "gram",
    "question", "answer", "mistake", "idea", "problem", "number", "letter",
}


def _pluralize(word: str) -> str:
    low = word.lower()
    if low in IRREGULAR_PLURALS:
        out = IRREGULAR_PLURALS[low]
    elif low.endswith(("s", "x", "z", "ch", "sh")):
        out = low + "es"
    elif len(low) > 1 and low.endswith("y") and low[-2] not in "aeiou":
        out = low[:-1] + "ies"
    else:
        out = low + "s"
    if word.isupper():
        return out.upper()
    if word[:1].isupper():
        return out[:1].upper() + out[1:]
    return out


PLURAL_TO_SINGULAR = {_pluralize(n): n for n in COUNTABLE_NOUNS}
PLURAL_NOUNS = set(PLURAL_TO_SINGULAR)

NUMBER_WORDS = {
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million",
    "both", "few", "several", "many",
}

DETERMINERS = {
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "his",
    "her", "its", "our", "their",
}
FUNCTION_WORDS = AUX_FORMS | DETERMINERS | {
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
    "them", "to", "of", "in", "on", "at", "for", "with", "from", "by", "as",
    "and", "or", "but", "not", "no", "so", "very", "too", "also", "just",
    "that", "this", "these", "those", "there", "here", "some", "any",
}
INSERTABLE_WORDS = AUX_FORMS | DETERMINERS | {
    "to", "of", "in", "on", "at", "for", "with", "from", "by", "as", "and",
    "or", "but", "not", "so", "there", "here", "very", "too", "also", "just",
}

# Confusable word families used by both rules and the neural-edit filter.
CONFUSABLE_GROUPS = [
    {"their", "there", "they're"},
    {"your", "you're"},
    {"its", "it's"},
    {"to", "too", "two"},
    {"then", "than"},
    {"were", "where", "we're"},
    {"loose", "lose"},
    {"weather", "whether"},
    {"quiet", "quite"},
    {"peace", "piece"},
    {"breath", "breathe"},
    {"advice", "advise"},
    {"affect", "effect"},
    {"whose", "who's"},
    {"accept", "except"},
    {"passed", "past"},
    {"threw", "through"},
    {"bare", "bear"},
    {"break", "brake"},
    {"hear", "here"},
    {"right", "write"},
    {"wear", "where"},
    {"a", "an"},
]
CONFUSABLE_PAIRS: set[tuple[str, str]] = set()
for _g in CONFUSABLE_GROUPS:
    _gl = sorted(_g)
    for _i, _a in enumerate(_gl):
        for _b in _gl[_i + 1:]:
            CONFUSABLE_PAIRS.add((_a, _b))
            CONFUSABLE_PAIRS.add((_b, _a))

CONFUSABLE_EXPLANATIONS = {
    ("their", "there"): "Use 'there' for a place or 'there is/are'; 'their' shows belonging.",
    ("their", "they're"): "'They're' means 'they are'.",
    ("there", "their"): "'Their' shows belonging; 'there' is for a place or 'there is/are'.",
    ("there", "they're"): "'They're' means 'they are'.",
    ("they're", "their"): "'Their' shows belonging.",
    ("they're", "there"): "Use 'there' for a place or 'there is/are'.",
    ("your", "you're"): "'You're' means 'you are'; 'your' shows belonging.",
    ("you're", "your"): "'Your' shows belonging; 'you're' means 'you are'.",
    ("its", "it's"): "'It's' means 'it is' or 'it has'; 'its' shows belonging.",
    ("it's", "its"): "'Its' shows belonging; 'it's' means 'it is' or 'it has'.",
    ("to", "too"): "'Too' means 'also' or 'more than enough'.",
    ("too", "to"): "'To' is a preposition / part of the verb; 'too' means 'also' or 'very'.",
    ("then", "than"): "Use 'than' when comparing; 'then' is for time or sequence.",
    ("than", "then"): "Use 'then' for time or sequence; 'than' is for comparisons.",
    ("were", "where"): "'Where' asks about a place or joins a place clause.",
    ("where", "were"): "'Were' is the past of 'are'.",
    ("were", "we're"): "'We're' means 'we are'.",
    ("we're", "were"): "'Were' is the past of 'are'.",
    ("loose", "lose"): "'Lose' is the verb (to lose something); 'loose' means not tight.",
    ("lose", "loose"): "'Loose' means not tight; 'lose' is the verb.",
    ("weather", "whether"): "Use 'whether' for choices ('whether or not').",
    ("whether", "weather"): "Use 'weather' for rain, sun, wind, etc.",
    ("quiet", "quite"): "'Quite' means fairly/very; 'quiet' means little noise.",
    ("quite", "quiet"): "'Quiet' means little noise; 'quite' means fairly/very.",
    ("peace", "piece"): "Use 'piece' for a part of something.",
    ("piece", "peace"): "'Peace' means calm/freedom from war.",
    ("breath", "breathe"): "'Breathe' is the verb; 'breath' is the noun.",
    ("breathe", "breath"): "'Breath' is the noun; 'breathe' is the verb.",
    ("advice", "advise"): "'Advise' is the verb; 'advice' is the noun.",
    ("advise", "advice"): "'Advice' is the noun; 'advise' is the verb.",
    ("affect", "effect"): "'Effect' is usually a noun (a result); 'affect' is the verb.",
    ("effect", "affect"): "'Affect' is the verb; 'effect' is usually a noun.",
    ("whose", "who's"): "'Who's' means 'who is' or 'who has'.",
    ("who's", "whose"): "'Whose' shows belonging (whose book?).",
    ("a", "an"): "Use 'an' before a vowel sound and 'a' before a consonant sound.",
    ("an", "a"): "Use 'a' before a consonant sound and 'an' before a vowel sound.",
}

# ---------------------------------------------------------------------------
# Tokenising / spacing helpers
# ---------------------------------------------------------------------------

WORD_RE = re.compile(r"^[A-Za-z]+(?:'[A-Za-z]+)?$")
TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-z\d]")
NO_SPACE_BEFORE = set(".,!?;:%")
NO_SPACE_AFTER = set("([{")


def _is_word(tok: str) -> bool:
    return bool(WORD_RE.match(tok))


def _match_case(original: str, replacement: str) -> str:
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


class _Recorder:
    def __init__(self):
        self.mistakes: list[dict] = []
        self._seen: set[tuple[str, str, str]] = set()

    def add(self, found: str, corrected: str, explanation: str,
            kind: str = "grammar", category: str = ""):
        key = (found.lower(), corrected.lower(), explanation)
        if found == corrected or key in self._seen:
            return
        self._seen.add(key)
        self.mistakes.append({
            "found": found,
            "corrected": corrected,
            "explanation": explanation,
            "type": kind,
            "category": category,
        })


def _normalize_spacing(text: str) -> str:
    """Normalise horizontal whitespace and punctuation spacing (silent)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"[ \t]+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,;:!?])(?=[A-Za-z0-9])", r"\1 ", text)
    # Period followed immediately by a letter: sentence boundary (avoid decimals).
    text = re.sub(r"(?<=[A-Za-z])\.(?=[A-Za-z])", ". ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    return text


def _detokenize(tokens: list[str]) -> str:
    out = ""
    for i, tok in enumerate(tokens):
        if tok is None:
            continue
        if not out:
            out = tok
        elif tok in NO_SPACE_BEFORE:
            out += tok
        elif tok == "-":
            out += tok
        elif out.endswith("-"):
            out += tok
        elif out[-1] in NO_SPACE_AFTER:
            out += tok
        else:
            out += " " + tok
    return out


# ---------------------------------------------------------------------------
# Capitalisation
# ---------------------------------------------------------------------------

def _fix_capitalization(text: str, rec: _Recorder) -> str:
    # Pronoun "i" and contractions.
    def _i_repl(m):
        tok = m.group(0)
        if tok == "I" or tok.startswith("I'"):
            return tok
        fixed = "I" + tok[1:]
        if tok.lower() == "i":
            rec.add(tok, fixed, "The pronoun 'I' is always capitalised.", "grammar", "capitalization")
        else:
            rec.add(tok, fixed, "The pronoun 'I' is always capitalised.", "grammar", "capitalization")
        return fixed

    text = re.sub(r"\bi(?:'(?:m|ve|ll|d))?\b", _i_repl, text)

    # Capitalise the first word of every sentence (and every new line).
    def _cap_sentence(sentence: str) -> str:
        m = re.match(r"^(\W*)([a-z])(\w*(?:'\w+)?)", sentence)
        if not m:
            return sentence
        lead, first_char, rest = m.groups()
        original = first_char + rest
        fixed = first_char.upper() + rest
        rec.add(original, fixed, "Start a sentence with a capital letter.", "punctuation", "capitalization")
        return lead + fixed + sentence[m.end():]

    lines_out = []
    prev_continues = False
    for line in text.split("\n"):
        if not line.strip():
            lines_out.append(line)
            prev_continues = False  # paragraph break starts a new block
            continue
        stripped = line.strip()
        # Split into sentence-ish chunks at . ! ? followed by whitespace.
        parts = re.split(r"(?<=[.!?])\s+", stripped)
        new_parts = []
        for pi, p in enumerate(parts):
            # An OCR line that continues the previous line mid-sentence (no
            # terminal punctuation) must not have its first word capitalised.
            if pi == 0 and prev_continues:
                new_parts.append(p)
            else:
                new_parts.append(_cap_sentence(p))
        lines_out.append(" ".join(new_parts))
        prev_continues = stripped[-1:] not in ".!?"
    return "\n".join(lines_out)


# ---------------------------------------------------------------------------
# Rule engine
# ---------------------------------------------------------------------------

_VOWEL_SOUND_EXCEPTIONS_A = ("uni", "use", "usu", "euro", "one", "once", "ubiq", "utensil", "utilit", "uranium")
_SILENT_H = ("hour", "honest", "honor", "honour", "heir")


def _article_for(next_word: str) -> str:
    low = next_word.lower()
    if low.startswith(_SILENT_H):
        return "an"
    if low[:1] in "aeiou":
        if low.startswith(_VOWEL_SOUND_EXCEPTIONS_A):
            return "a"
        return "an"
    return "a"


COMPARATIVE_FORMS = {
    "better", "best", "worse", "worst", "bigger", "biggest", "smaller",
    "smallest", "faster", "fastest", "slower", "slowest", "taller", "tallest",
    "shorter", "shortest", "older", "oldest", "younger", "youngest",
    "longer", "longest", "higher", "highest", "lower", "lowest", "cheaper",
    "cheapest", "easier", "easiest", "happier", "happiest", "nicer", "nicest",
    "harder", "hardest", "warmer", "warmest", "colder", "coldest", "louder",
    "loudest", "quicker", "quickest", "stronger", "strongest", "weaker",
    "weakest", "cleaner", "cleanest", "dirtier", "dirtiest", "heavier",
    "heaviest", "lighter", "lightest", "later", "latest", "earlier", "earliest",
}

THEN_COMPARATIVES = {
    "more", "less", "better", "worse", "rather", "other", "fewer", "greater",
    "smaller", "bigger", "faster", "slower", "older", "younger", "higher",
    "lower", "longer", "shorter", "farther", "further", "sooner", "earlier",
    "later", "cheaper", "easier", "harder", "stronger", "weaker", "nicer",
    "happier", "sadder", "taller",
}

TOO_ADJECTIVES = {
    "much", "many", "expensive", "loud", "quiet", "hard", "easy", "big",
    "small", "long", "short", "old", "young", "late", "early", "hot", "cold",
    "tired", "hungry", "busy", "heavy", "fast", "slow", "quick", "difficult",
    "high", "low", "far", "close", "dark", "bright", "scared", "afraid",
}

QUITE_ADJECTIVES = {
    "a", "an", "the", "good", "nice", "big", "small", "hot", "cold", "fast",
    "slow", "hard", "easy", "well", "often", "late", "early", "young", "old",
    "tall", "short", "funny", "interesting", "boring", "difficult", "different",
    "important", "sure", "true", "right", "wrong",
}

NOUN_AFTER_ITS_IT_IS = {
    "own", "name", "names", "color", "colour", "size", "shape", "tail",
    "leg", "legs", "head", "body", "surface", "price", "value", "purpose",
    "meaning", "history", "top", "bottom", "end", "edge", "wheels", "wings",
    "leaves", "eyes", "ears", "teeth", "fur", "skin", "roof", "door", "doors",
}

YOUR_VERB_ING = {
    "going", "coming", "doing", "trying", "playing", "working", "looking",
    "making", "taking", "having", "being", "getting", "saying", "thinking",
    "wanting", "needing", "learning", "studying", "reading", "writing",
    "running", "walking", "talking", "speaking", "eating", "drinking",
    "sleeping", "sitting", "standing", "waiting", "helping", "giving",
    "telling", "asking", "answering", "using", "moving", "living",
}
YOUR_ADJEKTIVES = {
    "welcome", "right", "wrong", "late", "early", "correct", "very", "so",
    "always", "never", "really", "not", "the", "a", "an", "my", "our",
}
THEIR_VERB_ING = {
    "going", "coming", "doing", "trying", "playing", "working", "looking",
    "making", "taking", "having", "being", "getting", "saying", "thinking",
    "learning", "studying", "reading", "writing", "running", "walking",
    "talking", "eating", "sleeping", "sitting", "waiting", "helping",
}
THEIR_NOUNS = {
    "book", "books", "house", "car", "dog", "cat", "friend", "friends",
    "parent", "parents", "family", "teacher", "teachers", "name", "names",
    "school", "class", "team", "bag", "bags", "pen", "pens", "pencil",
    "pencils", "toy", "toys", "shoe", "shoes", "clothes", "problem",
    "problems", "way", "mother", "father", "brother", "sister", "child",
    "children", "homework", "garden", "room", "rooms",
}
YOUR_NOUNS = {
    "book", "books", "name", "names", "friend", "friends", "family",
    "teacher", "teachers", "car", "dog", "cat", "house", "home", "school",
    "class", "bag", "pen", "pencil", "toy", "toys", "shoes", "clothes",
    "parents", "mother", "father", "brother", "sister", "child", "children",
    "homework", "garden", "room", "phone", "computer", "idea", "ideas",
    "question", "answer", "mistake", "mistakes", "own", "turn", "way",
}
WHOSE_NOUNS = {
    "book", "books", "name", "car", "dog", "cat", "bag", "bag", "pen",
    "house", "home", "friend", "teacher", "turn", "fault", "idea",
}
WHOSE_VERBS_ING = {"going", "coming", "doing", "trying", "playing", "working", "next", "there", "here"}
WHETHER_VERBS = ALL_BASE_VERBS | {"or", "not"}

COULD_OF = {"could", "should", "would", "must", "might", "may"}

ADVERBS_BETWEEN = {
    "always", "often", "never", "sometimes", "usually", "also", "really",
    "still", "just", "already", "rarely", "seldom", "normally", "generally",
    "actually", "only", "even",
}

SUBJ_SING = {"he", "she", "it"}
SUBJ_PLUR = {"i", "you", "we", "they"}

SINGULAR_VERB_TO_BASE_SPECIAL = {
    "has": "have", "does": "do", "doesn't": "don't", "is": "are", "was": "were",
}

CONDITIONAL_WORDS = {"if", "wish", "though", "as"}


def _apply_rules_to_sentence(sentence: str, rec: _Recorder) -> str:
    toks = TOKEN_RE.findall(sentence)
    if not toks:
        return sentence

    def w(i: int):
        return toks[i].lower() if 0 <= i < len(toks) and _is_word(toks[i]) else None

    def put(i: int, new_word: str, explanation: str, kind: str = "grammar", category: str = ""):
        old = toks[i]
        new = _match_case(old, new_word)
        if new != old:
            toks[i] = new
            rec.add(old, new, explanation, kind, category)

    # --- repeated word: "the the" -----------------------------------------
    if len(toks) > 1:
        out = []
        for i, t in enumerate(toks):
            if (
                out
                and _is_word(t)
                and _is_word(out[-1])
                and t.lower() == out[-1].lower()
                and len(t) > 1
                and not t.isupper()
                and t.lower() not in {"had", "that", "is"}
            ):
                rec.add(
                    f"{out[-1]} {t}", t,
                    "A word was repeated.", "grammar", "repetition",
                )
                continue
            out.append(t)
        toks = out

    n = len(toks)

    # --- a / an -----------------------------------------------------------
    for i in range(n - 1):
        low = w(i)
        nxt = w(i + 1)
        if low in {"a", "an"} and nxt:
            correct = _article_for(toks[i + 1])
            if correct != low:
                put(i, correct, "Use 'an' before a vowel sound and 'a' before a consonant sound.", "grammar", "article")

    # --- confusable words -------------------------------------------------
    for i in range(n):
        low = w(i)
        nxt = w(i + 1)
        nxt2 = w(i + 2)
        prev = w(i - 1)

        # could/should/would of -> have
        if low == "of" and prev in COULD_OF:
            put(i, "have", "Use 'have' (not 'of') after could/should/would/must/might.", "grammar", "confusable")
            continue

        # their / there / they're
        if low == "their":
            if nxt in {"is", "are", "was", "were", "will", "can", "has", "have", "wasn't", "weren't", "isn't", "aren't"}:
                put(i, "there", CONFUSABLE_EXPLANATIONS[("their", "there")], "grammar", "confusable")
                continue
            if nxt in THEIR_VERB_ING:
                put(i, "they're", CONFUSABLE_EXPLANATIONS[("their", "they're")], "grammar", "confusable")
                continue
            if nxt == "welcome":
                put(i, "they're", CONFUSABLE_EXPLANATIONS[("their", "they're")], "grammar", "confusable")
                continue
        if low == "there" and nxt in THEIR_VERB_ING and nxt != "going":
            # "there going" is almost always "they're going"
            if nxt == "going":
                put(i, "they're", CONFUSABLE_EXPLANATIONS[("there", "they're")], "grammar", "confusable")
                continue
        if low == "there" and nxt in THEIR_NOUNS and prev not in {"is", "are", "was", "were", "of", "in", "over", "under", "near", "from", "to"}:
            # "there books are on the table" -> their books
            if nxt in {"book", "books", "house", "car", "dog", "cat", "friend", "friends", "parents", "teacher", "teachers", "name", "names", "school", "class", "bag", "pen", "pencil", "toy", "shoes", "clothes", "problem", "problems", "way", "mother", "father", "brother", "sister", "child", "children", "homework", "garden", "room"}:
                put(i, "their", CONFUSABLE_EXPLANATIONS[("there", "their")], "grammar", "confusable")
                continue
        if low == "they're" and nxt in THEIR_NOUNS:
            put(i, "their", CONFUSABLE_EXPLANATIONS[("they're", "their")], "grammar", "confusable")
            continue

        # your / you're
        if low == "your":
            if nxt in YOUR_ADJEKTIVES or nxt in YOUR_VERB_ING:
                if nxt == "welcome":
                    put(i, "you're", "Use 'you're' (you are) in 'you're welcome'.", "grammar", "confusable")
                else:
                    put(i, "you're", CONFUSABLE_EXPLANATIONS[("your", "you're")], "grammar", "confusable")
                continue
            if nxt in {"a", "an", "the", "my", "our", "his", "her", "their"}:
                put(i, "you're", CONFUSABLE_EXPLANATIONS[("your", "you're")], "grammar", "confusable")
                continue
        if low == "you're" and nxt in YOUR_NOUNS:
            put(i, "your", CONFUSABLE_EXPLANATIONS[("you're", "your")], "grammar", "confusable")
            continue

        # its / it's
        if low == "its":
            if nxt in {"a", "an", "the", "my", "your", "his", "her", "our", "their", "this", "that"} \
                    or nxt in {"not", "been", "very", "so", "really", "too", "going", "raining", "snowing", "sunny", "cold", "hot", "late", "early", "time", "important", "easy", "hard", "difficult", "possible", "good", "great", "nice", "fun", "ok", "okay", "because"}:
                put(i, "it's", CONFUSABLE_EXPLANATIONS[("its", "it's")], "grammar", "confusable")
                continue
        if low == "it's" and nxt in NOUN_AFTER_ITS_IT_IS and nxt not in {"tail"}:
            # it's own / it's name / it's color -> its
            if nxt in {"own", "name", "names", "color", "colour", "size", "shape", "surface", "price", "value", "purpose", "meaning", "history", "top", "bottom", "end", "edge", "wheels", "wings", "leaves", "eyes", "ears", "teeth", "fur", "skin", "roof", "door", "doors", "legs"}:
                put(i, "its", CONFUSABLE_EXPLANATIONS[("it's", "its")], "grammar", "confusable")
                continue

        # to / too
        if low == "to" and nxt in TOO_ADJECTIVES:
            # avoid "to good use" etc.
            if not (nxt in {"good", "bad", "hard"} and nxt2 in {"use", "at", "work"}):
                put(i, "too", CONFUSABLE_EXPLANATIONS[("to", "too")], "grammar", "confusable")
                continue
        if low == "too":
            if nxt in ALL_BASE_VERBS or nxt in DETERMINERS or nxt in {
                "school", "home", "work", "town", "class", "bed", "church",
                "hospital", "store", "shop", "park", "market", "office",
            }:
                put(i, "to", CONFUSABLE_EXPLANATIONS[("too", "to")], "grammar", "confusable")
                continue

        # then / than
        if low == "then" and prev in THEN_COMPARATIVES:
            if nxt not in ALL_BASE_VERBS and nxt not in PAST_ONLY and nxt not in THIRD_TO_BASE:
                put(i, "than", CONFUSABLE_EXPLANATIONS[("then", "than")], "grammar", "confusable")
                continue
        if low == "than" and prev in {"and", "but"}:
            put(i, "then", CONFUSABLE_EXPLANATIONS[("than", "then")], "grammar", "confusable")
            continue

        # were / where / we're
        if low == "were" and nxt in {"is", "are", "was", "were", "did", "do", "does", "can", "will", "would", "should", "has", "have"}:
            put(i, "where", CONFUSABLE_EXPLANATIONS[("were", "where")], "grammar", "confusable")
            continue
        if low == "where" and nxt in {"was", "were"} and prev is None:
            # "Where was you" is handled by agreement rule; leave where.
            pass

        # loose / lose
        if low == "loose" and (prev in {"don't", "doesn't", "didn't", "won't", "can't", "not"} or prev in MODALS or prev in {"to", "will"}):
            if prev in {"will", "would", "could", "might", "may", "must", "should", "can"} or prev in {"don't", "doesn't", "didn't", "won't", "can't", "not"}:
                put(i, "lose", CONFUSABLE_EXPLANATIONS[("loose", "lose")], "grammar", "confusable")
                continue

        # weather / whether
        if low == "weather":
            if nxt == "or" or nxt in ALL_BASE_VERBS:
                put(i, "whether", CONFUSABLE_EXPLANATIONS[("weather", "whether")], "grammar", "confusable")
                continue

        # quiet / quite
        if low == "quiet" and nxt in QUITE_ADJECTIVES:
            put(i, "quite", CONFUSABLE_EXPLANATIONS[("quiet", "quite")], "grammar", "confusable")
            continue

        # peace / piece
        if low == "peace" and prev in {"a", "an", "the", "some", "any", "this", "that"} and nxt in {"of", "cake", "paper", "bread", "wood", "meat", "advice", "information", "news", "furniture"}:
            if nxt == "of" or prev in {"a", "an", "the", "some", "any", "this", "that"}:
                put(i, "piece", CONFUSABLE_EXPLANATIONS[("peace", "piece")], "grammar", "confusable")
                continue

        # breath / breathe
        if low == "breath" and prev in {"to", "can't", "cannot", "couldn't", "won't", "don't", "doesn't", "didn't", "not"}:
            put(i, "breathe", CONFUSABLE_EXPLANATIONS[("breath", "breathe")], "grammar", "confusable")
            continue

        # advice / advise
        if low == "advice" and prev in {"to", "can", "could", "will", "would", "should"}:
            put(i, "advise", CONFUSABLE_EXPLANATIONS[("advice", "advise")], "grammar", "confusable")
            continue
        if low == "advise" and prev in {"some", "any", "an", "the", "my", "your", "his", "her", "our", "their", "good", "bad"}:
            put(i, "advice", CONFUSABLE_EXPLANATIONS[("advise", "advice")], "grammar", "confusable")
            continue

        # affect / effect
        if low == "affect" and prev in {"the", "an", "a", "this", "that", "an", "side", "good", "bad", "no", "little"}:
            if prev != "a":
                put(i, "effect", CONFUSABLE_EXPLANATIONS[("affect", "effect")], "grammar", "confusable")
                continue

        # whose / who's
        if low == "who's" and nxt in WHOSE_NOUNS:
            put(i, "whose", CONFUSABLE_EXPLANATIONS[("who's", "whose")], "grammar", "confusable")
            continue
        if low == "whose" and nxt in WHOSE_VERBS_ING:
            put(i, "who's", CONFUSABLE_EXPLANATIONS[("whose", "who's")], "grammar", "confusable")
            continue

        # there is + plural
        if low == "there" and nxt in {"is", "was"}:
            plural = False
            if nxt2 in {"many", "several", "few", "both", "lots"} or nxt2 in NUMBER_WORDS:
                plural = True
            elif nxt2 in PLURAL_NOUNS:
                plural = True
            if plural:
                put(i + 1, "are" if nxt == "is" else "were", "Use 'there are/were' with plural nouns.", "grammar", "agreement")

    # --- missing be-support: "He playing" -> "He is playing" ---------------
    new_toks = []
    idx = 0
    while idx < len(toks):
        tok = toks[idx]
        low = w(idx)
        if (
            low in SUBJ_SING | SUBJ_PLUR
            and idx + 1 < len(toks)
            and _is_word(toks[idx + 1])
            and toks[idx + 1].lower() in ING_TO_BASE
            and (idx == 0 or (w(idx - 1) or "") not in AUX_FORMS)
        ):
            be = "am" if low == "i" else ("is" if low in SUBJ_SING else "are")
            verb_orig = toks[idx + 1]
            verb = verb_orig
            if verb[:1].isupper() and not tok.isupper():
                verb = verb[:1].lower() + verb[1:]
            new_toks.extend([tok, be, verb])
            rec.add(
                f"{tok} {verb_orig}", f"{tok} {be} {verb}",
                "Use a form of 'be' before the -ing verb (e.g. 'he is playing').",
                "grammar", "verb form",
            )
            idx += 2
            continue
        new_toks.append(tok)
        idx += 1
    toks = new_toks
    n = len(toks)

    # --- subject-verb agreement ------------------------------------------
    for i in range(n):
        subj = w(i)
        if subj not in SUBJ_SING and subj not in SUBJ_PLUR:
            continue
        j = i + 1
        hops = 0
        while j < n and w(j) in ADVERBS_BETWEEN and hops < 2:
            j += 1
            hops += 1
        if j >= n:
            continue
        verb = w(j)
        if not verb:
            continue
        singular = subj in SUBJ_SING

        # be / have / do agreement
        new_verb = None
        explanation = "The verb must match the subject ('he goes', 'they go')."
        if verb in {"am", "is", "are", "was", "were"}:
            if singular:
                if verb in {"am", "are"}:
                    new_verb = "is"
                elif verb == "were":
                    # keep subjunctive "if he were"
                    if not any(tok.lower() in CONDITIONAL_WORDS for tok in toks[:i]):
                        new_verb = "was"
            else:
                if subj == "i":
                    if verb in {"is", "are"}:
                        new_verb = "am"
                    elif verb == "were":
                        if not any(tok.lower() in CONDITIONAL_WORDS for tok in toks[:i]):
                            new_verb = "was"
                else:  # you, we, they
                    if verb == "was":
                        new_verb = "were"
                    elif verb in {"is", "am"}:
                        new_verb = "are"
        elif verb == "has":
            new_verb = "has" if singular else "have"
        elif verb == "have":
            new_verb = "have" if not singular else "has"
        elif verb == "does":
            new_verb = "does" if singular else "do"
        elif verb == "do":
            new_verb = "do" if not singular else "does"
        elif verb == "doesn't":
            new_verb = "doesn't" if singular else "don't"
        elif verb == "don't":
            new_verb = "don't" if not singular else "doesn't"
        elif verb == "did" or verb == "didn't":
            new_verb = None  # same for all subjects
        elif verb in THIRD_TO_BASE and verb not in {"is", "has", "does", "doesn't"}:
            if not singular:
                new_verb = THIRD_TO_BASE[verb]
        elif verb in ALL_BASE_VERBS and singular:
            new_verb = _third_person(verb)

        if new_verb and new_verb != verb:
            put(j, new_verb, explanation, "grammar", "subject-verb agreement")

    # --- do-support: did + past, does + -s, do/does + subject + verb ----
    for i in range(n):
        aux = w(i)
        if aux not in {"do", "does", "don't", "doesn't", "did", "didn't"}:
            continue
        # aux + subject + verb (questions/negatives)
        subj = w(i + 1)
        if subj in SUBJ_SING | SUBJ_PLUR:
            if aux in {"do", "does", "don't", "doesn't"}:
                singular = subj in SUBJ_SING
                desired = (
                    ("does" if singular else "do") if not aux.endswith("n't")
                    else ("doesn't" if singular else "don't")
                )
                if desired != aux:
                    put(i, desired, "Use 'does' with he/she/it and 'do' with I/you/we/they.", "grammar", "agreement")
            vj = i + 2
            # skip one adverb
            if w(vj) in ADVERBS_BETWEEN:
                vj += 1
            verb = w(vj)
            if verb and verb not in {"do", "does", "did", "be", "have", "has", "had"}:
                base = None
                if verb in PAST_ONLY:
                    base = PAST_TO_BASE.get(verb)
                elif verb in THIRD_TO_BASE and verb not in {"is", "has", "does"}:
                    base = THIRD_TO_BASE.get(verb)
                elif verb in ING_TO_BASE and verb not in {"being", "having", "doing"}:
                    base = ING_TO_BASE.get(verb)
                if base and base != verb and w(vj) == verb:
                    put(vj, base, "Use the base verb after do/does/did (e.g. 'did you go?').", "grammar", "verb form")
            continue
        # aux + verb directly
        vj = i + 1
        if w(vj) in ADVERBS_BETWEEN:
            vj += 1
        verb = w(vj)
        if not verb or verb in {"do", "does", "did", "be", "have", "has", "had"}:
            continue
        base = None
        if aux in {"did", "didn't"}:
            if verb in PAST_ONLY:
                base = PAST_TO_BASE.get(verb)
            elif verb in THIRD_TO_BASE and verb not in {"is", "has", "does"}:
                base = THIRD_TO_BASE.get(verb)
        else:  # do/does/don't/doesn't
            if verb in PAST_ONLY:
                base = PAST_TO_BASE.get(verb)
            elif verb in THIRD_TO_BASE and verb not in {"is", "has", "does"}:
                base = THIRD_TO_BASE.get(verb)
            elif verb in ING_TO_BASE and verb not in {"being", "having", "doing"}:
                base = ING_TO_BASE.get(verb)
        if base and base != verb:
            put(vj, base, "Use the base verb after do/does/did (e.g. 'didn't go').", "grammar", "verb form")

    # --- modal + inflected verb ------------------------------------------
    for i in range(n - 1):
        if w(i) in MODALS:
            verb = w(i + 1)
            if not verb or verb in {"be", "have", "do", "not"}:
                continue
            base = None
            if verb in THIRD_TO_BASE and verb not in {"is", "has", "does"}:
                base = THIRD_TO_BASE[verb]
            elif verb in PAST_ONLY:
                base = PAST_TO_BASE.get(verb)
            elif verb in ING_TO_BASE and verb not in {"being", "having", "doing"}:
                base = ING_TO_BASE[verb]
            if base and base != verb:
                put(i + 1, base, "Use the base verb after a modal verb (can/will/should + go).", "grammar", "verb form")

    # --- have/has/had + past -> past participle ---------------------------
    for i in range(n - 1):
        if w(i) in HAVE_FORMS:
            verb = w(i + 1)
            if verb in PAST_TO_PARTICIPLE:
                part = PAST_TO_PARTICIPLE[verb]
                if part != verb:
                    put(i + 1, part, "Use the past participle after have/has/had (e.g. 'have gone').", "grammar", "verb form")

    # --- be + action base -> -ing ----------------------------------------
    for i in range(n - 1):
        if w(i) in {"am", "is", "are", "was", "were", "be", "been", "being"}:
            verb = w(i + 1)
            if verb in ACTION_VERBS:
                ing = _ing_form(verb)
                if ing != verb:
                    put(i + 1, ing, "Use the -ing form after am/is/are/was/were (e.g. 'is going').", "grammar", "verb form")

    # --- "I am agree" -> "I agree" ---------------------------------------
    for i in range(n - 2):
        if w(i) == "i" and w(i + 1) == "am" and w(i + 2) == "agree":
            # remove "am"
            toks.pop(i + 1)
            rec.add("I am agree", "I agree", "Use 'I agree' (not 'I am agree').", "grammar", "verb form")
            break

    # --- determiners & number --------------------------------------------
    n = len(toks)
    for i in range(n):
        low = w(i)
        nxt = w(i + 1)
        nxt2 = w(i + 2)
        if low in {"this", "that"} and nxt in PLURAL_NOUNS:
            if nxt not in {"is", "was", "has", "does"}:
                put(i, "these" if low == "this" else "those", "Use 'these/those' with plural nouns.", "grammar", "agreement")
                continue
        if low in {"these", "those"} and nxt in COUNTABLE_NOUNS:
            if nxt2 not in COUNTABLE_NOUNS and nxt2 not in PLURAL_NOUNS:
                put(i + 1, _pluralize(toks[i + 1]), "Use the plural noun after these/those.", "grammar", "agreement")
                continue
        if low == "much" and nxt in PLURAL_NOUNS:
            put(i, "many", "Use 'many' with countable plural nouns.", "grammar", "agreement")
            continue
        if low == "many" and nxt in COUNTABLE_NOUNS:
            if nxt2 not in COUNTABLE_NOUNS and nxt2 not in PLURAL_NOUNS:
                put(i + 1, _pluralize(toks[i + 1]), "Use the plural noun after 'many'.", "grammar", "agreement")
                continue
        if (low in NUMBER_WORDS or (toks[i].isdigit() and int(toks[i]) > 1)):
            if nxt in COUNTABLE_NOUNS:
                if nxt2 not in COUNTABLE_NOUNS and nxt2 not in PLURAL_NOUNS:
                    # "one" is already excluded; number words like "both" included
                    if low not in {"one"}:
                        put(i + 1, _pluralize(toks[i + 1]), "Use the plural noun after a number.", "grammar", "agreement")
                        continue
        if low == "one" and nxt == "of" and nxt2 in DETERMINERS:
            j = i + 3
            if j < n and w(j) in COUNTABLE_NOUNS:
                put(j, _pluralize(toks[j]), "Use the plural noun in 'one of my friends'.", "grammar", "agreement")
                continue

    # --- double comparatives: "more better" -> "better" -------------------
    out = []
    i = 0
    while i < len(toks):
        low = w(i)
        nxt = w(i + 1)
        if low in {"more", "most"} and nxt in COMPARATIVE_FORMS:
            rec.add(
                f"{toks[i]} {toks[i + 1]}", toks[i + 1],
                "Do not use 'more/most' with a word that is already a comparative/superlative.",
                "grammar", "comparative",
            )
            out.append(toks[i + 1])
            i += 2
            continue
        out.append(toks[i])
        i += 1
    toks = out

    return _detokenize(toks)


def correct_grammar_rules(text: str) -> tuple[str, list[dict]]:
    """Apply deterministic syntax rules; return (corrected_text, mistakes)."""
    rec = _Recorder()
    text = _normalize_spacing(text)
    text = _fix_capitalization(text, rec)
    lines_out = []
    for line in text.split("\n"):
        if not line.strip():
            lines_out.append(line)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", line.strip())
        fixed_sentences = [_apply_rules_to_sentence(s, rec) for s in sentences]
        lines_out.append(" ".join(fixed_sentences))
    out = _normalize_spacing("\n".join(lines_out))
    return out, rec.mistakes


# ---------------------------------------------------------------------------
# Neural GEC acceptance (conservative diff filter)
# ---------------------------------------------------------------------------

_WORD_DIFF_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+")


def _diff_words(text: str) -> list[str]:
    return _WORD_DIFF_RE.findall(text or "")


def _strip_apos(w: str) -> str:
    return w.lower().replace("'", "")


_CONTRACTION_FAMILIES = [
    {"don't", "doesn't", "didn't"},
    {"isn't", "aren't", "wasn't", "weren't"},
    {"haven't", "hasn't", "hadn't"},
    {"can't", "couldn't", "won't", "wouldn't", "shouldn't", "mustn't"},
    {"i'm", "you're", "we're", "they're", "he's", "she's", "it's"},
]


def _contraction_equiv(a: str, b: str) -> bool:
    al, bl = a.lower(), b.lower()
    if _strip_apos(al) == _strip_apos(bl):
        return True
    for fam in _CONTRACTION_FAMILIES:
        if al in fam and bl in fam:
            return True
    return False


def _word_edit_allowed(old: str, new: str, sentence_initial: bool) -> bool:
    ol, nl = old.lower(), new.lower()
    if ol == nl:
        return old == new or (sentence_initial and old.capitalize() == new.capitalize())
    if old[:1].isupper() and not sentence_initial:
        return False  # protect names mid-sentence
    if old.isdigit() or new.isdigit():
        return False
    if (ol, nl) in CONFUSABLE_PAIRS:
        return True
    if ol in {"a", "an"} and nl in {"a", "an"}:
        return True
    # Verb inflections: any form of the same base verb.
    for base, forms in FORMS_OF.items():
        pool = forms | {base}
        if ol in pool and nl in pool:
            return True
    # be-forms / aux forms.
    be_set = {"am", "is", "are", "was", "were", "be", "been", "being"}
    if ol in be_set and nl in be_set:
        return True
    # noun singular/plural pairs.
    if nl in PLURAL_TO_SINGULAR.values() or nl in PLURAL_TO_SINGULAR:
        if _pluralize(ol) == nl or _pluralize(nl) == ol:
            return True
    if ol in COUNTABLE_NOUNS and nl == _pluralize(ol):
        return True
    if nl in COUNTABLE_NOUNS and ol == _pluralize(nl):
        return True
    # contractions (missing apostrophe / do-family).
    if _contraction_equiv(ol, nl):
        return True
    # spelling-style repair: old unknown, new known, small edit distance.
    if len(ol) >= 3 and len(nl) >= 3:
        if cm._levenshtein(ol, nl, 2) <= 2:
            new_valid = cm.is_valid_word(nl) or nl in {v.lower() for v in cm.COMMON_MISSPELLINGS.values()} or nl in ALL_BASE_VERBS
            old_valid = cm.is_valid_word(ol)
            if new_valid and (not old_valid or ol in {"lik", "rad"}):
                return True
    return False


def _explain_model_edit(old: str, new: str) -> tuple[str, str]:
    ol, nl = old.lower(), new.lower()
    if (ol, nl) in CONFUSABLE_PAIRS:
        return CONFUSABLE_EXPLANATIONS.get((ol, nl), f"Use '{new}' here."), "confusable word"
    for base, forms in FORMS_OF.items():
        pool = forms | {base}
        if ol in pool and nl in pool:
            if ol in {"am", "is", "are", "was", "were", "be", "been", "being"} or nl in {"am", "is", "are", "was", "were"}:
                return f"Use '{new}' to match the subject/tense.", "subject-verb agreement"
            return f"Use the correct verb form '{new}' here.", "verb form"
    if ol in COUNTABLE_NOUNS or nl in COUNTABLE_NOUNS or nl in PLURAL_NOUNS:
        return f"Use '{new}' to match the number (singular/plural).", "agreement"
    if _contraction_equiv(ol, nl):
        return f"Use the correct contraction '{new}'.", "contraction"
    return f"Spelling/grammar: '{old}' should be '{new}'.", "spelling/grammar"


def _accept_model_edits(before: str, after: str) -> tuple[bool, list[dict], str]:
    """Check whether a model rewrite is safe; return (ok, mistakes, text).

    `text` is the accepted sentence (with original terminal punctuation style).
    """
    a_words = _diff_words(before)
    b_words = _diff_words(after)
    if not b_words or not a_words:
        return False, [], before
    if len(b_words) > max(len(a_words) + 4, int(len(a_words) * 1.5) + 1):
        return False, [], before
    if len(b_words) < max(1, len(a_words) - 3):
        return False, [], before

    matcher = difflib.SequenceMatcher(None, [w.lower() for w in a_words], [w.lower() for w in b_words])
    edits: list[dict] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace":
            if (i2 - i1) != (j2 - j1):
                return False, [], before
            for k in range(i2 - i1):
                old, new = a_words[i1 + k], b_words[j1 + k]
                # Sentence-initial capitalisation only is fine (no mistake).
                if old.lower() == new.lower():
                    continue
                if not _word_edit_allowed(old, new, sentence_initial=(i1 + k) == 0):
                    return False, [], before
                expl, cat = _explain_model_edit(old, new)
                edits.append({
                    "found": old, "corrected": new, "explanation": expl,
                    "type": "grammar", "category": cat,
                })
        elif tag == "delete":
            DELETEABLE_AUX = {
                "am", "is", "are", "was", "were", "be", "been", "being",
                "do", "does", "did", "have", "has", "had",
            }
            for k in range(i1, i2):
                old = a_words[k].lower()
                # Only remove redundant auxiliary verbs. Deleting articles,
                # negations, prepositions or content words changes meaning.
                if old not in DELETEABLE_AUX:
                    return False, [], before
                edits.append({
                    "found": before, "corrected": after,
                    "explanation": f"The word '{a_words[k]}' is not needed here.",
                    "type": "grammar", "category": "word form",
                })
        elif tag == "insert":
            BE_FOR = {("i", "am"), ("he", "is"), ("she", "is"), ("it", "is"),
                      ("you", "are"), ("we", "are"), ("they", "are")}
            INFINITIVE_VERBS = {
                "want", "wants", "wanted", "need", "needs", "needed", "like",
                "likes", "love", "loves", "hate", "hates", "try", "tries",
                "tried", "plan", "plans", "planned", "hope", "hopes", "hoped",
                "wish", "wishes", "start", "starts", "started", "begin",
                "begins", "began", "learn", "learns", "learned", "decide",
                "decides", "decided", "choose", "chooses", "chose", "seem",
                "seems", "expect", "expects", "promise", "promises", "agree",
                "agrees", "offer", "offers", "going", "able", "used", "ought",
            }
            for k in range(j1, j2):
                new = b_words[k].lower()
                if new not in INSERTABLE_WORDS:
                    return False, [], before
                if k == 0 or k >= len(b_words) - 1:
                    # Don't accept a word appended at the end (fragment
                    # completion) or prepended at the start of a sentence.
                    return False, [], before
                nxt = b_words[k + 1].lower()
                nxt2 = b_words[k + 2].lower() if k + 2 < len(b_words) else ""
                prev = b_words[k - 1].lower()
                if new in {"a", "an", "the"}:
                    # Article insertion is only safe before a singular countable
                    # noun, never before a number expression ("page ten").
                    if nxt not in COUNTABLE_NOUNS:
                        return False, [], before
                    if nxt2.isdigit() or nxt2 in NUMBER_WORDS:
                        return False, [], before
                    if new in {"a", "an"} and new != _article_for(nxt):
                        return False, [], before
                elif new in {"am", "is", "are"}:
                    # "He going" -> "He is going": be-support before -ing form.
                    if (prev, new) not in BE_FOR or not nxt.endswith("ing"):
                        return False, [], before
                elif new == "to":
                    if nxt not in ALL_BASE_VERBS or prev not in INFINITIVE_VERBS:
                        return False, [], before
                elif new == "not":
                    if prev not in AUX_FORMS or (
                        nxt not in ALL_BASE_VERBS
                        and nxt not in THIRD_TO_BASE
                        and nxt not in PAST_TO_BASE
                        and not nxt.endswith("ing")
                    ):
                        return False, [], before
                else:
                    return False, [], before
                edits.append({
                    "found": before, "corrected": after,
                    "explanation": f"The word '{b_words[k]}' is missing here.",
                    "type": "grammar", "category": "missing word",
                })
        else:
            return False, [], before

    if not edits:
        return False, [], before
    if len(edits) > max(2, int(round(0.35 * len(a_words)))):
        return False, [], before

    accepted = _reconcile_punctuation(before, after)
    # Ensure word sequence is unchanged from the checked `after` words.
    if [w.lower() for w in _diff_words(accepted)] != [w.lower() for w in b_words]:
        return False, [], before
    # Give sentence-level context for inserted/deleted-word mistakes.
    fixed_edits = []
    for e in edits:
        if e["found"] == before and e["corrected"] == after:
            fixed_edits.append({
                "found": before, "corrected": accepted,
                "explanation": e["explanation"], "type": "grammar",
                "category": e["category"],
            })
        else:
            # preserve case of corrected word as in accepted sentence where possible
            fixed_edits.append(e)
    return True, fixed_edits, accepted


def _reconcile_punctuation(before: str, after: str) -> str:
    """Keep the original terminal punctuation style; drop invented end marks."""
    b = before.rstrip()
    a = after.strip()
    if not a:
        return before
    b_end = b[-1:] if b else ""
    # Strip trailing quote if any to inspect punctuation.
    def split_tail(s: str):
        q = ""
        while s and s[-1:] in {'"', "'", "”", "’"}:
            q = s[-1] + q
            s = s[:-1]
        return s, q

    a_core, a_q = split_tail(a)
    b_core, b_q = split_tail(b)
    if b_core[-1:] not in ".!?":
        # Model invented terminal punctuation on a fragment/line -> remove it.
        a_core = re.sub(r"[.!?]+$", "", a_core)
    else:
        bt = b_core[-1]
        if a_core[-1:] in ".!?" and a_core[-1] != bt:
            a_core = a_core[:-1] + bt
    return (a_core + a_q if a_q else a_core).strip()


def _sentence_spans(text: str):
    """Yield (start, end) char spans covering each sentence line."""
    pos = 0
    for line in text.split("\n"):
        line_start = pos
        stripped = line.strip()
        if stripped:
            for m in re.finditer(r".*?(?:[.!?]+(?=\s|$)|$)", line):
                frag = m.group(0)
                if not frag or not frag.strip():
                    continue
                start = line_start + m.start()
                end = line_start + m.end()
                yield start, end
        pos += len(line) + 1


def apply_gec_model(text: str, use_semantic_guard: bool = True) -> tuple[str, list[dict], dict]:
    """Run the local neural GEC proposer with conservative acceptance."""
    meta = {"enabled": False, "proposals": 0, "applied": 0, "time_ms": 0.0}
    try:
        import gec_model
    except Exception:
        return text, [], meta
    if not gec_model.enabled():
        return text, [], meta
    meta["enabled"] = True
    started = time.perf_counter()

    try:
        import semantic_model
    except Exception:
        semantic_model = None

    out_lines: list[str] = []
    mistakes: list[dict] = []
    seen: set[tuple[str, str]] = set()

    for line in text.split("\n"):
        if not line.strip():
            out_lines.append(line)
            continue
        # Process sentence chunks of this line.
        parts = re.split(r"(?<=[.!?])\s+", line.strip())
        new_parts = []
        for sentence in parts:
            if not sentence.strip() or len(_diff_words(sentence)) < 2:
                new_parts.append(sentence)
                continue
            proposal = gec_model.propose_correction(sentence)
            if not proposal or proposal.strip() == sentence.strip():
                new_parts.append(sentence)
                continue
            meta["proposals"] += 1
            ok, edits, accepted = _accept_model_edits(sentence, proposal)
            if ok:
                if use_semantic_guard and semantic_model is not None and semantic_model.available():
                    score = semantic_model.similarity(sentence, accepted)
                    if score is not None and score < 0.62:
                        ok = False
                if ok:
                    meta["applied"] += 1
                    new_parts.append(accepted)
                    for e in edits:
                        key = (e["found"].lower(), e["corrected"].lower())
                        if key not in seen:
                            seen.add(key)
                            mistakes.append(e)
                    continue
            new_parts.append(sentence)
        out_lines.append(" ".join(new_parts))

    meta["time_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return "\n".join(out_lines), mistakes, meta


def correct_grammar(text: str, use_model: bool | None = None, use_semantic_guard: bool = True) -> tuple[str, list[dict], dict]:
    """Run syntax rules and (unless disabled) the local neural GEC model."""
    rules_text, rule_mistakes = correct_grammar_rules(text)
    if use_model is None:
        use_model = os.getenv("LEXI_GRAMMAR_MODEL", "auto").strip().lower() not in {
            "0", "false", "no", "off", "never",
        }
    model_meta = {"enabled": False, "proposals": 0, "applied": 0, "time_ms": 0.0}
    model_mistakes: list[dict] = []
    final_text = rules_text
    if use_model:
        final_text, model_mistakes, model_meta = apply_gec_model(rules_text, use_semantic_guard=use_semantic_guard)
        final_text = _normalize_spacing(final_text)
    meta = {"rules": rule_mistakes.__len__(), "model": model_meta}
    return final_text, rule_mistakes + model_mistakes, meta
