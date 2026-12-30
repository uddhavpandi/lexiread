"""Dataset-trained spelling / letter-reversal correction model.

Dataset : WORDS — a frequency-ordered list of common English words
          (school/notes vocabulary a dyslexia learner is likely to write).
Training: at import time we synthesise corrupted spellings from the dataset
          (letter reversals b<->d, p<->q, n<->u, m<->w, s<->z, missing
          letters, swapped neighbours, single-letter substitutions) and learn
          (a) which correct word each corruption maps to, and
          (b) how often each confusion pair occurs.
Inference: an unknown word is corrected by combining the trained corruption
          map with edit-distance-1 candidates from the dataset, ranked by
          confusion frequency and word frequency (earlier = more common).

This runs after the local ONNX handwriting reader (handwriting_local.py) and
is also used to restore spaces the OCR may have dropped. The frequency-ordered
lexicon (resources/dictionaries/english_words.txt, ~47k words) plus a large
standard-English guard dictionary (resources/dictionaries/english_dictionary.txt,
~360k words) keep valid words such as "books", "fox", "viewer" or technical
terms unchanged.
"""
import os
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

# Frequency-ordered dataset of common English words.
WORDS = (
    "the of and a to in is it you that he was for on are as with his they i "
    "at be this have from or one had by word but not what all were we when your can said "
    "there use an each which she do how their if will up other about out many then them these so "
    "some her would make like him into time has look two more write go see number no way could people "
    "my than first water been call who oil its now find long down day did get come made may part "
    "over new sound take only little work know place year live me back give most very after thing our "
    "just name good sentence man think say great where help through much before line right too mean old any "
    "same tell boy follow came want show also around form three small set put end does another well large must "
    "big even such because turn here why ask went men read need land different home us move try kind hand picture "
    "again change off play spell air away animal house point page letter mother answer found study still learn should "
    "world high every near add food between own below country plant last school father keep tree never start city "
    "earth eye light thought head under story saw left few while along might close something seem next hard open example "
    "begin life always those both paper together got group often run dog horse cat bird fish sun moon star rain snow "
    "book read writing word words sentence friend family baby body happy school teacher student class lesson question "
    "morning night today tomorrow yesterday week month book page pencil paper desk chair room home family mother father "
    "sister brother baby child children people body hand head eye ear nose mouth tooth foot leg arm finger "
    "big small long short tall high low hot cold warm happy sad angry tired hungry thirsty good bad fast slow "
    "red blue green yellow black white brown orange pink purple "
    "one two three four five six seven eight nine ten eleven twelve first second third "
    "go went gone come came see saw look looked make made take took give gave find found tell told work worked "
    "call called try tried ask asked need needed feel felt become became leave left put mean meant keep kept "
    "let begin began seem seemed help helped talk talked turn turned start started show showed hear heard play played "
    "run ran move moved live lived believe believed hold held bring brought happen happened write wrote provide provided "
    "sit sat stand stood lose lost pay paid meet met include included continue continued set learn learned change changed "
    "lead led understand understood watch watched follow followed stop stopped create created speak spoke allow allowed add added "
    "spend spent grow grew open opened walk walked win won offer offered remember remembered love loved consider considered "
    "appear appeared buy bought wait waited serve served die died send sent expect expected build built stay stayed fall fell "
    "cut reached reached kill killed remain remained baby body school pupil lesson teacher notebook homework reading writing "
    "english maths science history geography computer drawing music sports picture story village river mountain garden flower tree "
    "leaf leaves seeds plant plants grow growing sunlight water air earth energy food animals birds insects fish cat dog "
    "horse cow sheep goat hen duck frog snake lion tiger elephant monkey "
    "morning evening night today tomorrow yesterday week month year season spring summer autumn winter "
    "doctor nurse farmer driver cook singer player writer reader "
    "happy sad angry tired hungry thirsty hot cold warm cool soft hard rough smooth heavy light strong weak "
    "beautiful pretty clean dirty safe careful quiet loud careful quickly slowly finally really very quite "
    "because when where which who what why how "
    "about above across after again against along among around before behind below between beside beyond during "
    "inside into like near off on onto out over through to under until up upon with within without "
    "and but or nor for so yet "
    "able about above across act add afraid after again age ago agree air all along already also although always "
    "among amount ancient anger animal answer angry arrive art ask asleep autumn away "
    "baby back bad ball band bank base basic behind believe bell below beside best better between big bird birth bit "
    "black block blood blow blue boat body bone book born borrow both bottom box boy bread break bright bring "
    "broad broken brother brown build busy but buy by "
    "call calm came camp can canal cap capital captain car card care carry case cat catch caught cause cell cent "
    "centre certain chain chair chance change character charge chart chase cheap check cheese chest chicken chief child "
    "choice choose church circle city claim class clean clear climb clock close cloth cloud coach coast coat cold "
    "collect colour come company compare complete condition consider consonant contain continent continue cook cool copy corn "
    "correct cost cotton could count course cover cow create crop cross crowd cry current cut "
    "dance danger dark day dead deal dear death decide decimal deep deer degree describe desert design determine "
    "develop dictionary die differ difficult direct discuss distant divide doctor does dog dollar done door double down "
    "draw dream dress drink drive drop dry duck during "
    "each early earth ease east easy eat edge effect egg eight either electric element else end enemy energy "
    "engine english enough enter equal equation especially even evening event ever every exactly example except excite "
    "exercise expect experiment explain express eye "
    "face fact fair fall family famous farm fast father fear feel feet fell felt few field fig fight figure fill "
    "final find fine finger finish fire first fish fit five flat floor flow fly follow food foot for force "
    "forest form found fraction free fresh friend front full fun "
    "game garden gas gather general gentle girl give glad glass go gold gone good gone got government grass "
    "gray great green grew ground group grow guess guide gun "
    "hair half hand happen happy hard has hat have he head hear heart heat heavy held help her here high "
    "hill him his history hit hold hole home hope horse hot hour house how huge human hundred hunt hurry "
    "ice idea imagine inch include indicate industry insect interest invent iron island it "
    "job join joy jump just "
    "keep key kill kind king kitchen knew know "
    "lady lake land language large last late laugh law lay lead learn leave led left leg length less let "
    "letter level lie life lift light like line liquid list listen little live locate log lonely long look lost "
    "lot loud love low "
    "machine made magnet main major make man many map march mark market master material matter may me mean "
    "measure meet melody men metal method middle might mile milk mill mind mine minute miss mix modern molecule "
    "moment money month moon more morning most mother motion mount mouse mouth move much multiply music must "
    "name nation natural near necessary neck need neighbour never new next night no noise noon nor north nose note "
    "noun now number "
    "object observe occur ocean of off offer office often oil old on once one only open operate opposite "
    "or organ original other our out over own oxygen "
    "page pair paper paragraph parent park part particular party pass past path pattern pay people period "
    "perhaps person phrase pick picture piece pitch place plain plan plane planet plural poem point poor popular "
    "port pose position possible pound power practice prepare present press pretty print probable problem process produce "
    "product proper property protect proud prove pull push put "
    "quarter queen question quick quiet quite quotient "
    "race radio rail rain raise ran range rather reach read ready real reason receive recent record red region "
    "remember repeat reply represent rest result rich ride right ring rise river road rock roll room round row "
    "rub rule run "
    "safe said sail same sand save saw say scale school science score sea search season seat second section see "
    "seed seem segment select self sell send sense sent sentence separate serve set settle seven several shape share "
    "sharp she sheet shell shine ship shoe shop shore short should shout show side sight sign silent silver similar "
    "simple since sing single sister sit six size skill skin sleep slip slow small smell smile snow soft soil "
    "soldier solution solve some son song soon sound south space speak special speed spell spot spread spring square "
    "stand star state station stay steam steel step stick still stone stood stop store story straight strange "
    "stream street string strong student study subject substance subtract success such suddenly suffix sugar suggest suit "
    "summer sun supply support surface surprise swim syllable symbol system "
    "table tail take talk tall teach team tell temperature ten term test than thank that the their them then "
    "there these they thick thin thing think third this those though thought thousand three through throw thus tie "
    "time tiny tire to together told tone tool top total touch toward town track trade train travel tree "
    "triangle tribe trick trip trouble truck true tube turn two type "
    "under unit until up upon us use usual "
    "valley value vary verb view village visit voice vowel "
    "wait walk wall want war warm was wash wave way we wear weather week weight well went were west "
    "wet wheel when where which while white who whole whose why wide wife wild will win window wing winter "
    "wire wish with woman women wonder wood word work world would write written wrong "
    "yard year yellow yes yet you young your "
    "zero zone zoo "
    # Extra everyday vocabulary (inflections + classroom nouns) so valid words
    # are never "corrected" by mistake.
    "goes going gone sat mat rug cup bus lunch break breakfast dinner happy holidays "
    "reads reading learns learning writes writing plays playing sings singing dances dancing "
    "runs running jumps jumping swims swimming eats eating drinks drinking sleeps sleeping "
    "wakes waking cooks cooking cleans cleaning washes washing watches watching listens listening "
    "speaks speaking talks talking walks walking sits sitting stands standing looks looking "
    "makes making takes taking gives giving finds finding tells telling works working calls calling "
    "tries trying asks asking needs needing feels feeling helps helping turns turning starts starting "
    "shows showing hears hearing moves moving lives living believes believing holds holding brings bringing "
    "happens happening provides providing stands understood watched followed stopped created spoke allowed "
    "added spends spending grows growing opens opening wins winning offers offering remembers remembering "
    "loves loving appears appearing buys buying waits waiting serves serving sends sending expects expecting "
    "builds building stays staying falls falling reaches reaching remains remaining "
    "eyes ears teeth tooth feet legs arms fingers hands heads bodies babies classes buses boxes wishes "
    "watches dishes lunches games stories families schools teachers students friends gardens flowers trees "
    "leaves rivers mountains villages pencils notebooks lessons questions pictures computers science english "
    "morning evening yesterday tomorrow week months seasons spring summer autumn winter "
    "sunny rainy snowy windy cloudy "
    "quickly slowly carefully quietly loudly finally really often always sometimes never "
    "because through enough thought bought brought fought caught taught sold told held kept left felt met "
    "began became came chose drove drank ate fell forgot got grew knew flew rode rang sang sank sat "
    "slept spoke spent stood swam took taught tore thought threw understood woke wore won wrote "
    "children women men people teeth feet geese mice "
    "dear near clear hear fear year bear wear care"
).split()

WORDS = list(dict.fromkeys(WORDS))  # de-duplicate, keep first (most frequent) rank
WORDSET = set(WORDS)
RANK = {w: i for i, w in enumerate(WORDS)}

# Common misspellings / missing-apostrophe forms corrected before the general
# spelling model runs. They stay in the big frequency/dictionary files, so
# is_valid_word() explicitly rejects them (see below).
COMMON_MISSPELLINGS = {
    "definately": "definitely", "definetly": "definitely", "definitly": "definitely",
    "definate": "definite",
    "recieve": "receive", "recieved": "received", "seperate": "separate",
    "seperated": "separated", "occured": "occurred", "occuring": "occurring",
    "untill": "until", "alot": "a lot", "wierd": "weird", "thier": "their",
    "teh": "the", "adn": "and", "becuase": "because", "beacuse": "because",
    "freind": "friend", "beleive": "believe", "tommorow": "tomorrow",
    "tomorow": "tomorrow", "accomodate": "accommodate", "acheive": "achieve",
    "arguement": "argument", "calender": "calendar", "cemetary": "cemetery",
    "changable": "changeable", "collegue": "colleague", "comming": "coming",
    "commitee": "committee", "concious": "conscious", "curiousity": "curiosity",
    "embarass": "embarrass", "enviroment": "environment", "existance": "existence",
    "foriegn": "foreign", "goverment": "government", "grammer": "grammar",
    "happend": "happened", "hieght": "height", "humourous": "humorous",
    "independant": "independent", "knowlege": "knowledge", "libary": "library",
    "lisence": "license", "maintainance": "maintenance", "millenium": "millennium",
    "neccessary": "necessary", "neice": "niece", "noticable": "noticeable",
    "occassion": "occasion", "occurence": "occurrence", "persistant": "persistent",
    "posession": "possession", "prefered": "preferred", "priviledge": "privilege",
    "publically": "publicly", "realy": "really", "refered": "referred",
    "relevent": "relevant", "religous": "religious", "remeber": "remember",
    "resistence": "resistance", "succesful": "successful", "supercede": "supersede",
    "suprise": "surprise", "tendancy": "tendency", "truely": "truly",
    "unfortunatly": "unfortunately", "vaccum": "vacuum", "wich": "which",
    "writting": "writing", "becaus": "because", "beutiful": "beautiful",
    "beatiful": "beautiful", "buisness": "business", "diffrent": "different",
    "differant": "different", "excellentt": "excellent", "familly": "family",
    "finaly": "finally", "gratefull": "grateful", "hobbys": "hobbies",
    "intresting": "interesting", "intersting": "interesting", "lonly": "lonely",
    "mornin": "morning", "nothin": "nothing", "oppurtunity": "opportunity",
    "playgroud": "playground", "quesion": "question", "queston": "question",
    "scince": "science", "sience": "science", "somthing": "something",
    "sumthing": "something", "techer": "teacher", "taecher": "teacher",
    "thnk": "think", "togather": "together", "togther": "together",
    "verry": "very", "wanna": "wanna", "wat": "what", "whta": "what",
    "yestarday": "yesterday", "yesterdy": "yesterday", "yuor": "your",
    "yoru": "your", "youre": "you're", "theyre": "they're",
    "dont": "don't", "cant": "can't", "wont": "won't", "didnt": "didn't",
    "doesnt": "doesn't", "isnt": "isn't", "arent": "aren't", "wasnt": "wasn't",
    "werent": "weren't", "hasnt": "hasn't", "havent": "haven't", "hadnt": "hadn't",
    "shouldnt": "shouldn't", "wouldnt": "wouldn't", "couldnt": "couldn't",
    "weve": "we've", "youve": "you've", "theyve": "they've",
    "couldve": "could've", "wouldve": "would've", "shouldve": "should've",
    "im": "I'm", "ive": "I've", "thats": "that's", "whats": "what's",
    "hes": "he's", "shes": "she's", "wheres": "where's", "theres": "there's",
    "heres": "here's", "whos": "who's",
}
# Remove no-op entries (e.g. "wanna" -> "wanna" is intentionally left alone).
COMMON_MISSPELLINGS = {k: v for k, v in COMMON_MISSPELLINGS.items() if k != v}

# Dictionary files:
#  - english_words.txt      : ~47k frequency-ordered English words (rank = frequency)
#  - english_dictionary.txt : ~360k standard English words (guard for long words)
_DICT_DIR = Path(__file__).resolve().parent.parent / "resources" / "dictionaries"
_FREQ_PATH = Path(os.getenv("LEXI_WORDLIST", _DICT_DIR / "english_words.txt"))
_LARGE_DICT_PATH = Path(os.getenv("LEXI_DICTIONARY", _DICT_DIR / "english_dictionary.txt"))
_SYSTEM_DICT = Path("/usr/share/dict/words")

# Words up to this frequency rank (~13.6k, frequency count >= ~1500) are
# trusted as valid even when short. Rare short words (e.g. "rad", "hols") are
# deliberately not trusted so learner misspellings still get corrected; all
# longer words (>= 5 letters) are trusted from the large standard dictionary.
COMMON_VALID_RANK = 13600


@lru_cache(maxsize=1)
def _load_freq() -> tuple[tuple[str, ...], dict[str, int]]:
    words: list[str] = []
    seen: set[str] = set()
    if _FREQ_PATH.is_file():
        try:
            for line in _FREQ_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
                w = line.strip().lower()
                if w.isascii() and w.isalpha() and w not in seen:
                    seen.add(w)
                    words.append(w)
        except Exception:
            pass
    if not words:
        words = list(WORDS)
        seen = set(words)
    else:
        # Ensure the curated learner vocabulary is present too.
        for w in WORDS:
            if w not in seen:
                seen.add(w)
                words.append(w)
    return tuple(words), {w: i for i, w in enumerate(words)}


FREQ_WORDS, FREQ_RANK = _load_freq()
FREQ_SET = frozenset(FREQ_WORDS)
# Candidate vocabulary for spelling correction (curated misspellings are never
# valid correction targets).
LEXICON = frozenset(
    w for w in (FREQ_SET | WORDSET) if w not in COMMON_MISSPELLINGS
)


@lru_cache(maxsize=1)
def _large_dict() -> frozenset[str]:
    words: set[str] = set()
    for candidate in (_LARGE_DICT_PATH, _SYSTEM_DICT):
        if candidate and Path(candidate).is_file():
            try:
                for line in Path(candidate).read_text(encoding="utf-8", errors="ignore").splitlines():
                    w = line.strip().lower()
                    if w.isascii() and w.isalpha() and len(w) >= 5:
                        words.add(w)
            except Exception:
                pass
            if words:
                break
    return frozenset(words)


def _valid_words() -> frozenset[str]:
    """All guarded valid words (used by restore_spaces / documentation)."""
    return frozenset(set(_large_dict()) | set(FREQ_WORDS[:COMMON_VALID_RANK]) | WORDSET)


VALID_WORDS = _valid_words()

_SUFFIXES = ("s", "es", "ed", "ing", "er", "est", "ly", "d")


def _base_valid(low: str) -> bool:
    if low in COMMON_MISSPELLINGS:
        return False
    if low in WORDSET:
        return True
    rank = FREQ_RANK.get(low)
    if rank is not None and rank < COMMON_VALID_RANK:
        return True
    if len(low) >= 5 and low in _large_dict():
        return True
    return False


def is_valid_word(low: str) -> bool:
    """True for known English words and their regular inflections.

    Protects real words (including technical terms, inflections and words
    missing from the frequency list such as 'viewer') from being wrongly
    'corrected', while keeping common misspellings correctable.
    """
    if low in COMMON_MISSPELLINGS:
        return False
    if _base_valid(low):
        return True
    for suffix in _SUFFIXES:
        if low.endswith(suffix) and len(low) > len(suffix) + 2:
            stem = low[: -len(suffix)]
            if _base_valid(stem):
                return True
            if len(stem) > 2 and stem[-1] == stem[-2] and _base_valid(stem[:-1]):
                return True  # running -> run
            if stem.endswith("i") and _base_valid(stem[:-1] + "y"):
                return True  # happily -> happy
    return False


def _is_adjacent_swap(a: str, b: str) -> bool:
    if len(a) != len(b):
        return False
    diffs = [i for i in range(len(a)) if a[i] != b[i]]
    if len(diffs) != 2 or diffs[1] != diffs[0] + 1:
        return False
    i, j = diffs
    return a[i] == b[j] and a[j] == b[i]


def _is_reversal_only(a: str, b: str) -> bool:
    if len(a) != len(b):
        return False
    diffs = [(x, y) for x, y in zip(a, b) if x != y]
    return len(diffs) == 1 and tuple(sorted(diffs[0])) in [
        tuple(sorted(p)) for p in REVERSAL_PAIRS
    ]

REVERSAL_PAIRS = [("b", "d"), ("p", "q"), ("n", "u"), ("m", "w"), ("s", "z")]
SWAP = {}
for _a, _b in REVERSAL_PAIRS:
    SWAP[_a], SWAP[_b] = _b, _a


def _reversal_variants(word):
    out = []
    for i, ch in enumerate(word):
        if ch in SWAP:
            out.append(word[:i] + SWAP[ch] + word[i + 1:])
    return out


def _train():
    """Learn corrupted -> correct mappings and confusion-pair frequencies."""
    corrupt_map = defaultdict(Counter)
    pair_counts = Counter()
    for word in WORDS:
        for variant in _reversal_variants(word):
            corrupt_map[variant][word] += 3  # reversals are common for our learners
            for a, b in zip(word, variant):
                if a != b:
                    pair_counts[tuple(sorted((a, b)))] += 1
        for i in range(len(word)):  # missing letter
            corrupt_map[word[:i] + word[i + 1:]][word] += 1
        for i in range(len(word) - 1):  # swapped neighbours
            corrupt_map[word[:i] + word[i + 1] + word[i] + word[i + 2:]][word] += 1
    return corrupt_map, pair_counts


CORRUPT_MAP, PAIR_COUNTS = _train()


def _edit1_candidates(word):
    found = set()
    letters = "abcdefghijklmnopqrstuvwxyz"
    for i in range(len(word) + 1):  # insertions
        for c in letters:
            cand = word[:i] + c + word[i:]
            if cand in LEXICON:
                found.add(cand)
    for i in range(len(word)):  # deletions / substitutions
        if word[:i] + word[i + 1:] in LEXICON:
            found.add(word[:i] + word[i + 1:])
        for c in letters:
            cand = word[:i] + c + word[i + 1:]
            if cand in LEXICON and cand != word:
                found.add(cand)
    for i in range(len(word) - 1):  # transpositions
        cand = word[:i] + word[i + 1] + word[i] + word[i + 2:]
        if cand in LEXICON:
            found.add(cand)
    return found


def _explain(found, corrected):
    if len(found) == len(corrected):
        diffs = [(a, b) for a, b in zip(found, corrected) if a != b]
        if len(diffs) == 1 and tuple(sorted(diffs[0])) in [tuple(sorted(p)) for p in REVERSAL_PAIRS]:
            a, b = diffs[0]
            return f"Letter reversal: '{a}' and '{b}' are flipped."
        if len(found) >= 2 and any(
            found[:i] + found[i + 1] + found[i] + found[i + 2:] == corrected
            for i in range(len(found) - 1)
        ):
            return "The letters are in the wrong order."
        return "Spelling mistake."
    if len(corrected) == len(found) + 1:
        return "A letter is missing."
    if len(found) == len(corrected) + 1:
        return "An extra letter was added."
    return "Spelling mistake."


def _levenshtein(a, b, max_dist=2):
    """Edit distance with early exit; returns max_dist+1 if exceeded."""
    if abs(len(a) - len(b)) > max_dist:
        return max_dist + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        row_min = cur[0]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            row_min = min(row_min, cur[-1])
        if row_min > max_dist:
            return max_dist + 1
        prev = cur
    return prev[-1]


@lru_cache(maxsize=4096)
def _edit2_candidate(word):
    """Fallback for two-letter errors (e.g. 'scheel' -> 'school').

    Searches the top ~20k frequency words plus the learner vocabulary for
    words with the same first letter within edit distance 2; prefers the
    smallest distance, then the most common word.
    """
    best, best_key = None, None
    if len(word) < 4:
        return None
    pool = list(FREQ_WORDS[:15000])
    pool_set = set(pool)
    pool.extend(w for w in WORDS if w not in pool_set)
    for cand in pool:
        if cand in COMMON_MISSPELLINGS:
            continue
        if cand[:2] != word[:2] or abs(len(cand) - len(word)) > 1:
            continue
        dist = _levenshtein(word, cand, 2)
        if dist <= 2:
            key = (dist, FREQ_RANK.get(cand, 99999), RANK.get(cand, 99999))
            if best_key is None or key < best_key:
                best, best_key = cand, key
    return best


def correct_word(word):
    """Return (corrected_word, explanation) or (word, '') if already correct/unknown."""
    lowered = word.lower()
    if is_valid_word(lowered) or len(lowered) < 3:
        return word, ""
    scores = Counter()
    for cand, count in CORRUPT_MAP.get(lowered, {}).items():
        scores[cand] += count * 2.0
    for cand in _reversal_variants(lowered):
        if cand in WORDSET or (cand in LEXICON and FREQ_RANK.get(cand, 99999) < COMMON_VALID_RANK):
            # Reversal candidates: only trust genuinely common words (e.g.
            # "rad" -> "rab" must not win because "rab" is a rare token).
            scores[cand] += 3.0
    # Only trust edit-1 suggestions that match typical handwriting/learner
    # slips: a missing or extra letter, adjacent swap, or letter reversal.
    # Arbitrary same-length substitutions corrupt real words/names (Rev->Red).
    for cand in _edit1_candidates(lowered):
        ok = (
            len(cand) == len(lowered) + 1
            or len(cand) == len(lowered) - 1
            or _is_adjacent_swap(lowered, cand)
            or _is_reversal_only(lowered, cand)
        )
        if not ok or len(cand) < 3:
            continue
        rank = FREQ_RANK.get(cand, 99999)
        # Very short misspellings ("lik", "rad") only map to common words;
        # rare tokens like "revs" must not "fix" abbreviations like "Rev.".
        if len(lowered) <= 3 and rank >= 6000:
            continue
        # Prefer everyday words strongly over obscure lexicon entries.
        if rank < 3000:
            scores[cand] += 2.5
        elif rank < 10000:
            scores[cand] += 2.0
        elif rank < 20000:
            scores[cand] += 1.5
        else:
            scores[cand] += 1.0
    if not scores:
        # Two-edit fallback only for longer words; short tokens like "Rev" are
        # usually abbreviations/names and get corrupted by fuzzy matching.
        if len(lowered) < 4:
            return word, ""
        best2 = _edit2_candidate(lowered)
        if best2 is None:
            return word, ""
        corrected = best2.capitalize() if word[:1].isupper() else best2
        return corrected, _explain(lowered, best2)

    # Rank: trained score, then shared prefix (keeps first letters steady),
    # then common words (low rank = more common).
    def _prefix_len(a, b):
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    best, best_score = max(
        scores.items(),
        key=lambda kv: (
            kv[1],
            _prefix_len(lowered, kv[0]),
            -RANK.get(kv[0], 99999),
            -FREQ_RANK.get(kv[0], 99999),
        ),
    )
    # Guard against over-correcting valid out-of-vocabulary words: a bare
    # edit-distance guess is only trusted when it clearly keeps the word's
    # opening letters (e.g. 'scheel' -> 'school'). Trained corruption matches
    # and true letter reversals always pass.
    if best_score < 2.0 and _prefix_len(lowered, best) < 2:
        remainder = lowered[1:]
        best2 = _edit2_candidate(lowered) if len(remainder) >= 3 else None
        if best2 is None:
            return word, ""
        best = best2
    if best == lowered:
        return word, ""
    corrected = best.capitalize() if word[:1].isupper() else best
    return corrected, _explain(lowered, best)


# Vocabulary trusted for splitting glued OCR words: common frequency words
# (top ~12k) plus the curated learner list. Keeping this tight avoids bogus
# splits from obscure dictionary entries.
_SPLIT_WORDS = frozenset(
    (set(FREQ_WORDS[:12000]) | WORDSET) - set(COMMON_MISSPELLINGS)
)


def _split_glued_token(token: str) -> str | None:
    """Split an OCR-glued token such as 'overthe' into 'over the'."""
    low = token.lower()
    if len(low) < 5 or is_valid_word(low) or low in COMMON_MISSPELLINGS:
        return None
    n = len(low)
    # dp[pos] = (score, pieces); fewer pieces is better, common words preferred.
    dp: list[tuple[float, list[str]] | None] = [None] * (n + 1)
    dp[0] = (0.0, [])
    for i in range(1, n + 1):
        for j in range(max(0, i - 24), i):
            state = dp[j]
            if state is None:
                continue
            piece = low[j:i]
            if len(piece) < 2:
                continue
            if piece not in _SPLIT_WORDS:
                continue
            if len(piece) == 2 and piece not in WORDSET and FREQ_RANK.get(piece, 99999) >= 3000:
                continue
            # Prefer common vocabulary and fewer pieces.
            rank = FREQ_RANK.get(piece, 99999)
            piece_cost = 1.0 + (0.0 if piece in RANK or rank < 5000 else 1.2)
            candidate = (state[0] + piece_cost, state[1] + [piece])
            if dp[i] is None or candidate[0] < dp[i][0]:
                dp[i] = candidate
    result = dp[n]
    if result is None or len(result[1]) < 2 or len(result[1]) > 3:
        return None
    pieces = result[1]
    # Require at least one common word so rare dictionary words do not create
    # bogus splits (e.g. "Ilile" -> "I lile").
    if not any(p in RANK or FREQ_RANK.get(p, 99999) < 8000 for p in pieces):
        return None
    if token.isupper():
        pieces = [p.upper() for p in pieces]
    elif token[0].isupper():
        pieces = [pieces[0].capitalize()] + pieces[1:]
    return " ".join(pieces)


def restore_spaces(text: str) -> str:
    """Re-insert spaces the OCR fallback may have dropped (no other change)."""
    def repl(match):
        token = match.group(0)
        split = _split_glued_token(token)
        return split if split else token

    return re.sub(r"[A-Za-z]{4,}", repl, text)


def _apply_common_misspelling(token: str) -> str | None:
    """Correct a curated common misspelling, preserving case."""
    low = token.lower()
    fix = COMMON_MISSPELLINGS.get(low)
    if not fix:
        return None
    if fix == fix.upper() or low in {"im", "ive"}:
        return fix  # I'm / I've always use capital I
    if token.isupper():
        return fix.upper()
    if token[:1].isupper():
        return fix[:1].upper() + fix[1:]
    return fix


_WORD_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def correct_text(text):
    """Correct spelling in `text`; return (corrected_text, mistakes list).

    Handles curated common misspellings and missing apostrophes first, then
    unknown words via the trained confusion/edit-distance model. Contractions
    ("don't", "couldn't") are kept intact as single tokens.
    """
    mistakes, seen = [], set()

    def repl(match):
        original = match.group(0)
        low = original.lower()
        # Contraction token: verify the base before the apostrophe is valid;
        # leave contractions untouched (grammar rules handle apostrophes).
        base_fix = _apply_common_misspelling(original)
        if base_fix is not None:
            if base_fix != original and low not in seen:
                seen.add(low)
                explanation = (
                    "Missing apostrophe." if "'" in base_fix and "'" not in original
                    else "Common misspelling."
                )
                mistakes.append({
                    "found": original,
                    "corrected": base_fix,
                    "explanation": explanation,
                    "type": "spelling",
                })
            return base_fix
        if "'" in original:
            return original
        corrected, why = correct_word(original)
        if corrected != original and low not in seen:
            seen.add(low)
            mistakes.append({
                "found": original,
                "corrected": corrected,
                "explanation": why,
                "type": "spelling",
            })
        return corrected

    corrected_text = _WORD_TOKEN_RE.sub(repl, text)
    return corrected_text, mistakes
