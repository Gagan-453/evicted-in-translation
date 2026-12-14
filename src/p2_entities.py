"""Entity alignment for the Phase 2 entity-copy task.

For a Belebele passage (built from FLORES sentences) we:
  1. locate the passage's FLORES sentences in every language (substring match against FLORES+),
  2. pick English named-entity candidates: capitalized, not sentence-initial, alphabetic, >=4 chars,
     occurring exactly once in the English passage (and nowhere in the distractor passages),
  3. in each Indic language, transliterate the *parallel sentence* to Latin and find the whitespace word
     whose consonant skeleton best matches the English entity (prefix match tolerates case suffixes),
  4. accept only if the best match is confident and clearly better than the runner-up.
The gold answer in each language is the whole whitespace word (punctuation stripped), which is what the
cloze prompt blanks out.
"""
import difflib
import re
import unicodedata

from indic_transliteration import sanscript

SCRIPT = {"hin_Deva": sanscript.DEVANAGARI, "ben_Beng": sanscript.BENGALI, "tam_Taml": sanscript.TAMIL,
          "tel_Telu": sanscript.TELUGU, "mal_Mlym": sanscript.MALAYALAM}
PUNCT = "\"'“”‘’.,;:!?()[]{}«»—–-।॥"
STOP = {"The", "This", "That", "These", "There", "They", "When", "While", "However", "Although", "After",
        "Before", "During", "Some", "Many", "Most", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
        "Saturday", "Sunday", "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December", "English"}


def strip_punct(w):
    return w.strip(PUNCT + " ‌‍")


def skeleton(s):
    """Lowercase Latin consonant skeleton with voicing/aspiration/length collapsed (Tamil script does not
    mark voicing; transliterations of English names vary in vowels)."""
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if c.isalpha() and not unicodedata.combining(c))
    for a, b in (("ph", "f"), ("th", "t"), ("dh", "t"), ("kh", "k"), ("gh", "k"), ("bh", "p"), ("ch", "c"),
                 ("sh", "s"), ("zh", "l"), ("g", "k"), ("d", "t"), ("b", "p"), ("j", "c"), ("v", "w"),
                 ("z", "s"), ("q", "k"), ("x", "ks"), ("y", "i"), ("f", "p")):
        s = s.replace(a, b)
    return re.sub(r"[aeiou]", "", s)


def translit(word, lang):
    return sanscript.transliterate(word, SCRIPT[lang], sanscript.IAST)


def similarity(entity, word, lang):
    e = skeleton(entity)
    w = skeleton(translit(word, lang))
    if len(e) < 3 or not w:
        return 0.0
    # compare against prefixes of the Indic word (case suffixes follow the name)
    best = 0.0
    for L in range(len(e), min(len(w), len(e) + 2) + 1):
        best = max(best, difflib.SequenceMatcher(None, e, w[:L]).ratio())
    return best


def english_candidates(sentences_en, passage_en, distractor_text_en):
    """[(sentence_idx, entity)] for capitalized, non-initial, unique words."""
    out = []
    for si, s in enumerate(sentences_en):
        words = s.split()
        for i, w in enumerate(words[1:], 1):
            c = strip_punct(w)
            if (len(c) >= 4 and c[0].isupper() and c.isalpha() and c not in STOP
                    and len(re.findall(rf"\b{re.escape(c)}\b", passage_en)) == 1
                    and not re.search(rf"\b{re.escape(c)}\b", distractor_text_en)):
                out.append((si, c))
    return out


def align(entity, sentence, lang, min_sim=0.8, margin=0.15):
    scored = sorted(((similarity(entity, w, lang), strip_punct(w)) for w in sentence.split()), reverse=True)
    scored = [x for x in scored if x[1]]
    if not scored or scored[0][0] < min_sim:
        return None, scored[:3]
    if len(scored) > 1 and scored[1][0] > scored[0][0] - margin and scored[1][1] != scored[0][1]:
        return None, scored[:3]
    return scored[0][1], scored[:3]
