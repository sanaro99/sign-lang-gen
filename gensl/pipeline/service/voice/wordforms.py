"""Fallbacks for gloss words the sign library has no clip for, before Bruce fingerspells them.

The translator mostly writes base-form glosses (QUICK, CHILD, WALK), but English forms still leak through
(QUICKLY, CHILDREN, WALKING), and some English words are signed with another word's sign in ASL (BEAUTIFUL and
PRETTY are one sign; so are PROBABLY and MAYBE). Spelling such a word letter by letter reads as English, so the
player tries these first and plays the related sign, marked as an approximation in the handoff.

Two tables, both used only when the word itself has no clip and the target does:
  SAME_SIGN  words ASL signs with another gloss's sign (checked against ASL dictionaries; kept small on purpose:
             a wrong entry changes meaning, so only clear one-sign pairs belong here).
  base_forms rule-based English endings: -LY, plural -S/-ES/-IES, -ING, -ED. Words that only look inflected
             (NEWS, EVENING, NEED) are listed in NOT_INFLECTED.
"""
from __future__ import annotations

# word -> glosses to try, in order. Targets may come from any source (e.g. Studio Galt's raw takes add PARENTS,
# SPORTS, ALL-RIGHT); an entry whose targets are all absent does nothing.
SAME_SIGN: dict[str, tuple[str, ...]] = {
    "BEAUTIFUL": ("PRETTY",),
    "PROBABLY": ("MAYBE",),
    "PERHAPS": ("MAYBE",),
    "MIGHT": ("MAYBE",),
    "DON'T": ("NOT",),
    "DONT": ("NOT",),
    "DOESN'T": ("NOT",),
    "DIDN'T": ("NOT",),
    "ISN'T": ("NOT",),
    "AREN'T": ("NOT",),
    "WASN'T": ("NOT",),
    "CAN'T": ("CANNOT",),
    "CANT": ("CANNOT",),
    "THANKS": ("THANK-YOU",),
    "THANK": ("THANK-YOU",),
    "OKAY": ("OK", "ALL-RIGHT"),
    "ALRIGHT": ("ALL-RIGHT", "OK"),
    "PARENT": ("PARENTS",),
    "SPORT": ("SPORTS",),
    "PHOTO": ("PICTURE", "PHOTOGRAPH"),
    "PHOTOGRAPH": ("PICTURE",),
    "MOM": ("MOTHER",),
    "MOMMY": ("MOM", "MOTHER"),
    "DAD": ("FATHER",),
    "DADDY": ("DAD", "FATHER"),
    "KIDS": ("KID", "CHILDREN"),
    "TV": ("TELEVISION",),
    "TELEVISION": ("TV",),
    "CERTAIN": ("SURE",),
    "CERTAINLY": ("SURE",),
    "DIFFERENCE": ("DIFFERENT",),
    "AUTUMN": ("FALL-AUTUMN",),
    "LOOK": ("LOOK-AT",),
    # DO, DOES and DID are one sign in ASL (both hands, palms down, moving side to side); Studio Galt recorded it
    # under DID. Raw takes named Do have no glove data.
    "DO": ("DID",),
    "DO-DO": ("DID",),
    "DOES": ("DID",),
    "DOING": ("DID",),
    # short -ING forms the endings rule leaves alone (it needs 6+ letters so USING never becomes US)
    "GOING": ("GO",),
    "USING": ("USE",),
}

# Words that end like an inflected form but are not one (or whose "base" is a different sign).
NOT_INFLECTED = {
    # -S
    "NEWS", "THIS", "HIS", "HERS", "ITS", "IS", "WAS", "HAS", "US", "YES", "LESS", "ALWAYS", "PERHAPS", "SERIES",
    "BUS", "PLUS", "THUS", "GAS", "CLASS", "GLASS", "GRASS", "BOSS", "LOSS", "MISS", "KISS", "DRESS", "PRESS",
    "PROCESS", "SUCCESS", "BUSINESS", "STATUS", "FOCUS", "BONUS", "VIRUS", "CAMPUS", "CHAOS", "MEANS", "GOODS",
    "OTHERS", "POLITICS", "PHYSICS", "MATHEMATICS", "MATHS", "LYRICS", "SCISSORS", "PANTS", "JEANS",
    "GLASSES", "THANKS", "CHRISTMAS", "TEXAS", "PARIS", "ILLINOIS", "KANSAS", "ARKANSAS", "AIDS",
    # -ING
    "THING", "NOTHING", "SOMETHING", "ANYTHING", "EVERYTHING", "MORNING", "EVENING", "MEETING", "CEILING",
    "WEDDING", "PUDDING", "DURING", "KING", "SING", "RING", "WING", "STRING", "SPRING", "BRING", "SWING", "STING",
    "CLOTHING", "BEING", "DARLING", "SIBLING", "LIGHTNING", "STERLING", "SHILLING",
    "VIKING", "BEIJING", "PADDING", "STUFFING", "HEARING",
    # -ED
    "NEED", "SEED", "FEED", "SPEED", "BLEED", "BREED", "WEED", "INDEED", "BED", "RED", "SHED", "TED", "FED", "LED",
    "WED", "HUNDRED", "NAKED", "WICKED", "SACRED", "BELOVED", "RAGGED", "TIRED",
    # -LY
    "ONLY", "EARLY", "FAMILY", "REALLY", "HOLY", "UGLY", "JULY", "ITALY", "BELLY", "JELLY", "BULLY", "SILLY",
    "LONELY", "LOVELY", "FRIENDLY", "LIKELY", "DAILY", "WEEKLY", "MONTHLY", "YEARLY", "ELDERLY", "SUPPLY",
    "APPLY", "REPLY", "RALLY", "ALLY", "FLY", "BUTTERFLY", "JOLLY", "HOLLY", "SALLY", "KELLY", "EMILY", "LILY",
}


def base_forms(word: str) -> list[str]:
    """Possible base forms of an English-looking gloss word, most likely first (may include non-words; the caller
    keeps only those the library has). Empty for compounds, notation and short words."""
    w = word.upper()
    if not w.isalpha() or len(w) < 4 or w in NOT_INFLECTED:
        return []
    out: list[str] = []
    if w.endswith("LY") and len(w) >= 6:
        stem = w[:-2]
        if w.endswith("ILY"):
            out.append(w[:-3] + "Y")                      # EASILY -> EASY, HAPPILY -> HAPPY
        if w.endswith("ALLY"):
            out.append(w[:-4] + "AL")                     # BASICALLY -> BASICAL (rarely a sign) ...
            out.append(w[:-4])                            # ... BASIC
        if w.endswith("LLY"):
            out.append(w[:-1])                            # FULLY -> FULL
        if w.endswith("BLY") or w.endswith("PLY"):
            out.append(w[:-1] + "E")                      # POSSIBLY -> POSSIBLE, SIMPLY -> SIMPLE
        if w.endswith("ULY"):
            out.append(w[:-2] + "E")                      # TRULY -> TRUE
        out.append(stem)                                  # QUICKLY -> QUICK, SLOWLY -> SLOW
    elif w.endswith("IES") and len(w) >= 5:
        out.append(w[:-3] + "Y")                          # STORIES -> STORY
    elif w.endswith("ES") and len(w) >= 5 and w[-3] in "SXZH":
        out.append(w[:-2])                                # BOXES -> BOX, WATCHES -> WATCH
        out.append(w[:-1])                                # HOUSES -> HOUSE
    elif w.endswith("S") and not w.endswith("SS") and not w.endswith("US") and not w.endswith("IS"):
        out.append(w[:-1])                                # BOOKS -> BOOK, LIKES -> LIKE
    elif w.endswith("ING") and len(w) >= 6:
        stem = w[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "LSZ":
            out.append(stem[:-1])                         # RUNNING -> RUN, STOPPING -> STOP
        out.append(stem)                                  # WALKING -> WALK
        out.append(stem + "E")                            # MAKING -> MAKE
    elif w.endswith("IED") and len(w) >= 5:
        out.append(w[:-3] + "Y")                          # STUDIED -> STUDY
    elif w.endswith("ED") and len(w) >= 5:
        stem = w[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "LSZ":
            out.append(stem[:-1])                         # STOPPED -> STOP
        out.append(stem)                                  # WALKED -> WALK
        out.append(w[:-1])                                # MOVED -> MOVE
    return [b for b in dict.fromkeys(out) if len(b) >= 2 and b != w]


def related_sign(word: str, has) -> tuple[str, str] | None:
    """(gloss, why) for a word with no clip of its own, or None. `has(gloss)` says whether the library has it."""
    w = word.upper()
    for g in SAME_SIGN.get(w, ()):
        if has(g):
            return g, f"no recorded {w}; plays {g}, the same sign in ASL"
    for g in base_forms(w):
        if has(g):
            return g, f"no recorded {w}; plays the sign for {g}"
        if g in SAME_SIGN:
            for h in SAME_SIGN[g]:
                if has(h):
                    return h, f"no recorded {w}; plays {h}, the sign for {g}"
    return None
