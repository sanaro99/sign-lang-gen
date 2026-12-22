"""Fallbacks for gloss words the sign library has no clip for, before Bruce fingerspells them.

The translator mostly writes base-form glosses (QUICK, CHILD, WALK), but English forms still leak through
(QUICKLY, CHILDREN, WALKING), and some English words are signed with another word's sign in ASL (BEAUTIFUL and
PRETTY are one sign; so are PROBABLY and MAYBE). Spelling such a word letter by letter reads as English, so the
player tries these first and plays the related sign, marked as an approximation in the handoff.

All used only when the word itself has no clip and the target does:
  SAME_SIGN  words ASL signs with another gloss's sign (checked against ASL dictionaries; kept small on purpose:
             a wrong entry changes meaning, so only clear one-sign pairs belong here).
  IRREGULAR  English forms no rule finds: TOOK -> TAKE, WOMEN -> WOMAN, HIGHER -> HIGH. ASL does not change the sign
             for tense or number. Nouns and adjectives of the same word family are here too (DEVELOPMENT -> DEVELOP):
             ASL mostly uses one sign for both, or shows the difference in the movement. Left out where the spelling is also another word (LEFT, ROSE, LAY, GROUND).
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
    # The Sign Bank or ASL-LEX 2.0 lists these English words under the sign they point to
    "LOT": ("A-LOT", "MUCH"),
    "POLITICAL": ("POLITICS", "GOVERNMENT"),
    "LOTS": ("A-LOT", "MUCH"),
    "CENTRAL": ("CENTER", "MIDDLE"),
    "FIELD": ("AREA",),
    "QUITE": ("VERY",),
    "WEBSITE": ("INTERNET",),
    "BRITISH": ("ENGLAND",),
    "BOARD": ("BOARD-COMMITEE",),             # the group of people; the studio's own spelling
    "COULDN'T": ("CANNOT",),
    "WON'T": ("REFUSE",),
    "WOULDN'T": ("REFUSE",),
    "HAVEN'T": ("NOT-YET",),
    "YEAH": ("YES",),
    "MAY": ("MAYBE",),                        # like MIGHT; the month is spelled, as names are
    "ORIGINAL": ("START",),
    "ALBUM": ("BOOK",),
    "FOREIGN": ("COUNTRY",),
    "BASE": ("BASIC",),
    "RECORD": ("DOCUMENT",),                  # on record: written down
    "SET": ("ESTABLISH",),                    # set up
    "GROUND": ("DIRT",),                      # Lifeprint: dirt, soil, ground
    "BILL": ("BILL-OWING",),                  # a bill to pay; the law and the banknote have signs of their own
    "BIT": ("LITTLE-BIT",),
    "TYPING": ("KEYBOARD",),                  # TYPE itself is "kind of": see CLEANER
    "TYPED": ("KEYBOARD",),
    "WANNA": ("WANT",),
    "GONNA": ("WILL", "FUTURE"),
}

# Tenses, plurals, comparisons, and nouns or adjectives of the same word family. The Sign Bank or ASL-LEX lists most of the
# families under one sign; the rest (FAILURE, EXPANSION, WESTERN, ...) follow the same pattern without an entry of their own.
# Not here: words the Sign Bank signs differently, such as persons (DRIVER, USER, OWNER take an extra "person" sign) and SEXUAL.
_FORMS = """
HAVE HAD HAS | SAY SAID | MAKE MADE | GET GOT GOTTEN | USE USED | TELL TOLD | SEE SAW SEEN | TAKE TOOK TAKEN | COME CAME
GO WENT GOES GONE | MEAN MEANS MEANT | GIVE GAVE GIVEN | KNOW KNEW KNOWN | LOSE LOST | HEAR HEARD | HOLD HELD | DIE DIED
WIN WON | BRING BROUGHT | SEND SENT | FEEL FELT | PAY PAID | LEAD LED | MEET MET | WRITE WROTE WRITTEN | BEGIN BEGAN BEGUN
BUILD BUILT | EAT ATE EATEN | BITE BITTEN | BLOW BLEW BLOWN | BREAK BROKEN | BUY BOUGHT | CATCH CAUGHT | CHOOSE CHOSE CHOSEN
DRAW DREW DRAWN | DRIVE DROVE DRIVEN | DRINK DRANK | FALL FELL FALLEN | FEED FED | FIGHT FOUGHT | FLY FLEW FLOWN
FORGET FORGOT FORGOTTEN | FORGIVE FORGAVE FORGIVEN | FREEZE FROZE FROZEN | GROW GREW GROWN | HIDE HID HIDDEN | HANG HUNG
KEEP KEPT | LEND LENT | RIDE RODE RIDDEN | RUN RAN | SHINE SHONE | SHOW SHOWN | SING SANG SUNG | SIT SAT | SLEEP SLEPT
SELL SOLD | SEEK SOUGHT | SPEAK SPOKE SPOKEN | SPEND SPENT | STAND STOOD | STEAL STOLE STOLEN | SWIM SWAM | SWEEP SWEPT
TEACH TAUGHT | THINK THOUGHT | THROW THREW THROWN | UNDERSTAND UNDERSTOOD | WAKE-UP WOKE | WEAR WORE WORN | LEARN LEARNT
DREAM DREAMT | BURN BURNT | BECOME BECAME | FIND FOUND | BASED-ON BASED
WOMAN WOMEN | MAN MEN | CHILD CHILDREN | FOOT FEET | TOOTH TEETH | MOUSE MICE | WIFE WIVES | KNIFE KNIVES | HALF HALVES
SHELF SHELVES | WOLF WOLVES | OTHER OTHERS | HER HERS
HIGH HIGHER HIGHEST | LONG LONGER LONGEST | LOW LOWER LOWEST | BIG BIGGER BIGGEST | LARGE LARGER LARGEST
SMALL SMALLER SMALLEST | OLD OLDER OLDEST | YOUNG YOUNGER YOUNGEST | GREAT GREATER GREATEST | EARLY EARLIER EARLIEST
ADD ADDITION ADDITIONAL | CONSTRUCT CONSTRUCTION | COLLECT COLLECTION | SUCCEED SUCCESS SUCCESSFUL | OPERATE OPERATION
ANALYZE ANALYSIS | COMPETE COMPETITION COMPETITIVE | FREE FREEDOM | POWER POWERFUL | PROTECT PROTECTION
RELIGION RELIGIOUS | INVEST INVESTMENT | TRADITION TRADITIONAL | HEALTH HEALTHY
MOVIE MOVIES | CONNECT CONNECTION | CULTURE CULTURAL 
INVESTIGATE INVESTIGATION | DESCRIBE DESCRIPTION | FAIL FAILURE | DISCUSS DISCUSSION | ENVIRONMENT ENVIRONMENTAL
SCIENCE SCIENTIFIC | COMMUNICATE COMMUNICATION | EMOTION EMOTIONAL | PAY PAYMENT | ARGUE ARGUMENT
REQUIRE REQUIREMENT REQUIREMENTS | SELECT SELECTION | EDUCATION EDUCATIONAL | ASSIST ASSISTANCE | CONTROL CONTROLLED
DEFINE DEFINITION | POSSIBLE POSSIBILITY | RECOVER RECOVERY | CREATE CREATION | IMPORTANT IMPORTANCE
DEPRESSED DEPRESSION | EXIST EXISTENCE | RESIST RESISTANCE | EXCITED EXCITING | EXPAND EXPANSION | RETIRE RETIREMENT
INTRODUCE INTRODUCTION | PRESIDENT PRESIDENTIAL | MUSIC MUSICAL | COMPARE COMPARISON | DEFEND DEFENCE DEFENSE
OPPOSE OPPOSITION | DEVELOP DEVELOPMENT | MANAGE MANAGEMENT | PERFORM PERFORMANCE | PRODUCE PRODUCTION
GROW GROWTH | LOSE LOSS | ECONOMY ECONOMIC | FINANCE FINANCIAL | FEELING FEELINGS | DIE DYING
PROGRAM PROGRAMME | LABOR LABOUR | CENTER CENTRE | FAVORITE FAVOURITE | WORSE WORST
CHINA CHINESE | JAPAN JAPANESE | INDIA INDIAN | AFRICA AFRICAN | ASIA ASIAN | AUSTRALIA AUSTRALIAN | IRELAND IRISH
SCOTLAND SCOTTISH | GREECE GREEK | NORTH NORTHERN | SOUTH SOUTHERN | EAST EASTERN | WEST WESTERN
STRONG STRONGER STRONGEST | FAST FASTER FASTEST | EASY EASIER EASIEST | HARD HARDER HARDEST | CLOSE CLOSER CLOSEST
"""
IRREGULAR = {form: base for row in _FORMS.replace("\n", "|").split("|") if row.strip()
             for base, *forms in [row.split()] for form in forms}

# The library's own take of these words was estimated from ordinary video, and a clean studio recording of the same sign
# is there under another word. Each pair is one sign in ASL-LEX 2.0 or the ASLLRP Sign Bank (or two forms of one word), and
# was accepted only after seeing the studio take next to the word's video. The studio take plays; the video take is the fallback.
# TYPE is the exception: its video shows typing on a keyboard, but the word is nearly always "kind of" (sign KIND).
CLEANER = dict(pair.split(":") for pair in """
ADAPT:CHANGE BAPTIZE:BAPTISM BIKE:BICYCLE BUG:INSECT BUILD:CONSTRUCT CHOOSE:PICK COUNSEL:ADVISE DEAD:DEATH
DEMOCRAT:DEMOCRATS DISCIPLINE:PUNISH DISCOVER:FIND DISMISS:EXCUSE DISSOLVE:MELT DISTURB:BOTHER DIVISION:DIVIDE
DORM:DORMITORY DOWNSTAIRS:DOWN DRAMA:ACT DRAW:ART DULL:BORED DURING:WHILE DUTY:CHORE EACH:EVERY ELECTRICITY:ELECTRIC
ENGAGEMENT:RING ENGLISH:ENGLAND ERASER:ERASE FAMILIAR:KNOW GASOLINE:GAS GERMANY:GERMAN GREY:GRAY LINE:STRING
MARCH:PARADE MECHANIC:WRENCH MULTIPLY:WORSE NOTICE:RECOGNIZE PEACEFUL:PEACE POLICEMAN:POLICE PRESENT:CURRENT
PUBLISH:PRINT RELEASE:DISCONNECT SEPARATE:APART SILENT:QUIET SPANISH:SPAIN SPECIFIC:POINT THEATER:ACT TV:TELEVISION
TYPE:KIND VISITOR:VISIT
""".split())

# ASL has no "to be": I'M, HE'S and THEY'RE are signed as the pronoun alone. ('LL and 'D are left out: dropping them
# would change the meaning.)
CONTRACTED = {"I'M": "I", "YOU'RE": "YOU", "WE'RE": "WE", "THEY'RE": "THEY", "HE'S": "HE", "SHE'S": "SHE", "IT'S": "IT",
              "THAT'S": "THAT", "THERE'S": "THERE", "WHAT'S": "WHAT"}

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
    for g in (*SAME_SIGN.get(w, ()), *([CLEANER[w]] if w in CLEANER else [])):
        if has(g):
            return g, f"no recorded {w}; plays {g}, the same sign in ASL"
    for g in ([IRREGULAR[w]] if w in IRREGULAR else []) + base_forms(w):
        if has(g):
            return g, f"no recorded {w}; plays the sign for {g}"
        if g in SAME_SIGN:
            for h in SAME_SIGN[g]:
                if has(h):
                    return h, f"no recorded {w}; plays {h}, the sign for {g}"
    return None
