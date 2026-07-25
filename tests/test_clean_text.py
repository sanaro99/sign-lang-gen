"""Invisible-character hygiene for loaded corpus fields (no network).

Regression: the HF ASLG-PC12 export's first row carries a UTF-8 BOM. `.strip()` does not
remove it, so the BOM'd sentence survived exact-dedup as a *distinct* string alongside its
clean twin, and the first gloss token ("﻿MEMBERSHIP") could never match a reference
under exact-token BLEU.
"""
import sys
from pathlib import Path

from aslgloss.data.loaders import clean_text

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from download_data import _norm  # noqa: E402

BOM = "﻿"
ZWSP = "​"


def test_strips_bom_and_surrounding_whitespace():
    assert clean_text(BOM + "  membership of parliament  ") == "membership of parliament"
    assert clean_text(BOM + "MEMBERSHIP PARLIAMENT") == "MEMBERSHIP PARLIAMENT"


def test_strips_interior_zero_width_marks():
    assert clean_text("MEMBER" + ZWSP + "SHIP") == "MEMBERSHIP"


def test_leaves_ordinary_text_untouched():
    # ASLLRP notation is punctuation-heavy; none of it may be collateral damage.
    gloss = 'ns-GALLAUDET IX-loc:i/j (2h)alt.SEE 5"pause" #ALL fs-LY'
    assert clean_text(gloss) == gloss


def test_dedup_key_collapses_bom_twin():
    """The actual bug: two visually identical sentences must hash to one dedup key."""
    assert _norm(BOM + "membership of parliament see minutes") == _norm(
        "membership of parliament see minutes"
    )
