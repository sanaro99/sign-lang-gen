"""Canonical ASLLRP notation primitives.

These patterns had been copy-pasted into eight files and drifted apart. The tests below pin the
categories down so a future edit to one call site cannot quietly re-fork them.
"""
from aslgloss import notation as N


class TestClassifier:
    def test_recognises_the_classifier_families(self):
        for tok in ["DCL:1", 'SCL:3"walking"', "BCL:5", "LCL:1", "ICL:C", "PCL:55", "BPCL:1"]:
            assert N.is_classifier(tok), tok

    def test_accepts_a_leading_parenthetical(self):
        assert N.is_classifier("(2h)LCL:1")
        assert N.is_classifier("(alt.)DCL:1")

    def test_rejects_ordinary_signs_that_merely_start_with_those_letters(self):
        for tok in ["DECLINE", "BOOK", "SCHOOL", "PLAY", "fs-CLUBS", "CLASS"]:
            assert not N.is_classifier(tok), tok

    def test_the_character_class_bug_is_gone(self):
        r"""The old diagnostics copy ended `CL[:\b]`. Inside a character class `\b` is a
        BACKSPACE (\x08), not a word boundary, so that pattern meant "CL followed by a colon or
        a backspace". It behaved correctly on this corpus only because every classifier token
        here is followed by a colon.

        The discriminating case is a token ending at `CL` with nothing after it: the old pattern
        required a character to consume and so missed it, while a real word boundary matches.
        """
        assert N.is_classifier("DCL")           # missed by the old `CL[:\b]`
        assert N.is_classifier("DCL:1")         # matched by both
        assert not N.is_classifier("DCLX")      # rejected by both -- \b needs a non-word char


class TestOtherCategories:
    def test_locus_suffix(self):
        assert N.has_locus("IX-3p:i")
        assert N.has_locus("IX-loc:i/j")
        assert not N.has_locus("IX-1p")

    def test_hand_marker_anywhere_vs_leading_only(self):
        """These are deliberately different predicates -- Step-2 cleaning strips a marker
        anywhere, while the missed-token audit categorises on a LEADING one. Collapsing them
        moves `OLD+(1h)MOST` between categories and shifts a published figure."""
        assert N.starts_with_hand_marker("(1h)WANT")
        assert not N.starts_with_hand_marker("OLD+(1h)MOST")
        assert N.has_hand_marker("OLD+(1h)MOST")

    def test_prosody_is_marked_by_quoting(self):
        assert N.is_prosody('5"pause"')
        assert not N.is_prosody("PAUSE")

    def test_pointing(self):
        for tok in ["IX-1p", "POSS-2p", "SELF-3p:i"]:
            assert N.is_pointing(tok), tok
        assert not N.is_pointing("IXNAY")   # \b prevents a bare prefix match

    def test_name_or_loan_is_separate_from_fingerspelling(self):
        """A fingerspelled word IS derivable from English text -- you can spell a name you were
        given -- while a name sign is a lexical item you would have to already know."""
        assert N.is_name_or_loan("ns-PARIS")
        assert N.is_name_or_loan("#EARLY")
        assert not N.is_name_or_loan("fs-J-O-H-N")
        assert N.is_fingerspelled("fs-J-O-H-N")

    def test_discourse_excludes_naming(self):
        assert N.is_discourse("part:indef")
        assert not N.is_discourse("ns-PARIS")


class TestLexicalCore:
    def test_strips_the_decorations_the_analysis_depends_on(self):
        cases = {
            "(25)WHY": "WHY", "(S)BORN": "BORN", "WANT+": "WANT", "fs-DANA": "DANA",
            "FIND/FIND-OUT^#OUT": "FIND", "IX-3p:i": "IX", "TOTAL_2": "TOTAL",
            "EVERYDAY+fs-DAY": "EVERYDAY", "MOTHER+FATHER": "MOTHER", "AGE-THREE": "AGE",
        }
        for tok, want in cases.items():
            assert N.lexical_core(tok) == want, f"{tok} -> {N.lexical_core(tok)}, wanted {want}"

    def test_prosody_has_no_lexical_core(self):
        assert N.lexical_core('5"pause"') is None

    def test_returns_none_rather_than_empty_string(self):
        assert N.lexical_core("123") is None


class TestTextDerivable:
    def test_notation_categories_are_not_derivable(self):
        for tok in ['DCL:1', '5"pause"', "IX-3p:i", "part:indef", "(2h)ALL"]:
            assert not N.is_text_derivable(tok), tok

    def test_ordinary_signs_are(self):
        for tok in ["WHY", "BORN", "MOTHER+FATHER", "fs-J-O-H-N"]:
            assert N.is_text_derivable(tok), tok
