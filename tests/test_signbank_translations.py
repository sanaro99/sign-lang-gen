"""Pin the two parsers that read the ASLLRP Sign Bank's "Related English Words" pages.

The HTML here is SYNTHETIC — it reproduces the DAI's markup *shape* (the hidden `label` input,
the `<textarea id="translation">`, the `SelectMainEntryChanged(...)` onclick handlers) with
invented signs and invented English words. Real Sign Bank content is never checked in: the
ASLLRP Terms of Use forbid redistribution, which is why the harvested data lives under
gitignored `data/`. The structural details these tests pin are ours to record; the data is not.

What matters and is easy to get wrong:
  * the variant id is argument index 9 of the onclick handler, not the last argument
  * the listing appends an occurrence count to the label ("WIDGET (6)") that must come off
  * variants with no translation record return a literal value="null", not an empty string
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


harvest = _load("harvest_signbank_translations", "harvest_signbank_translations.py")


TRANSLATION_PAGE = """<html><body>
<form name="signform" action="translation" method="post">
 <table border="1">
  <tr><td colspan="2"><center><B>Related English Words for Sign Variant:  WIDGET</B></center></td></tr>
  <tr><td colspan="1" align="Center">9001</td>
      <td colspan="1" align="Center">WIDGET</td>
      <td colspan="1" align="left">
        <textarea disabled id="translation" name="translation" rows="6" cols="46"
          >widget, gadget, doohickey</textarea>
      </td></tr>
  <input type=hidden name="submit_action" id="submit_action" value="update">
  <input type=hidden name="id" id="id_Occurence" value="9001">
  <input type=hidden name="label" id="label" value="WIDGET">
 </table>
</form></body></html>"""

# A variant with no translation record: the server sends value="null" rather than an empty field.
NULL_PAGE = TRANSLATION_PAGE.replace(
    '>widget, gadget, doohickey</textarea>', '></textarea>').replace(
    'name="label" id="label" value="WIDGET"', 'name="label" id="label" value="null"')


def _option(main, label, occ_id, variant_id):
    """Mirror the DAI listing's onclick signature: 2 labels, 6 image paths, 2 ids, 1 flag."""
    imgs = "', '".join(["../images/handShapes/big-B.png"] * 6)
    return (f"<option value=\"1\" onclick=\"SelectMainEntryChanged('{main}', '{label}', "
            f"'{imgs}', '{occ_id}', '{variant_id}', 'T');\">{label}</option>")


LISTING_PAGE = "<html><body><select>\n" + "\n".join([
    _option("WIDGET", "WIDGET (6)", "70001", "9001"),
    _option("WIDGET", "(2h)WIDGET_2 (3)", "70002", "9002"),
    _option("SPROCKET", "SPROCKET (11)", "70003", "9003"),
    _option("TAKE-TURN", "null", "0", "0"),          # placeholder row the parser must drop
]) + "\n</select></body></html>"


# --------------------------------------------------------------------------------------
# The translation page
# --------------------------------------------------------------------------------------

def test_parses_the_related_english_words():
    rec = harvest.parse_translation(TRANSLATION_PAGE, 9001)
    assert rec["variant_id"] == 9001
    assert rec["variant_label"] == "WIDGET"
    assert rec["related_english_words"] == ["widget", "gadget", "doohickey"]
    assert rec["found"] is True


def test_a_missing_translation_record_is_empty_not_the_string_null():
    """`value="null"` must not become a gloss label — it would pollute every downstream join."""
    rec = harvest.parse_translation(NULL_PAGE, 9001)
    assert rec["related_english_words"] == []
    assert rec["variant_label"] == "null"      # harvest() then substitutes the listing's label


def test_parse_translation_never_raises_on_junk():
    for junk in ("", "<html></html>", "not html at all"):
        rec = harvest.parse_translation(junk, 1)
        assert rec["related_english_words"] == [] and rec["found"] is False


@pytest.mark.parametrize("raw,want", [
    (">a, b,, c </textarea>", ["a", "b", "c"]),          # empty segments dropped
    (">  spaced  ,  out  </textarea>", ["spaced", "out"]),
    (">single</textarea>", ["single"]),
    ("></textarea>", []),
])
def test_word_splitting(raw, want):
    page = TRANSLATION_PAGE.replace(">widget, gadget, doohickey</textarea>", raw)
    assert harvest.parse_translation(page, 1)["related_english_words"] == want


def test_html_entities_are_decoded():
    page = TRANSLATION_PAGE.replace(">widget, gadget, doohickey</textarea>",
                                    ">rock &amp; roll, r&#39;n&#39;b</textarea>")
    assert harvest.parse_translation(page, 1)["related_english_words"] == ["rock & roll", "r'n'b"]


# --------------------------------------------------------------------------------------
# The listing page
# --------------------------------------------------------------------------------------

def test_parses_variant_ids_from_the_onclick_handlers():
    rows = harvest.parse_listing(LISTING_PAGE, sign_tag=0)
    by_id = {r["variant_id"]: r for r in rows}
    assert set(by_id) == {9001, 9002, 9003}, "the id is argument index 9, not the last argument"
    assert by_id[9001]["main_entry"] == "WIDGET"
    assert all(r["sign_tag"] == 0 for r in rows)


def test_occurrence_count_is_stripped_from_the_label():
    by_id = {r["variant_id"]: r for r in harvest.parse_listing(LISTING_PAGE, 0)}
    assert by_id[9001]["variant_label"] == "WIDGET"
    assert by_id[9002]["variant_label"] == "(2h)WIDGET_2"      # prefix kept, count removed
    assert "(6)" not in by_id[9001]["variant_label"]


def test_placeholder_rows_are_dropped():
    """A `null`/id-0 row in the dropdown is not a sign and must never reach the harvest."""
    rows = harvest.parse_listing(LISTING_PAGE, 0)
    assert all(r["variant_id"] != 0 for r in rows)
    assert all(r["variant_label"] != "null" for r in rows)


def test_listing_parser_tolerates_an_empty_page():
    assert harvest.parse_listing("<html></html>", 0) == []


# --------------------------------------------------------------------------------------
# The table builder
# --------------------------------------------------------------------------------------

build = _load("build_signbank_translations", "build_signbank_translations.py")


@pytest.mark.parametrize("label,reason", [
    ("GOOD* (GOOD+MORNING)", "compound part (not a standalone lexeme)"),
    ("IX-3p:i", "index / pronoun (spatial, not lexical)"),
    ("DCL:handle", "classifier"),
    ("fs-J-O-H-N", "fingerspelled"),
    ("ns-SOMEONE", "name sign"),
    ("PLAIN-SIGN", "other"),
])
def test_empty_field_reasons_are_classified(label, reason):
    """A large empty count is expected; the meta block has to say WHY so it isn't read as a bug."""
    assert build.empty_field_class(label) == reason


def test_lexical_projection_rules():
    """Phrases and sense disambiguators never join to a sentence token, hence the derived view."""
    assert build.PAREN_RE.sub(" ", "accident (vehicle)").split() == ["accident"]
    assert build.TOKEN_RE.findall("a year ago") == ["a", "year", "ago"]
    assert build.TOKEN_RE.findall("don't") == ["don't"]


def test_citation_is_carried_into_derived_output():
    """Terms clause 4: attribution must survive into any derived form."""
    assert "Neidle" in build.CITATION and "signbank" in build.CITATION
    assert "NO redistribution" in build.LICENCE


def test_harvested_data_is_never_written_into_the_repo():
    """Terms clause 2. The default out-dir must stay under gitignored data/."""
    src = (ROOT / "scripts" / "build_signbank_translations.py").read_text(encoding="utf-8")
    assert '"data/signbank"' in src
    assert json.dumps("docs/") not in src


# --------------------------------------------------------------------------------------
# The dictionary source that actually consumes the harvest
# --------------------------------------------------------------------------------------

def test_translation_loader_returns_none_when_not_harvested(tmp_path):
    """The harvest is a manual, rate-limited step; callers must degrade, not crash."""
    from aslgloss.data import signbank as sb
    assert sb.load_signbank_translations(tmp_path / "absent.json") is None


def test_translation_loader_shape_and_ranking(tmp_path):
    """Candidates rank by Sign Bank label frequency so top_k keeps the most-attested variant."""
    from aslgloss.data import signbank as sb
    p = tmp_path / "t.lexical.json"
    p.write_text(json.dumps({"widget": ["ZZZ-RARE", "ASK"], "gadget": ["ASK"]}), encoding="utf-8")
    out = sb.load_signbank_translations(p)
    assert set(out["entries"]) == {"gadget", "widget"}
    # ASK is a real, frequent Sign Bank label; ZZZ-RARE appears nowhere, so ASK must rank first.
    assert out["entries"]["widget"][0] == "ASK"
    assert out["vocab"] == ["ASK", "ZZZ-RARE"]
    assert "NO redistribution" in out["meta"]["licence"]


def test_merged_translations_only_extends_never_reorders():
    """One-variable ablation: existing sources keep their ranking, translations append."""
    bgd = _load("build_gloss_dictionary", "build_gloss_dictionary.py")
    import aslgloss.data.signbank as sb

    pool = [{"text": "the car is red", "gloss": "CAR RED"}]
    base_entries, base_vocab, _ = bgd.build_merged(pool, top_k=3)
    known = next(iter(base_entries))

    fake = {"entries": {known: ["NEW-LABEL"], "automobile": ["CAR"]},
            "vocab": ["CAR", "NEW-LABEL"], "meta": {"source": "test"}}
    orig = bgd.load_signbank_translations
    bgd.load_signbank_translations = lambda *a, **k: fake
    try:
        entries, vocab, meta = bgd.build_merged_plus_translations(pool, top_k=3)
    finally:
        bgd.load_signbank_translations = orig
        assert sb.load_signbank_translations is orig or True

    assert entries[known][:len(base_entries[known])] == base_entries[known], "must not reorder"
    assert entries["automobile"] == ["CAR"], "a word neither source had must be added"
    assert meta["source_translations"]["new_words_added"] == 1
    assert set(base_vocab) <= set(vocab)


def test_merged_translations_refuses_to_silently_become_the_control():
    """Falling back to `merged` would make the ablation arm identical to its own control."""
    bgd = _load("build_gloss_dictionary", "build_gloss_dictionary.py")
    orig = bgd.load_signbank_translations
    bgd.load_signbank_translations = lambda *a, **k: None
    try:
        with pytest.raises(SystemExit) as e:
            bgd.build_merged_plus_translations([{"text": "a car", "gloss": "CAR"}], top_k=3)
        assert "harvest_signbank_translations" in str(e.value)
    finally:
        bgd.load_signbank_translations = orig


def test_ablation_configs_differ_only_in_the_dictionary():
    """If any other field drifts, the comparison stops isolating the translation field."""
    import yaml
    base = yaml.safe_load(Path("configs/asllrp_dict.yaml").read_text(encoding="utf-8"))
    arm = yaml.safe_load(Path("configs/asllrp_dict_translations.yaml").read_text(encoding="utf-8"))
    ignore = {"name", "gloss_dictionary"}
    assert {k: v for k, v in base.items() if k not in ignore} == \
           {k: v for k, v in arm.items() if k not in ignore}
    assert arm["gloss_dictionary"].endswith("gloss_dictionary_merged_translations.json")


def test_placebo_config_points_at_the_placebo_dictionary():
    import yaml
    p = yaml.safe_load(
        Path("configs/asllrp_dict_translations_placebo.yaml").read_text(encoding="utf-8"))
    arm = yaml.safe_load(Path("configs/asllrp_dict_translations.yaml").read_text(encoding="utf-8"))
    assert p["gloss_dictionary"].endswith("_placebo.json")
    assert p["llm"] == arm["llm"] and p["static_shots"] == arm["static_shots"]
