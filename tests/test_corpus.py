"""Tests for app.corpus.

Three groups:
  1. The real policy corpus loads exactly as expected.
  2. Every evidence unit would pass the contract's quote check, tested with an
     implementation written independently of the one in app.corpus.
  3. The parser fails loudly on input it was not designed for.
"""

import re
from pathlib import Path

import pytest

from app.corpus import (
    CorpusError,
    load_corpus,
    normalize_for_match,
    parse_document,
    quote_matches_source,
    verify_corpus,
)

POLICIES_DIR = Path(__file__).resolve().parent.parent / "policies"

EXPECTED_DOCS = {
    # doc_id: (title, number of sections)
    "01_annual_leave_policy": ("Annual Leave Policy", 6),
    "02_sick_leave_policy": ("Sick Leave Policy", 5),
    "03_remote_and_hybrid_work_policy": ("Remote and Hybrid Work Policy", 4),
    "04_business_travel_policy": ("Business Travel Policy", 6),
    "05_expense_reimbursement_policy": ("Expense Reimbursement Policy", 5),
    "06_it_equipment_and_security_policy": ("IT Equipment and Security Policy", 5),
    "07_learning_and_development_policy": ("Learning and Development Policy", 4),
    "08_parental_leave_policy": ("Parental Leave Policy", 5),
    "09_code_of_conduct_gifts_policy": ("Code of Conduct: Gifts and Hospitality", 4),
    "10_working_hours_and_overtime_policy": ("Working Hours and Overtime Policy", 4),
}


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(POLICIES_DIR)


def all_units(corpus):
    return list(corpus.units_by_id.values())


# ---------------------------------------------------------------------------
# 1. The real corpus
# ---------------------------------------------------------------------------


def test_loads_the_ten_expected_documents(corpus):
    assert {d.doc_id: (d.title, len(d.sections)) for d in corpus.documents} == EXPECTED_DOCS


def test_doc_ids_have_no_extension_and_match_file_names(corpus):
    for doc in corpus.documents:
        assert not doc.doc_id.endswith(".md")
        assert doc.path.name == f"{doc.doc_id}.md"


def test_section_numbers_are_strings_matching_the_headings(corpus):
    for doc in corpus.documents:
        for sec in doc.sections:
            assert isinstance(sec.number, str)
            heading_line = doc.raw[sec.start :].splitlines()[0]
            assert heading_line == f"## {sec.number}. {sec.title}"


def test_self_check_reports_no_problems(corpus):
    assert verify_corpus(corpus) == []


def test_unit_ids_are_unique_and_well_formed(corpus):
    ids = [u.unit_id for u in all_units(corpus)]
    assert len(ids) == len(set(ids)) == 107
    for unit in all_units(corpus):
        doc_num, section, n = unit.unit_id.split(".")
        assert unit.doc_id.startswith(doc_num + "_")
        assert section == unit.section
        assert int(n) >= 1


def test_preamble_is_never_citable(corpus):
    for unit in all_units(corpus):
        assert "FICTIONAL DOCUMENT" not in unit.text
        assert "Version" not in unit.text
        assert not unit.text.startswith(("#", ">", "- "))


def test_self_check_catches_tampered_units():
    """Prove the self-check can fail: alter units in a fresh copy of the corpus."""
    from dataclasses import replace

    from app.corpus import Corpus

    fresh = load_corpus(POLICIES_DIR)
    doc = fresh.document("04_business_travel_policy")
    sec4 = doc.sections[3]
    good = sec4.units[0]
    bad_units = (
        replace(good, text=good.text.replace("80,000", "90,000")),  # changed quote
        replace(sec4.units[1], section="5"),  # wrong section label
    )
    bad_doc = replace(doc, sections=doc.sections[:3] + (replace(sec4, units=bad_units),) + doc.sections[4:])
    tampered = Corpus(documents=tuple(bad_doc if d is doc else d for d in fresh.documents))

    problems = "\n".join(verify_corpus(tampered))
    assert "04.4.1" in problems and "fails the normalised quote check" in problems
    assert "wrong doc_id/section label" in problems
    assert "do not cover the whole section" in problems


def test_contract_example_citation_is_reproduced_exactly(corpus):
    # The example in API_CONTRACT.md cites 04_business_travel_policy, section 4.
    unit = corpus.unit("04.4.1")
    assert unit.doc_id == "04_business_travel_policy"
    assert unit.section == "4"
    assert unit.text == "Domestic hotels: maximum **NGN 80,000 per night**."


@pytest.mark.parametrize(
    "unit_id, doc_id, section, must_contain",
    [
        ("01.3.1", "01_annual_leave_policy", "3", "**20 working days**"),
        ("01.6.1", "01_annual_leave_policy", "6", "paid out at the employee's basic daily rate"),
        ("05.3.2", "05_expense_reimbursement_policy", "3", "line manager **and** Finance approval"),
        ("07.4.1", "07_learning_and_development_policy", "4", "repay **50%** of the cost"),
        ("09.2.2", "09_code_of_conduct_gifts_policy", "2", "(compliance@kestrelnova.example)"),
        ("10.3.1", "10_working_hours_and_overtime_policy", "3", "grades 1–4"),  # en dash kept
    ],
)
def test_key_evidence_units(corpus, unit_id, doc_id, section, must_contain):
    unit = corpus.unit(unit_id)
    assert (unit.doc_id, unit.section) == (doc_id, section)
    assert must_contain in unit.text


def test_plain_text_drops_bold_markers_only(corpus):
    unit = corpus.unit("05.5.2")
    assert unit.text == "**Alcohol is not reimbursable.**"
    assert unit.plain == "Alcohol is not reimbursable."


def test_loading_is_deterministic():
    a = load_corpus(POLICIES_DIR)
    b = load_corpus(POLICIES_DIR)
    assert [(u.unit_id, u.text) for u in a.units_by_id.values()] == [
        (u.unit_id, u.text) for u in b.units_by_id.values()
    ]


# ---------------------------------------------------------------------------
# 2. Quote check, written independently of app.corpus
# ---------------------------------------------------------------------------


def grader_lenient(text):
    """Another reasonable reading of the contract: strip bold, headings and
    leading bullet markers only, then collapse whitespace."""
    text = text.replace("**", "")
    text = re.sub(r"(?m)^\s*#+\s*", "", text)
    text = re.sub(r"(?m)^\s*-\s+", "", text)
    return " ".join(text.split())


def grader_strict(text):
    """The strictest reading: remove every *, # and - character."""
    return " ".join(re.sub(r"[*#-]", "", text).split())


@pytest.mark.parametrize("normalise", [grader_lenient, grader_strict])
def test_every_unit_passes_both_readings_of_the_grader_check(corpus, normalise):
    for unit in all_units(corpus):
        source = corpus.document(unit.doc_id).raw
        assert normalise(unit.text) in normalise(source), unit.unit_id


def test_every_unit_is_an_exact_substring_of_its_file(corpus):
    for unit in all_units(corpus):
        assert unit.text in Path(POLICIES_DIR, unit.doc_id + ".md").read_text("utf-8")


def test_quote_check_rejects_altered_quotes(corpus):
    source = corpus.document("04_business_travel_policy").raw
    assert quote_matches_source("Domestic hotels: maximum NGN 80,000 per night.", source)
    assert quote_matches_source("Domestic hotels:   maximum **NGN 80,000 per night**.", source)
    assert not quote_matches_source("Domestic hotels: maximum NGN 90,000 per night.", source)
    assert not quote_matches_source("Domestic hotels: max NGN 80,000 per night.", source)
    assert not quote_matches_source("", source)
    assert not quote_matches_source("  ** ", source)


def test_normalize_for_match():
    assert normalize_for_match("- Items **above NGN 50,000**:\n  line") == "Items above NGN 50,000: line"


# ---------------------------------------------------------------------------
# 3. Parser behaviour on synthetic files
# ---------------------------------------------------------------------------

HEADER = "> Notice line.\n\n# Test Policy\n**Meta · Version 1**\n\n"


def write(tmp_path, body, name="01_test_policy.md", header=HEADER):
    path = tmp_path / name
    path.write_bytes((header + body).encode("utf-8"))
    return path


def test_splits_paragraph_sentences_and_keeps_bullets_separate(tmp_path):
    doc = parse_document(
        write(
            tmp_path,
            "## 1. Rules\nFirst sentence. Second one (see e.g. Lagos office). Email a@b.example now.\n"
            "- Bullet one. Bullet two.\n- **Bold bullet.**\n",
        )
    )
    texts = [u.text for u in doc.sections[0].units]
    assert texts == [
        "First sentence.",
        "Second one (see e.g. Lagos office).",
        "Email a@b.example now.",
        "Bullet one.",
        "Bullet two.",
        "**Bold bullet.**",
    ]


def test_wrapped_paragraph_becomes_one_valid_quote(tmp_path):
    path = write(tmp_path, "## 1. Rules\nThis sentence is wrapped\nover two lines.\n")
    corpus = load_corpus(tmp_path)
    unit = corpus.unit("01.1.1")
    assert unit.text == "This sentence is wrapped\nover two lines."
    assert quote_matches_source("This sentence is wrapped over two lines.", path.read_text())


def test_crlf_and_bom_are_handled(tmp_path):
    body = "## 1. Rules\r\n- Keep **this** exact.\r\n"
    (tmp_path / "01_test_policy.md").write_bytes(("﻿" + HEADER + body).replace("\n", "\r\n").replace("\r\r", "\r").encode("utf-8"))
    corpus = load_corpus(tmp_path)
    unit = corpus.unit("01.1.1")
    assert unit.text == "Keep **this** exact."
    assert "\r" not in unit.text


@pytest.mark.parametrize(
    "body, message",
    [
        ("## 1. A\ntext\n### Sub\nmore\n", "unsupported heading"),
        ("## 1. A\ntext\n## 3. C\ntext\n", "not 1..2"),
        ("## 1. A\ntext\n## 1. A again\ntext\n", "not 1..2"),
        ("## A without number\ntext\n", "unrecognised section heading"),
        ("## 1. A\n| col | col |\n", "unsupported Markdown"),
        ("## 1. A\n1. numbered item\n", "unsupported Markdown"),
        ("## 1. A\n- item\n  continued\n", "unsupported Markdown"),
        ("## 1. A\n\n## 2. B\ntext\n", "has no text"),
        ("Just text, no sections.\n", "no '## N. Title' sections"),
    ],
)
def test_malformed_documents_fail_loudly(tmp_path, body, message):
    with pytest.raises(CorpusError, match=re.escape(message)):
        parse_document(write(tmp_path, body))


def test_missing_title_fails(tmp_path):
    with pytest.raises(CorpusError, match="missing '# Title'"):
        parse_document(write(tmp_path, "## 1. A\ntext\n", header=""))


def test_bad_file_name_fails(tmp_path):
    with pytest.raises(CorpusError, match="file name"):
        parse_document(write(tmp_path, "## 1. A\ntext\n", name="Annual Leave.md"))


def test_duplicate_numeric_prefix_fails(tmp_path):
    write(tmp_path, "## 1. A\ntext\n", name="01_a_policy.md")
    write(tmp_path, "## 1. A\ntext\n", name="01_b_policy.md")
    with pytest.raises(CorpusError, match="share a numeric prefix"):
        load_corpus(tmp_path)


def test_missing_or_empty_directory_fails(tmp_path):
    with pytest.raises(CorpusError, match="not found"):
        load_corpus(tmp_path / "nope")
    with pytest.raises(CorpusError, match="No .md files"):
        load_corpus(tmp_path)
