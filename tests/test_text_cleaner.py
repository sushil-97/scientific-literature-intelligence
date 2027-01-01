"""Unit tests for scientific text cleaning and normalization."""

import pytest

from src.ingestion.exceptions import DocumentProcessingError
from src.ingestion.models import DocumentPage
from src.ingestion.text_cleaner import TextCleaner


@pytest.fixture
def cleaner():
    """Create a scientific text cleaner."""

    return TextCleaner()


@pytest.fixture
def scientific_page():
    """Create a page containing scientific text."""

    return DocumentPage(
        document_id="doc_test_001",
        page_number=1,
        text=(
            "  Scientific   Results  \n\n\n"
            "The study evaluated 250 patients.\n"
            "Accuracy was 95.2% with p < 0.05."
        ),
    )


# --------------------------------------------------
# Basic text cleaning
# --------------------------------------------------


def test_empty_text(cleaner):
    assert cleaner.clean_text("") == ""


@pytest.mark.parametrize(
    "text",
    [" ", "   ", "\n", "\t", " \n\t "],
)
def test_whitespace_only_text(cleaner, text):
    assert cleaner.clean_text(text) == ""


def test_clean_text_remains_unchanged(cleaner):
    text = "The study evaluated 250 patients."

    assert cleaner.clean_text(text) == text


def test_leading_and_trailing_whitespace(cleaner):
    text = "   Scientific research content.   "

    assert cleaner.clean_text(text) == (
        "Scientific research content."
    )


def test_multiple_spaces(cleaner):
    text = "Scientific    research    findings."

    assert cleaner.clean_text(text) == (
        "Scientific research findings."
    )


def test_tab_normalization(cleaner):
    text = "Scientific\tresearch\tfindings."

    assert cleaner.clean_text(text) == (
        "Scientific research findings."
    )


@pytest.mark.parametrize(
    "line_break",
    ["\r\n", "\r", "\n"],
)
def test_line_break_normalization(cleaner, line_break):
    text = f"Introduction{line_break}Methods"

    assert cleaner.clean_text(text) == (
        "Introduction\nMethods"
    )


def test_excessive_line_breaks(cleaner):
    text = "Introduction\n\n\n\n\nMethods"

    assert cleaner.clean_text(text) == (
        "Introduction\n\nMethods"
    )


def test_paragraph_boundary_preservation(cleaner):
    text = "Introduction\n\nMethods\n\nResults"

    assert cleaner.clean_text(text) == text


def test_line_whitespace_removal(cleaner):
    text = "  Introduction  \n  Methods  "

    assert cleaner.clean_text(text) == (
        "Introduction\nMethods"
    )


# --------------------------------------------------
# Unicode and PDF artifact normalization
# --------------------------------------------------


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("\ufb00", "ff"),
        ("\ufb01", "fi"),
        ("\ufb02", "fl"),
        ("\ufb03", "ffi"),
        ("\ufb04", "ffl"),
        ("\ufb05", "st"),
        ("\ufb06", "st"),
    ],
)
def test_ligature_normalization(
    cleaner,
    original,
    expected,
):
    assert cleaner.clean_text(original) == expected


def test_ligatures_in_scientific_words(cleaner):
    text = "The \ufb01ndings were statistically signi\ufb01cant."

    assert cleaner.clean_text(text) == (
        "The findings were statistically significant."
    )


@pytest.mark.parametrize(
    "character",
    ["\u200b", "\u2060", "\ufeff"],
)
def test_invisible_character_removal(
    cleaner,
    character,
):
    text = f"Scien{character}tific"

    assert cleaner.clean_text(text) == "Scientific"


@pytest.mark.parametrize(
    "character",
    ["\x00", "\x01", "\x07", "\x0b", "\x0c", "\x7f"],
)
def test_control_character_removal(
    cleaner,
    character,
):
    text = f"Research{character} findings"

    assert cleaner.clean_text(text) == (
        "Research findings"
    )


def test_unicode_nfc_normalization(cleaner):
    text = "Cafe\u0301"

    assert cleaner.clean_text(text) == "Caf\u00e9"


def test_soft_hyphen_removal(cleaner):
    text = "inter\u00adnational"

    assert cleaner.clean_text(text) == "international"


def test_soft_hyphen_line_break_removal(cleaner):
    text = "inter\u00ad\nnational"

    assert cleaner.clean_text(text) == "international"


def test_soft_hyphen_with_indentation(cleaner):
    text = "inter\u00ad \n    national"

    assert cleaner.clean_text(text) == "international"


def test_regular_hyphen_preservation(cleaner):
    text = "Evidence-based machine-learning research."

    assert cleaner.clean_text(text) == text


def test_regular_hyphen_line_break_preservation(cleaner):
    text = "Evidence-\nbased research."

    assert cleaner.clean_text(text) == text


# --------------------------------------------------
# Scientific information preservation
# --------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "p < 0.05",
        "p > 0.01",
        "p = 0.001",
        "Accuracy was 95.2%.",
        "The study evaluated 250 patients.",
        "Temperature was −12.5°C.",
        "H₂O and CO₂ concentrations.",
        "Concentration was 10⁻⁶ mol/L.",
        "β = 0.82",
        "α = 0.05",
        "μ = 12.4",
        "Standard deviation was ±2.5.",
        "95% CI [1.2, 3.4]",
        "R² = 0.91",
        "x² + y² = z²",
        "5 × 10⁻³",
        "Dose was 10 mg/kg.",
        "Range: 10–20 years.",
        "n = 250",
        "Accuracy ≥ 90%",
        "Error rate ≤ 5%",
    ],
)
def test_scientific_information_preservation(
    cleaner,
    text,
):
    assert cleaner.clean_text(text) == text


def test_doi_preservation(cleaner):
    text = "DOI: 10.1234/example.2025"

    assert cleaner.clean_text(text) == text


def test_url_preservation(cleaner):
    text = "https://doi.org/10.1234/example.2025"

    assert cleaner.clean_text(text) == text


def test_reference_citation_preservation(cleaner):
    text = "Previous studies reported similar results [1, 2]."

    assert cleaner.clean_text(text) == text


def test_scientific_section_preservation(cleaner):
    text = (
        "Introduction\n\n"
        "Methods\n\n"
        "Results\n\n"
        "Discussion\n\n"
        "Conclusion"
    )

    assert cleaner.clean_text(text) == text


# --------------------------------------------------
# Page-level cleaning
# --------------------------------------------------


def test_clean_page(cleaner, scientific_page):
    result = cleaner.clean_page(scientific_page)

    assert isinstance(result, DocumentPage)

    assert result.text == (
        "Scientific Results\n\n"
        "The study evaluated 250 patients.\n"
        "Accuracy was 95.2% with p < 0.05."
    )


def test_page_document_identity_preservation(
    cleaner,
    scientific_page,
):
    result = cleaner.clean_page(scientific_page)

    assert result.document_id == scientific_page.document_id


def test_page_number_preservation(
    cleaner,
    scientific_page,
):
    result = cleaner.clean_page(scientific_page)

    assert result.page_number == scientific_page.page_number


def test_extraction_method_preservation(
    cleaner,
    scientific_page,
):
    result = cleaner.clean_page(scientific_page)

    assert (
        result.extraction_method
        == scientific_page.extraction_method
    )


def test_original_page_not_modified(
    cleaner,
    scientific_page,
):
    original_text = scientific_page.text

    result = cleaner.clean_page(scientific_page)

    assert scientific_page.text == original_text
    assert result.text != original_text
    assert result is not scientific_page


def test_blank_page_preservation(cleaner):
    page = DocumentPage(
        document_id="doc_test",
        page_number=2,
        text=" \n\t ",
    )

    result = cleaner.clean_page(page)

    assert result.text == ""
    assert result.is_empty is True
    assert result.page_number == 2


# --------------------------------------------------
# Multiple-page cleaning
# --------------------------------------------------


def test_clean_empty_page_list(cleaner):
    assert cleaner.clean_pages([]) == []


def test_multiple_page_cleaning(cleaner):
    pages = [
        DocumentPage(
            document_id="doc_test",
            page_number=1,
            text="  Introduction   text. ",
        ),
        DocumentPage(
            document_id="doc_test",
            page_number=2,
            text="  Methods   text. ",
        ),
    ]

    results = cleaner.clean_pages(pages)

    assert len(results) == 2
    assert results[0].text == "Introduction text."
    assert results[1].text == "Methods text."


def test_multiple_page_order_preservation(cleaner):
    pages = [
        DocumentPage(
            document_id="doc_test",
            page_number=number,
            text=f"  Page {number} content.  ",
        )
        for number in range(1, 4)
    ]

    results = cleaner.clean_pages(pages)

    assert [
        page.page_number for page in results
    ] == [1, 2, 3]


def test_mixed_document_identity_rejection(cleaner):
    pages = [
        DocumentPage(
            document_id="doc_first",
            page_number=1,
            text="First document.",
        ),
        DocumentPage(
            document_id="doc_second",
            page_number=2,
            text="Second document.",
        ),
    ]

    with pytest.raises(
        DocumentProcessingError,
        match="Pages must belong to the same document",
    ):
        cleaner.clean_pages(pages)


def test_cleaning_failure_handling(
    cleaner,
    scientific_page,
    monkeypatch,
):
    def failed_cleaning(text):
        raise ValueError("Simulated cleaning failure")

    monkeypatch.setattr(
        cleaner,
        "clean_text",
        failed_cleaning,
    )

    with pytest.raises(
        DocumentProcessingError,
        match="Unable to clean document page",
    ) as exc_info:
        cleaner.clean_page(scientific_page)

    assert (
        exc_info.value.document_id
        == scientific_page.document_id
    )


# --------------------------------------------------
# Repeatability and serialization
# --------------------------------------------------


def test_cleaning_idempotency(cleaner):
    text = (
        "  The \ufb01ndings   were significant.\n\n\n"
        "Accuracy was 95.2% with p < 0.05.  "
    )

    first = cleaner.clean_text(text)
    second = cleaner.clean_text(first)

    assert first == second


def test_cleaning_repeatability(
    cleaner,
    scientific_page,
):
    first = cleaner.clean_page(scientific_page)
    second = cleaner.clean_page(scientific_page)

    assert first == second


def test_cleaned_page_serialization(
    cleaner,
    scientific_page,
):
    result = cleaner.clean_page(scientific_page)

    restored = DocumentPage.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result
