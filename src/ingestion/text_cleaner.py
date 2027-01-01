"""Scientific text cleaning and normalization."""

import re
import unicodedata
from time import perf_counter

from src.ingestion.exceptions import DocumentProcessingError
from src.ingestion.models import DocumentPage
from src.logger import get_logger

logger = get_logger(__name__)

LIGATURE_TRANSLATIONS = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    }
)

INVISIBLE_CHARACTERS = str.maketrans(
    {
        "\u200b": None,
        "\u2060": None,
        "\ufeff": None,
    }
)

CONTROL_CHARACTER_PATTERN = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)

SOFT_HYPHEN_LINE_BREAK_PATTERN = re.compile(
    r"\u00ad[ \t]*\n[ \t]*"
)

HORIZONTAL_WHITESPACE_PATTERN = re.compile(
    r"[^\S\n]+"
)

EXCESSIVE_LINE_BREAK_PATTERN = re.compile(
    r"\n{3,}"
)


class TextCleaner:
    """Normalize scientific text while preserving its meaning."""

    def clean_text(self, text: str) -> str:
        """Clean extracted text without removing scientific notation."""

        if not text:
            return ""

        # Normalize line endings.
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        # Normalize Unicode without compatibility transformations.
        text = unicodedata.normalize("NFC", text)

        # Expand common PDF ligatures.
        text = text.translate(LIGATURE_TRANSLATIONS)

        # Remove selected invisible formatting characters.
        text = text.translate(INVISIBLE_CHARACTERS)

        # Remove non-printable control characters.
        text = CONTROL_CHARACTER_PATTERN.sub("", text)

        # Repair line breaks introduced by discretionary hyphens.
        text = SOFT_HYPHEN_LINE_BREAK_PATTERN.sub("", text)
        text = text.replace("\u00ad", "")

        # Normalize horizontal whitespace.
        text = HORIZONTAL_WHITESPACE_PATTERN.sub(" ", text)

        # Remove unnecessary whitespace around individual lines.
        text = "\n".join(
            line.strip()
            for line in text.split("\n")
        )

        # Preserve paragraph boundaries.
        text = EXCESSIVE_LINE_BREAK_PATTERN.sub(
            "\n\n",
            text,
        )

        return text.strip()

    def clean_page(
        self,
        page: DocumentPage,
    ) -> DocumentPage:
        """Clean a page while preserving its source information."""

        try:
            cleaned_text = self.clean_text(page.text)

            return DocumentPage(
                document_id=page.document_id,
                page_number=page.page_number,
                text=cleaned_text,
                extraction_method=page.extraction_method,
            )

        except (TypeError, ValueError) as exc:
            raise DocumentProcessingError(
                f"Unable to clean document page {page.page_number}",
                document_id=page.document_id,
            ) from exc

    def clean_pages(
        self,
        pages: list[DocumentPage],
    ) -> list[DocumentPage]:
        """Clean multiple pages and record preprocessing statistics."""

        if not pages:
            return []

        start_time = perf_counter()

        document_id = pages[0].document_id

        if any(
            page.document_id != document_id
            for page in pages
        ):
            raise DocumentProcessingError(
                "Pages must belong to the same document",
                document_id=document_id,
            )

        logger.info(
            "text_cleaning_started",
            document_id=document_id,
            total_pages=len(pages),
        )

        original_characters = sum(
            page.character_count
            for page in pages
        )

        cleaned_pages = [
            self.clean_page(page)
            for page in pages
        ]

        cleaned_characters = sum(
            page.character_count
            for page in cleaned_pages
        )

        duration_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        logger.info(
            "text_cleaning_completed",
            document_id=document_id,
            total_pages=len(cleaned_pages),
            original_characters=original_characters,
            cleaned_characters=cleaned_characters,
            character_count_change=(
                cleaned_characters - original_characters
            ),
            empty_pages=sum(
                page.is_empty
                for page in cleaned_pages
            ),
            duration_ms=duration_ms,
        )

        return cleaned_pages
