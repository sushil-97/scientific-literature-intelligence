"""Bibliographic metadata extraction for scientific PDF documents."""

import hashlib
import re
from pathlib import Path
from time import perf_counter

import pymupdf

from src.ingestion.exceptions import MetadataExtractionError
from src.ingestion.models import DocumentMetadata, DocumentPage
from src.ingestion.validator import ValidatedDocument
from src.logger import get_logger

logger = get_logger(__name__)

DOI_PATTERN = re.compile(
    r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+",
    re.IGNORECASE,
)

PUBLICATION_YEAR_PATTERN = re.compile(
    r"\b(?:published|publication\s+year)"
    r"\s*(?:online\s*)?[:\-]?\s*(?:in\s+)?"
    r"((?:19|20)\d{2})\b",
    re.IGNORECASE,
)

AUTHOR_SEPARATOR = re.compile(r"\s*[;|]\s*")
KEYWORD_SEPARATOR = re.compile(r"\s*[,;|]\s*")

INVALID_METADATA_VALUES = {
    "",
    "unknown",
    "untitled",
    "none",
    "n/a",
    "null",
}


class MetadataExtractor:
    """Extract bibliographic and technical document metadata."""

    def extract(
        self,
        validated_document: ValidatedDocument,
        pages: list[DocumentPage],
    ) -> DocumentMetadata:
        """Extract metadata from a validated scientific PDF."""

        start_time = perf_counter()
        document_id = validated_document.document_id

        logger.info(
            "metadata_extraction_started",
            document_id=document_id,
        )

        try:
            if len(pages) != validated_document.total_pages:
                raise MetadataExtractionError(
                    "Page count does not match validated document",
                    document_id=document_id,
                )

            for expected_number, page in enumerate(pages, start=1):
                if (
                    page.document_id != document_id
                    or page.page_number != expected_number
                ):
                    raise MetadataExtractionError(
                        "Page identity or ordering is inconsistent",
                        document_id=document_id,
                    )

            raw_metadata = self._read_pdf_metadata(
                validated_document
            )

            first_page_text = pages[0].text if pages else ""

            title = self._clean_value(
                raw_metadata.get("title")
            )

            authors = self._extract_authors(
                raw_metadata.get("author")
            )

            subject = self._clean_value(
                raw_metadata.get("subject")
            )

            keywords = self._extract_keywords(
                raw_metadata.get("keywords")
            )

            doi = self._extract_doi(
                raw_metadata,
                first_page_text,
            )

            publication_year = self._extract_publication_year(
                first_page_text
            )

            metadata = DocumentMetadata(
                document_id=document_id,
                filename=validated_document.filename,
                source_path=validated_document.source_path,
                file_size_bytes=validated_document.file_size_bytes,
                file_hash=validated_document.file_hash,
                title=title,
                authors=authors,
                subject=subject,
                keywords=keywords,
                doi=doi,
                publication_year=publication_year,
                total_pages=validated_document.total_pages,
            )

        except (OSError, RuntimeError, ValueError) as exc:
            raise MetadataExtractionError(
                "Unable to extract scientific document metadata",
                document_id=document_id,
            ) from exc

        duration_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        logger.info(
            "metadata_extraction_completed",
            document_id=document_id,
            title_available=metadata.title is not None,
            author_count=len(metadata.authors),
            keyword_count=len(metadata.keywords),
            doi_available=metadata.doi is not None,
            publication_year_available=(
                metadata.publication_year is not None
            ),
            duration_ms=duration_ms,
        )

        return metadata

    @staticmethod
    def _read_pdf_metadata(
        validated_document: ValidatedDocument,
    ) -> dict:
        """Read embedded metadata after verifying file integrity."""

        path = Path(validated_document.source_path)

        with path.open("rb") as file:
            pdf_data = file.read(
                validated_document.file_size_bytes + 1
            )

        if (
            len(pdf_data) != validated_document.file_size_bytes
            or hashlib.sha256(pdf_data).hexdigest()
            != validated_document.file_hash
        ):
            raise MetadataExtractionError(
                "Document content changed after validation",
                document_id=validated_document.document_id,
            )

        with pymupdf.open(
            stream=pdf_data,
            filetype="pdf",
        ) as document:
            return document.metadata or {}

    @staticmethod
    def _clean_value(value: str | None) -> str | None:
        """Normalize metadata and remove placeholder values."""

        if not value:
            return None

        cleaned = " ".join(value.split())

        if cleaned.lower() in INVALID_METADATA_VALUES:
            return None

        return cleaned

    @classmethod
    def _extract_authors(
        cls,
        value: str | None,
    ) -> list[str]:
        """Extract authors from embedded PDF metadata."""

        cleaned = cls._clean_value(value)

        if cleaned is None:
            return []

        authors = [
            author.strip()
            for author in AUTHOR_SEPARATOR.split(cleaned)
            if author.strip()
        ]

        return list(dict.fromkeys(authors))

    @classmethod
    def _extract_keywords(
        cls,
        value: str | None,
    ) -> list[str]:
        """Extract and deduplicate document keywords."""

        cleaned = cls._clean_value(value)

        if cleaned is None:
            return []

        keywords = [
            keyword.strip()
            for keyword in KEYWORD_SEPARATOR.split(cleaned)
            if keyword.strip()
        ]

        return list(dict.fromkeys(keywords))

    @staticmethod
    def _extract_doi(
        metadata: dict,
        first_page_text: str,
    ) -> str | None:
        """Identify an unambiguous DOI candidate."""

        sources = [
            metadata.get("doi") or "",
            metadata.get("subject") or "",
            metadata.get("keywords") or "",
            first_page_text,
        ]

        candidates = set()

        for source in sources:
            for match in DOI_PATTERN.finditer(source):
                candidate = match.group().rstrip(".,;:")

                while (
                    candidate.endswith(")")
                    and candidate.count(")") > candidate.count("(")
                ):
                    candidate = candidate[:-1]

                candidates.add(candidate.lower())

        if len(candidates) == 1:
            return next(iter(candidates))

        return None

    @staticmethod
    def _extract_publication_year(
        first_page_text: str,
    ) -> int | None:
        """Extract an explicitly identified publication year."""

        years = {
            int(match.group(1))
            for match in PUBLICATION_YEAR_PATTERN.finditer(
                first_page_text
            )
        }

        if len(years) == 1:
            return next(iter(years))

        return None
