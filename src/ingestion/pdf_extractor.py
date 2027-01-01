"""Page-level text extraction for scientific PDF documents."""

import hashlib
from pathlib import Path
from time import perf_counter

import pymupdf

from src.ingestion.exceptions import (
    DocumentAccessError,
    NoExtractableTextError,
    TextExtractionError,
)
from src.ingestion.models import DocumentPage
from src.ingestion.validator import ValidatedDocument
from src.logger import get_logger

logger = get_logger(__name__)


class PDFExtractor:
    """Extract scientific PDF text while preserving page traceability."""

    def extract(
        self,
        validated_document: ValidatedDocument,
    ) -> list[DocumentPage]:
        """Extract page-level text from a validated PDF."""

        start_time = perf_counter()

        document_id = validated_document.document_id
        path = Path(validated_document.source_path)

        logger.info(
            "pdf_extraction_started",
            document_id=document_id,
            filename=validated_document.filename,
            expected_pages=validated_document.total_pages,
        )

        pages: list[DocumentPage] = []

        try:
            with path.open("rb") as file:
                pdf_data = file.read(
                    validated_document.file_size_bytes + 1
                )

            if (
                len(pdf_data) != validated_document.file_size_bytes
                or hashlib.sha256(pdf_data).hexdigest()
                != validated_document.file_hash
            ):
                raise TextExtractionError(
                    "Document content changed after validation",
                    document_id=document_id,
                )

            with pymupdf.open(
                stream=pdf_data,
                filetype="pdf",
            ) as document:
                if document.needs_pass:
                    raise TextExtractionError(
                        "PDF requires authentication",
                        document_id=document_id,
                    )

                if document.page_count != validated_document.total_pages:
                    raise TextExtractionError(
                        "PDF page count changed after validation",
                        document_id=document_id,
                    )

                for page_index, page in enumerate(document):
                    extracted_text = page.get_text(
                        "text",
                        sort=True,
                    )

                    document_page = DocumentPage(
                        document_id=document_id,
                        page_number=page_index + 1,
                        text=extracted_text,
                        extraction_method="pymupdf",
                    )

                    pages.append(document_page)

                    if document_page.is_empty:
                        logger.warning(
                            "empty_pdf_page_detected",
                            document_id=document_id,
                            page_number=page_index + 1,
                        )

        except OSError as exc:
            raise DocumentAccessError(
                "Unable to access PDF during extraction",
                document_id=document_id,
            ) from exc

        except (RuntimeError, ValueError) as exc:
            raise TextExtractionError(
                "Unable to extract text from PDF",
                document_id=document_id,
            ) from exc

        if not pages or all(page.is_empty for page in pages):
            raise NoExtractableTextError(
                "PDF contains no extractable text",
                document_id=document_id,
            )

        duration_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        total_characters = sum(
            page.character_count for page in pages
        )

        total_words = sum(
            page.word_count for page in pages
        )

        empty_pages = sum(
            page.is_empty for page in pages
        )

        logger.info(
            "pdf_extraction_completed",
            document_id=document_id,
            total_pages=len(pages),
            total_characters=total_characters,
            total_words=total_words,
            empty_pages=empty_pages,
            duration_ms=duration_ms,
        )

        return pages
