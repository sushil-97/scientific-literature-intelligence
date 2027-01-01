"""Validation and identity generation for scientific PDF documents."""

import hashlib
from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field

from src.ingestion.exceptions import (
    CorruptedDocumentError,
    DocumentAccessError,
    DocumentNotFoundError,
    DocumentSizeLimitError,
    EmptyDocumentError,
    PasswordProtectedDocumentError,
    UnsupportedFileTypeError,
)
from src.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MAX_FILE_SIZE = 50 * 1024 * 1024
HASH_BUFFER_SIZE = 64 * 1024


class ValidatedDocument(BaseModel):
    """Validated document information for downstream ingestion."""

    document_id: str
    filename: str
    source_path: str
    file_size_bytes: int = Field(gt=0)
    file_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    total_pages: int = Field(gt=0)


class DocumentValidator:
    """Validate scientific PDF documents before ingestion."""

    def __init__(
        self,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE,
    ) -> None:
        if max_file_size_bytes <= 0:
            raise ValueError("Maximum file size must be positive")

        self.max_file_size_bytes = max_file_size_bytes

    def validate(
        self,
        file_path: str | Path,
    ) -> ValidatedDocument:
        """Validate a PDF and return its verified file information."""

        path = Path(file_path)

        logger.info(
            "document_validation_started",
            filename=path.name,
        )

        file_size = self._validate_file(path)

        file_hash = self._generate_file_hash(path)

        document_id = f"doc_{file_hash}"

        total_pages = self._validate_pdf(
            path,
            document_id,
        )

        result = ValidatedDocument(
            document_id=document_id,
            filename=path.name,
            source_path=str(path.resolve()),
            file_size_bytes=file_size,
            file_hash=file_hash,
            total_pages=total_pages,
        )

        logger.info(
            "document_validation_completed",
            document_id=document_id,
            filename=path.name,
            file_size_bytes=file_size,
            total_pages=total_pages,
        )

        return result

    def _validate_file(self, path: Path) -> int:
        """Validate file existence, type, accessibility and size."""

        try:
            if not path.exists():
                raise DocumentNotFoundError(
                    f"Document not found: {path.name}"
                )

            if not path.is_file():
                raise UnsupportedFileTypeError(
                    "Document path must reference a regular file"
                )

            if path.suffix.lower() != ".pdf":
                raise UnsupportedFileTypeError(
                    "Only PDF documents are supported"
                )

            file_size = path.stat().st_size

        except OSError as exc:
            raise DocumentAccessError(
                f"Unable to access document: {path.name}"
            ) from exc

        if file_size == 0:
            raise EmptyDocumentError(
                "Document contains no file data"
            )

        if file_size > self.max_file_size_bytes:
            raise DocumentSizeLimitError(
                "Document exceeds the configured file size limit"
            )

        return file_size

    @staticmethod
    def _generate_file_hash(path: Path) -> str:
        """Generate a SHA-256 hash without loading the entire file."""

        sha256 = hashlib.sha256()

        try:
            with path.open("rb") as file:
                while block := file.read(HASH_BUFFER_SIZE):
                    sha256.update(block)

        except OSError as exc:
            raise DocumentAccessError(
                f"Unable to read document: {path.name}"
            ) from exc

        return sha256.hexdigest()

    @staticmethod
    def _validate_pdf(
        path: Path,
        document_id: str,
    ) -> int:
        """Verify PDF format, integrity, encryption and page count."""

        try:
            with pymupdf.open(str(path)) as document:
                if not document.is_pdf:
                    raise UnsupportedFileTypeError(
                        "File content is not a valid PDF",
                        document_id=document_id,
                    )

                if document.needs_pass:
                    raise PasswordProtectedDocumentError(
                        "PDF requires a password",
                        document_id=document_id,
                    )

                if document.is_repaired:
                    raise CorruptedDocumentError(
                        "PDF contains structural damage",
                        document_id=document_id,
                    )

                if document.page_count == 0:
                    raise EmptyDocumentError(
                        "PDF contains no pages",
                        document_id=document_id,
                    )

                return document.page_count

        except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
            raise CorruptedDocumentError(
                "PDF is corrupted or unreadable",
                document_id=document_id,
            ) from exc

        except OSError as exc:
            raise DocumentAccessError(
                "PDF could not be accessed",
                document_id=document_id,
            ) from exc
