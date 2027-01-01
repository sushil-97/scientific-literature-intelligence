"""Custom exceptions for scientific document ingestion."""


class IngestionError(Exception):
    """Base exception for all document ingestion failures."""

    error_code = "INGESTION_ERROR"

    def __init__(
        self,
        message: str,
        document_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.document_id = document_id

    def to_dict(self) -> dict[str, str | None]:
        """Return a structured representation of the error."""

        return {
            "error_code": self.error_code,
            "message": self.message,
            "document_id": self.document_id,
        }


class DocumentValidationError(IngestionError):
    """Raised when a document fails validation."""

    error_code = "DOCUMENT_VALIDATION_ERROR"


class DocumentNotFoundError(DocumentValidationError):
    """Raised when the requested document does not exist."""

    error_code = "DOCUMENT_NOT_FOUND"


class UnsupportedFileTypeError(DocumentValidationError):
    """Raised when the document file type is unsupported."""

    error_code = "UNSUPPORTED_FILE_TYPE"


class EmptyDocumentError(DocumentValidationError):
    """Raised when a document contains no file data or pages."""

    error_code = "EMPTY_DOCUMENT"


class DocumentSizeLimitError(DocumentValidationError):
    """Raised when a document exceeds the allowed file size."""

    error_code = "DOCUMENT_SIZE_LIMIT_EXCEEDED"


class CorruptedDocumentError(DocumentValidationError):
    """Raised when a document is corrupted or unreadable."""

    error_code = "CORRUPTED_DOCUMENT"


class PasswordProtectedDocumentError(DocumentValidationError):
    """Raised when a document requires authentication."""

    error_code = "PASSWORD_PROTECTED_DOCUMENT"


class DocumentAccessError(DocumentValidationError):
    """Raised when a document cannot be accessed."""

    error_code = "DOCUMENT_ACCESS_ERROR"


class TextExtractionError(IngestionError):
    """Raised when document text extraction fails."""

    error_code = "TEXT_EXTRACTION_ERROR"


class NoExtractableTextError(TextExtractionError):
    """Raised when no meaningful text can be extracted."""

    error_code = "NO_EXTRACTABLE_TEXT"


class MetadataExtractionError(IngestionError):
    """Raised when document metadata extraction fails."""

    error_code = "METADATA_EXTRACTION_ERROR"


class DocumentProcessingError(IngestionError):
    """Raised when document preprocessing fails."""

    error_code = "DOCUMENT_PROCESSING_ERROR"


class ChunkingError(DocumentProcessingError):
    """Raised when document chunking fails."""

    error_code = "CHUNKING_ERROR"


class DocumentStorageError(IngestionError):
    """Raised when document storage or persistence fails."""

    error_code = "DOCUMENT_STORAGE_ERROR"
