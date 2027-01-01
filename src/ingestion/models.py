"""Data models for scientific document ingestion."""

from datetime import datetime, timezone

from pydantic import BaseModel, Field, model_validator


class DocumentMetadata(BaseModel):
    """Metadata associated with a scientific document."""

    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    file_size_bytes: int = Field(gt=0)
    file_hash: str = Field(pattern=r"^[a-f0-9]{64}$")

    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    subject: str | None = None
    keywords: list[str] = Field(default_factory=list)
    doi: str | None = None
    publication_year: int | None = Field(
        default=None,
        ge=1000,
        le=9999,
    )

    total_pages: int = Field(gt=0)

    ingested_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class DocumentPage(BaseModel):
    """Extracted content from an individual document page."""

    document_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    text: str
    extraction_method: str = "pymupdf"

    @property
    def character_count(self) -> int:
        """Return the number of extracted characters."""

        return len(self.text)

    @property
    def word_count(self) -> int:
        """Return the number of extracted words."""

        return len(self.text.split())

    @property
    def is_empty(self) -> bool:
        """Identify pages without meaningful text."""

        return not self.text.strip()


class ScientificDocument(BaseModel):
    """Complete scientific document with page-level content."""

    metadata: DocumentMetadata
    pages: list[DocumentPage] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_pages(self) -> "ScientificDocument":
        """Ensure document and page metadata are consistent."""

        if len(self.pages) != self.metadata.total_pages:
            raise ValueError(
                "Extracted page count must match document metadata"
            )

        for expected_number, page in enumerate(self.pages, start=1):
            if page.document_id != self.metadata.document_id:
                raise ValueError(
                    "Page document_id must match document metadata"
                )

            if page.page_number != expected_number:
                raise ValueError(
                    "Pages must be sequential and correctly ordered"
                )

        return self

    @property
    def full_text(self) -> str:
        """Combine extracted text from all document pages."""

        return "\n\n".join(page.text for page in self.pages)

    @property
    def total_characters(self) -> int:
        """Return the total extracted character count."""

        return sum(page.character_count for page in self.pages)

    @property
    def total_words(self) -> int:
        """Return the total page-level word count."""

        return sum(page.word_count for page in self.pages)

    @property
    def empty_page_count(self) -> int:
        """Return the number of pages without extracted text."""

        return sum(page.is_empty for page in self.pages)


class DocumentChunk(BaseModel):
    """Text chunk prepared for downstream retrieval."""

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)

    text: str = Field(min_length=1)

    start_page: int = Field(ge=1)
    end_page: int = Field(ge=1)

    section_title: str | None = None

    metadata: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def validate_chunk(self) -> "DocumentChunk":
        """Validate chunk content and source page range."""

        if not self.text.strip():
            raise ValueError("Chunk text must not be empty")

        if self.end_page < self.start_page:
            raise ValueError(
                "end_page must be greater than or equal to start_page"
            )

        return self

    @property
    def character_count(self) -> int:
        """Return the chunk character count."""

        return len(self.text)

    @property
    def word_count(self) -> int:
        """Return the chunk word count."""

        return len(self.text.split())
