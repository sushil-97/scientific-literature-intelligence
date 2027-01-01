"""Boundary-aware chunking for scientific documents."""

import hashlib
from time import perf_counter

from src.config import get_settings
from src.ingestion.exceptions import ChunkingError
from src.ingestion.models import DocumentChunk, ScientificDocument
from src.logger import get_logger

logger = get_logger(__name__)


class DocumentChunker:
    """Create overlapping scientific text chunks with source traceability."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        settings = get_settings()

        self.chunk_size = (
            settings.chunk_size
            if chunk_size is None
            else chunk_size
        )

        self.chunk_overlap = (
            settings.chunk_overlap
            if chunk_overlap is None
            else chunk_overlap
        )

        if self.chunk_size <= 0:
            raise ValueError("Chunk size must be positive")

        if self.chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot be negative")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size"
            )

    def chunk_document(
        self,
        document: ScientificDocument,
    ) -> list[DocumentChunk]:
        """Split a scientific document into traceable text chunks."""

        start_time = perf_counter()
        document_id = document.metadata.document_id

        logger.info(
            "document_chunking_started",
            document_id=document_id,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            total_pages=len(document.pages),
        )

        chunks: list[DocumentChunk] = []

        try:
            for page in document.pages:
                if page.is_empty:
                    continue

                page_chunks = self._split_text(page.text)

                for text in page_chunks:
                    chunk_index = len(chunks)

                    chunk_id = self._generate_chunk_id(
                        document_id=document_id,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        text=text,
                    )

                    chunk = DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        chunk_index=chunk_index,
                        text=text,
                        start_page=page.page_number,
                        end_page=page.page_number,
                        metadata={
                            "filename": document.metadata.filename,
                            "title": document.metadata.title,
                            "doi": document.metadata.doi,
                            "publication_year": (
                                document.metadata.publication_year
                            ),
                            "chunking_strategy": "page_boundary_aware",
                            "chunk_size": self.chunk_size,
                            "chunk_overlap": self.chunk_overlap,
                        },
                    )

                    chunks.append(chunk)

        except (TypeError, ValueError, RuntimeError) as exc:
            raise ChunkingError(
                "Unable to generate scientific document chunks",
                document_id=document_id,
            ) from exc

        if not chunks:
            raise ChunkingError(
                "Document contains no chunkable text",
                document_id=document_id,
            )

        duration_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        logger.info(
            "document_chunking_completed",
            document_id=document_id,
            total_chunks=len(chunks),
            average_chunk_characters=round(
                sum(chunk.character_count for chunk in chunks)
                / len(chunks),
                2,
            ),
            maximum_chunk_characters=max(
                chunk.character_count for chunk in chunks
            ),
            total_chunk_characters=sum(
                chunk.character_count for chunk in chunks
            ),
            duration_ms=duration_ms,
        )

        return chunks

    def _split_text(self, text: str) -> list[str]:
        """Split text using preferred natural-language boundaries."""

        text = text.strip()

        if not text:
            return []

        chunks: list[str] = []
        start = 0
        text_length = len(text)

        while start < text_length:
            maximum_end = min(
                start + self.chunk_size,
                text_length,
            )

            if maximum_end == text_length:
                end = text_length
            else:
                end = self._find_boundary(
                    text,
                    start,
                    maximum_end,
                )

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(chunk_text)

            if end >= text_length:
                break

            next_start = max(
                start + 1,
                end - self.chunk_overlap,
            )

            # Avoid starting inside a word where possible.
            while (
                next_start < end
                and next_start > 0
                and not text[next_start - 1].isspace()
                and not text[next_start].isspace()
            ):
                next_start += 1

            # Skip whitespace before the next chunk.
            while (
                next_start < text_length
                and text[next_start].isspace()
            ):
                next_start += 1

            start = next_start

        return chunks

    def _find_boundary(
        self,
        text: str,
        start: int,
        maximum_end: int,
    ) -> int:
        """Prefer paragraph, sentence, line and word boundaries."""

        minimum_end = start + max(
            self.chunk_overlap + 1,
            self.chunk_size // 2,
        )

        if minimum_end >= maximum_end:
            return maximum_end

        separators = (
            "\n\n",
            ". ",
            "? ",
            "! ",
            "\n",
            " ",
        )

        for separator in separators:
            position = text.rfind(
                separator,
                minimum_end,
                maximum_end,
            )

            if position != -1:
                return position + len(separator)

        return maximum_end

    @staticmethod
    def _generate_chunk_id(
        document_id: str,
        page_number: int,
        chunk_index: int,
        text: str,
    ) -> str:
        """Generate a deterministic identifier for a document chunk."""

        identity = (
            f"{document_id}:"
            f"{page_number}:"
            f"{chunk_index}:"
            f"{text}"
        )

        chunk_hash = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

        return f"chunk_{chunk_hash}"
