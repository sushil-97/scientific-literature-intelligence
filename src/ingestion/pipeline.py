"""End-to-end scientific document ingestion pipeline."""

from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, Field

from src.ingestion.chunker import DocumentChunker
from src.ingestion.exceptions import (
    DocumentProcessingError,
    IngestionError,
)
from src.ingestion.metadata_extractor import MetadataExtractor
from src.ingestion.models import DocumentChunk, ScientificDocument
from src.ingestion.pdf_extractor import PDFExtractor
from src.ingestion.text_cleaner import TextCleaner
from src.ingestion.validator import DocumentValidator
from src.logger import get_logger

logger = get_logger(__name__)


class IngestionMetrics(BaseModel):
    """Performance and quality metrics for document ingestion."""

    total_pages: int = Field(gt=0)
    total_chunks: int = Field(gt=0)
    total_characters: int = Field(ge=0)
    total_words: int = Field(ge=0)
    empty_pages: int = Field(ge=0)
    average_chunk_characters: float = Field(ge=0)
    duration_ms: float = Field(ge=0)

    stage_durations_ms: dict[str, float] = Field(
        default_factory=dict
    )


class IngestionResult(BaseModel):
    """Complete result of a successful document ingestion."""

    document: ScientificDocument
    chunks: list[DocumentChunk] = Field(min_length=1)
    metrics: IngestionMetrics


class DocumentIngestionPipeline:
    """Orchestrate scientific document ingestion components."""

    def __init__(
        self,
        validator: DocumentValidator | None = None,
        extractor: PDFExtractor | None = None,
        metadata_extractor: MetadataExtractor | None = None,
        cleaner: TextCleaner | None = None,
        chunker: DocumentChunker | None = None,
    ) -> None:
        self.validator = (
            validator if validator is not None
            else DocumentValidator()
        )

        self.extractor = (
            extractor if extractor is not None
            else PDFExtractor()
        )

        self.metadata_extractor = (
            metadata_extractor
            if metadata_extractor is not None
            else MetadataExtractor()
        )

        self.cleaner = (
            cleaner if cleaner is not None
            else TextCleaner()
        )

        self.chunker = (
            chunker if chunker is not None
            else DocumentChunker()
        )

    @staticmethod
    def _elapsed_ms(start_time: float) -> float:
        """Calculate elapsed execution time in milliseconds."""

        return round(
            (perf_counter() - start_time) * 1000,
            2,
        )

    def ingest(
        self,
        file_path: str | Path,
    ) -> IngestionResult:
        """Process a scientific PDF from validation to chunking."""

        pipeline_start = perf_counter()
        path = Path(file_path)

        stage_durations: dict[str, float] = {}
        document_id: str | None = None
        current_stage = "validation"

        logger.info(
            "document_ingestion_started",
            filename=path.name,
        )

        try:
            # Stage 1: Document validation.
            stage_start = perf_counter()

            validated_document = self.validator.validate(path)
            document_id = validated_document.document_id

            stage_durations["validation"] = self._elapsed_ms(
                stage_start
            )

            # Stage 2: PDF text extraction.
            current_stage = "text_extraction"
            stage_start = perf_counter()

            extracted_pages = self.extractor.extract(
                validated_document
            )

            stage_durations["text_extraction"] = self._elapsed_ms(
                stage_start
            )

            # Stage 3: Bibliographic metadata extraction.
            current_stage = "metadata_extraction"
            stage_start = perf_counter()

            metadata = self.metadata_extractor.extract(
                validated_document,
                extracted_pages,
            )

            stage_durations["metadata_extraction"] = (
                self._elapsed_ms(stage_start)
            )

            # Stage 4: Scientific text preprocessing.
            current_stage = "text_cleaning"
            stage_start = perf_counter()

            cleaned_pages = self.cleaner.clean_pages(
                extracted_pages
            )

            stage_durations["text_cleaning"] = self._elapsed_ms(
                stage_start
            )

            # Stage 5: Structured document construction.
            current_stage = "document_construction"
            stage_start = perf_counter()

            document = ScientificDocument(
                metadata=metadata,
                pages=cleaned_pages,
            )

            stage_durations["document_construction"] = (
                self._elapsed_ms(stage_start)
            )

            # Stage 6: Document chunking.
            current_stage = "chunking"
            stage_start = perf_counter()

            chunks = self.chunker.chunk_document(document)

            stage_durations["chunking"] = self._elapsed_ms(
                stage_start
            )

            # Stage 7: Ingestion metrics and result.
            current_stage = "result_construction"

            metrics = IngestionMetrics(
                total_pages=len(document.pages),
                total_chunks=len(chunks),
                total_characters=document.total_characters,
                total_words=document.total_words,
                empty_pages=document.empty_page_count,
                average_chunk_characters=round(
                    sum(
                        chunk.character_count
                        for chunk in chunks
                    ) / len(chunks),
                    2,
                ),
                duration_ms=self._elapsed_ms(pipeline_start),
                stage_durations_ms=stage_durations,
            )

            result = IngestionResult(
                document=document,
                chunks=chunks,
                metrics=metrics,
            )

        except IngestionError as exc:
            logger.error(
                "document_ingestion_failed",
                filename=path.name,
                document_id=exc.document_id or document_id,
                stage=current_stage,
                error_code=exc.error_code,
                duration_ms=self._elapsed_ms(pipeline_start),
            )

            raise

        except Exception as exc:
            logger.error(
                "document_ingestion_unexpected_failure",
                filename=path.name,
                document_id=document_id,
                stage=current_stage,
                error_type=type(exc).__name__,
                duration_ms=self._elapsed_ms(pipeline_start),
            )

            raise DocumentProcessingError(
                f"Document ingestion failed during {current_stage}",
                document_id=document_id,
            ) from exc

        logger.info(
            "document_ingestion_completed",
            document_id=document_id,
            filename=path.name,
            total_pages=metrics.total_pages,
            total_chunks=metrics.total_chunks,
            total_words=metrics.total_words,
            duration_ms=metrics.duration_ms,
            stage_durations_ms=metrics.stage_durations_ms,
        )

        return result
