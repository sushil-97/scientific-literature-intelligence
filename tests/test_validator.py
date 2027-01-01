"""Unit tests for scientific PDF document validation."""

import hashlib
import shutil
from pathlib import Path

import pymupdf
import pytest

from src.ingestion.exceptions import (
    CorruptedDocumentError,
    DocumentAccessError,
    DocumentNotFoundError,
    DocumentSizeLimitError,
    EmptyDocumentError,
    PasswordProtectedDocumentError,
    UnsupportedFileTypeError,
)
from src.ingestion.validator import (
    DEFAULT_MAX_FILE_SIZE,
    DocumentValidator,
    ValidatedDocument,
)


@pytest.fixture
def validator():
    """Create a document validator."""

    return DocumentValidator()


@pytest.fixture
def valid_pdf(tmp_path):
    """Generate a valid two-page scientific PDF."""

    path = tmp_path / "research_paper.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text(
            (72, 72),
            "Artificial Intelligence in Healthcare",
        )

        page = document.new_page()
        page.insert_text(
            (72, 72),
            "The study evaluated 250 patients.",
        )

        document.save(str(path))

    return path


@pytest.fixture
def encrypted_pdf(tmp_path):
    """Generate a password-protected PDF."""

    path = tmp_path / "encrypted_paper.pdf"

    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "Protected scientific content.",
        )

        document.save(
            str(path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner_password",
            user_pw="user_password",
        )

    return path


def test_default_file_size_limit(validator):
    assert validator.max_file_size_bytes == DEFAULT_MAX_FILE_SIZE


@pytest.mark.parametrize("size", [0, -1, -100])
def test_invalid_file_size_configuration(size):
    with pytest.raises(
        ValueError,
        match="Maximum file size must be positive",
    ):
        DocumentValidator(max_file_size_bytes=size)


def test_valid_pdf(validator, valid_pdf):
    result = validator.validate(valid_pdf)

    assert isinstance(result, ValidatedDocument)
    assert result.filename == "research_paper.pdf"
    assert result.total_pages == 2
    assert result.file_size_bytes > 0


def test_pdf_validation_with_string_path(
    validator,
    valid_pdf,
):
    result = validator.validate(str(valid_pdf))

    assert result.total_pages == 2


def test_absolute_source_path(validator, valid_pdf):
    result = validator.validate(valid_pdf)

    assert Path(result.source_path).is_absolute()
    assert result.source_path == str(valid_pdf.resolve())


def test_file_size_accuracy(validator, valid_pdf):
    result = validator.validate(valid_pdf)

    assert result.file_size_bytes == valid_pdf.stat().st_size


def test_sha256_hash_accuracy(validator, valid_pdf):
    result = validator.validate(valid_pdf)

    expected_hash = hashlib.sha256(
        valid_pdf.read_bytes()
    ).hexdigest()

    assert result.file_hash == expected_hash
    assert len(result.file_hash) == 64


def test_document_id_format(validator, valid_pdf):
    result = validator.validate(valid_pdf)

    assert result.document_id == f"doc_{result.file_hash}"


def test_deterministic_document_identity(
    validator,
    valid_pdf,
):
    first = validator.validate(valid_pdf)
    second = validator.validate(valid_pdf)

    assert first.document_id == second.document_id
    assert first.file_hash == second.file_hash


def test_identical_content_different_filenames(
    validator,
    valid_pdf,
    tmp_path,
):
    duplicate = tmp_path / "duplicate_paper.pdf"

    shutil.copyfile(valid_pdf, duplicate)

    first = validator.validate(valid_pdf)
    second = validator.validate(duplicate)

    assert first.document_id == second.document_id
    assert first.file_hash == second.file_hash
    assert first.filename != second.filename


def test_different_content_different_identity(
    validator,
    valid_pdf,
    tmp_path,
):
    second_pdf = tmp_path / "different_paper.pdf"

    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "A different scientific research study.",
        )

        document.save(str(second_pdf))

    first = validator.validate(valid_pdf)
    second = validator.validate(second_pdf)

    assert first.document_id != second.document_id
    assert first.file_hash != second.file_hash


def test_missing_document(validator, tmp_path):
    missing_file = tmp_path / "missing.pdf"

    with pytest.raises(DocumentNotFoundError):
        validator.validate(missing_file)


def test_directory_instead_of_file(
    validator,
    tmp_path,
):
    directory = tmp_path / "directory.pdf"
    directory.mkdir()

    with pytest.raises(UnsupportedFileTypeError):
        validator.validate(directory)


@pytest.mark.parametrize(
    "extension",
    [".txt", ".docx", ".csv", ".jpg"],
)
def test_unsupported_file_extension(
    validator,
    tmp_path,
    extension,
):
    path = tmp_path / f"document{extension}"
    path.write_text("Scientific content")

    with pytest.raises(UnsupportedFileTypeError):
        validator.validate(path)


def test_uppercase_pdf_extension(
    validator,
    valid_pdf,
    tmp_path,
):
    uppercase_pdf = tmp_path / "PAPER.PDF"

    shutil.copyfile(valid_pdf, uppercase_pdf)

    result = validator.validate(uppercase_pdf)

    assert result.filename == "PAPER.PDF"
    assert result.total_pages == 2


def test_empty_pdf_file(validator, tmp_path):
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.touch()

    with pytest.raises(EmptyDocumentError):
        validator.validate(empty_pdf)


def test_corrupted_pdf(validator, tmp_path):
    corrupted_pdf = tmp_path / "corrupted.pdf"

    corrupted_pdf.write_bytes(
        b"%PDF-1.7\nInvalid PDF content"
    )

    with pytest.raises(CorruptedDocumentError):
        validator.validate(corrupted_pdf)


def test_non_pdf_content_with_pdf_extension(
    validator,
    tmp_path,
):
    fake_pdf = tmp_path / "fake.pdf"

    fake_pdf.write_bytes(
        b"This is not a valid PDF document."
    )

    with pytest.raises(
        (CorruptedDocumentError, UnsupportedFileTypeError)
    ):
        validator.validate(fake_pdf)


def test_password_protected_pdf(
    validator,
    encrypted_pdf,
):
    with pytest.raises(PasswordProtectedDocumentError):
        validator.validate(encrypted_pdf)


def test_file_exceeds_size_limit(valid_pdf):
    validator = DocumentValidator(
        max_file_size_bytes=valid_pdf.stat().st_size - 1
    )

    with pytest.raises(DocumentSizeLimitError):
        validator.validate(valid_pdf)


def test_file_at_exact_size_limit(valid_pdf):
    validator = DocumentValidator(
        max_file_size_bytes=valid_pdf.stat().st_size
    )

    result = validator.validate(valid_pdf)

    assert result.file_size_bytes == valid_pdf.stat().st_size


def test_document_access_failure(
    validator,
    valid_pdf,
    monkeypatch,
):
    original_open = Path.open

    def blocked_open(self, *args, **kwargs):
        if self == valid_pdf:
            raise PermissionError("Access denied")

        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", blocked_open)

    with pytest.raises(DocumentAccessError):
        validator.validate(valid_pdf)


def test_blank_page_pdf(validator, tmp_path):
    path = tmp_path / "blank_page.pdf"

    with pymupdf.open() as document:
        document.new_page()
        document.save(str(path))

    result = validator.validate(path)

    assert result.total_pages == 1


def test_validation_result_serialization(
    validator,
    valid_pdf,
):
    result = validator.validate(valid_pdf)

    serialized = result.model_dump_json()

    restored = ValidatedDocument.model_validate_json(
        serialized
    )

    assert restored == result


def test_validation_error_structure(
    validator,
    tmp_path,
):
    with pytest.raises(DocumentNotFoundError) as exc_info:
        validator.validate(tmp_path / "missing.pdf")

    error = exc_info.value.to_dict()

    assert error["error_code"] == "DOCUMENT_NOT_FOUND"
    assert error["document_id"] is None
    assert "missing.pdf" in error["message"]
