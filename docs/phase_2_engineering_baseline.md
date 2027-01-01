# Phase 2 — Scientific Document Ingestion: Engineering Baseline

## 1. Project Information

- Project: Scientific Literature Intelligence System (SLIS)
- Phase: 2 — Scientific Document Ingestion
- Status: Completed
- Baseline Date: 2027-01-01
- Language: Python
- CI Environments: Python 3.11 and 3.12

## 2. Objective

Establish a reliable, modular and testable scientific document
ingestion foundation for a Retrieval-Augmented Generation (RAG)
and knowledge graph intelligence system.

The ingestion layer converts scientific PDF documents into
structured, traceable text chunks suitable for downstream
embedding generation, vector indexing and evidence-grounded
answer generation.

## 3. Implemented Architecture

Scientific PDF
    |
    v
Document Validation
    |
    v
SHA-256 Integrity Verification
    |
    v
Page-Level PDF Text Extraction
    |
    v
Bibliographic Metadata Extraction
    |
    v
Scientific Text Cleaning and Normalization
    |
    v
Structured Document Construction
    |
    v
Boundary-Aware Document Chunking
    |
    v
Ingestion Result
    |
    +-- Scientific Document
    +-- Traceable Document Chunks
    +-- Ingestion Performance Metrics

## 4. Implementation Components

| Component | Responsibility |
|---|---|
| config.py | Centralized application configuration |
| logger.py | Structured application logging |
| models.py | Validated scientific document data models |
| exceptions.py | Domain-specific exception hierarchy |
| validator.py | PDF validation and document identity generation |
| pdf_extractor.py | Page-level scientific text extraction |
| metadata_extractor.py | Bibliographic metadata extraction |
| text_cleaner.py | Scientific text normalization |
| chunker.py | Boundary-aware overlapping text chunking |
| pipeline.py | End-to-end ingestion orchestration |

## 5. Engineering Capabilities

### Document Validation

- PDF file type verification
- File existence and accessibility checks
- Configurable maximum file size
- Corrupted PDF detection
- Password-protected PDF rejection
- Structurally repaired PDF rejection
- Empty document rejection

### Document Integrity

- SHA-256 content hashing
- Deterministic document identifiers
- File modification detection after validation
- Duplicate content identification through content hashes

### Scientific Text Extraction

- Page-level text extraction using PyMuPDF
- Original page number preservation
- Empty page detection
- Scientific evidence preservation in tested inputs
- Document identity consistency

### Metadata Extraction

- Document title
- Author names
- Subject
- Keywords
- Digital Object Identifier (DOI)
- Publication year
- File identity and size
- Total page count

Metadata extraction follows conservative rules to avoid
assigning ambiguous DOI and publication year values.

### Scientific Text Normalization

- Unicode NFC normalization
- Ligature normalization
- Invisible character removal
- Control character removal
- Soft hyphen normalization
- Whitespace normalization
- Paragraph boundary preservation
- Scientific notation preservation in tested inputs

### Document Chunking

- Configurable character-based chunk size
- Configurable chunk overlap
- Default chunk size: 1000 characters
- Default chunk overlap: 200 characters
- Preferred natural-language boundaries
- Page-boundary-aware chunk generation
- Deterministic chunk identifiers
- Source document and page traceability
- Metadata propagation
- Empty content filtering

### Pipeline Orchestration

- Modular ingestion components
- Dependency injection
- Domain-specific error propagation
- Unexpected exception wrapping
- Fail-fast processing
- Structured ingestion results
- Recovery through subsequent valid ingestion requests

### Observability

- Structured application logs
- Document-level processing metrics
- Stage-level processing duration
- Total page count
- Total chunk count
- Character and word counts
- Empty page count
- Average chunk character count

## 6. Automated Testing Strategy

The project uses Pytest for automated testing.

Testing approaches include:

- Unit testing
- Integration testing
- Parameterized testing
- Boundary condition testing
- Fault injection
- Mock-based testing
- Exception propagation testing
- Data integrity testing
- Serialization testing
- Deterministic identifier testing
- Scientific evidence preservation testing
- Source traceability testing
- Pipeline recovery testing

## 7. Testing Modules

| Test Module | Responsibility |
|---|---|
| test_config.py | Configuration validation |
| test_logger.py | Structured logging verification |
| test_ingestion_models.py | Scientific data model validation |
| test_validator.py | PDF validation testing |
| test_pdf_extractor.py | PDF extraction testing |
| test_metadata_extractor.py | Metadata extraction testing |
| test_text_cleaner.py | Scientific text normalization testing |
| test_chunker.py | Document chunking testing |
| test_ingestion_pipeline.py | End-to-end integration testing |
| test_validator_edge_cases.py | Defensive validation testing |
| test_pdf_extractor_edge_cases.py | Defensive extraction testing |
| test_chunker_edge_cases.py | Defensive chunking testing |

## 8. Verified Engineering Baseline

| Metric | Result |
|---|---:|
| Total passing automated tests | 361 |
| Failed tests | 0 |
| Test execution duration | 2.82 seconds |
| Executable statements | 579 |
| Covered statements | 579 |
| Uncovered statements | 0 |
| Statement coverage | 100% |
| Automated testing modules | 12 |
| Minimum CI coverage threshold | 95% |

Results are based on the reported successful GitHub Actions
execution at the completion of Phase 2.

Execution duration is specific to the recorded CI environment
and may vary across subsequent executions.

## 9. Component-Level Coverage

| Source Module | Statements | Missed | Coverage |
|---|---:|---:|---:|
| src/__init__.py | 1 | 0 | 100% |
| src/config.py | 37 | 0 | 100% |
| src/ingestion/__init__.py | 0 | 0 | 100% |
| src/ingestion/chunker.py | 79 | 0 | 100% |
| src/ingestion/exceptions.py | 36 | 0 | 100% |
| src/ingestion/metadata_extractor.py | 90 | 0 | 100% |
| src/ingestion/models.py | 77 | 0 | 100% |
| src/ingestion/pdf_extractor.py | 44 | 0 | 100% |
| src/ingestion/pipeline.py | 78 | 0 | 100% |
| src/ingestion/text_cleaner.py | 49 | 0 | 100% |
| src/ingestion/validator.py | 74 | 0 | 100% |
| src/logger.py | 14 | 0 | 100% |
| TOTAL | 579 | 0 | 100% |

## 10. Continuous Integration

The project uses GitHub Actions for continuous integration.

The CI workflow includes:

- Python 3.11 and 3.12 test environments
- Automated dependency installation
- Dependency consistency verification
- Ruff static code analysis
- Pytest automated testing
- Statement coverage measurement
- XML coverage report generation
- JUnit test report generation
- CI artifact retention
- Minimum 95% statement coverage enforcement

The CI workflow fails when automated tests fail or overall
statement coverage falls below the configured threshold.

## 11. Architectural Decisions

### Modular Architecture

Individual ingestion responsibilities are separated into
independently testable components.

### Deterministic Identity

SHA-256 content hashes provide deterministic document
identifiers and support content-based duplicate identification.

Chunk identifiers incorporate document identity, page number,
chunk index and chunk text.

### Source Traceability

Each generated chunk retains document identity and source
page information to support future evidence-grounded retrieval.

### Conservative Metadata Extraction

Ambiguous DOI and publication year candidates are not
automatically assigned.

### Defensive Programming

The ingestion components perform defensive validation and
raise domain-specific exceptions for known failure conditions.

### Quality Enforcement

A minimum 95% statement coverage threshold is enforced
through continuous integration.

## 12. Known Limitations

- Scanned PDF OCR is not implemented.
- Complex multi-column PDF layouts may require improved extraction.
- Scientific tables and figures are not independently parsed.
- Mathematical equation extraction has not been comprehensively evaluated.
- Metadata is not externally verified through Crossref or ORCID.
- Chunking is character-based rather than token-based or semantic.
- Section-aware chunking is not implemented.
- Large-scale concurrent ingestion has not been benchmarked.
- Real-world scientific PDF extraction accuracy is not yet measured.
- Persistent document storage and version management are not implemented.
- Automated testing primarily uses synthetic documents and simulated failures.
- Statement coverage does not establish complete branch coverage.
- 100% statement coverage does not guarantee defect-free software.
- Production deployment and cloud integration are not yet implemented.

## 13. Phase 2 Completion Criteria

- [x] Scientific document data models
- [x] Custom exception hierarchy
- [x] PDF validation
- [x] SHA-256 integrity verification
- [x] Page-level text extraction
- [x] Bibliographic metadata extraction
- [x] Scientific text normalization
- [x] Boundary-aware document chunking
- [x] End-to-end ingestion orchestration
- [x] Structured logging and performance metrics
- [x] Unit and integration testing
- [x] Defensive edge-case testing
- [x] Continuous integration
- [x] Minimum coverage quality gate
- [x] Engineering baseline documentation

## 14. Next Phase

Phase 3 — Core RAG and Embedding Generation

Planned capabilities:

- Embedding provider abstraction
- AWS Bedrock integration
- Amazon Titan text embeddings
- Batch embedding generation
- Retry and error-handling mechanisms
- Vector storage and indexing
- Semantic similarity search
- Grounded LLM answer generation
- Core RAG pipeline orchestration
- Automated AI component testing

## 15. Conclusion

Phase 2 establishes a modular, tested and traceable
scientific document ingestion foundation.

The verified baseline of 361 passing automated tests and
100% statement coverage provides a measurable engineering
reference for subsequent AI and cloud integration phases.

Future development will focus on retrieval quality,
embedding generation, grounded answer generation,
knowledge graph integration and deployment readiness.
