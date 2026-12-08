"""Typed request/response contracts shared by the API, Swagger docs and the UI."""
from __future__ import annotations

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500,
                       examples=["What are the latest specs in MacBook this year?"])


class Source(BaseModel):
    id: str = ""
    index: int
    title: str
    url: str
    snippet: str
    cited: bool
    retrieval_status: str = "snippet_only"
    published_date: str | None = None
    freshness: str = "Date unavailable"
    source_category: str = "Other domain"
    provider_score: float | None = None
    search_provider: str = ""


class TraceStepOut(BaseModel):
    label: str
    detail: str
    ms: int


class CitationValidationOut(BaseModel):
    valid: bool = True
    cited_ids: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    warning: str | None = None


class SearchResponse(BaseModel):
    query: str
    search_query: str
    answer: str
    sources: list[Source]
    trace: list[TraceStepOut]
    answer_id: str = ""
    search_provider: str = ""
    search_fallback_used: bool = False
    search_iterations: int = 1
    corrective_query: str | None = None
    provider: str = ""
    model: str
    fallback_used: bool = False
    usage: dict[str, int] = Field(default_factory=dict)
    citation_validation: CitationValidationOut = Field(default_factory=CitationValidationOut)
    insufficient_evidence: bool = False
    evidence_strength: str = "Not assessed"
    evidence_strength_reason: str = ""
    follow_up_questions: list[str] = Field(default_factory=list)
    seconds: float


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    safe_filename: str = ""
    file_size: int = 0
    pages: int
    chunks: int
    status: str = "ready"
    embedding_backend: str
    embedding_model: str = ""
    embedding_dimensions: int = 768
    embedding_degraded: bool = False
    vector_backend: str
    uploaded_at: float = 0.0


class DocumentInfoOut(BaseModel):
    doc_id: str
    filename: str
    safe_filename: str
    file_size: int
    pages: int
    chunk_count: int
    uploaded_at: float
    status: str
    embedding_backend: str
    embedding_model: str
    embedding_dimensions: int
    embedding_degraded: bool
    vector_backend: str
    error: str = ""


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfoOut]


class DeleteDocumentResponse(BaseModel):
    doc_id: str
    deleted: bool


class SuggestedQuestionsResponse(BaseModel):
    doc_id: str
    questions: list[str]


class PDFCitationValidationOut(BaseModel):
    valid: bool = True
    cited_refs: list[str] = Field(default_factory=list)
    cited_pages: list[int] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    warning: str | None = None


class SummarizeRequest(BaseModel):
    doc_id: str


class SummarizeResponse(BaseModel):
    summary: str
    strategy: str
    answer_id: str = ""
    page_references: list[int] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    citation_validation: PDFCitationValidationOut = Field(default_factory=PDFCitationValidationOut)
    chunks_covered: int = 0
    chunks_total: int = 0
    batches_processed: int = 0
    cached: bool = False
    provider: str = ""
    model: str
    fallback_used: bool = False
    usage: dict[str, int] = Field(default_factory=dict)
    seconds: float


class AskRequest(BaseModel):
    doc_id: str
    question: str = Field(..., min_length=3, max_length=1000)


class CitationOut(BaseModel):
    doc_id: str = ""
    ref_id: str = ""
    page: int
    chunk_id: int
    rank: int = 1
    score: float
    text: str
    cited: bool


class AskResponse(BaseModel):
    doc_id: str = ""
    answer_id: str = ""
    answer: str
    citations: list[CitationOut]
    citation_validation: PDFCitationValidationOut = Field(default_factory=PDFCitationValidationOut)
    retrieval_mode: str = "semantic"
    vector_backend: str = "faiss"
    insufficient_evidence: bool = False
    evidence_strength: str = "Not assessed"
    evidence_strength_reason: str = ""
    follow_up_questions: list[str] = Field(default_factory=list)
    provider: str = ""
    model: str
    fallback_used: bool = False
    usage: dict[str, int] = Field(default_factory=dict)
    seconds: float


class CompareRequest(BaseModel):
    doc_id_a: str
    doc_id_b: str
    question: str = Field(..., min_length=3, max_length=1000)


class CompareResponse(BaseModel):
    doc_id_a: str
    filename_a: str
    doc_id_b: str
    filename_b: str
    question: str
    answer: str
    citations_a: list[CitationOut]
    citations_b: list[CitationOut]
    answer_id: str = ""
    provider: str = ""
    model: str
    fallback_used: bool = False
    usage: dict[str, int] = Field(default_factory=dict)
    citation_validation: PDFCitationValidationOut = Field(default_factory=PDFCitationValidationOut)
    insufficient_evidence: bool = False
    evidence_strength: str = "Not assessed"
    evidence_strength_reason: str = ""
    seconds: float


class VerifyRequest(BaseModel):
    answer_id: str = Field(..., min_length=6, max_length=64)


class ClaimVerificationOut(BaseModel):
    claim: str
    status: str
    explanation: str
    source_ids: list[str] = Field(default_factory=list)
    page_references: list[int] = Field(default_factory=list)
    evidence_quote: str = ""
    quote_verified: bool = False


class VerificationResponse(BaseModel):
    answer_id: str
    kind: str
    overall_status: str
    supported_count: int
    weakly_supported_count: int
    not_found_count: int
    claims: list[ClaimVerificationOut]
    note: str
    provider: str = ""
    model: str = ""
    fallback_used: bool = False
    seconds: float


class ProviderHealth(BaseModel):
    provider: str
    role: str
    model: str
    configured: bool
    live_verified: bool = False


class Health(BaseModel):
    status: str
    status_note: str
    llm_providers: list[str]
    llm_provider_details: list[ProviderHealth]
    search_provider: str
    embeddings: str
    embeddings_degraded: bool
    vector_store: str
