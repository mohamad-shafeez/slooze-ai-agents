"""Phase 4 pytest suite: server-side verification, PDF viewer API, comparison, streaming, and suggestions."""
from __future__ import annotations

import json
import time
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient

from agent.app import (
    app,
    get_pdf_agent,
    get_search_agent,
    get_verification_store,
    get_verifier,
)
from agent.config import Settings
from agent.evidence_check import (
    AnswerVerifier,
    StoredEvidence,
    VerificationRecordNotFound,
    VerificationStore,
)
from agent.llm import LLMClient, LLMResult, LLMStreamEvent, StreamInterruptedError
from agent.pdf_rag import PDFAgent
from agent.web_search import SearchResult, WebSearchAgent
from tests.conftest import FakeLLM, make_pdf


class _FakeSearchProvider:
    name = "fake"

    def __init__(self, results):
        self.results = results

    def search(self, query, n):
        return self.results[:n]


class _FakeSSEHTTPResp:
    def __init__(self, status_code: int, lines: list[str], fail_after: int | None = None):
        self.status_code = status_code
        self._lines = lines
        self._fail_after = fail_after
        self.headers = {}
        self.text = ""
        self.reason_phrase = "OK"

    def read(self):
        return b""

    def json(self):
        return {"error": {"message": "Upstream error"}}

    def iter_lines(self):
        for idx, line in enumerate(self._lines):
            if self._fail_after is not None and idx >= self._fail_after:
                raise httpx.ReadError("connection dropped mid-stream")
            yield line


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


# --------------------------------------------------------------------------- 1. Answer Verification
def test_answer_verification_statuses_quote_check_and_invalid_ids():
    store = VerificationStore(max_records=10, ttl_seconds=60.0)
    aid = store.put(
        kind="web",
        question="What are the M5 specs?",
        answer="MacBook Pro uses the M5 chip. Battery lasts 40 hours. Released in 2026.",
        evidence=[
            StoredEvidence(
                source_id="S1",
                label="Apple Specs",
                text="The MacBook Pro uses the M5 chip and was released in March 2026.",
                url="https://example.com/specs",
            )
        ],
    )
    scripted = json.dumps([
        {
            "claim": "MacBook Pro uses the M5 chip.",
            "status": "SUPPORTED",
            "explanation": "Directly stated in S1.",
            "source_ids": ["S1"],
            "quote": "The MacBook Pro uses the M5 chip",
        },
        {
            "claim": "Released in 2026 with unverified quote.",
            "status": "SUPPORTED",
            "explanation": "Mentions 2026.",
            "source_ids": ["S1", "S99"],
            "quote": "This exact sentence does not exist anywhere in the source text",
        },
        {
            "claim": "Battery lasts 40 hours.",
            "status": "NOT_FOUND",
            "explanation": "Battery duration is not mentioned in S1.",
            "source_ids": [],
            "quote": "",
        },
    ])
    verifier = AnswerVerifier(FakeLLM(scripted), store)
    res = verifier.verify(aid)

    assert res.overall_status == "partially_verified"
    assert res.supported_count == 1
    assert res.weakly_supported_count == 1  # downgraded because quote wasn't in stored evidence
    assert res.not_found_count == 1
    assert res.claims[0].quote_verified is True
    assert res.claims[1].source_ids == ["S1"]  # S99 stripped
    assert "S99" in res.claims[1].explanation
    assert "does not automatically mean the claim is false" in res.note


def test_verification_store_ttl_expiration_and_doc_deletion_purge(settings, sample_pdf):
    store = VerificationStore(max_records=5, ttl_seconds=0.05)
    aid = store.put(
        kind="pdf", question="q", answer="a",
        evidence=[StoredEvidence(source_id="P1-C0", label="p1", text="hello world text", page=1, doc_id="doc1")],
        doc_ids=["doc1"],
    )
    time.sleep(0.08)
    with pytest.raises(VerificationRecordNotFound):
        store.get(aid)

    # Purging on PDF delete
    vstore = VerificationStore(max_records=20, ttl_seconds=600)
    llm = FakeLLM("Case studies [P2-C1].")
    agent = PDFAgent(llm, settings=settings, verification_store=vstore)
    doc = agent.ingest("paper.pdf", sample_pdf)
    ans = agent.ask(doc.doc_id, "What methodology was used?")
    assert ans.answer_id
    assert vstore.get(ans.answer_id).doc_ids == [doc.doc_id]

    assert agent.delete_document(doc.doc_id) is True
    with pytest.raises(VerificationRecordNotFound):
        vstore.get(ans.answer_id)


def test_api_verify_endpoint_and_404(settings, sample_pdf):
    vstore = VerificationStore()
    verify_json = json.dumps([{
        "claim": "The study used case studies.",
        "status": "SUPPORTED",
        "explanation": "Matched in P2-C1.",
        "source_ids": ["P2-C1"],
        "quote": "The study used case studies combined with experimental evaluations",
    }])
    pdf_agent = PDFAgent(FakeLLM("The study used case studies [P2-C1]."), settings=settings, verification_store=vstore)
    verifier = AnswerVerifier(FakeLLM(verify_json), vstore)

    app.dependency_overrides[get_pdf_agent] = lambda: pdf_agent
    app.dependency_overrides[get_verification_store] = lambda: vstore
    app.dependency_overrides[get_verifier] = lambda: verifier
    c = TestClient(app)
    try:
        up = c.post("/api/pdf/upload", files={"file": ("paper.pdf", sample_pdf, "application/pdf")}).json()
        ask = c.post("/api/pdf/ask", json={"doc_id": up["doc_id"], "question": "What methodology was used?"}).json()
        assert ask["answer_id"]

        vr = c.post("/api/verify", json={"answer_id": ask["answer_id"]})
        assert vr.status_code == 200
        body = vr.json()
        assert body["overall_status"] == "verified"
        assert body["supported_count"] == 1
        assert body["claims"][0]["page_references"] == [2]

        assert c.post("/api/verify", json={"answer_id": "nonexistent00"}).status_code == 404
    finally:
        app.dependency_overrides.clear()


# --------------------------------------------------------------------------- 2. PDF Viewer File Endpoint
def test_pdf_viewer_file_endpoint_security_and_lifecycle(settings, sample_pdf):
    agent = PDFAgent(FakeLLM(), settings=settings)
    app.dependency_overrides[get_pdf_agent] = lambda: agent
    c = TestClient(app)
    try:
        up = c.post("/api/pdf/upload", files={"file": ("report.pdf", sample_pdf, "application/pdf")}).json()
        doc_id = up["doc_id"]

        f = c.get(f"/api/pdf/documents/{doc_id}/file")
        assert f.status_code == 200
        assert f.headers["content-type"] == "application/pdf"
        assert f.headers["x-content-type-options"] == "nosniff"
        assert f.content.startswith(b"%PDF-")

        # Unknown & path traversal attempts
        assert c.get("/api/pdf/documents/000000000000/file").status_code == 404
        assert c.get("/api/pdf/documents/..%2F..%2Fetc%2Fpasswd/file").status_code == 404

        # Deleted document returns 404
        assert c.delete(f"/api/pdf/documents/{doc_id}").status_code == 200
        assert c.get(f"/api/pdf/documents/{doc_id}/file").status_code == 404
    finally:
        app.dependency_overrides.clear()


# --------------------------------------------------------------------------- 3. Two-Document Comparison
def test_pdf_comparison_attribution_and_validation(settings):
    pdf_a = make_pdf(["Study A used randomized controlled trials with 500 participants and found 18% gain."])
    pdf_b = make_pdf(["Study B used qualitative interviews with 40 managers and found mixed results."])
    vstore = VerificationStore()
    llm = FakeLLM(
        "Study A used randomized controlled trials [A:P1-C0] whereas Study B used qualitative interviews [B:P1-C0]. "
        "Invalid ref [A:P99-C99]."
    )
    agent = PDFAgent(llm, settings=settings, verification_store=vstore)
    app.dependency_overrides[get_pdf_agent] = lambda: agent
    c = TestClient(app)
    try:
        a_id = c.post("/api/pdf/upload", files={"file": ("study_a.pdf", pdf_a, "application/pdf")}).json()["doc_id"]
        b_id = c.post("/api/pdf/upload", files={"file": ("study_b.pdf", pdf_b, "application/pdf")}).json()["doc_id"]

        # Same doc rejected
        assert c.post("/api/pdf/compare", json={"doc_id_a": a_id, "doc_id_b": a_id, "question": "Compare methodology"}).status_code == 422
        # Missing doc -> 404
        assert c.post("/api/pdf/compare", json={"doc_id_a": a_id, "doc_id_b": "000000000000", "question": "Compare methodology"}).status_code == 404

        r = c.post("/api/pdf/compare", json={"doc_id_a": a_id, "doc_id_b": b_id, "question": "Compare the methodologies"})
        assert r.status_code == 200
        body = r.json()
        assert "[A:P1-C0]" in body["answer"] and "[B:P1-C0]" in body["answer"]
        assert "[A:P99-C99]" not in body["answer"]
        assert body["citation_validation"]["invalid_citations"] == ["[A:P99-C99]"]
        assert body["citations_a"][0]["doc_id"] == a_id
        assert body["citations_b"][0]["doc_id"] == b_id
        assert body["answer_id"]
        assert vstore.get(body["answer_id"]).kind == "compare"
    finally:
        app.dependency_overrides.clear()


# --------------------------------------------------------------------------- 4. Genuine SSE Streaming
def test_llm_client_genuine_stream_pre_token_fallback_and_mid_stream_interrupt():
    # Case A: Gemini fails BEFORE output -> falls back to Groq Cloud stream cleanly
    def stream_fallback(method, url, headers, json, timeout):
        @contextmanager
        def _cm():
            if "generativelanguage.googleapis.com" in url:
                yield _FakeSSEHTTPResp(429, [])
            else:
                yield _FakeSSEHTTPResp(200, [
                    'data: {"choices":[{"delta":{"content":"Hello "}}]}',
                    'data: {"choices":[{"delta":{"content":"from Groq"}}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}',
                    "data: [DONE]",
                ])
        return _cm()

    s = Settings(
        gemini_api_key="AIzaFakeKeyForUnitTest1234567890",
        groq_api_key="gsk_FakeKeyForUnitTest1234567890",
    )
    client = LLMClient(s, stream_fn=stream_fallback)
    events = list(client.generate_stream("sys", "prompt"))
    deltas = [e.delta for e in events if e.kind == "delta"]
    done = [e.result for e in events if e.kind == "done"][0]
    assert "".join(deltas) == "Hello from Groq"
    assert done.provider == "groq"
    assert done.fallback_used is True
    assert done.usage["total_tokens"] == 8

    # Case B: Gemini fails AFTER emitting partial text -> raises StreamInterruptedError (no duplicate fallback!)
    called_urls = []

    def stream_interrupt(method, url, headers, json, timeout):
        called_urls.append(url)
        @contextmanager
        def _cm():
            yield _FakeSSEHTTPResp(
                200,
                [
                    'data: {"candidates":[{"content":{"parts":[{"text":"Partial start "}]}}]}',
                    'data: {"candidates":[{"content":{"parts":[{"text":"never reached"}]}}]}',
                ],
                fail_after=1,
            )
        return _cm()

    client2 = LLMClient(s, stream_fn=stream_interrupt)
    gen = client2.generate_stream("sys", "prompt")
    first = next(gen)
    assert first.kind == "delta" and first.delta == "Partial start "
    with pytest.raises(StreamInterruptedError) as exc_info:
        list(gen)
    assert exc_info.value.partial_text == "Partial start "
    assert len(called_urls) == 1  # did NOT call Groq to duplicate the answer


def test_api_search_stream_and_pdf_ask_stream(settings, sample_pdf):
    class _StreamingFakeLLM(FakeLLM):
        def generate_stream(self, system, prompt, temperature=0.2, max_tokens=2048):
            self.calls.append((system, prompt))
            yield LLMStreamEvent(kind="delta", delta="Streamed ")
            yield LLMStreamEvent(kind="delta", delta=self.reply)
            yield LLMStreamEvent(
                kind="done",
                result=LLMResult("Streamed " + self.reply, "fake", "fake-model", 0.02, usage={"total_tokens": 11}),
            )

    vstore = VerificationStore()
    s_agent = WebSearchAgent(
        _StreamingFakeLLM("answer [S1]."),
        _FakeSearchProvider([SearchResult("Docs", "https://docs.python.org/3/", "Python 3 docs.")]),
        settings,
        fetcher=lambda _: "",
        verification_store=vstore,
    )
    p_agent = PDFAgent(_StreamingFakeLLM("case studies [P2-C1]."), settings=settings, verification_store=vstore)

    app.dependency_overrides[get_search_agent] = lambda: s_agent
    app.dependency_overrides[get_pdf_agent] = lambda: p_agent
    c = TestClient(app)
    try:
        sr = c.post("/api/search/stream", json={"query": "Python 3 docs"})
        assert sr.status_code == 200
        assert "text/event-stream" in sr.headers["content-type"]
        s_events = _parse_sse(sr.text)
        kinds = [k for k, _ in s_events]
        assert "stage" in kinds and "delta" in kinds and "done" in kinds
        done_data = [d for k, d in s_events if k == "done"][0]
        assert done_data["answer"].startswith("Streamed answer [S1]")
        assert done_data["sources"][0]["source_category"] == "Official documentation"
        assert done_data["usage"]["total_tokens"] == 11

        up = c.post("/api/pdf/upload", files={"file": ("paper.pdf", sample_pdf, "application/pdf")}).json()
        pr = c.post("/api/pdf/ask/stream", json={"doc_id": up["doc_id"], "question": "What methodology was used?"})
        assert pr.status_code == 200
        p_events = _parse_sse(pr.text)
        p_done = [d for k, d in p_events if k == "done"][0]
        assert "[P2-C1]" in p_done["answer"]
        assert p_done["answer_id"]
    finally:
        app.dependency_overrides.clear()


# --------------------------------------------------------------------------- 5. Suggested PDF Questions & Static Assets
def test_suggested_pdf_questions_cached_and_static_pdfjs_served(settings, sample_pdf):
    llm = FakeLLM(
        "What enterprise workflows are analyzed in this study?\n"
        "How were the case studies and experiments structured?\n"
        "What productivity improvement percentage was observed?\n"
        "How long were participants observed?"
    )
    agent = PDFAgent(llm, settings=settings)
    app.dependency_overrides[get_pdf_agent] = lambda: agent
    c = TestClient(app)
    try:
        up = c.post("/api/pdf/upload", files={"file": ("paper.pdf", sample_pdf, "application/pdf")}).json()
        r1 = c.post(f"/api/pdf/documents/{up['doc_id']}/suggestions")
        assert r1.status_code == 200
        qs = r1.json()["questions"]
        assert len(qs) == 4 and all(q.endswith("?") for q in qs)
        calls_after_first = len(llm.calls)
        r2 = c.post(f"/api/pdf/documents/{up['doc_id']}/suggestions")
        assert r2.json()["questions"] == qs
        assert len(llm.calls) == calls_after_first  # cached in SQLite

        assert c.get("/").status_code == 200
        assert c.get("/static/vendor/pdfjs/pdf.min.js").status_code == 200
        assert c.get("/static/vendor/pdfjs/pdf.worker.min.js").status_code == 200
    finally:
        app.dependency_overrides.clear()
