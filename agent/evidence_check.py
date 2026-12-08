"""Server-side claim checking against stored evidence for Web Search and PDF RAG.

Evidence records live strictly on the server in a bounded, TTL-expiring cache
keyed by an opaque answer_id. The client only sends answer_id.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from .llm import LLM

log = logging.getLogger(__name__)

VALID_CLAIM_STATUSES = ("SUPPORTED", "WEAKLY_SUPPORTED", "NOT_FOUND")
VERIFICATION_NOTE = (
    "NOT_FOUND means the retrieved evidence does not establish the claim; "
    "it does not automatically mean the claim is false."
)
_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+")


class VerificationRecordNotFound(KeyError):
    """Raised when an answer_id is unknown, expired, or removed."""


@dataclass
class StoredEvidence:
    source_id: str
    label: str
    text: str
    page: int | None = None
    doc_id: str = ""
    url: str = ""


@dataclass
class VerificationRecord:
    answer_id: str
    kind: str  # "web" | "pdf" | "compare"
    question: str
    answer: str
    evidence: list[StoredEvidence]
    doc_ids: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


class VerificationStore:
    """Bounded, TTL-expiring, thread-safe server-side evidence cache."""

    def __init__(self, max_records: int = 100, ttl_seconds: float = 1800.0):
        self.max_records = max_records
        self.ttl_seconds = ttl_seconds
        self._records: OrderedDict[str, VerificationRecord] = OrderedDict()
        self._lock = threading.RLock()

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, v in self._records.items() if (now - v.created_at) > self.ttl_seconds]
        for k in expired:
            self._records.pop(k, None)

    def put(
        self,
        *,
        kind: str,
        question: str,
        answer: str,
        evidence: list[StoredEvidence],
        doc_ids: list[str] | None = None,
    ) -> str:
        with self._lock:
            now = time.time()
            self._evict_expired(now)
            answer_id = uuid.uuid4().hex[:12]
            self._records[answer_id] = VerificationRecord(
                answer_id=answer_id,
                kind=kind,
                question=question,
                answer=answer,
                evidence=list(evidence),
                doc_ids=list(doc_ids or []),
                created_at=now,
            )
            while len(self._records) > self.max_records:
                self._records.popitem(last=False)
            return answer_id

    def get(self, answer_id: str) -> VerificationRecord:
        with self._lock:
            now = time.time()
            self._evict_expired(now)
            rec = self._records.get(answer_id)
            if rec is None:
                raise VerificationRecordNotFound(
                    "Verification record not found or expired. Re-run the query to verify."
                )
            self._records.move_to_end(answer_id)
            return rec

    def purge_for_doc(self, doc_id: str) -> int:
        with self._lock:
            to_remove = [k for k, v in self._records.items() if doc_id in v.doc_ids]
            for k in to_remove:
                self._records.pop(k, None)
            return len(to_remove)


@dataclass
class ClaimVerification:
    claim: str
    status: str
    explanation: str
    source_ids: list[str] = field(default_factory=list)
    page_references: list[int] = field(default_factory=list)
    evidence_quote: str = ""
    quote_verified: bool = False


@dataclass
class VerificationResult:
    answer_id: str
    kind: str
    overall_status: str
    supported_count: int
    weakly_supported_count: int
    not_found_count: int
    claims: list[ClaimVerification]
    note: str = VERIFICATION_NOTE
    provider: str = ""
    model: str = ""
    fallback_used: bool = False
    seconds: float = 0.0


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())).strip()


def _quote_exists_in_evidence(quote: str, evidence_texts: list[str]) -> bool:
    nq = _norm(quote)
    if len(nq) < 12:
        return False
    for txt in evidence_texts:
        if nq in _norm(txt):
            return True
    q_tokens = set(_WORD_RE.findall(nq))
    if len(q_tokens) < 4:
        return False
    for txt in evidence_texts:
        t_tokens = set(_WORD_RE.findall(_norm(txt)))
        if len(q_tokens & t_tokens) / len(q_tokens) >= 0.85:
            return True
    return False


def _extract_json_array(raw: str) -> list[dict] | None:
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    except ValueError:
        pass
    return None


def _split_claims_fallback(answer: str) -> list[str]:
    clean = re.sub(r"\*\*|\`", "", answer)
    parts = [re.sub(r"^[-*\u2022\d.)]+\s*", "", p).strip() for p in _SENT_SPLIT_RE.split(clean)]
    return [p for p in parts if len(p) >= 15][:8]


CHECK_SYSTEM = (
    "Split the provided answer into up to 8 concise factual claims and evaluate each claim "
    "against the numbered source excerpts below. Return ONLY a JSON array where each element has "
    "keys: claim, status (SUPPORTED | WEAKLY_SUPPORTED | NOT_FOUND), explanation, "
    "source_ids (list of matching excerpt IDs), and quote (short verbatim quote from the excerpt)."
)


class AnswerVerifier:
    """Evaluates answer claims against server-stored evidence."""

    def __init__(self, llm: LLM, store: VerificationStore):
        self.llm = llm
        self.store = store

    def verify(self, answer_id: str) -> VerificationResult:
        t0 = time.perf_counter()
        rec = self.store.get(answer_id)
        if not rec.evidence:
            return VerificationResult(
                answer_id=rec.answer_id,
                kind=rec.kind,
                overall_status="unverified",
                supported_count=0,
                weakly_supported_count=0,
                not_found_count=0,
                claims=[],
                note="No stored evidence passages were available for this answer. " + VERIFICATION_NOTE,
                seconds=round(time.perf_counter() - t0, 2),
            )

        ev_map = {e.source_id: e for e in rec.evidence}
        ev_blocks = "\n\n".join(
            f"[EXCERPT {e.source_id}]\n{e.text[:2000]}\n[/EXCERPT {e.source_id}]"
            for e in rec.evidence
        )
        prompt = (
            f"Question: {rec.question}\n\n"
            f"Answer:\n{rec.answer}\n\n"
            f"Source Excerpts:\n{ev_blocks}\n\n"
            f"JSON array:"
        )
        out = self.llm.generate(CHECK_SYSTEM, prompt, temperature=0.0, max_tokens=1600)
        parsed = _extract_json_array(out.text)

        claims: list[ClaimVerification] = []
        if parsed is None:
            for claim_text in _split_claims_fallback(rec.answer):
                matched = [
                    e for e in rec.evidence
                    if _quote_exists_in_evidence(claim_text, [e.text])
                ]
                if matched:
                    claims.append(
                        ClaimVerification(
                            claim=claim_text,
                            status="WEAKLY_SUPPORTED",
                            explanation="Structured JSON unavailable; lexical overlap detected in stored evidence.",
                            source_ids=[m.source_id for m in matched[:2]],
                            page_references=sorted({m.page for m in matched[:2] if m.page is not None}),
                            evidence_quote=matched[0].text[:220],
                            quote_verified=True,
                        )
                    )
                else:
                    claims.append(
                        ClaimVerification(
                            claim=claim_text,
                            status="NOT_FOUND",
                            explanation="Structured JSON unavailable and no matching evidence found.",
                        )
                    )
        else:
            for item in parsed[:10]:
                claim_text = str(item.get("claim") or "").strip()
                if not claim_text:
                    continue
                raw_status = str(item.get("status") or "NOT_FOUND").strip().upper()
                status = raw_status if raw_status in VALID_CLAIM_STATUSES else "NOT_FOUND"
                explanation = str(item.get("explanation") or "").strip()
                raw_ids = item.get("source_ids") or []
                if isinstance(raw_ids, str):
                    raw_ids = [raw_ids]
                valid_ids: list[str] = []
                invalid_ids: list[str] = []
                for sid in raw_ids:
                    clean_sid = str(sid).strip().strip("[]")
                    if clean_sid in ev_map and clean_sid not in valid_ids:
                        valid_ids.append(clean_sid)
                    elif clean_sid:
                        invalid_ids.append(clean_sid)

                quote = str(item.get("quote") or "").strip()
                ev_texts = [ev_map[sid].text for sid in valid_ids] if valid_ids else [e.text for e in rec.evidence]
                quote_ok = _quote_exists_in_evidence(quote, ev_texts) if quote else False

                if invalid_ids:
                    explanation = (
                        f"{explanation} (Ignored unsupported reference(s): {', '.join(invalid_ids)}.)"
                    ).strip()

                if status == "SUPPORTED" and not valid_ids:
                    status = "NOT_FOUND"
                    explanation = (explanation + " Downgraded: no valid stored evidence ID cited.").strip()
                elif status == "SUPPORTED" and quote and not quote_ok:
                    status = "WEAKLY_SUPPORTED"
                    explanation = (
                        explanation + " Downgraded: quoted passage did not match stored evidence verbatim."
                    ).strip()
                elif status == "NOT_FOUND":
                    quote_ok = False

                pages = sorted({
                    ev_map[sid].page for sid in valid_ids if ev_map[sid].page is not None
                })
                claims.append(
                    ClaimVerification(
                        claim=claim_text,
                        status=status,
                        explanation=explanation or "Evaluated against stored evidence.",
                        source_ids=valid_ids,
                        page_references=pages,
                        evidence_quote=quote[:280] if quote_ok else (ev_map[valid_ids[0]].text[:240] if valid_ids else ""),
                        quote_verified=quote_ok,
                    )
                )

        sup = sum(1 for c in claims if c.status == "SUPPORTED")
        weak = sum(1 for c in claims if c.status == "WEAKLY_SUPPORTED")
        nf = sum(1 for c in claims if c.status == "NOT_FOUND")
        if claims and sup == len(claims):
            overall = "verified"
        elif sup > 0 or weak > 0:
            overall = "partially_verified"
        else:
            overall = "unverified"

        return VerificationResult(
            answer_id=rec.answer_id,
            kind=rec.kind,
            overall_status=overall,
            supported_count=sup,
            weakly_supported_count=weak,
            not_found_count=nf,
            claims=claims,
            note=VERIFICATION_NOTE,
            provider=out.provider,
            model=out.model,
            fallback_used=getattr(out, "fallback_used", False),
            seconds=round(time.perf_counter() - t0, 2),
        )
