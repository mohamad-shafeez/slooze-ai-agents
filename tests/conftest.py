import io

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from agent.config import Settings
from agent.llm import LLMResult


class FakeLLM:
    """Records prompts and returns a scripted reply, so tests need no network or keys."""

    def __init__(self, reply="Fake answer [1][p2]."):
        self.reply, self.calls = reply, []

    def available(self):
        return ["fake"]

    def generate(self, system, prompt, temperature=0.2, max_tokens=2048):
        self.calls.append((system, prompt))
        return LLMResult(self.reply, "fake", "fake-model", 0.01)


@pytest.fixture
def settings(tmp_path):
    return Settings(
        chunk_size=300,
        chunk_overlap=60,
        top_k=3,
        embedding_fallback="hashing",
        pdf_storage_dir=str(tmp_path / "pdfs"),
    )


def make_pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for text in pages:
        y = 800
        for line in text.split("\n"):
            c.drawString(50, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def sample_pdf():
    return make_pdf([
        "Introduction\nThis study examines AI-driven automation in enterprise workflows.\n"
        "We measure productivity improvements across several organizations.",
        "Methodology\nThe study used case studies combined with experimental evaluations\n"
        "across three enterprise environments. Participants were observed for six months.",
        "Results\nProductivity improved by 23 percent on average. Support ticket volume fell sharply.",
    ])
