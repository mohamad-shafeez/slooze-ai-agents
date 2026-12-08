"""Command-line access for reviewers who prefer a terminal.

  python -m agent.cli search "What are the latest specs in MacBook this year?"
  python -m agent.cli pdf paper.pdf "Summarize the document. What methodology was used?"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import get_settings
from .llm import LLMClient
from .pdf_rag import PDFAgent
from .web_search import WebSearchAgent


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("search", help="Challenge A")
    a.add_argument("query")
    b = sub.add_parser("pdf", help="Challenge B")
    b.add_argument("file")
    b.add_argument("question", nargs="?", help="omit to just print a summary")
    args = p.parse_args(argv)

    st, llm = get_settings(), LLMClient(get_settings())
    if args.cmd == "search":
        r = WebSearchAgent(llm, settings=st).run(args.query)
        print(f"Answer: {r.answer}\n\nSources:")
        for s in r.sources:
            tag = s.id or f"S{s.index}"
            print(f"  [{tag}] {s.title} — {s.url} ({s.retrieval_status})" + ("  (cited)" if s.cited else ""))
    else:
        agent = PDFAgent(llm, settings=st)
        doc = agent.ingest(Path(args.file).name, Path(args.file).read_bytes())
        print(f"Indexed {doc.pages} pages into {len(doc.chunks)} chunks ({doc.backend} embeddings)\n")
        if args.question:
            r = agent.ask(doc.doc_id, args.question)
            print(f"Answer: {r.answer}\n\nPassages used:")
            for c in r.citations:
                print(f"  p{c.page} (score {c.score}){' *' if c.cited else ''}: {c.text[:100]}...")
        else:
            print(agent.summarize(doc.doc_id).summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
