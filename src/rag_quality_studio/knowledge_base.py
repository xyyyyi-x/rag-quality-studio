from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    source: str
    raw: str


def load_documents(kb_dir: Path | str) -> list[Document]:
    """Load synthetic markdown policies named like KB-001_xxx.md."""
    kb_dir = Path(kb_dir)
    docs: list[Document] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        match = re.search(r"^#\s+(.+?)\s*$", raw, flags=re.MULTILINE)
        title = match.group(1).strip() if match else path.stem
        doc_id = path.stem.split("_", 1)[0]
        docs.append(Document(doc_id=doc_id, title=title, source=str(path), raw=raw))
    if not docs:
        raise FileNotFoundError(f"No markdown knowledge documents found under {kb_dir}")
    return docs


def chunk_documents(documents: list[Document]) -> list[Chunk]:
    """Split on level-2 headings, keeping doc title + section as retrievable metadata."""
    chunks: list[Chunk] = []
    for doc in documents:
        lines = doc.raw.splitlines()
        current_section: str | None = None
        buf: list[str] = []
        section_no = 0

        def flush() -> None:
            nonlocal section_no, buf
            if current_section is None:
                buf = []
                return
            text = "\n".join(buf).strip()
            if text:
                section_no += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}#s{section_no}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        section=current_section,
                        text=text,
                        source=doc.source,
                    )
                )
            buf = []

        for line in lines:
            if line.startswith("# "):
                continue
            h2 = re.match(r"^##\s+(.+?)\s*$", line)
            if h2:
                flush()
                current_section = h2.group(1).strip()
            else:
                buf.append(line)
        flush()
    if not chunks:
        raise ValueError("Knowledge base produced zero chunks")
    return chunks


def group_chunks_by_doc(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    out: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        out.setdefault(chunk.doc_id, []).append(chunk)
    return out
