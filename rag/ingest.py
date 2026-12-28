from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Document:
    source: str
    page: int | None
    text: str


def load_documents(root: str | Path) -> list[Document]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)

    docs = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        source = path.relative_to(root).as_posix()
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            reader = PdfReader(path)
            for i, page in enumerate(reader.pages, start=1):
                content = (page.extract_text() or "").strip()
                if content:
                    docs.append(Document(source, i, content))

        elif suffix in {".txt", ".md"}:
            content = path.read_text(encoding="utf-8").strip()
            if content:
                docs.append(Document(source, None, content))

    if not docs:
        raise ValueError("No readable documents found")
    return docs
