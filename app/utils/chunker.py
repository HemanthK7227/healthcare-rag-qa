from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.core.config import settings

def chunk_text(text: str, metadata: dict = None) -> list[dict]:
    """Split text into overlapping chunks with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [
        {"text": chunk, "metadata": metadata or {}}
        for chunk in chunks
        if chunk.strip()
    ]
