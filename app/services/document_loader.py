import fitz  # PyMuPDF
import logging
from pathlib import Path
from app.utils.chunker import chunk_text
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

class DocumentLoader:
    def __init__(self):
        self.vector_store = VectorStore()

    def load_pdf(self, file_path: str) -> list[dict]:
        """Extract text and metadata from a PDF file."""
        doc = fitz.open(file_path)
        pages = []
        for page_num, page in enumerate(doc):
            text = page.get_text()
            if text.strip():
                pages.append({
                    "text": text,
                    "metadata": {
                        "document": Path(file_path).name,
                        "page": page_num + 1,
                    }
                })
        doc.close()
        logger.info(f"Loaded {len(pages)} pages from {file_path}")
        return pages

    def ingest_bytes(self, pdf_bytes: bytes, filename: str) -> int:
        """Ingest a PDF from bytes (uploaded via API)."""
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
        try:
            pages = self.load_pdf(tmp_path)
            chunks = []
            for page in pages:
                page_chunks = chunk_text(page["text"], metadata=page["metadata"])
                chunks.extend(page_chunks)
            self.vector_store.add_documents(chunks)
            logger.info(f"Indexed {len(chunks)} chunks from {filename}")
            return len(chunks)
        finally:
            os.unlink(tmp_path)

    def ingest_directory(self, directory: str) -> int:
        """Ingest all PDFs in a directory."""
        total = 0
        for pdf_path in Path(directory).glob("*.pdf"):
            pages = self.load_pdf(str(pdf_path))
            chunks = []
            for page in pages:
                page_chunks = chunk_text(page["text"], metadata=page["metadata"])
                chunks.extend(page_chunks)
            self.vector_store.add_documents(chunks)
            total += len(chunks)
            logger.info(f"Indexed {len(chunks)} chunks from {pdf_path.name}")
        return total
