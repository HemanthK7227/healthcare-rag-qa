"""
CLI script to ingest all PDFs from a directory into the FAISS vector store.

Usage:
    python scripts/ingest_documents.py --input data/raw/ --output data/processed/
"""
import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.document_loader import DocumentLoader
from app.core.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Ingest PDF documents into vector store")
    parser.add_argument("--input", required=True, help="Directory containing PDF files")
    parser.add_argument("--output", default="data/processed/", help="Output directory for index")
    args = parser.parse_args()

    loader = DocumentLoader()
    logger.info(f"Ingesting PDFs from: {args.input}")
    total = loader.ingest_directory(args.input)
    logger.info(f"Done. Total chunks indexed: {total}")

if __name__ == "__main__":
    main()
