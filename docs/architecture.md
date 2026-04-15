# Architecture Notes

## RAG Pipeline Flow

1. **Document Ingestion** — PDFs loaded via PyMuPDF, chunked with RecursiveCharacterTextSplitter
2. **Embedding** — Each chunk embedded using OpenAI text-embedding-3-small (1536 dims)
3. **Indexing** — Vectors stored in FAISS IndexFlatL2 with metadata pickled alongside
4. **Query** — User query embedded, top-K nearest neighbors retrieved via L2 distance
5. **Generation** — Retrieved chunks injected into LangChain prompt, GPT-4o generates answer
6. **Guardrails** — Input/output checked for medical advice violations before returning

## Scaling Considerations

- Swap FAISS for Pinecone when corpus exceeds 100K chunks
- Use AWS Lambda + S3 trigger for automated ingestion of new policy PDFs
- Add cross-encoder reranker between retrieval and generation for higher accuracy
- Use SageMaker endpoint for custom healthcare embedding model (fine-tuned on clinical text)
