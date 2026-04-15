from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from app.services.vector_store import VectorStore
from app.utils.citation import format_citations
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = PromptTemplate.from_template("""
You are a helpful healthcare policy assistant. Answer the user's question using ONLY
the context provided below. Be accurate, concise, and factual. If the answer is not
contained in the context, say "I could not find this information in the provided documents."

Do NOT provide medical diagnoses, prescribe treatments, or give legal advice.
Always recommend consulting a qualified healthcare professional for medical decisions.

Context:
{context}

Question: {question}

Answer (cite specific documents where relevant):
""")

class RAGPipeline:
    def __init__(self):
        self.vector_store = VectorStore()
        self.llm = ChatOpenAI(
            model=settings.llm_model,
            openai_api_key=settings.openai_api_key,
            temperature=0.0,
            streaming=False,
        )

    def query(self, question: str, top_k: int = 5) -> dict:
        # Retrieve relevant chunks
        retrieved = self.vector_store.similarity_search(question, top_k=top_k)
        if not retrieved:
            return {
                "answer": "No relevant documents found. Please ingest policy documents first.",
                "sources": [],
                "confidence": 0.0,
            }

        # Build context string
        context = "\n\n---\n\n".join(
            f"[{r['metadata']['document']}, Page {r['metadata'].get('page', 'N/A')}]\n{r['text']}"
            for r in retrieved
        )

        # Run LLM
        prompt = SYSTEM_PROMPT.format(context=context, question=question)
        response = self.llm.invoke(prompt)
        answer = response.content.strip()

        # Format citations
        sources = format_citations(retrieved)
        avg_confidence = sum(r["similarity_score"] for r in retrieved) / len(retrieved)

        logger.info(f"Query answered with {len(retrieved)} sources, confidence={avg_confidence:.2f}")
        return {
            "answer": answer,
            "sources": sources,
            "confidence": round(avg_confidence, 2),
        }
