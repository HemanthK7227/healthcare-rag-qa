from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_s3_bucket: str = "healthcare-rag-docs"
    faiss_index_path: str = "data/processed/faiss_index"
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o"
    top_k_chunks: int = 5
    chunk_size: int = 512
    chunk_overlap: int = 64

    class Config:
        env_file = ".env"

settings = Settings()
