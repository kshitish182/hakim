"""Configuration management for Hakim."""

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

# Fix for "libomp.dylib already initialized" error on macOS
# This must be set before importing numpy/torch/scikit-learn
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

load_dotenv()


@dataclass
class Config:
    """Application configuration."""

    # AWS Configuration
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")
    aws_access_key_id: Optional[str] = os.getenv("AWS_ACCESS_KEY_ID")
    aws_secret_access_key: Optional[str] = os.getenv("AWS_SECRET_ACCESS_KEY")
    aws_session_token: Optional[str] = os.getenv("AWS_SESSION_TOKEN")

    # Bedrock Model Configuration
    bedrock_model_id: str = os.getenv(
        "BEDROCK_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0"
    )
    bedrock_embedding_model_id: str = os.getenv(
        "BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v1"
    )

    # Vector Store Configuration
    vector_store_type: str = os.getenv("VECTOR_STORE_TYPE", "faiss")
    vector_store_path: str = os.getenv("VECTOR_STORE_PATH", "./data/vector_store")

    # Document Processing
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # RAG Configuration
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "5"))
    temperature: float = float(os.getenv("TEMPERATURE", "0.7"))
    max_tokens: int = int(os.getenv("MAX_TOKENS", "2048"))

    def validate(self) -> None:
        """Validate required configuration."""
        if not self.aws_access_key_id or not self.aws_secret_access_key:
            raise ValueError(
                "AWS credentials not set. Please configure AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY"
            )


config = Config()
