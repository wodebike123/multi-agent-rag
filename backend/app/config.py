"""
Centralized configuration for the Multi-Agent RAG System.

All settings are loaded from environment variables with sensible defaults.
"""

from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings
from pydantic import Field, validator


class QdrantSettings(BaseSettings):
    """Qdrant vector database settings."""
    url: str = Field(default="http://localhost:6333", env="QDRANT_URL")
    collection_name: str = Field(default="rag_documents", env="QDRANT_COLLECTION_NAME")
    vector_size: int = Field(default=1024, env="QDRANT_VECTOR_SIZE")
    grpc_port: int = Field(default=6334, env="QDRANT_GRPC_PORT")

    class Config:
        env_prefix = "QDRANT_"


class Neo4jSettings(BaseSettings):
    """Neo4j graph database settings."""
    uri: str = Field(default="bolt://localhost:7687", env="NEO4J_URI")
    user: str = Field(default="neo4j", env="NEO4J_USER")
    password: str = Field(default="password123", env="NEO4J_PASSWORD")

    class Config:
        env_prefix = "NEO4J_"


class ElasticsearchSettings(BaseSettings):
    """Elasticsearch settings for keyword/BM25 search."""
    url: str = Field(default="http://localhost:9200", env="ELASTICSEARCH_URL")
    index: str = Field(default="rag_documents", env="ELASTICSEARCH_INDEX")

    class Config:
        env_prefix = "ELASTICSEARCH_"


class RedisSettings(BaseSettings):
    """Redis settings for caching and pub/sub."""
    url: str = Field(default="redis://localhost:6379", env="REDIS_URL")

    class Config:
        env_prefix = "REDIS_"


class LLMSettings(BaseSettings):
    """LLM and embedding model settings."""
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    llm_model: str = Field(default="gpt-4", env="LLM_MODEL")
    embedding_model: str = Field(default="BAAI/bge-large-zh-v1.5", env="EMBEDDING_MODEL")
    llm_temperature: float = Field(default=0.0, env="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=4096, env="LLM_MAX_TOKENS")

    class Config:
        env_prefix = "LLM_"


class RetrievalSettings(BaseSettings):
    """Retrieval pipeline settings."""
    top_k: int = Field(default=100, env="RETRIEVAL_TOP_K")
    score_threshold: float = Field(default=0.7, env="RETRIEVAL_SCORE_THRESHOLD")
    reranker_model: str = Field(default="BAAI/bge-reranker-large", env="RERANKER_MODEL")
    enable_reranker: bool = Field(default=True, env="ENABLE_RERANKER")
    fusion_weights: dict = Field(
        default={"vector": 0.4, "keyword": 0.3, "graph": 0.3},
        env="FUSION_WEIGHTS",
    )

    class Config:
        env_prefix = "RETRIEVAL_"


class ChunkingSettings(BaseSettings):
    """Document chunking settings."""
    chunk_size: int = Field(default=512, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=64, env="CHUNK_OVERLAP")
    code_chunk_size: int = Field(default=1024, env="CODE_CHUNK_SIZE")
    table_chunk_strategy: str = Field(default="row", env="TABLE_CHUNK_STRATEGY")
    formula_preserve: bool = Field(default=True, env="FORMULA_PRESERVE")

    class Config:
        env_prefix = "CHUNKING_"


class ServerSettings(BaseSettings):
    """Server settings."""
    debug: bool = Field(default=True, env="DEBUG")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    max_upload_size_mb: int = Field(default=50, env="MAX_UPLOAD_SIZE_MB")
    host: str = Field(default="0.0.0.0", env="HOST")
    port: int = Field(default=8000, env="PORT")

    class Config:
        env_prefix = "SERVER_"


class Settings(BaseSettings):
    """Top-level settings aggregating all subsystems."""

    qdrant: QdrantSettings = QdrantSettings()
    neo4j: Neo4jSettings = Neo4jSettings()
    elasticsearch: ElasticsearchSettings = ElasticsearchSettings()
    redis: RedisSettings = RedisSettings()
    llm: LLMSettings = LLMSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    server: ServerSettings = ServerSettings()

    # Paths
    base_dir: Path = Path(__file__).resolve().parent.parent
    upload_dir: Path = base_dir / "data" / "uploads"
    log_dir: Path = base_dir / "data" / "logs"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
