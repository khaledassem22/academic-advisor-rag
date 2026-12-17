from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/academic_advisor"

    jwt_secret: str = "change-me-in-production-use-at-least-32-characters"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 480

    cors_origins: str = "*"
    upload_dir: str = "uploads"
    max_upload_mb: int = 25

    admin_email: str | None = None
    admin_password: str | None = None
    admin_name: str = "Administrator"

    # RAG / LLM
    embedding_provider: str = "hash"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    llm_provider: str = "none"
    llm_api_key: str = ""
    llm_model: str = "gemini-3.5-flash-lite"
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_max_output_tokens: int = 1024
    llm_max_context_chars: int = 6000
    llm_timeout: float = 30
    llm_max_retries: int = 2
    rag_engine: str = "baseline"
    rag_top_k: int = 5
    rag_min_score: float = 0.0
    chunk_size: int = 1000
    chunk_overlap: int = 150
    history_messages: int = 2

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
