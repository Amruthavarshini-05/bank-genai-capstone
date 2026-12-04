"""All AI settings come from environment variables (see .env.example). Nothing secret is hard-coded."""
import os
from dataclasses import dataclass, field


def _f(name: str, default: str) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: str) -> int:
    return int(os.getenv(name, default))


@dataclass
class Settings:
    # Azure OpenAI
    aoai_endpoint: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", ""))
    aoai_key: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_KEY", ""))
    # "v1" (default) = new Azure AI Foundry v1 API (<resource>.services.ai.azure.com/openai/v1, no api-version).
    # Or a dated version such as 2025-04-01-preview to use the classic /openai/deployments/... API.
    aoai_api_version: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_VERSION", "v1"))
    chat_deployment: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", ""))
    embedding_deployment: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", ""))
    # Reasoning models (gpt-5*, o-series) do not accept temperature/top_p and use max_completion_tokens.
    # "auto" detects them from the chat deployment name; set true/false to force.
    reasoning_model_setting: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_REASONING_MODEL", "auto"))
    reasoning_effort: str = field(default_factory=lambda: os.getenv("REASONING_EFFORT", "low"))
    explain_reasoning_effort: str = field(default_factory=lambda: os.getenv("EXPLAIN_REASONING_EFFORT", "low"))
    llm_timeout_s: float = field(default_factory=lambda: _f("LLM_TIMEOUT_SECONDS", "60"))
    llm_max_attempts: int = field(default_factory=lambda: _i("LLM_MAX_ATTEMPTS", "4"))

    # Azure Blob
    storage_conn: str = field(default_factory=lambda: os.getenv("AZURE_STORAGE_CONNECTION_STRING", ""))
    container: str = field(default_factory=lambda: os.getenv("AZURE_STORAGE_CONTAINER", "bank-policies"))

    # Vector DB
    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", "http://qdrant:6333"))
    collection: str = field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "bank_policies"))

    # RAG
    chunk_size: int = field(default_factory=lambda: _i("CHUNK_SIZE_TOKENS", "600"))
    chunk_overlap: int = field(default_factory=lambda: _i("CHUNK_OVERLAP_TOKENS", "80"))
    top_k: int = field(default_factory=lambda: _i("TOP_K", "4"))
    similarity_threshold: float = field(default_factory=lambda: _f("SIMILARITY_THRESHOLD", "0.40"))

    # Generation (RAG Q&A: low temperature -> consistent, factual answers)
    temperature: float = field(default_factory=lambda: _f("TEMPERATURE", "0.2"))
    top_p: float = field(default_factory=lambda: _f("TOP_P", "0.9"))
    max_output_tokens: int = field(default_factory=lambda: _i("MAX_OUTPUT_TOKENS", "2500"))
    # Transaction explanation: slightly warmer for natural wording, facts still come from the tool
    explain_temperature: float = field(default_factory=lambda: _f("EXPLAIN_TEMPERATURE", "0.4"))
    explain_max_output_tokens: int = field(default_factory=lambda: _i("EXPLAIN_MAX_OUTPUT_TOKENS", "2500"))
    max_input_chars: int = field(default_factory=lambda: _i("MAX_INPUT_CHARS", "2000"))
    max_input_tokens: int = field(default_factory=lambda: _i("MAX_INPUT_TOKENS", "500"))
    low_confidence_threshold: float = field(default_factory=lambda: _f("LOW_CONFIDENCE_THRESHOLD", "0.5"))

    # Prompts
    prompts_dir: str = field(default_factory=lambda: os.getenv("PROMPTS_DIR", "/app/prompts"))

    # Governance
    rate_limit_per_minute: int = field(default_factory=lambda: _i("AI_RATE_LIMIT_PER_MINUTE", "10"))
    audit_db_url: str = field(default_factory=lambda: os.getenv("AUDIT_DATABASE_URL", "sqlite:////data/ai_audit.db"))

    # Cost estimate (USD per 1M tokens) - set from the Azure OpenAI pricing page for YOUR model/region
    price_input_per_1m: float = field(default_factory=lambda: _f("PRICE_INPUT_PER_1M_TOKENS", "0.25"))
    price_output_per_1m: float = field(default_factory=lambda: _f("PRICE_OUTPUT_PER_1M_TOKENS", "2.00"))
    price_embedding_per_1m: float = field(default_factory=lambda: _f("PRICE_EMBEDDING_PER_1M_TOKENS", "0.02"))

    # Other services (used by tools)
    account_service_url: str = field(default_factory=lambda: os.getenv("ACCOUNT_SERVICE_URL", "http://account-service:8000"))
    transaction_service_url: str = field(default_factory=lambda: os.getenv("TRANSACTION_SERVICE_URL", "http://transaction-service:8000"))

    def cost_usd(self, prompt_tokens: int, completion_tokens: int, embedding_tokens: int = 0) -> float:
        return round(prompt_tokens / 1e6 * self.price_input_per_1m
                     + completion_tokens / 1e6 * self.price_output_per_1m
                     + embedding_tokens / 1e6 * self.price_embedding_per_1m, 8)

    @property
    def use_v1_api(self) -> bool:
        return self.aoai_api_version.strip().lower() in ("", "v1") or "/openai/v1" in self.aoai_endpoint

    @property
    def is_reasoning_model(self) -> bool:
        v = self.reasoning_model_setting.strip().lower()
        if v in ("true", "1", "yes"):
            return True
        if v in ("false", "0", "no"):
            return False
        name = self.chat_deployment.lower()
        return name.startswith(("gpt-5", "o1", "o3", "o4")) and "chat" not in name

    @property
    def llm_configured(self) -> bool:
        return bool(self.aoai_endpoint and self.aoai_key and self.chat_deployment and self.embedding_deployment)


settings = Settings()
