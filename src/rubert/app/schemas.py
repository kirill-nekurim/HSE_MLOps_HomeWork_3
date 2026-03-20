from pydantic import BaseModel, Field

from rubert.config import MAX_TEXTS_PER_REQUEST


class EmbedRequest(BaseModel):
    """Тело POST /embed."""

    texts: list[str] = Field(
        min_length=1,
        max_length=MAX_TEXTS_PER_REQUEST,
        description="Тексты для эмбеддинга (один запрос = один батч).",
    )
    normalize: bool = Field(
        default=True,
        description="L2-нормализация векторов (удобно для cosine similarity).",
    )
    max_length: int = Field(
        default=128,
        ge=8,
        le=512,
        description="Максимальная длина после токенизации (truncation).",
    )


class EmbedResponse(BaseModel):
    """Ответ POST /embed — контракт для бенчмарков и частей 2–3."""

    model_name: str
    batch_size: int
    inference_ms: float = Field(description="Время инференса на сервере, мс")
    embeddings: list[list[float]]
