from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI

from rubert.inference.torch_backend import TorchEmbedder

from .dependencies import get_embedder
from .schemas import EmbedRequest, EmbedResponse

app = FastAPI(
    title="rubert-mini-frida — baseline (CPU)",
    version="0.1.0",
    description="Часть 1 ДЗ: PyTorch + transformers, POST /embed",
)



@app.post("/embed", response_model=EmbedResponse)
def embed(
    req: EmbedRequest,
    embedder: Annotated[TorchEmbedder, Depends(get_embedder)],
) -> EmbedResponse:
    embeddings, inference_ms = embedder.embed(
        req.texts,
        max_length=req.max_length,
        normalize=req.normalize,
    )
    return EmbedResponse(
        model_name=embedder.model_id,
        batch_size=len(req.texts),
        inference_ms=inference_ms,
        embeddings=embeddings,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}