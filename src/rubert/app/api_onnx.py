from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI

from rubert.inference.onnx_backend import OnnxEmbedder

from .dependencies import get_onnx_embedder
from .schemas import EmbedRequest, EmbedResponse

app = FastAPI(
    title="rubert-mini-frida — ONNX Runtime (CPU)",
    version="0.1.0",
    description="Часть 2 ДЗ: ONNX Runtime + mean pooling, POST /embed",
)


@app.post("/embed", response_model=EmbedResponse)
def embed(
    req: EmbedRequest,
    embedder: Annotated[OnnxEmbedder, Depends(get_onnx_embedder)],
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

