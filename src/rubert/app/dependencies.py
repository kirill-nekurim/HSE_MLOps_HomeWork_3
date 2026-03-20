"""Singleton эмбеддера: модель грузится один раз при первом запросе."""

from __future__ import annotations

from functools import lru_cache

from rubert.config import DEFAULT_MODEL_ID
from rubert.inference.torch_backend import TorchEmbedder
from rubert.inference.onnx_backend import OnnxEmbedder


@lru_cache(maxsize=1)
def get_embedder() -> TorchEmbedder:
    return TorchEmbedder(DEFAULT_MODEL_ID)


@lru_cache(maxsize=1)
def get_onnx_embedder() -> OnnxEmbedder:
    return OnnxEmbedder(DEFAULT_MODEL_ID)
