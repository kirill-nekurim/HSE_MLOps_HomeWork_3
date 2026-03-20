"""CPU-инференс через PyTorch + transformers (baseline, Часть 1)."""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from rubert.config import DEFAULT_MODEL_ID


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean pooling по реальным токенам (учёт attention_mask)."""
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class TorchEmbedder:
    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or DEFAULT_MODEL_ID
        self._device = torch.device("cpu")
        # Try local cache first to avoid HF 403/rate-limit issues.
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, local_files_only=True
            )
            self._model = AutoModel.from_pretrained(
                self.model_id, local_files_only=True
            )
        except Exception:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._model = AutoModel.from_pretrained(self.model_id)
        self._model.to(self._device)
        self._model.eval()

    def embed(
        self,
        texts: list[str],
        *,
        max_length: int,
        normalize: bool,
    ) -> tuple[list[list[float]], float]:
        """
        Возвращает эмбеддинги и время чистого инференса (мс).

        Время включает токенизацию + forward + pooling — это то, что обычно
        сравнивают между baseline и ONNX в отчёте.
        """
        t0 = time.perf_counter()
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self._device) for k, v in encoded.items()}

        with torch.inference_mode():
            outputs = self._model(**encoded)
            pooled = _mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
            if normalize:
                pooled = F.normalize(pooled, p=2, dim=1)

        inference_ms = (time.perf_counter() - t0) * 1000.0
        return pooled.cpu().tolist(), inference_ms
