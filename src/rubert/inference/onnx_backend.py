"""CPU-инференс через ONNX Runtime (Часть 2)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from rubert.config import DEFAULT_MODEL_ID, DEFAULT_ONNX_MODEL_PATH


def _l2_normalize(x: np.ndarray, axis: int = 1, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, ord=2, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


class OnnxEmbedder:
    def __init__(
        self,
        model_id: str | None = None,
        *,
        onnx_model_path: str | None = None,
    ) -> None:
        self.model_id = model_id or DEFAULT_MODEL_ID
        self._onnx_model_path = onnx_model_path or str(DEFAULT_ONNX_MODEL_PATH)

        # Tokenizer is needed for text->ids. Try cache first to avoid 403/rate limits.
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, local_files_only=True
            )
        except Exception:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        # CPU-only inference (required for this assignment).
        self._session = ort.InferenceSession(
            self._onnx_model_path,
            providers=["CPUExecutionProvider"],
        )

        # Cache IO names for speed.
        inputs = {i.name: i for i in self._session.get_inputs()}
        outputs = self._session.get_outputs()
        self._input_ids_name = "input_ids" if "input_ids" in inputs else inputs[next(iter(inputs))].name
        self._attention_mask_name = (
            "attention_mask" if "attention_mask" in inputs else inputs[next(iter(inputs))].name
        )
        self._output_name = outputs[0].name

    def embed(
        self,
        texts: list[str],
        *,
        max_length: int,
        normalize: bool,
    ) -> tuple[list[list[float]], float]:
        """
        Возвращает эмбеддинги и время чистого инференса (мс).

        Время включает токенизацию + onnx forward — так же, как у baseline Torch.
        """
        t0 = time.perf_counter()

        encoded: dict[str, Any] = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )

        input_ids = encoded["input_ids"].astype(np.int64, copy=False)
        attention_mask = encoded["attention_mask"].astype(np.int64, copy=False)

        with np.errstate(all="ignore"):
            outputs = self._session.run(
                [self._output_name],
                {
                    self._input_ids_name: input_ids,
                    self._attention_mask_name: attention_mask,
                },
            )

        embeddings = outputs[0].astype(np.float32, copy=False)
        if normalize:
            embeddings = _l2_normalize(embeddings, axis=1)

        inference_ms = (time.perf_counter() - t0) * 1000.0
        return embeddings.tolist(), inference_ms

