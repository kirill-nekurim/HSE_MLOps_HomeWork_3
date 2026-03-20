"""Конфиг сервисов/инференса (Части 1-3)."""

from pathlib import Path

# Модель с HF: https://huggingface.co/sergeyzh/rubert-mini-frida
DEFAULT_MODEL_ID = "sergeyzh/rubert-mini-frida"

# Где лежит экспортированный ONNX (Часть 2).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ONNX_MODEL_PATH = (
    PROJECT_ROOT / "models" / "onnx" / "rubert-mini-frida_pooled.onnx"
)

# Защита API от слишком больших батчей (подстрой под свой CPU / отчёт).
MAX_TEXTS_PER_REQUEST = 256
