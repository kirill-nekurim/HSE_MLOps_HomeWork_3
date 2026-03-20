"""Запуск сервиса.

По умолчанию поднимает baseline (Часть 1).

Переключение:
* RUBERT_VARIANT=torch (default) -> src/rubert/app/api.py
* RUBERT_VARIANT=onnx -> src/rubert/app/api_onnx.py
* PORT=8001 (по желанию) -> чтобы запускать рядом с baseline
"""

import os
import uvicorn

if __name__ == "__main__":
    variant = os.environ.get("RUBERT_VARIANT", "torch").lower()
    port = int(os.environ.get("PORT", "8000"))

    if variant == "torch":
        app_path = "rubert.app.api:app"
    elif variant == "onnx":
        app_path = "rubert.app.api_onnx:app"
    else:
        raise SystemExit(f"Unknown RUBERT_VARIANT={variant}. Use torch|onnx.")

    uvicorn.run(
        app_path,
        host="0.0.0.0",
        port=port,
        reload=False,
    )
