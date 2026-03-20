from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from rubert.config import DEFAULT_MODEL_ID


class PooledEmbedder(torch.nn.Module):

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state  # (B, T, H)

        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).to(last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)  # (B, H)
        counts = mask.sum(dim=1).clamp(min=1e-9)  # (B, H)
        pooled = summed / counts
        return pooled


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--out",
        default="models/onnx/rubert-mini-frida_pooled.onnx",
        help="Path to exported ONNX file.",
    )
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Try local cache first to avoid potential 403/rate-limit issues.
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
        model = AutoModel.from_pretrained(args.model_id, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        model = AutoModel.from_pretrained(args.model_id)
    model.eval()

    wrapper = PooledEmbedder(model).eval()

    dummy_text = ["hello world"]
    encoded = tokenizer(
        dummy_text,
        padding="max_length",
        truncation=True,
        max_length=args.seq_len,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "attention_mask": {0: "batch_size", 1: "seq_len"},
        "embeddings": {0: "batch_size"},
    }

    torch.onnx.export(
        wrapper,
        args=(input_ids, attention_mask),
        f=str(out_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_axes=dynamic_axes,
        # Legacy exporter handles `dynamic_axes` more predictably for this setup.
        dynamo=False,
        opset_version=args.opset,
        do_constant_folding=True,
    )

    print(f"Exported ONNX: {out_path}")


if __name__ == "__main__":
    main()

