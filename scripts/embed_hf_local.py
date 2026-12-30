#!/usr/bin/env python3
"""Persistent HuggingFace Transformers dense embedding worker (`BAAI/bge-small-en-v1.5`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="kshard persistent HF embedding worker")
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    use_cuda = bool(torch.cuda.is_available())
    device = torch.device("cuda:0" if use_cuda else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model_kwargs: dict[str, Any] = {}
    if importlib.util.find_spec("triton") is None:
        model_kwargs["use_kernels"] = False
    model = AutoModel.from_pretrained(args.model, **model_kwargs).to(device)
    model.eval()

    sys.stdout.write(json.dumps({"ready": True, "model": args.model, "device": str(device)}) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        stripped = raw_line.strip()
        if not stripped:
            continue
        req = json.loads(stripped)
        if req.get("cmd") == "quit":
            break

        texts: list[str] = [str(t) for t in (req.get("texts") or [])]
        all_vecs: list[list[float]] = []
        bs = max(1, int(args.batch_size))

        with torch.no_grad():
            for start in range(0, len(texts), bs):
                chunk = texts[start : start + bs]
                encoded = tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device)
                outputs = model(**encoded)
                # Standard BGE CLS pooling + L2 normalization
                cls_emb = outputs.last_hidden_state[:, 0]
                normed = F.normalize(cls_emb.float(), p=2, dim=1)
                all_vecs.extend(normed.cpu().tolist())

        sys.stdout.write(json.dumps({"ok": True, "embeddings": all_vecs}) + "\n")
        sys.stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
