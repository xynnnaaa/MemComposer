"""Precompute query and digest embeddings once, never load an encoder in train.py."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch
import torch.nn.functional as F

from . import BANK, DIM, ROOT, WORK
from .data import MODEL, load_rows, query_prefix, read_features, text_key


def local_encoder(path, device, gpu_memory_gib=None):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    dtype = torch.float32 if device == "cpu" else (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    options = {}
    if gpu_memory_gib is not None:
        if device != "cuda" or gpu_memory_gib < 2:
            raise ValueError("Use --device cuda and at least 2 GiB for GPU offload")
        options = dict(device_map="auto", max_memory={0: f"{gpu_memory_gib}GiB", "cpu": "32GiB"})
    model = AutoModel.from_pretrained(path, local_files_only=True, dtype=dtype, **options).eval()
    if options:
        print("Encoder placement", model.hf_device_map, flush=True)
    else:
        model.to(device)

    @torch.inference_mode()
    def encode(texts):
        tokens = tokenizer(texts, padding=True, truncation=False, return_tensors="pt").to(device)
        # Left padding places every sequence's final non-padding token at -1.
        return model(**tokens, use_cache=False).last_hidden_state[:, -1].float().cpu()

    return encode


def server_encoder(base):
    def encode(texts):
        payload = json.dumps(dict(model=MODEL, input=texts, encoding_format="float")).encode()
        request = Request(base.rstrip("/") + "/embeddings", data=payload,
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=600) as response:
            data = sorted(json.load(response)["data"], key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(len(texts))):
            raise ValueError("Embedding server returned incomplete/duplicate rows")
        return torch.tensor([item["embedding"] for item in data], dtype=torch.float32)
    return encode


def build_cache(directory, path, batch_size, make_encoder, bank=BANK):
    prefix = query_prefix(bank)
    texts = {prefix + r["opening"] for name in ("train", "validation", "test")
             for r in load_rows(directory, name)}
    texts.update(f.read_text().strip() for f in bank.glob("*/digest.txt"))
    vectors = read_features(path) if path.exists() else {}
    missing = sorted((t for t in texts if text_key(t) not in vectors), key=lambda t: (len(t), t))
    print(f"{len(texts)} unique texts, {len(missing)} new embeddings", flush=True)
    if not missing:
        return
    if batch_size < 1:
        raise ValueError("Expected positive batch size")
    encode = make_encoder()
    for start in range(0, len(missing), batch_size):
        chunk = missing[start:start + batch_size]
        vec = F.normalize(encode(chunk).float().cpu(), dim=-1)
        if (vec.shape != (len(chunk), DIM) or not torch.isfinite(vec).all()
                or (vec.norm(dim=-1) < 0.99).any()):
            raise ValueError("Invalid embeddings")
        vectors.update(zip(map(text_key, chunk), vec))
        print(f"Embedded {start + len(chunk)}/{len(missing)}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, model=MODEL, pooling="LAST", keys=list(vectors),
             vectors=torch.stack(list(vectors.values())).numpy())
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=WORK / "data")
    parser.add_argument("--cache", type=Path, default=WORK / "embeddings.npz")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path, default=ROOT / "models" / MODEL)
    source.add_argument("--url", help="Existing Qwen3-Embedding-8B endpoint, including /v1")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpu-memory-gib", type=int, help="Limit GPU weight placement via Accelerate")
    args = parser.parse_args()
    build_cache(args.data, args.cache, args.batch_size,
                lambda: server_encoder(args.url) if args.url else local_encoder(args.model, args.device, args.gpu_memory_gib))
