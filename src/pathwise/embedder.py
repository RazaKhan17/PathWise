"""Image and text encoders.

PLIP maps a pathology image and a caption into one 512-dimensional space.
Vectors are L2-normalized so inner product equals cosine similarity.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from PIL import Image
from tqdm import tqdm

from pathwise.data import load_images


class Embedder(Protocol):
    name: str
    model_name: str
    dim: int

    def encode_images(self, images: list[Image.Image]) -> np.ndarray: ...

    def encode_texts(self, texts: list[str]) -> np.ndarray: ...


def encode_image_paths(embedder: Embedder, paths: list[str], batch_size: int = 8) -> np.ndarray:
    if not paths:
        return np.zeros((0, embedder.dim), dtype=np.float32)
    chunks = []
    starts = range(0, len(paths), batch_size)
    if len(paths) > batch_size:
        starts = tqdm(list(starts), desc="Embedding images")
    for start in starts:
        batch = load_images(paths[start : start + batch_size])
        chunks.append(embedder.encode_images(batch))
    return np.vstack(chunks)


class PLIPEmbedder:
    """Frozen PLIP encoder (vinid/plip), a CLIP model trained on pathology figures."""

    name = "plip"

    def __init__(self, model_name: str = "vinid/plip", device: str = "cpu", batch_size: int = 8):
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise RuntimeError(
                'PLIP embeddings need torch and transformers. Install them with: pip install -e ".[models]"'
            ) from exc

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch does not see a GPU. Use --device cpu.")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.torch = torch
        print(f"Loading PLIP weights ({model_name}) on {device}.", flush=True)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name)
        self.model.eval()
        self.model.to(device)
        self.dim = int(self.model.config.projection_dim)

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        return self._encode(images, kind="image")

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, kind="text")

    def _encode(self, items: list, kind: str) -> np.ndarray:
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        chunks = []
        starts = list(range(0, len(items), self.batch_size))
        iterator = starts
        if len(starts) > 1:
            label = "Embedding images" if kind == "image" else "Embedding text"
            iterator = tqdm(starts, desc=label, leave=False)
        for start in iterator:
            batch = items[start : start + self.batch_size]
            if kind == "image":
                prepared = [image.convert("RGB") for image in batch]
                inputs = self.processor(images=prepared, return_tensors="pt")
            else:
                inputs = self.processor(
                    text=list(batch),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=77,
                )
            allowed = {"input_ids", "attention_mask", "pixel_values"}
            inputs = {key: value.to(self.device) for key, value in inputs.items() if key in allowed}
            with self.torch.inference_mode():
                if kind == "image":
                    raw = self.model.get_image_features(**inputs)
                else:
                    raw = self.model.get_text_features(**inputs)
                features = self._project(_unwrap(raw, kind), kind)
                features = self.torch.nn.functional.normalize(features.float(), dim=-1)
            chunks.append(features.cpu().numpy().astype(np.float32))
        return np.vstack(chunks)

    def _project(self, features, kind: str):
        if features.shape[-1] == self.dim:
            return features
        projection = self.model.visual_projection if kind == "image" else self.model.text_projection
        return projection(features)


def open_embedder(kind: str, model_name: str, device: str, batch_size: int) -> Embedder:
    if kind != "plip":
        raise ValueError(f"Unknown embedder {kind!r}. Use 'plip'.")
    return PLIPEmbedder(model_name=model_name, device=device, batch_size=batch_size)


def default_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _unwrap(output, kind: str):
    import torch

    if isinstance(output, torch.Tensor):
        return output
    preferred = "image_embeds" if kind == "image" else "text_embeds"
    value = getattr(output, preferred, None)
    if isinstance(value, torch.Tensor):
        return value
    value = getattr(output, "pooler_output", None)
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item
    raise TypeError(f"Unexpected embedding output type: {type(output)}")
