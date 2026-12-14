"""Photo -> vector with frozen DINOv3 ViT-S/16. Shared by notebooks, scripts and the app.

Three vector variants per photo (all L2-normalised):
    cls         CLS token (384-d for ViT-S)
    patch_mean  mean of patch tokens, register tokens excluded (384-d)
    concat      [cls, patch_mean] re-normalised (768-d)  <- default
torch/transformers are imported lazily so tests and the index code run without them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps

from . import config

try:  # iPhone HEIC support, optional
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pass


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def load_image(path_or_img) -> Image.Image:
    if isinstance(path_or_img, Image.Image):
        return ImageOps.exif_transpose(path_or_img).convert("RGB")
    return ImageOps.exif_transpose(Image.open(path_or_img)).convert("RGB")


class Embedder:
    def __init__(self, model_id: str | None = None, device: str | None = None, allow_fallback: bool = True):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        wanted = model_id or config.MODEL_ID
        try:
            self.processor = AutoImageProcessor.from_pretrained(wanted)
            self.model = AutoModel.from_pretrained(wanted)
            self.model_id = wanted
        except Exception as e:
            if not allow_fallback:
                raise
            print(f"WARNING: could not load {wanted} ({e}). Falling back to {config.FALLBACK_MODEL_ID}. "
                  "Record this in any results you report.")
            self.processor = AutoImageProcessor.from_pretrained(config.FALLBACK_MODEL_ID)
            self.model = AutoModel.from_pretrained(config.FALLBACK_MODEL_ID)
            self.model_id = config.FALLBACK_MODEL_ID
        self.model = self.model.to(self.device).eval()
        self.n_reg = int(getattr(self.model.config, "num_register_tokens", 0) or 0)

    def embed(self, images: Iterable, batch_size: int = 16) -> dict[str, np.ndarray]:
        images = list(images)
        cls_all, patch_all = [], []
        with self.torch.no_grad():
            for i in range(0, len(images), batch_size):
                ims = [load_image(x) for x in images[i : i + batch_size]]
                x = self.processor(images=ims, return_tensors="pt").to(self.device)
                h = self.model(**x).last_hidden_state  # [B, 1 + n_reg + patches, D]
                cls_all.append(h[:, 0].float().cpu().numpy())
                patch_all.append(h[:, 1 + self.n_reg :].mean(1).float().cpu().numpy())
        c, p = l2(np.concatenate(cls_all)), l2(np.concatenate(patch_all))
        return {"cls": c, "patch_mean": p, "concat": l2(np.concatenate([c, p], axis=1))}


def save_embeddings(path: Path | str, ids, passes, paths, emb: dict[str, np.ndarray], model_id: str) -> None:
    # Plain str arrays only: Path objects would become object arrays that load_embeddings
    # (allow_pickle=False, on purpose) refuses to read.
    def s(xs):
        return np.asarray([str(x) for x in xs], dtype=str)
    np.savez(path, ids=s(ids), passes=s(passes), paths=s(paths), model_id=np.asarray(str(model_id)), **emb)


def load_embeddings(path: Path | str) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}
