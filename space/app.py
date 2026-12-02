"""The GeoReSeT Corpus Explorer Space: loads the data and the query encoder, then serves the page.

On ZeroGPU the encoder is placed on ``cuda`` here, at import, and only runs on a GPU inside ``encode_on_gpu``.
Without a GPU for the visitor, queries are encoded on the CPU instead (``explorer.encoder``).
"""

import os
from pathlib import Path

import numpy as np
import spaces
import torch
from sentence_transformers import SentenceTransformer

from explorer.corpus import Corpus
from explorer.encoder import Encode, with_fallback
from explorer.ui import Explorer, blocks, launch

corpus = Corpus(Path(os.environ.get("EXPLORER_DATA", Path(__file__).parent / "data")))


def load(device: str, dtype: torch.dtype) -> SentenceTransformer:
    model = SentenceTransformer(corpus.manifest["model"], device=device, model_kwargs={"dtype": dtype})
    model.max_seq_length = corpus.manifest["max_tokens"]
    return model


def encoder(model: SentenceTransformer) -> Encode:
    """``query`` embedded as the corpus sentences were: same model, instruction and normalisation."""

    def encode(query: str) -> np.ndarray:
        vectors = model.encode([query], prompt=corpus.manifest["prompt"], normalize_embeddings=True)
        return vectors[0].astype(np.float32)

    return encode


encode_on_gpu = spaces.GPU(duration=15)(encoder(load("cuda", torch.bfloat16)))
demo = blocks(Explorer(corpus, with_fallback(encode_on_gpu, lambda: encoder(load("cpu", torch.float32)))))

if __name__ == "__main__":
    launch(demo)
