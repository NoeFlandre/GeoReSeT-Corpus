"""The GeoReSeT Corpus Explorer Space: loads the data and the query encoder, then serves the page.

On ZeroGPU the encoder is placed on ``cuda`` here, at import, and only runs on a GPU inside ``encode``.
"""

import os
from pathlib import Path

import numpy as np
import spaces
import torch
from sentence_transformers import SentenceTransformer

from explorer.corpus import Corpus
from explorer.ui import Explorer, blocks, launch

corpus = Corpus(Path(os.environ.get("EXPLORER_DATA", Path(__file__).parent / "data")))
model = SentenceTransformer(corpus.manifest["model"], device="cuda", model_kwargs={"dtype": torch.bfloat16})
model.max_seq_length = corpus.manifest["max_tokens"]


@spaces.GPU(duration=15)
def encode(query: str) -> np.ndarray:
    """``query`` embedded as the corpus sentences were: same model, instruction and normalisation."""
    vectors = model.encode([query], prompt=corpus.manifest["prompt"], normalize_embeddings=True)
    return vectors[0].astype(np.float32)


demo = blocks(Explorer(corpus, encode))

if __name__ == "__main__":
    launch(demo)
