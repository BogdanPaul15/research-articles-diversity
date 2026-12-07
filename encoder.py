import hashlib
import os
import numpy as np
import config

_model = None


class FakeEncoder:
    dim = 384

    def encode(self, texts, **_):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                h = int(hashlib.md5(w.strip(".,;:()").encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-12)


def get():
    global _model
    if _model is None:
        if os.environ.get("AE_FAKE_ENCODER") == "1":
            _model = FakeEncoder()
        else:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(config.MODEL_NAME, device="cpu")
    return _model


def encode(texts, batch_size=64, progress=False):
    m = get()
    if isinstance(m, FakeEncoder):
        return m.encode(texts)
    v = m.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                 show_progress_bar=progress, convert_to_numpy=True)
    return v.astype(np.float32)
