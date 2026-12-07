import json
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import config
import encoder
from text_units import units


def make_tfidf(docs):
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_df=0.5,
                          ngram_range=(1, 2), dtype=np.float32)
    return vec, vec.fit_transform(docs)


def main():
    t0 = time.time()
    corpus = pd.read_json(config.DATA / "corpus.jsonl", lines=True)
    docs = (corpus.title + ". " + corpus.abstract).tolist()
    config.INDEX.mkdir(parents=True, exist_ok=True)

    vec, X = make_tfidf(docs)
    pickle.dump({"vectorizer": vec, "X": X}, open(config.INDEX / "tfidf.pkl", "wb"))
    print(f"TF-IDF: {X.shape[0]} papers x {X.shape[1]} terms")

    rows = []
    for i, r in corpus.iterrows():
        for kind, text in units(r.title, r.abstract):
            rows.append({"paper": i, "kind": kind, "text": text})
    U = pd.DataFrame(rows)
    U.to_json(config.INDEX / "units.jsonl", orient="records", lines=True, force_ascii=False)
    print(f"units: {len(U)} (title + sentences), {len(U) / len(corpus):.1f} per paper")

    t1 = time.time()
    E = encoder.encode(docs, progress=True)
    S = encoder.encode(U.text.tolist(), progress=True)
    np.save(config.INDEX / "E.npy", E.astype(np.float16))
    np.save(config.INDEX / "S.npy", S.astype(np.float16))
    meta = {"papers": int(len(corpus)), "units": int(len(U)), "tfidf_terms": int(X.shape[1]),
            "dim": int(E.shape[1]), "model": config.MODEL_NAME,
            "encode_seconds": round(time.time() - t1, 1), "total_seconds": round(time.time() - t0, 1)}
    json.dump(meta, open(config.INDEX / "meta.json", "w"), indent=2)
    print(meta)


if __name__ == "__main__":
    main()
