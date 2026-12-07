import json
import pickle
import re
import warnings
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import config
import encoder


@dataclass
class Query:
    text: str
    vec: np.ndarray
    seed: int | None = None            
    cache: dict = field(default_factory=dict)


class Engine:
    def __init__(self, index_dir=config.INDEX, corpus_path=config.DATA / "corpus.jsonl"):
        self.corpus = pd.read_json(corpus_path, lines=True)
        try:
            with warnings.catch_warnings():
                from sklearn.exceptions import InconsistentVersionWarning
                warnings.simplefilter("error", InconsistentVersionWarning)  
                with open(index_dir / "tfidf.pkl", "rb") as f:
                    t = pickle.load(f)
            self.vectorizer, self.X = t["vectorizer"], t["X"]
        except Exception:      
            from build_index import make_tfidf
            self.vectorizer, self.X = make_tfidf((self.corpus.title + ". " + self.corpus.abstract).tolist())
        self.terms = np.array(self.vectorizer.get_feature_names_out())
        self.E = np.load(index_dir / "E.npy").astype(np.float32)
        self.S = np.load(index_dir / "S.npy").astype(np.float32)
        self.units = pd.read_json(index_dir / "units.jsonl", lines=True)
        paper = self.units.paper.to_numpy()
        n = len(self.corpus)
        assert (np.diff(paper) >= 0).all() and set(paper) == set(range(n)), "every paper needs >= 1 unit"
        self.unit_start = np.searchsorted(paper, np.arange(n))
        self.unit_end = np.searchsorted(paper, np.arange(n), side="right")

        c = self.corpus
        self.years = c.year.to_numpy()
        self.cites = c.citations.to_numpy()
        self.subfields = c.subfield.fillna("").to_numpy()
        _, self.sub_id = np.unique(self.subfields, return_inverse=True)
        y0, y1 = config.YEAR_FROM, config.YEAR_TO
        recency = np.clip((self.years - y0) / (y1 - y0), 0, 1)
        lc = np.log1p(self.cites)
        self.novelty = 0.5 * recency + 0.5 * (1 - lc / max(lc.max(), 1e-12))
        self.median_citations = float(np.median(self.cites))
        self.seed_rows = {qid: i for i, s in enumerate(c.seed_for) for qid in (s or [])}

    def query(self, text):
        return Query(text=text, vec=encoder.encode([text])[0])

    def query_from_paper(self, row):
        p = self.corpus.iloc[row]
        return Query(text=f"{p.title}. {p.abstract}", vec=self.E[row], seed=row)

    def query_for(self, q):
        if q["type"] == "seed":
            return self.query_from_paper(self.seed_rows[q["id"]])
        return self.query(q["text"])

    def semantic(self, q):
        if "rel" not in q.cache:
            a = config.SENTENCE_WEIGHT
            paper = self.E @ q.vec
            unit = self.S @ q.vec
            best = np.maximum.reduceat(unit, self.unit_start)
            raw = (1 - a) * paper + a * best
            mask = np.ones(len(raw), bool)
            if q.seed is not None:
                mask[q.seed] = False
            rel = np.clip(raw / max(raw[mask].max(), 1e-12), 0, 1)
            rel[~mask] = -1
            q.cache.update(paper=paper, unit=unit, best=best, raw=raw, rel=rel)
        return q.cache

    def tfidf_scores(self, q):
        if "tfidf" not in q.cache:
            qv = self.vectorizer.transform([q.text])
            s = (self.X @ qv.T).toarray().ravel()
            if q.seed is not None:
                s[q.seed] = -1
            q.cache.update(tfidf=s, tfidf_q=qv)
        return q.cache["tfidf"]

    def evidence(self, q, i):
        sem = self.semantic(q)
        lo, hi = self.unit_start[i], self.unit_end[i]
        u = int(lo + np.argmax(sem["unit"][lo:hi]))
        return {"kind": self.units.kind.iloc[u], "text": self.units.text.iloc[u],
                "sim": float(sem["unit"][u]), "sim_paper": float(sem["paper"][i])}

    def shared_terms(self, q, i, n=6):
        qv = q.cache["tfidf_q"]
        w = self.X[i].multiply(qv).toarray().ravel()
        top = np.argsort(-w)[:n]
        return [self.terms[j] for j in top if w[j] > 0]

    def rank(self, q, variant="system", w_r=1.0, w_n=0.3, w_d=0.5, tau=config.TAU, k=config.K):
        if variant == "tfidf":
            s = self.tfidf_scores(q)
            order = np.argsort(-s)[:k]
            return [self._result(q, int(i), r, variant, tfidf=float(s[i])) for r, i in enumerate(order, 1)]
        rel = self.semantic(q)["rel"]
        if variant == "semantic":
            order = np.argsort(-rel)[:k]
            return [self._result(q, int(i), r, variant) for r, i in enumerate(order, 1)]
        return self.mmr(q, w_r, w_n, w_d, tau, k)

    def mmr(self, q, w_r, w_n, w_d, tau, k):
        rel = self.semantic(q)["rel"]
        pool = np.flatnonzero(rel >= tau)
        if len(pool) == 0:
            return []
        E = self.E[pool]
        sub = self.sub_id[pool]
        red = np.zeros(len(pool), np.float32)      
        free = np.ones(len(pool), bool)
        picked, seen_sub, out = [], set(), []
        for r in range(1, min(k, len(pool)) + 1):
            score = w_r * rel[pool] + w_n * self.novelty[pool] - w_d * red
            score[~free] = -np.inf
            j = int(np.argmax(score))
            i = int(pool[j])
            contrib = {"relevanță": w_r * float(rel[i]), "noutate": w_n * float(self.novelty[i]),
                       "redundanță": -w_d * float(red[j])}
            out.append(self._result(q, i, r, "system", score=float(score[j]), contrib=contrib,
                                    redundancy=float(red[j]), tau=tau,
                                    new_subfield=self.subfields[i] not in seen_sub))
            seen_sub.add(self.subfields[i])
            free[j] = False
            picked.append(i)
            sim = config.RED_COS * (E @ self.E[i]) + config.RED_SUBFIELD * (sub == self.sub_id[i])
            red = np.maximum(red, sim)
        return out

    def _result(self, q, i, rank, variant, **extra):
        p = self.corpus.iloc[i]
        rel = float(self.semantic(q)["rel"][i])
        res = {"row": i, "rank": rank, "variant": variant, "openalex_id": p.openalex_id,
               "title": p.title, "year": int(p.year), "subfield": p.subfield, "citations": int(p.citations),
               "doi": p.doi, "authors": p.authors, "theme": p.theme, "relevance": rel,
               "novelty": float(self.novelty[i])}
        res.update(extra)
        if variant == "tfidf":
            res["terms"] = self.shared_terms(q, i)
        else:
            res["evidence"] = self.evidence(q, i)
        if variant == "system":
            res["weak"] = rel < extra["tau"] + config.WEAK_MARGIN
        return res

    def list_metrics(self, results):
        idx = np.array([r["row"] for r in results], int)
        if len(idx) == 0:
            return {}
        E = self.E[idx]
        n = len(idx)
        sims = E @ E.T
        ild = float((1 - sims[np.triu_indices(n, 1)]).mean()) if n > 1 else 0.0
        return {"n": n, "ILD@10": ild, "subdomenii": int(len(set(self.subfields[idx]))),
                "an_median": float(np.median(self.years[idx])),
                "sub_mediana_citari": float((self.cites[idx] < self.median_citations).mean()),
                "relevanță_medie": float(np.mean([r["relevance"] for r in results]))}


def doi_url(doi):
    return f"https://doi.org/{doi}" if doi else None


_WS = re.compile(r"\s+")


def short(text, n=320):
    text = _WS.sub(" ", text or "")
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"
