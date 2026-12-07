import argparse
import csv
import hashlib
import json
import random
import time
from itertools import product
import numpy as np
import config
from engine import Engine, short

OUT = config.ROOT / "results"
ANN = config.ROOT / "annotations"


def load_queries(split):
    qs = json.load(open(config.ROOT / "queries.json", encoding="utf-8"))["queries"]
    return [q for q in qs if split == "all" or q["split"] == split]


def settings():
    p = config.ROOT / "settings.json"
    s = dict(config.DEFAULTS)
    if p.exists():
        s.update({k: v for k, v in json.load(open(p)).items() if k in s})
    return s


def describe(eng, q):
    if q["type"] == "seed":
        return "Pornind de la: " + eng.corpus.title[eng.seed_rows[q["id"]]]
    return q["text"]

def run(eng, split, s, quiet=False):
    rows, per = [], {v: [] for v in config.VARIANTS}
    for q in load_queries(split):
        lists = {}
        for v in config.VARIANTS:
            qq = eng.query_for(q)
            t = time.perf_counter()
            res = eng.rank(qq, v, **s)
            ms = (time.perf_counter() - t) * 1000
            m = eng.list_metrics(res)
            m["ms"] = ms
            lists[v] = [r["openalex_id"] for r in res]
            if v == "system":
                m["legatura_slaba"] = float(np.mean([r["weak"] for r in res])) if res else 0.0
            per[v].append(m)
            rows.append({"query": q["id"], "variant": v, "ids": lists[v],
                         "titles": [r["title"] for r in res], "metrics": m})
        for v in ("semantic", "system"):
            per[v][-1]["suprapunere_cu_TFIDF"] = len(set(lists[v]) & set(lists["tfidf"])) / config.K
        per["tfidf"][-1]["suprapunere_cu_TFIDF"] = 1.0
    summary = {v: {k: float(np.mean([m[k] for m in ms if k in m])) for k in ms[0]} for v, ms in per.items()}
    if not quiet:
        OUT.mkdir(exist_ok=True)
        with open(OUT / f"run_{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        json.dump({"split": split, "settings": s, "summary": summary}, open(OUT / f"metrics_{split}.json", "w"),
                  indent=2, ensure_ascii=False)
        print_table(summary, f"Metrici automate · {split} · {len(load_queries(split))} interogări · setări {s}")
    return summary, rows


def print_table(summary, title):
    keys = ["ILD@10", "subdomenii", "an_median", "sub_mediana_citari", "relevanță_medie",
            "suprapunere_cu_TFIDF", "legatura_slaba", "ms"]
    print("\n" + title)
    print(f"{'varianta':<10}" + "".join(f"{k[:14]:>16}" for k in keys))
    for v, m in summary.items():
        print(f"{v:<10}" + "".join(f"{m.get(k, float('nan')):>16.3f}" for k in keys))

def item_id(qid, oid):
    return hashlib.sha1(f"{qid}:{oid}".encode()).hexdigest()[:8]


def pool(eng, split, annotators, seed=13):
    path = OUT / f"run_{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"run first: python evaluate.py run --split {split}")
    runs = [json.loads(l) for l in open(path, encoding="utf-8")]
    by_q = {}
    for r in runs:
        for rank, oid in enumerate(r["ids"], 1):
            by_q.setdefault(r["query"], {}).setdefault(oid, []).append((r["variant"], rank))
    ANN.mkdir(exist_ok=True)
    rows, key = [], {}
    qs = {q["id"]: q for q in load_queries(split)}
    row_of = dict(zip(eng.corpus.openalex_id, range(len(eng.corpus))))
    for qid, items in by_q.items():
        for oid, src in items.items():
            i = row_of[oid]
            iid = item_id(qid, oid)
            key[iid] = {"query": qid, "openalex_id": oid, "from": src}
            rows.append({"item": iid, "query_id": qid, "query": describe(eng, qs[qid]),
                         "title": eng.corpus.title[i], "year": int(eng.corpus.year[i]),
                         "abstract": short(eng.corpus.abstract[i], 1500), "relevance_0_1_2": "",
                         "new_perspective_da_nu": ""})
    rnd = random.Random(seed)
    rnd.shuffle(rows)                                     # no variant order can be guessed
    rows.sort(key=lambda r: r["query_id"])                # still grouped by query, shuffled inside
    for a in annotators:
        with open(ANN / f"{split}_{a}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    json.dump(key, open(ANN / f"{split}_key.json", "w"), indent=1)
    sizes = {q: len(v) for q, v in by_q.items()}
    print(f"{len(rows)} lucrări de adnotat ({np.mean(list(sizes.values())):.1f} / interogare, maxim 30) "
          f"-> {', '.join(f'annotations/{split}_{a}.csv' for a in annotators)}")


def fleiss_kappa(table):
    t = np.asarray(table, float)
    n = t.sum(1)[0]
    p_j = t.sum(0) / t.sum()
    P_i = ((t ** 2).sum(1) - n) / (n * (n - 1))
    Pbar, Pe = P_i.mean(), (p_j ** 2).sum()
    return float((Pbar - Pe) / (1 - Pe)) if Pe < 1 else 1.0


def dcg(gains):
    return sum(g / np.log2(r + 1) for r, g in enumerate(gains, 1))


def score(split):
    key = json.load(open(ANN / f"{split}_key.json"))
    sheets = sorted(ANN.glob(f"{split}_*.csv"))
    labels = {}
    for p in sheets:
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            rel, new = r["relevance_0_1_2"].strip(), r["new_perspective_da_nu"].strip().lower()
            if rel != "":
                labels.setdefault(r["item"], []).append((int(rel), new in ("da", "d", "yes", "y", "1")))
    n_ann = len(sheets)
    full = {i: v for i, v in labels.items() if len(v) == n_ann}
    print(f"{len(sheets)} adnotatori, {len(full)}/{len(key)} lucrări adnotate complet")
    if not full:
        return
    agg = {i: (int(np.median([x[0] for x in v])), sum(x[1] for x in v) > len(v) / 2) for i, v in full.items()}
    if n_ann >= 2:
        k_rel = fleiss_kappa([[sum(x[0] == c for x in v) for c in (0, 1, 2)] for v in full.values()])
        k_new = fleiss_kappa([[sum(x[1] == c for x in v) for c in (False, True)] for v in full.values()])
        print(f"acord (Fleiss kappa): relevanță {k_rel:.2f}, perspectivă nouă {k_new:.2f}")
    runs = [json.loads(l) for l in open(OUT / f"run_{split}.jsonl", encoding="utf-8")]
    ideal = {}
    for i, (rel, _) in agg.items():
        ideal.setdefault(key[i]["query"], []).append(rel)
    res = {v: {"P@10": [], "nDCG@10": [], "perspective_noi": [], "irelevante": []} for v in config.VARIANTS}
    for r in runs:
        g = [agg.get(item_id(r["query"], oid)) for oid in r["ids"]]
        if any(x is None for x in g):
            continue                      # skip queries not fully annotated yet
        rel = [x[0] for x in g]
        best = sorted(ideal[r["query"]], reverse=True)[:config.K]
        m = res[r["variant"]]
        m["P@10"].append(np.mean([x >= 1 for x in rel]))
        m["nDCG@10"].append(dcg(rel) / max(dcg(best), 1e-12))
        m["perspective_noi"].append(np.mean([x[1] for x in g]))
        m["irelevante"].append(np.mean([x == 0 for x in rel]))
    out = {v: {k: float(np.mean(x)) if x else None for k, x in m.items()} for v, m in res.items()}
    base = out["tfidf"]
    for v in out:
        for k in ("P@10", "nDCG@10"):
            if out[v][k] is not None and base[k]:
                out[v][k + "_vs_referinta"] = out[v][k] / base[k]
    json.dump(out, open(OUT / f"scores_{split}.json", "w"), indent=2)
    for v, m in out.items():
        print(v, {k: round(x, 3) for k, x in m.items() if x is not None})

def sweep(eng):
    grid = []
    for w_n, w_d in product([0.0, 0.15, 0.3, 0.5], [0.0, 0.25, 0.5, 0.75, 1.0]):
        s = dict(settings(), w_n=w_n, w_d=w_d)
        summ, _ = run(eng, "dev", s, quiet=True)
        m = summ["system"]
        grid.append({"w_n": w_n, "w_d": w_d, **{k: round(m[k], 3) for k in
                     ("ILD@10", "subdomenii", "an_median", "sub_mediana_citari", "relevanță_medie",
                      "suprapunere_cu_TFIDF", "legatura_slaba")}})
        print(grid[-1])
    OUT.mkdir(exist_ok=True)
    json.dump(grid, open(OUT / "sweep_dev.json", "w"), indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "pool", "score", "sweep"])
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--annotators", nargs="+", default=["A", "B", "C"])
    a = ap.parse_args()
    if a.cmd == "score":
        return score(a.split)
    eng = Engine()
    if a.cmd == "run":
        run(eng, a.split, settings())
    elif a.cmd == "pool":
        pool(eng, a.split, a.annotators)
    else:
        sweep(eng)


if __name__ == "__main__":
    main()
