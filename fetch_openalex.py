import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import config

API = "https://api.openalex.org/works"
FIELDS = ("id,doi,display_name,abstract_inverted_index,publication_year,authorships,cited_by_count,"
          "primary_topic,keywords,referenced_works,language,type")


def get(params, key, tries=5):
    params = dict(params, api_key=key) if key else dict(params)
    url = API + "?" + urllib.parse.urlencode(params)
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and t < tries - 1:
                time.sleep(2 ** t)
                continue
            raise SystemExit(f"OpenAlex error {e.code}: {e.read()[:300]!r}")
        except urllib.error.URLError:
            if t < tries - 1:
                time.sleep(2 ** t)
                continue
            raise


def abstract_from_index(inv):
    if not inv:
        return ""
    pos = {}
    for word, idx in inv.items():
        for i in idx:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def slim(w, theme):
    pt = w.get("primary_topic") or {}
    return {
        "openalex_id": w["id"].rsplit("/", 1)[-1],
        "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
        "title": (w.get("display_name") or "").strip(),
        "abstract": abstract_from_index(w.get("abstract_inverted_index")),
        "year": w.get("publication_year"),
        "authors": [a["author"]["display_name"] for a in (w.get("authorships") or [])[:10] if a.get("author")],
        "citations": w.get("cited_by_count") or 0,
        "topic": pt.get("display_name") or "",
        "subfield": (pt.get("subfield") or {}).get("display_name") or "",
        "field": (pt.get("field") or {}).get("display_name") or "",
        "keywords": [k["display_name"] for k in (w.get("keywords") or [])],
        "n_references": len(w.get("referenced_works") or []),
        "language": w.get("language"),
        "type": w.get("type"),
        "theme": theme,
    }


def fetch_theme(theme, spec, key, limit):
    flt = (f"title_and_abstract.search:{spec['search']},publication_year:{config.YEAR_FROM}-{config.YEAR_TO},"
           "language:en,type:article|preprint|review")
    out, cursor = [], "*"
    while cursor and len(out) < limit:
        d = get({"filter": flt, "sort": "relevance_score:desc", "per_page": 200,
                 "cursor": cursor, "select": FIELDS}, key)
        out += [slim(w, theme) for w in d["results"]]
        cursor = d["meta"].get("next_cursor")
        print(f"  {theme}: {min(len(out), limit)} / {min(d['meta']['count'], limit)}", end="\r")
    print()
    return out[:limit], d["meta"]["count"]


def fetch_seed(q, key):
    title = q["seed_title"].replace(",", " ").replace(":", " ")
    d = get({"filter": f"title.search:{title}", "sort": "cited_by_count:desc", "per_page": 5,
             "select": FIELDS}, key)
    for w in d["results"]:
        if w.get("abstract_inverted_index"):
            s = slim(w, q["theme"])
            s["seed_for"] = q["id"]
            return s
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.environ.get("OPENALEX_API_KEY"))
    ap.add_argument("--limit", type=int, default=config.MAX_PER_THEME)
    a = ap.parse_args()
    if not a.key:
        print("Warning: no API key (set OPENALEX_API_KEY or pass --key); OpenAlex may refuse or throttle.")
    config.DATA.mkdir(exist_ok=True)
    totals = {}
    for theme, spec in config.THEMES.items():
        works, total = fetch_theme(theme, spec, a.key, a.limit)
        totals[theme] = total
        with open(config.DATA / f"raw_{theme}.jsonl", "w", encoding="utf-8") as f:
            for w in works:
                f.write(json.dumps(w, ensure_ascii=False) + "\n")
    queries = json.load(open(config.ROOT / "queries.json", encoding="utf-8"))["queries"]
    seeds = []
    for q in queries:
        if q["type"] == "seed":
            s = fetch_seed(q, a.key)
            print(f"  seed {q['id']}: {s['title'][:70] if s else 'NOT FOUND'}")
            if s:
                seeds.append(s)
    with open(config.DATA / "raw_seeds.jsonl", "w", encoding="utf-8") as f:
        for s in seeds:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    json.dump({"matches_in_openalex": totals}, open(config.DATA / "fetch_meta.json", "w"), indent=2)
    print("done:", {t: n for t, n in totals.items()})


if __name__ == "__main__":
    sys.exit(main())
