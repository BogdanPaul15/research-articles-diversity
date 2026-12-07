import json
import re
import pandas as pd
import config

TYPE_RANK = {"article": 0, "review": 1, "preprint": 2}  


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def load_raw():
    rows = []
    for theme in config.THEMES:
        p = config.DATA / f"raw_{theme}.jsonl"
        rows += [json.loads(line) for line in open(p, encoding="utf-8")]
    seeds_path = config.DATA / "raw_seeds.jsonl"
    if seeds_path.exists():
        rows += [json.loads(line) for line in open(seeds_path, encoding="utf-8")]
    df = pd.DataFrame(rows)
    if "seed_for" not in df:
        df["seed_for"] = None
    return df


def quality(df):
    out = {}
    for theme, g in df[df.seed_for.isna()].groupby("theme"):
        n = len(g)
        out[theme] = {
            "raw_works": n,
            "usable_abstracts": float(round((g.abstract.str.split().str.len() >= config.MIN_ABSTRACT_WORDS).mean(), 3)),
            "has_keywords": float(round((g.keywords.str.len() > 0).mean(), 3)),
            "has_subfield": float(round((g.subfield != "").mean(), 3)),
            "has_references": float(round((g.n_references > 0).mean(), 3)),
            "has_doi": float(round((g.doi != "").mean(), 3)),
        }
        out[theme]["ok"] = bool(out[theme]["usable_abstracts"] >= config.MIN_USABLE_SHARE)
    return out


def clean(df):
    log = {"raw_rows": len(df)}
    df = df.copy()
    df["n_words"] = df.abstract.str.split().str.len()
    is_seed = df.seed_for.notna()
    keep_year = df.year.between(config.YEAR_FROM, config.YEAR_TO) | is_seed
    keep_lang = (df.language == "en") | is_seed
    df = df[keep_year & keep_lang]
    log["after_year_language"] = len(df)

    short = df.n_words < config.MIN_ABSTRACT_WORDS
    log["removed_short_abstract"] = int(short.sum())
    df = df[~short]

    themes = df.groupby("openalex_id").theme.agg(lambda s: sorted(set(s)))
    seed_for = df.groupby("openalex_id").seed_for.agg(lambda s: sorted({x for x in s if isinstance(x, str)}))
    n0 = len(df)
    df = df.drop_duplicates("openalex_id").set_index("openalex_id")
    df["themes"], df["seed_for"] = themes, seed_for
    df = df.reset_index()
    log["removed_same_work_two_themes"] = n0 - len(df)

    df["ntitle"] = df.title.map(norm_title)
    df["type_rank"] = df.type.map(TYPE_RANK).fillna(3)
    df = df.sort_values(["type_rank", "citations"], ascending=[True, False])
    n0 = len(df)
    merged_seed = df.groupby("ntitle").seed_for.agg(lambda s: sorted({x for v in s for x in v}))
    df = df[~((df.doi != "") & df.doi.duplicated())]
    df = df.drop_duplicates("ntitle")
    df["seed_for"] = df.ntitle.map(merged_seed)
    log["removed_duplicates"] = n0 - len(df)

    df["theme"] = df.themes.str[0]
    df = df.sort_values(["theme", "citations"], ascending=[True, False]).reset_index(drop=True)
    log["final_corpus"] = len(df)
    cols = ["openalex_id", "doi", "title", "abstract", "year", "authors", "citations", "topic",
            "subfield", "field", "keywords", "n_references", "type", "theme", "themes", "seed_for"]
    return df[cols], log


def main():
    raw = load_raw()
    q = quality(raw)
    corpus, log = clean(raw)
    with open(config.DATA / "corpus.jsonl", "w", encoding="utf-8") as f:
        for r in corpus.to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    config.REPORTS.mkdir(exist_ok=True)
    per_theme = {k: int(v) for k, v in corpus.groupby("theme").size().items()}
    top_sub = {k: int(v) for k, v in corpus.subfield.value_counts().head(10).items()}
    json.dump({"quality_before_cleaning": q, "cleaning": log, "per_theme": per_theme,
               "top_subfields": top_sub, "n_subfields": int(corpus.subfield.nunique()),
               "median_citations": float(corpus.citations.median()),
               "median_year": float(corpus.year.median())},
              open(config.REPORTS / "data_quality.json", "w"), indent=2, ensure_ascii=False)
    lines = ["# Calitatea datelor\n", "| Temă | lucrări brute | rezumate utilizabile | cuvinte-cheie | subdomeniu | referințe | DOI | OK (≥70%) |",
             "|---|---|---|---|---|---|---|---|"]
    for t, v in q.items():
        lines.append(f"| {config.THEMES[t]['label']} | {v['raw_works']} | {v['usable_abstracts']:.0%} | {v['has_keywords']:.0%} | "
                     f"{v['has_subfield']:.0%} | {v['has_references']:.0%} | {v['has_doi']:.0%} | {'da' if v['ok'] else 'NU'} |")
    lines += ["", "## Curățare", *[f"- {k}: {v}" for k, v in log.items()], "",
              f"Corpus final pe temă: {per_theme}", f"Subdomenii distincte: {corpus.subfield.nunique()}"]
    (config.REPORTS / "data_quality.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
