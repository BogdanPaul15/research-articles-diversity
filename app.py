import json
import time
import uuid

import streamlit as st

import config
from engine import Engine, doi_url, short

st.set_page_config(page_title="Explorator de articole XAI", layout="wide")


@st.cache_resource(show_spinner="Se încarcă indexul local…")
def load_engine():
    e = Engine()
    e.query("warm-up")
    return e


eng = load_engine()
ss = st.session_state
for k, v in config.DEFAULTS.items():
    ss.setdefault(k, v)
ss.setdefault("session_id", uuid.uuid4().hex[:8])
ss.setdefault("saved", {})


def log(event, **data):
    config.LOGS.mkdir(exist_ok=True)
    who = ss.get("participant") or ss.session_id
    with open(config.LOGS / f"session_{who}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": round(time.time(), 2), "event": event, **data}, ensure_ascii=False) + "\n")


def set_weights(values, name):
    for k, v in values.items():
        ss[k] = v
    log("buton", name=name)


with st.sidebar:
    st.header("Căutare")
    mode = st.radio("", ["Temă (text liber)", "Un articol cunoscut"], key="mode")
    query, label = None, ""
    if mode.startswith("Temă"):
        text = st.text_input("Interogare (în engleză)", value="evaluating SHAP explanations", key="qtext")
        if text.strip():
            query, label = ("text", text.strip()), text.strip()
    else:
        f = st.text_input("Caută titlul articolului de pornire", value="SHAP", key="seed_filter")
        hits = eng.corpus[eng.corpus.title.str.contains(f, case=False, regex=False)] if f else eng.corpus.iloc[:0]
        hits = hits.sort_values("citations", ascending=False).head(50)
        if len(hits):
            row = st.selectbox("Articolul", hits.index.tolist(),
                               format_func=lambda i: f"{eng.corpus.title[i][:90]} ({eng.corpus.year[i]})")
            query, label = ("seed", int(row)), eng.corpus.title[row]
        else:
            st.info("Niciun titlu nu conține textul căutat.")

    st.divider()
    study = st.toggle("Mod studiu cu utilizatori", key="study")
    if study:
        st.text_input("Cod participant", key="participant")
        cond = st.radio("Condiția", ["A", "B"], horizontal=True, key="condition",
                        help="A = ordonarea standard (TF-IDF), B = sistemul propus. Numele variantelor nu se afișează.")
        variant = "tfidf" if cond == "A" else "system"
        if st.button("Pornește cronometrul"):
            ss.t0 = time.time()
            ss.saved = {}
            log("start", condition=cond, query=label)
        if "t0" in ss:
            st.caption(f"Timp scurs: {int(time.time() - ss.t0)} s (limită 8 min)")
    else:
        variant = st.radio("Varianta", list(config.VARIANTS), index=2,
                           format_func=config.VARIANTS.get, key="variant")

    if variant == "system":
        st.subheader("Reglaje")
        st.slider("Relevanță", 0.0, 2.0, step=0.1, key="w_r", on_change=lambda: log("reglaj", w_r=ss.w_r))
        st.slider("Noutate", 0.0, 1.0, step=0.05, key="w_n", on_change=lambda: log("reglaj", w_n=ss.w_n))
        st.slider("Diversitate", 0.0, 1.5, step=0.05, key="w_d", on_change=lambda: log("reglaj", w_d=ss.w_d))
        st.slider("Prag minim de relevanță τ", 0.3, 0.9, step=0.05, key="tau",
                  on_change=lambda: log("reglaj", tau=ss.tau))
        st.button("Ordonare standard", on_click=set_weights, args=(config.STANDARD, "standard"),
                  help="Doar relevanța: fără noutate și fără penalizarea repetiției.")
        st.button("Resetează reglajele", on_click=set_weights, args=(config.DEFAULTS, "reset"))

st.title("Explorator de articole științifice cu diversitate controlabilă")
st.caption(f"Corpus local OpenAlex: {len(eng.corpus):,} lucrări despre XAI ({config.YEAR_FROM}–{config.YEAR_TO}) · "
           "căutarea rulează fără internet".replace(",", "."))

if query is None:
    st.stop()


@st.cache_data(show_spinner=False, max_entries=64)
def run(kind, value, variant, w_r, w_n, w_d, tau):
    t = time.perf_counter()
    q = eng.query(value) if kind == "text" else eng.query_from_paper(value)
    res = eng.rank(q, variant, w_r=w_r, w_n=w_n, w_d=w_d, tau=tau)
    best = float(eng.semantic(q)["raw"].max())
    return res, eng.list_metrics(res), (time.perf_counter() - t) * 1000, best


res, m, ms, best = run(*query, variant, ss.w_r, ss.w_n, ss.w_d, ss.tau)
log("cautare", query=label, variant=variant, w=[ss.w_r, ss.w_n, ss.w_d, ss.tau], n=len(res))

tab_list, tab_cmp = st.tabs(["Rezultate", "Comparație între variante"])

with tab_list:
    if query[0] == "seed":
        st.markdown(f"**Pornind de la:** {label}")
    if best < config.MIN_BEST_SIMILARITY:
        st.warning(f"Corpusul nu pare să conțină lucrări despre această interogare: cea mai apropiată lucrare are "
                   f"similaritatea {best:.2f} (sub {config.MIN_BEST_SIMILARITY}). Relevanța e relativă la cea mai bună "
                   "lucrare, deci lista de mai jos poate fi irelevantă.")
    if not res:
        st.warning("Nicio lucrare nu trece de pragul minim. Coborâți pragul τ.")
    else:
        cols = st.columns(5)
        cols[0].metric("Diversitate ILD@10", f"{m['ILD@10']:.2f}")
        cols[1].metric("Subdomenii distincte", m["subdomenii"])
        cols[2].metric("An median", int(m["an_median"]))
        cols[3].metric("Sub mediana citărilor", f"{m['sub_mediana_citari']:.0%}")
        cols[4].metric("Timp de răspuns", f"{ms:.0f} ms")
        if len(res) < config.K:
            st.info(f"Doar {len(res)} lucrări trec de pragul τ = {ss.tau:.2f}.")

    for r in res:
        with st.container(border=True):
            url = doi_url(r["doi"])
            title = f"[{r['title']}]({url})" if url else r["title"]
            st.markdown(f"**{r['rank']}. {title}**")
            tags = [f"{r['year']}", r["subfield"] or "fără subdomeniu", f"{r['citations']} citări"]
            if r.get("new_subfield") and r["rank"] > 1:
                tags.append(":green[subdomeniu nou în listă]")
            if r.get("weak"):
                tags.append(":orange[legătură slabă]")
            st.markdown(" · ".join(tags))
            if "evidence" in r:
                ev = r["evidence"]
                where = "Titlul" if ev["kind"] == "titlu" else "Fraza din rezumat"
                st.markdown(f"> „{ev['text']}”")
                st.caption(f"{where} cea mai apropiată de interogare · similaritate {ev['sim']:.2f}")
            else:
                st.caption("Termeni comuni cu interogarea (cele mai mari ponderi TF-IDF): "
                           + (", ".join(r["terms"]) or "—"))
            if not study:
                with st.expander("De ce această lucrare?"):
                    st.write(short(eng.corpus.abstract[r["row"]], 600))
                    if r["variant"] == "system":
                        c = r["contrib"]
                        st.markdown(
                            f"scor = **{r['score']:.3f}** = relevanță {c['relevanță']:.3f} "
                            f"(w_r={ss.w_r} × {r['relevance']:.2f}) + noutate {c['noutate']:.3f} "
                            f"(w_n={ss.w_n} × {r['novelty']:.2f}) − redundanță {-c['redundanță']:.3f} "
                            f"(w_d={ss.w_d} × {r['redundancy']:.2f})")
                    elif r["variant"] == "tfidf":
                        st.markdown(f"similaritate TF-IDF = **{r['tfidf']:.3f}**")
                    else:
                        st.markdown(f"relevanță semantică = **{r['relevance']:.3f}**")
            else:
                key = r["openalex_id"]
                c1, c2 = st.columns(2)
                if c1.checkbox("O aleg pentru citit", key=f"pick_{key}_{variant}", value=key in ss.saved):
                    ss.saved.setdefault(key, {"t": round(time.time() - ss.get("t0", time.time()), 1)})
                if c2.checkbox("Perspectivă diferită", key=f"new_{key}_{variant}"):
                    if key in ss.saved and "new" not in ss.saved[key]:
                        ss.saved[key]["new"] = round(time.time() - ss.get("t0", time.time()), 1)
    if study and st.button("Am terminat sarcina"):
        log("final", condition=ss.condition, saved=ss.saved,
            seconds=round(time.time() - ss.get("t0", time.time()), 1))
        st.success(f"Salvat: {len(ss.saved)} lucrări alese.")

with tab_cmp:
    if study:
        st.info("Comparația e ascunsă în modul studiu.")
    else:
        cols = st.columns(3)
        for col, v in zip(cols, config.VARIANTS):
            rv, mv, _, _ = run(*query, v, ss.w_r, ss.w_n, ss.w_d, ss.tau)
            col.subheader(config.VARIANTS[v])
            if mv:
                col.caption(f"ILD@10 {mv['ILD@10']:.2f} · {mv['subdomenii']} subdomenii · "
                            f"an median {int(mv['an_median'])} · {mv['sub_mediana_citari']:.0%} sub mediana citărilor")
            for r in rv:
                col.markdown(f"{r['rank']}. {r['title'][:90]}  \n<small>{r['year']} · {r['subfield']}</small>",
                             unsafe_allow_html=True)
