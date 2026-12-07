# Explorator de articole științifice cu diversitate controlabilă (Tema 4)

## Instalare

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Arhiva conține deja corpusul curatat (`data/corpus.jsonl`) si indexul (`data/index/`), deci aplicatia
porneste direct:

```bash
streamlit run app.py
```

La prima pornire se descarca modelul MiniLM (~90 MB) de pe Hugging Face; dupa aceea totul ruleaza
local.

## Refacerea corpusului de la zero (optional)

```bash
set OPENALEX_API_KEY=YOUR_API_KEY
python fetch_openalex.py
python prepare.py
python build_index.py
```

## Evaluare

```bash
python evaluate.py run   --split dev      # top-10 pentru cele 3 variante + metrici automate
python evaluate.py sweep --split dev      # metrici automate pe o grila de w_n, w_d (doar dev)
python evaluate.py pool  --split dev      # fise de adnotare anonimizate: annotations/dev_A|B|C.csv
python evaluate.py score --split dev      # dupa adnotare: P@10, nDCG@10, % perspective noi, Fleiss kappa
```

Setările sistemului propus se îngheață în `settings.json` înainte de rularea pe `--split test`
(o singură rulare). Fișele de adnotare au coloanele `relevance_0_1_2` și `new_perspective_da_nu`.

## Fisiere

| Fisier | Rol |
|---|---|
| `config.py` | toți parametrii (teme, τ = 0,6, ponderi implicite, 0,7/0,3 la redundanță) |
| `fetch_openalex.py` | descărcarea corpusului și a articolelor de pornire |
| `prepare.py` | filtre, duplicate, rezumate scurte, raport de calitate pe temă |
| `text_units.py` | împarte rezumatul în fraze (pentru fraza-dovadă) |
| `build_index.py` | indexul local: TF-IDF, vectori MiniLM pe lucrare și pe frază |
| `engine.py` | cele 3 variante, relevanță, noutate, redundanță, MMR, metrici pe listă |
| `app.py` | interfața, inclusiv modul de studiu cu utilizatori (jurnal în `logs/`) |
| `evaluate.py` | metrici automate, pooling anonimizat, scoruri după adnotare |
| `queries.json` | 30 de interogări: 12 dezvoltare, 18 test |
| `tests/smoke_test.py` | test offline al întregului lanț (corpus sintetic) |

## Formula sistemului propus

```
relevanță  = [0,5·cos(q, lucrare) + 0,5·cos(q, cea mai apropiată frază)] / maximul din corpus
noutate    = 0,5·recență + 0,5·(1 − log(1+citări) / max log(1+citări))
redundanță = max peste lucrările deja alese din (0,7·cos + 0,3·[același subdomeniu])
scor       = w_r·relevanță + w_n·noutate − w_d·redundanță   (doar lucrările cu relevanță ≥ τ)
```
