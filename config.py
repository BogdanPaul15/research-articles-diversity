from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INDEX = DATA / "index"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"

YEAR_FROM, YEAR_TO = 2015, 2026
MAX_PER_THEME = 2000
MIN_ABSTRACT_WORDS = 30
MIN_USABLE_SHARE = 0.70         

_XAI = '(explainable OR interpretable OR interpretability OR XAI OR "explainable AI" OR saliency OR SHAP OR LIME OR "Grad-CAM" OR "feature attribution")'
THEMES = {
    "xai_methods": {
        "label": "Metode XAI",
        "search": _XAI + ' AND (method OR methods OR attribution OR "deep learning" OR "neural network" OR benchmark)',
    },
    "xai_medical": {
        "label": "XAI în domeniul medical",
        "search": _XAI + " AND (medical OR clinical OR clinician OR healthcare OR radiology OR diagnosis OR patient)",
    },
    "xai_user": {
        "label": "XAI centrată pe utilizator",
        "search": '(explainable OR explanation OR explanations OR interpretability OR XAI) AND '
                  '("user study" OR "human-centered" OR "user-centered" OR "human-AI" OR "end users" OR trust OR "mental model")',
    },
}

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2" 

SENTENCE_WEIGHT = 0.5    
TAU = 0.6              
MIN_BEST_SIMILARITY = 0.5  
WEAK_MARGIN = 0.08         
RED_COS, RED_SUBFIELD = 0.7, 0.3  
DEFAULTS = {"w_r": 1.0, "w_n": 0.3, "w_d": 0.5, "tau": TAU}
STANDARD = {"w_r": 1.0, "w_n": 0.0, "w_d": 0.0, "tau": TAU}  
K = 10

VARIANTS = {
    "tfidf": "Varianta de referință (TF-IDF)",
    "semantic": "Varianta semantică (MiniLM)",
    "system": "Sistemul propus (MiniLM + MMR)",
}
