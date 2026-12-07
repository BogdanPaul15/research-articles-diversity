import re

_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"“])")
_ABBR = re.compile(r"\b(e\.g|i\.e|et al|vs|Fig|Eq|approx|resp)\.$", re.I)


def sentences(text, min_words=4):
    parts = _SPLIT.split((text or "").strip())
    out = []
    for p in parts:
        p = p.strip()
        if out and (_ABBR.search(out[-1]) or len(out[-1].split()) < min_words):
            out[-1] = out[-1] + " " + p
        elif p:
            out.append(p)
    return [s for s in out if len(s.split()) >= min_words] or ([text.strip()] if text and text.strip() else [])


def units(title, abstract):
    u = [("titlu", title.strip())] if title and title.strip() else []
    return u + [("frază", s) for s in sentences(abstract)]
