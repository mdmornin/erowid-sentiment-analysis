"""Emotional-signature analysis of Erowid trip reports.

Layers:
  1. NRC Emotion Lexicon (Plutchik's 8 emotions + valence), per 1k tokens.
  2. A domain lexicon of altered-state affect (awe, dread, dissociation ...),
     stem-matched, per 1k tokens.
  3. VADER sentence valence: mean, volatility, and a 10-segment emotional arc.
  4. Latent factors: NMF on TF-IDF over affective vocabulary only.
  5. Distinctive affect words per drug: weighted log-odds with an informative
     Dirichlet prior (Monroe, Colaresi & Quinn 2008).
  6. Validation: measures vs Erowid's human-assigned report categories.

Output: data/analysis.json
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import nrclex
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).parent
REPORTS = ROOT / "data" / "reports.jsonl"
OUT = ROOT / "data" / "analysis.json"
RNG = np.random.default_rng(7)

PLUTCHIK = ["joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation"]

# Altered-state affect lexicon. Entries ending in '*' are prefix stems.
DOMAIN = {
    "Awe & Transcendence": "awe awesome sublime transcend* divine* god* spiritual* sacred holy infinit* eternal* eternity cosmic* universe* mystical* enlighten* heaven* profound* majest* vast* rebirth reborn ego oneness",
    "Love & Connection": "love* loving connect* together* unity united oneness empath* hug* hugg* compassion* intimat* bond* warmth affection* friend* embrac* tender*",
    "Euphoria & Bliss": "euphori* bliss* ecsta* ecstasy rush* orgasm* elat* amazing wonderful* incredibl* fantastic beautiful* glorious happ* joy* giggl* laugh* grin*",
    "Calm & Serenity": "calm* peace* relax* seren* tranquil* content* comfort* sooth* mellow* gentle* stillness ease",
    "Insight & Clarity": "insight* realiz* understand* clarity clear* lesson* learn* meaning* revelat* epiphan* truth* wisdom wise perspective* reflect* heal* therap*",
    "Fear & Dread": "fear* afraid scare* terrif* terror* horr* dread* nightmar* demon* evil hell* doom* creep* sinister menac*",
    "Anxiety & Paranoia": "anxi* panic* paranoi* nervous* worr* stress* tense* tension uneas* restless* jitter* heart*race* racing overwhelm*",
    "Confusion & Delirium": "confus* disorient* delir* hallucinat* incoheren* nonsens* gibberish forgot* forget* memory blackout amnes* lost bizarre weird* strange*",
    "Dissociation & Unreality": "dissociat* detach* numb* unreal* depersonal* dereal* void nothingness disembod* float* out-of-body hole k-hole robot* dream* outside",
    "Despair & Sadness": "sad* depress* despair* hopeless* lonel* cry* cried tears grief griev* regret* guilt* shame* ashamed miser* empty emptiness suicid* worthless",
    "Craving & Compulsion": "crav* addict* compuls* withdraw* habit* binge* relaps* fiend* need* more dependen* tolerance hooked urge*",
    "Somatic Distress": "nause* vomit* puk* throw*up sick* pain* ache* cramp* sweat* dizz* shak* tremor* chill* headache* hangover* seiz*",
    "Energy & Drive": "energ* alert* focus* motivat* talkativ* confiden* power* euphoric* wired awake productiv* invincib* stimulat* buzz*",
}

TOKEN = re.compile(r"[a-z]+(?:[-'][a-z]+)*")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def build_domain_matcher():
    exact, prefixes = {}, []
    for dim, words in DOMAIN.items():
        for w in words.split():
            if "*" in w and not w.endswith("*"):
                continue  # mid-word wildcards are documentation only
            if w.endswith("*"):
                prefixes.append((w[:-1], dim))
            else:
                exact.setdefault(w, set()).add(dim)
    prefixes.sort(key=lambda p: -len(p[0]))
    cache: dict[str, set] = {}

    def match(tok: str) -> set:
        if tok in cache:
            return cache[tok]
        dims = set(exact.get(tok, ()))
        for pre, dim in prefixes:
            if tok.startswith(pre) and len(tok) <= len(pre) + 6:
                dims.add(dim)
        cache[tok] = dims
        return dims

    return match


def load_nrc():
    path = Path(nrclex.__file__).parent / "data" / "nrc_en.json"
    lex = json.loads(path.read_text(encoding="utf-8"))

    def look(tok):
        if tok in lex:
            return lex[tok]
        for suf in ("s", "es", "ed", "ing", "ly"):
            if tok.endswith(suf) and tok[: -len(suf)] in lex:
                return lex[tok[: -len(suf)]]
        return ()

    return lex, look


# Words that are emotionally tagged in NRC but are just drug-report vocabulary.
NRC_STOP = {"high", "drug", "trip", "dose", "pill", "smoke", "weed", "alcohol", "feeling",
            "feel", "time", "mother", "god", "rush", "hit", "ground", "pot", "kick", "shot",
            # ambiguous or non-affective in this genre
            "don", "pretty", "kind", "real", "word", "words", "school", "start", "found", "level",
            "general", "usual", "shit", "music", "art", "paint", "blue", "chocolate", "machine",
            "festival", "explain", "experiment", "daily", "father", "couch", "fire", "stomach",
            "doctor", "police", "hospital", "medical", "outside", "tripping", "happening", "leave",
            "immediately", "experienced", "present", "needed", "need", "prepared", "white", "green",
            "red", "black", "late", "money", "car", "food", "case", "bed", "room",
            # product and preparation words (e.g. "Heavenly Blue" morning glory seeds)
            "glory", "heavenly", "grinder", "crushed", "seeds", "seed"}


def main():
    reports = [json.loads(l) for l in REPORTS.read_text(encoding="utf-8").split("\n") if l.strip()]
    print(f"{len(reports)} reports")
    drug_names = list(dict.fromkeys(r["drug"] for r in reports))
    nrc_lex, nrc = load_nrc()
    dom = build_domain_matcher()
    vader = SentimentIntensityAnalyzer()
    dims = list(DOMAIN)

    feats = []
    for r in reports:
        toks = TOKEN.findall(r["text"].lower().replace("’", "'"))
        n = max(len(toks), 1)
        emo, dc = Counter(), Counter()
        for t in toks:
            if t not in NRC_STOP:
                emo.update(nrc(t))
            dc.update(dom(t))
        sents = [s for s in SENT_SPLIT.split(r["text"]) if len(s.split()) >= 3]
        comp = np.array([vader.polarity_scores(s)["compound"] for s in sents] or [0.0])
        segs = np.array_split(comp, 10) if len(comp) >= 10 else [comp] * 10
        f = {
            "tokens": n,
            **{f"nrc_{e}": 1000 * emo[e] / n for e in PLUTCHIK + ["positive", "negative"]},
            **{f"dom_{d}": 1000 * dc[d] / n for d in dims},
            "vader_mean": float(comp.mean()),
            "vader_sd": float(comp.std()),
            "vader_neg_share": float((comp <= -0.5).mean()),
            "vader_pos_share": float((comp >= 0.5).mean()),
            "arc": [float(s.mean()) for s in segs],
        }
        f["valence_ratio"] = (f["nrc_positive"] - f["nrc_negative"]) / max(f["nrc_positive"] + f["nrc_negative"], 1e-9)
        feats.append(f)

    scalar_keys = [k for k in feats[0] if k not in ("arc", "tokens")]

    def ci(vals):
        vals = np.asarray(vals)
        boots = RNG.choice(vals, size=(1000, len(vals)), replace=True).mean(axis=1)
        return [float(vals.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

    by_drug = defaultdict(list)
    for r, f in zip(reports, feats):
        by_drug[r["drug"]].append((r, f))

    drugs = {}
    for d in drug_names:
        rows = by_drug[d]
        fs = [f for _, f in rows]
        drugs[d] = {
            "class": rows[0][0]["drug_class"],
            "slug": rows[0][0]["slug"],
            "n": len(rows),
            "words": int(sum(f["tokens"] for f in fs)),
            "stats": {k: ci([f[k] for f in fs]) for k in scalar_keys},
            "arc": [ci([f["arc"][i] for f in fs]) for i in range(10)],
            "sections": Counter(r["index_category"] for r, _ in rows).most_common(),
        }

    # z-scored signature across drugs (each feature standardized over drug means)
    sig_keys = [f"nrc_{e}" for e in PLUTCHIK] + [f"dom_{d}" for d in dims] + ["vader_mean", "vader_sd"]
    M = np.array([[drugs[d]["stats"][k][0] for k in sig_keys] for d in drug_names])
    Z = (M - M.mean(0)) / (M.std(0) + 1e-9)
    for i, d in enumerate(drug_names):
        drugs[d]["z"] = dict(zip(sig_keys, Z[i].round(3).tolist()))
        order = np.argsort(-Z[i])
        drugs[d]["top_up"] = [sig_keys[j] for j in order[:3]]
        drugs[d]["top_down"] = [sig_keys[j] for j in order[::-1][:3]]

    # cosine similarity of domain+NRC signatures, with clustering order
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    sim = Zn @ Zn.T
    order = leaves_list(linkage(Z, method="average", metric="cosine"))
    cluster_order = [drug_names[i] for i in order]

    # ---- latent factors: NMF on affective vocabulary --------------------------
    affect_vocab = {w for w, tags in nrc_lex.items() if set(tags) & set(PLUTCHIK)} - NRC_STOP

    def affect_only(text):
        toks = TOKEN.findall(text.lower().replace("’", "'"))
        return " ".join(t for t in toks if t not in NRC_STOP and (t in affect_vocab or dom(t)))

    docs = [affect_only(r["text"]) for r in reports]
    vec = TfidfVectorizer(min_df=5, max_df=0.6, sublinear_tf=True, token_pattern=r"[a-z][a-z'-]+")
    X = vec.fit_transform(docs)
    vocab = np.array(vec.get_feature_names_out())
    K = 8
    nmf = NMF(n_components=K, init="nndsvda", random_state=0, max_iter=800)
    W = nmf.fit_transform(X)
    W = W / (W.sum(1, keepdims=True) + 1e-9)  # per-report factor mixture
    factors = []
    for k in range(K):
        top = vocab[np.argsort(-nmf.components_[k])[:14]].tolist()
        factors.append({"id": k, "top_words": top})
    for d in drug_names:
        idx = [i for i, r in enumerate(reports) if r["drug"] == d]
        drugs[d]["factors"] = W[idx].mean(0).round(4).tolist()

    # ---- distinctive affect words per drug (log-odds, informative prior) -----
    counts = {d: Counter() for d in drug_names}
    for r, doc in zip(reports, docs):
        counts[r["drug"]].update(doc.split())
    total = Counter()
    for c in counts.values():
        total.update(c)
    a0 = sum(total.values())
    alpha = {w: 500 * v / a0 for w, v in total.items()}  # prior scaled to 500 pseudo-counts
    A = sum(alpha.values())
    for d in drug_names:
        ci_, rest = counts[d], total - counts[d]
        n1, n2 = sum(ci_.values()), sum(rest.values())
        scores = []
        for w, aw in alpha.items():
            y1, y2 = ci_[w], rest[w]
            if y1 < 5:
                continue
            l1 = np.log((y1 + aw) / (n1 + A - y1 - aw))
            l2 = np.log((y2 + aw) / (n2 + A - y2 - aw))
            var = 1 / (y1 + aw) + 1 / (y2 + aw)
            scores.append((float((l1 - l2) / np.sqrt(var)), w))
        scores.sort(reverse=True)
        drugs[d]["distinctive"] = [[w, round(s, 2)] for s, w in scores[:15] if s > 1.96]

    # ---- validation against Erowid categories --------------------------------
    by_sec = defaultdict(list)
    for r, f in zip(reports, feats):
        by_sec[r["index_category"]].append(f)
    validation = {
        s: {"n": len(fs),
            "vader_mean": float(np.mean([f["vader_mean"] for f in fs])),
            "fear": float(np.mean([f["dom_Fear & Dread"] for f in fs])),
            "awe": float(np.mean([f["dom_Awe & Transcendence"] for f in fs])),
            "valence_ratio": float(np.mean([f["valence_ratio"] for f in fs]))}
        for s, fs in by_sec.items() if len(fs) >= 15
    }

    # per-report points for scatter (no text)
    points = [{"id": r["id"], "drug": r["drug"], "title": r["title"],
               "v": round(f["vader_mean"], 3), "awe": round(f["dom_Awe & Transcendence"], 2),
               "fear": round(f["dom_Fear & Dread"] + f["dom_Anxiety & Paranoia"], 2),
               "factor": int(np.argmax(W[i]))}
              for i, (r, f) in enumerate(zip(reports, feats))]

    # exemplar report per drug per factor (highest weight) — link only, no text
    for d in drug_names:
        idx = [i for i, r in enumerate(reports) if r["drug"] == d]
        dom_f = int(np.argmax(drugs[d]["factors"]))
        best = max(idx, key=lambda i: W[i, dom_f])
        drugs[d]["exemplar"] = {"id": reports[best]["id"], "title": reports[best]["title"], "factor": dom_f}

    OUT.write_text(json.dumps({
        "n_reports": len(reports),
        "n_words": int(sum(f["tokens"] for f in feats)),
        "drug_order": drug_names,
        "cluster_order": cluster_order,
        "dims": dims, "plutchik": PLUTCHIK, "sig_keys": sig_keys,
        "drugs": drugs, "similarity": sim.round(3).tolist(),
        "factors": factors, "validation": validation, "points": points,
        "domain_lexicon": DOMAIN,
    }, indent=1), encoding="utf-8")
    print("wrote", OUT)
    for k, f in enumerate(factors):
        print(k, " ".join(f["top_words"]))


if __name__ == "__main__":
    main()
