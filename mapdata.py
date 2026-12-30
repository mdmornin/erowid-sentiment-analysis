"""Layouts for the animated map: reports placed by what happens in them, not by drug name.

  python mapdata.py embed    all-mpnet-base-v2 embeddings, drug names masked   -> data/work/ (GPU)
  python mapdata.py umap10   10-D UMAP                                         -> data/work/
  python mapdata.py loose    2-D UMAP of the embeddings                        -> data/work/
  python mapdata.py build    second UMAP pass, outlines, neighbour statistics  -> data/map.json

umap10 and loose can run side by side. data/map.json holds coordinates only, no text.
Needs requirements-map.txt. Method adapted from the dream report map.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
WORK = ROOT / "data" / "work"
CHUNK, MAX_CHUNKS, NN, SEED = 250, 8, 30, 7
GW, GH = 220, 150          # density grid, same aspect as the plot
MASS = (0.75, 0.50, 0.25)  # outer to inner
MIN_POCKET = 0.05          # pockets holding less of a class than this are not outlined

# Substance names, brands and slang, replaced by "the drug" so that reports cannot group by name.
# Some everyday words that double as slang (ice, speed, roll) are lost too; "robot" is kept.
NAMES = r"""
lsd|lsd-25|acid|lucy|psilocybin|psilocin|psilocybe\w*|shrooms?|shroomed|mushies|mushrooms?|cubensis|cubes|semilanceata|liberty caps?
|dmt|n,n-dmt|5-?meo-?dmt|5-?meo|spice|changa|bufo\w*|ayahuasca|aya|yage|yaj[eé]|caapi|chacruna|psychotria|viridis|mimosa|hostilis|harmala|harmaline|rue
|mescaline|peyote|san pedro|cact(?:us|i)|buttons?|mdma|mda|ecstasy|ecstacy|xtc|molly|sassafras|sass|rolls?|rolling|rolled
|ketamine|ket|special k|k-?holes?|k-?holed|k-?holing|dxm|dextromethorphan|robitussin|robo|robo-?trip\w*|robotuss\w*|tussin|coricidin|ccc|delsym|dex|cough (?:syrup|medicine|gels?|pills?)
|nitrous(?: oxide)?|n2o|whip-?its?|whippets?|laughing gas|noz|salvia|divinorum|sally|salvinorin\w*|datura|jimson\w*|stramonium|inoxia|metel|moonflowers?|thorn ?apples?|brugmansia|angel'?s? trumpets?
|amanitas?|muscaria|fly agarics?|pantherina|muscimol|ibotenic|cannabis|marijuana|marihuana|weed|pot|ganja|hash|hashish|thc|cbd|bud|buds|joints?|blunts?|stoned|dronabinol|marinol
|alcohol|alcoholic|beers?|vodka|whiske?y|rum|wine|liquor|tequila|gin|drunk|drunken|booze|heroin|smack|dope|h|black tar|kratom|mitragyna|speciosa|mitragynine
|cocaine|coke|crack|blow|yayo|methamphetamine|meth|crystal|ice|tweak\w*|speed|2c-?b|2cb|nexus|morning glor(?:y|ies)|heavenly blues?|lsa|ergine|woodrose|hbwr|rivea|ololiuqui
|ibogaine|iboga|ibogaine hcl|pcp|phencyclidine|angel dust|sherm|methoxetamine|mxe|diphenhydramine|dph|benadryl|unisom|sominex|dramamine
|jwh-?\d*|am-?\d{3,4}|k2|synthetic cannabinoids?|cannabinoids?|ghb|gbl|xyrem|alprazolam|xanax|xanny|xannies|xans?|benzos?|benzodiazepines?|valium|klonopin
|oxycodone|oxycontin|oxys?|oc|ocs|percocets?|percs?|roxicodone|roxis?|tramadol|ultram|ultracet|o-desmethyltramadol|opiates?|opioids?|opium|morphine|hydrocodone|vicodin|codeine|methadone|suboxone
|amphetamines?|adderall|addy|dexedrine|dextroamphetamine|vyvanse|methylphenidate|ritalin|concerta|focalin|dexmethylphenidate|stimulants?|psychedelics?|entheogens?|dissociatives?|deliriants?
"""
NAME = re.compile(r"(?<![\w-])(?:" + NAMES.replace("\n", "") + r")(?![\w-])", re.I)


def load():
    rows = [json.loads(l) for l in (ROOT / "data" / "reports.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    pts = json.loads((ROOT / "data" / "analysis.json").read_text(encoding="utf-8"))["points"]
    assert [r["id"] for r in rows] == [p["id"] for p in pts], "re-run analyze.py: analysis.json does not match reports.jsonl"
    seen, keep = set(), []
    for i, r in enumerate(rows):  # a few reports are listed under two substances
        if r["id"] not in seen:
            seen.add(r["id"])
            keep.append(i)
    return [rows[i] for i in keep], np.array(keep), pts


def mask(text):
    return re.sub(r"the drug(?:[\s,/&-]+the drug)+", "the drug", NAME.sub("the drug", text.replace("\u2019", "'")))


# How a report is written, rather than what happens in it; regressed out of the embeddings.
STYLE = [re.compile(rf"^(?:{p})$") for p in (
    r"was|were|had|did|went|came|got|said|saw|felt|told|knew|took|ran|didn't|wasn't|couldn't|\w{2,}ed",
    r"am|is|are|i'm|it's|he's|she's|don't|says|goes|comes|gets|see|go|\w{3,}ing",
    r"i|me|my|myself|i'm|i've|i'd", r"he|she|him|her|his|they|them|their", r"you|your|you're",
    r"the|a|an|of|and|to|in|that|it|but|then|so|with")]


def style(text):
    toks = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower().replace("\u2019", "'"))
    n, c = max(len(toks), 1), max(len(text), 1)
    kinds = [sum(bool(rx.match(t)) for t in toks) / n for rx in STYLE]
    ends = max(len(re.findall(r"[.!?]+", text)), 1)
    return [*kinds, np.log(n), min(n / ends, 80), sum(x.isupper() for x in text) / c, sum(x.isdigit() for x in text) / c,
            text.count("\n") / n, text.count(",") / n]


def embed():
    from sentence_transformers import SentenceTransformer
    rows, _, _ = load()
    WORK.mkdir(parents=True, exist_ok=True)
    chunks, owner = [], []
    for i, r in enumerate(rows):
        w = mask(r["text"]).split()[:CHUNK * MAX_CHUNKS]
        parts = [w[j:j + CHUNK] for j in range(0, len(w), CHUNK)]
        if len(parts) > 1 and len(parts[-1]) < 40:
            tail = parts.pop()
            parts[-1] = parts[-1] + tail
        chunks += [" ".join(p) for p in parts]
        owner += [i] * len(parts)
    print(len(rows), "reports,", len(chunks), "chunks", flush=True)
    m = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda").half()
    v = m.encode(chunks, batch_size=48, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    E = np.zeros((len(rows), v.shape[1]), np.float32)
    np.add.at(E, owner, v)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    S = np.array([style(r["text"]) for r in rows])
    S = np.clip((S - S.mean(0)) / S.std(0), -4, 4)
    X = np.hstack([np.ones((len(S), 1)), S, S ** 2])
    R = E - X @ np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ E)
    print(f"style explained {1 - (R ** 2).sum() / ((E - E.mean(0)) ** 2).sum():.1%} of embedding variance")
    np.save(WORK / "embeddings.npy", (R / np.linalg.norm(R, axis=1, keepdims=True)).astype(np.float32))


def run_umap(dim, min_dist, name):
    import umap
    E = np.load(WORK / "embeddings.npy")
    np.save(WORK / name, umap.UMAP(n_neighbors=NN, n_components=dim, min_dist=min_dist, metric="cosine", random_state=SEED).fit_transform(E))


def scale(xy):
    """Map a layout to 0..1000 on both axes; the few stray points are pulled to the margin."""
    lo, hi = np.percentile(xy, [0.3, 99.7], axis=0)
    pad = (hi - lo) * 0.04
    return np.clip((xy - lo + pad) / (hi - lo + 2 * pad) * 1000, 6, 994)


def density(P, sigma):
    from scipy.ndimage import gaussian_filter
    H, _, _ = np.histogram2d(P[:, 1], P[:, 0], bins=[GH, GW], range=[[0, 1000], [0, 1000]])
    return gaussian_filter(H, sigma)


def contours(P, sigma):
    """Highest-density regions: [level][ring] -> flat [x, y, ...]."""
    import contourpy
    from matplotlib.path import Path as Ring
    D = np.pad(density(P, sigma), 1)
    order = np.sort(D.ravel())[::-1]
    cum = np.cumsum(order) / order.sum()
    x, y = (np.arange(GW + 2) - 0.5) / GW * 1000, (np.arange(GH + 2) - 0.5) / GH * 1000
    gen, out = contourpy.contour_generator(x, y, D), []
    for m in MASS:
        rings = []
        for r in gen.lines(order[np.searchsorted(cum, m)]):
            if Ring(r).contains_points(P).mean() >= MIN_POCKET:
                rings.append(np.round(np.vstack([r[:-1:2 if len(r) > 40 else 1], r[:1]])).astype(int).ravel().tolist())
        out.append(rings)
    return out


def peak(P, sigma):
    D = density(P, sigma)
    i, j = np.unravel_index(D.argmax(), D.shape)
    return [int((j + 0.5) / GW * 1000), int((i + 0.5) / GH * 1000)]


def neighbours(E, lab, k=15):
    """Share of each report's k nearest neighbours with the same label, averaged per label, and chance."""
    S = E @ E.T
    np.fill_diagonal(S, -9)
    nn = np.argpartition(-S, k, axis=1)[:, :k]
    same = (lab[nn] == lab[:, None]).mean(1)
    n = len(lab)
    chance = {l: ((lab == l).sum() - 1) / (n - 1) for l in np.unique(lab)}
    link = {}
    for l in chance:  # which other label turns up most, relative to its size
        c = {o: float((lab[nn[lab == l]] == o).mean() / chance[o]) for o in chance if o != l}
        link[l] = max(c, key=c.get)
    return {l: [round(float(same[lab == l].mean()), 4), round(float(chance[l]), 4), link[l]] for l in chance}, \
        [round(float(same.mean()), 4), round(float(np.mean([chance[l] for l in lab])), 4)]


def build():
    import umap
    rows, keep, _ = load()
    E, U, m = (np.load(WORK / f) for f in ("embeddings.npy", "umap10.npy", "loose.npy"))
    # Second pass starts from the loose layout, so the two maps share an orientation.
    # Smaller min_dist or n_neighbors squeezes a corpus this size into thin strands.
    tight = umap.UMAP(n_neighbors=100, min_dist=0.8, spread=1.5, init=((m - m.mean(0)) / m.std() * 4).astype(np.float32), random_state=SEED).fit_transform(U)
    drug = np.array([r["drug"] for r in rows])
    cls = np.array(["Dissociative" if r["drug_class"].startswith("Atypical") else r["drug_class"] for r in rows])
    has = lambda *t: np.array([any(x in r["topics"] for x in t) for r in rows])
    flag = has("Bad Trips", "Difficult Experiences", "Train Wrecks") * 1 + has("Mystical Experiences") * 2
    per_drug, all_drug = neighbours(E, drug)
    per_class, all_class = neighbours(E, cls)
    out = {"i": keep.tolist(), "flag": flag.tolist(), "layouts": {},
           "same_drug": per_drug, "same_class": per_class, "same_drug_all": all_drug, "same_class_all": all_class}
    for name, xy, sigma in (("loose", m, 5), ("clustered", tight, 4)):
        s = scale(xy)
        out["layouts"][name] = {"xy": np.round(s).astype(int).ravel().tolist(),
                                "contours": {c: contours(s[cls == c], sigma) for c in np.unique(cls)},
                                "class_peak": {c: peak(s[cls == c], 6) for c in np.unique(cls)},
                                "drug_peak": {d: peak(s[drug == d], 5) for d in np.unique(drug)}}
    (ROOT / "data" / "map.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("same drug", all_drug, "same class", all_class, "flags", np.bincount(flag))
    for d, v in sorted(per_drug.items(), key=lambda q: -q[1][0]):
        print(f"{d:24s} same {v[0]:.2f} chance {v[1]:.2f} nearest other: {v[2]}")
    for d, v in per_class.items():
        print(f"{d:24s} same {v[0]:.2f} chance {v[1]:.2f} nearest other: {v[2]}")


if __name__ == "__main__":
    {"embed": embed, "umap10": lambda: run_umap(10, 0.0, "umap10.npy"), "loose": lambda: run_umap(2, 0.08, "loose.npy"), "build": build}[sys.argv[1]]()
