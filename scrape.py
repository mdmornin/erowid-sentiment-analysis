"""Scrape Erowid Experience Vault trip reports per substance.

Collects every report ID from each substance's category listings, samples
uniformly at random, fetches each report (cached on disk), and keeps only
single-substance reports so the emotional signal belongs to one drug.

Output: data/reports.jsonl (one JSON object per report).
"""
import json
import random
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://erowid.org/experiences/"
HEADERS = {"User-Agent": "Mozilla/5.0 (erowid-sentiment research script)"}
DELAY = 4.0  # seconds between network requests (slowed after a 403 at 1.5s)
PER_DRUG = 250
SEED = 42

# slug on Erowid -> (display name, pharmacological class)
DRUGS = {
    "LSD": ("LSD", "Psychedelic"),
    "Mushrooms": ("Psilocybin Mushrooms", "Psychedelic"),
    "DMT": ("DMT", "Psychedelic"),
    "Ayahuasca": ("Ayahuasca", "Psychedelic"),
    "Mescaline": ("Mescaline", "Psychedelic"),
    "MDMA": ("MDMA", "Empathogen"),
    "Ketamine": ("Ketamine", "Dissociative"),
    "DXM": ("DXM", "Dissociative"),
    "Nitrous_Oxide": ("Nitrous Oxide", "Dissociative"),
    "Salvia_divinorum": ("Salvia divinorum", "Atypical (kappa)"),
    "Datura": ("Datura", "Deliriant"),
    "Amanitas_A_muscaria": ("Amanita muscaria", "Deliriant"),
    "Cannabis": ("Cannabis", "Cannabinoid"),
    "Alcohol": ("Alcohol", "Depressant"),
    "Heroin": ("Heroin", "Opioid"),
    "Kratom": ("Kratom", "Opioid"),
    "Cocaine": ("Cocaine", "Stimulant"),
    "Methamphetamine": ("Methamphetamine", "Stimulant"),
    # second batch (Dec 2026), each mapped onto one of the same 8 classes
    "2CB": ("2C-B", "Psychedelic"),
    "5MeODMT": ("5-MeO-DMT", "Psychedelic"),
    "Morning_Glory": ("Morning Glory (LSA)", "Psychedelic"),
    "Peyote": ("Peyote", "Psychedelic"),
    "Ibogaine": ("Ibogaine", "Psychedelic"),
    "MDA": ("MDA", "Empathogen"),
    "PCP": ("PCP", "Dissociative"),
    "Methoxetamine": ("Methoxetamine", "Dissociative"),
    "Diphenhydramine": ("Diphenhydramine", "Deliriant"),
    "Cannabinoid_Receptor_Agonists": ("Synthetic Cannabinoids", "Cannabinoid"),
    "GHB": ("GHB", "Depressant"),
    "Pharms_Alprazolam": ("Alprazolam", "Depressant"),
    "Oxycodone": ("Oxycodone", "Opioid"),
    "Pharms_Tramadol": ("Tramadol", "Opioid"),
    "Amphetamines": ("Amphetamines", "Stimulant"),
    "Pharms_Methylphenidate": ("Methylphenidate", "Stimulant"),
}
# Category listings to sample from, most specific first (a report filed under several
# keeps the first). Combinations, What Was in That? and Preparation / Recipes are left
# out: multi-drug, unknown-substance and recipe reports would blur the per-drug signal.
CATEGORIES = [
    "Mystical_Experiences", "Glowing_Experiences", "Bad_Trips", "Train_Wrecks_Trip_Disasters",
    "Health_Problems", "Difficult_Experiences", "Addiction_Habituation", "Health_Benefits",
    "Medical_Use", "Families", "Retrospective_I_Summary", "First_Times", "General",
]

ROOT = Path(__file__).parent
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "data" / "reports.jsonl"
session = requests.Session()
session.headers.update(HEADERS)


def fetch(url: str, key: str) -> str | None:
    path = CACHE / f"{key}.html"
    if path.exists():
        return path.read_text(encoding="utf-8")
    for attempt in range(3):
        try:
            time.sleep(DELAY)
            r = session.get(url, timeout=30, allow_redirects=False)
            if r.status_code == 403:
                # Cloudflare challenge: stop rather than try to get around it
                raise SystemExit(f"Blocked (403) at {url}; stopping.")
            if r.status_code == 404 or 300 <= r.status_code < 400:  # missing, or moved off-site
                path.write_text("", encoding="utf-8")
                return ""
            r.raise_for_status()
            r.encoding = r.encoding if r.encoding and r.encoding.lower() != "iso-8859-1" else "cp1252"
            path.write_text(r.text, encoding="utf-8")
            return r.text
        except requests.RequestException as e:
            print(f"  retry {attempt + 1} {url}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    return None


def index_ids(slug: str) -> dict[int, str]:
    """Return {report_id: category} over every report in the substance's category listings.

    Each category page shows the first 100 IDs; larger categories are listed in
    full through the search page it links to (exp.cgi?S=<substance>&C=<category>).
    A report filed under several categories keeps the first, most specific, one.
    """
    ids: dict[int, str] = {}
    for cat in CATEGORIES:
        html = fetch(f"{BASE}subs/exp_{slug}_{cat}.shtml", f"idx_{slug}_{cat}")
        if not html:
            continue
        label = {"Train_Wrecks_Trip_Disasters": "Train Wrecks & Trip Disasters",
                 "Addiction_Habituation": "Addiction & Habituation"}.get(cat, cat.replace("_I_", " / ").replace("_", " "))
        pages = [html]
        total = re.search(r"\((\d+) Total\)", html)
        sc = re.search(r"exp\.cgi\?S=(\d+)&(?:amp;)?C=(\d+)", html)
        if total and sc and int(total.group(1)) > 100:
            n, (S, C) = int(total.group(1)), sc.groups()
            for start in range(0, n, 2000):
                pages.append(fetch(f"{BASE}exp.cgi?S={S}&C={C}&ShowViews=0&Cellar=0&Start={start}&Max=2000",
                                   f"idx_{slug}_{cat}_{start}") or "")
        for page in pages:
            for m in re.finditer(r"exp\.php\?ID=(\d+)", page):
                ids.setdefault(int(m.group(1)), label)
    return ids


def parse_report(html: str) -> dict | None:
    m = re.search(r"<!-- Start Body -->(.*?)<!-- End Body -->", html, re.S)
    if not m:
        return None
    body = BeautifulSoup(m.group(1), "html.parser")
    for el in body.select(".pullquote-right1, .pullquote-left1, table"):
        el.decompose()
    text = re.sub(r"[ \t]+", " ", body.get_text("\n")).strip()
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    soup = BeautifulSoup(html, "html.parser")

    def sel(css):
        el = soup.select_one(css)
        return el.get_text(" ", strip=True) if el else ""

    year = re.search(r"\d{4}", sel(".footdata-expyear"))
    return {
        "title": sel(".title"),
        "substance": sel(".substance"),
        "gender": sel(".footdata-gender").replace("Gender:", "").strip(),
        "exp_year": int(year.group()) if year else None,
        "topics": sel(".footdata-topic-list"),
        "text": text,
    }


def main():
    global PER_DRUG
    if len(sys.argv) > 1:
        PER_DRUG = int(sys.argv[1])
    CACHE.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    with OUT.open("w", encoding="utf-8") as out:
        for slug, (name, klass) in DRUGS.items():
            ids = index_ids(slug)
            pool = sorted(ids)
            rng.shuffle(pool)
            kept = 0
            print(f"[{name}] {len(pool)} indexed reports", flush=True)
            for rid in pool:
                if kept >= PER_DRUG:
                    break
                html = fetch(f"{BASE}exp.php?ID={rid}", f"exp_{rid}")
                if not html:
                    continue
                rep = parse_report(html)
                # single-substance only, and enough text to analyse
                if not rep or re.search(r",|&|\+", rep["substance"]) or len(rep["text"].split()) < 150:
                    continue
                rep.update(id=rid, drug=name, slug=slug, drug_class=klass, index_category=ids[rid])
                out.write(json.dumps(rep, ensure_ascii=False) + "\n")
                kept += 1
            print(f"[{name}] kept {kept}", flush=True)


if __name__ == "__main__":
    main()
