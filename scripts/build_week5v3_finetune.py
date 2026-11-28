"""
Week 5 v3 - Balanced-cuisine fine-tune rebuild.

The v2 training set fixed the complexity regression but its CUISINE coverage was
lopsided (American+French = 63%; 7 cuisines <=2 examples, Portuguese/Filipino 0),
which caused the small 84->80/82 cuisine dip. v3 fixes the real defect - empty
cuisines - WITHOUT undoing the regression fix and without pretending the rare
classes can scale:

  - COMMON classes: teacher-label a cuisine-spread pool, then assemble ~12 per
    cuisine across all 14 (round-robin) so no cuisine is starved.
  - COMPLEXITY stays MATCHED to the eval (firm per-class caps 44/44/12) - this is
    the lever that fixed the regression (eureka #30); do not flatten it.
  - VIBE tracked as a soft target (it already works); reported, not forced.
  - RARE classes (Advanced, adventurous): hand-authored anchors (Claude-maintained),
    NOT teacher-sourced - the teacher can't identify them (eureka #26/#29).

Leakage guard: id AND name checks vs the 84 eval recipes (eureka #27), reused
from build_week5v2_finetune.

Run:  uv run python scripts/build_week5v3_finetune.py --dry-run   # selection only
      uv run python scripts/build_week5v3_finetune.py             # full build
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import CUISINE_VALUES, COMPLEXITY_VALUES, VIBE_VALUES  # noqa: E402
from build_week5v2_finetune import (  # noqa: E402
    TIER1, RARE_ANCHORS, KEEP_ANCHOR_NAMES, NEW_ANCHORS,
    teacher_label, to_example, anchor_to_example,
    eval_tokens, name_leak,
)

DATASET = Path("data/All_Recipe_Web_Scraping_Dataset_Labeled.csv")
EVAL = Path("data/prompt_eval_v2.csv")
OUT = Path("data/finetune_recipe.jsonl")

CANDS_PER_CUISINE = 16     # how many candidates to teacher-label per cuisine bucket
CUISINE_MAX = 13           # cap kept per cuisine (round-robin fills toward this)

# Complexity caps = eval-84 marginals (Easy 44 / Int 44 / Adv 12 %) at ~T=170.
# FIRM: protects the regression fix. Advanced is anchor-sourced, so its cap is
# effectively a ceiling the teacher won't reach.
CX_CAP = {"Easy": 74, "Intermediate": 74, "Advanced": 22}
# Vibe = soft target (eval-84: cheat 56 / healthy 30 / adventurous 14 %); reported.
VB_SOFT = {"cheat day": 95, "healthy": 52, "adventurous": 24}

# Cuisine-indicative dish patterns. The teacher assigns the actual cuisine label;
# these just fish likely-X dishes out of the unlabeled dataset so thin cuisines
# aren't starved. Eval-overlapping names are dropped by the leakage guard.
CUISINE_PATTERNS = {
    "American": ["Meatloaf", "BBQ|Barbecue", "Cornbread", "Coleslaw", "Pot Roast",
                 "Sloppy Joe", "Buffalo", "Chili", "Grilled Cheese", "Pulled Pork",
                 "Biscuits and Gravy", "Jambalaya", "Cheesesteak", "Reuben"],
    "Italian": ["Spaghetti", "Alfredo", "Bolognese", "Minestrone", "Parmigiana",
                "Focaccia", "Marinara", "Piccata", "Cacio e Pepe", "Panzanella",
                "Arancini", "Ossobuco", "Polenta", "Tiramisu"],
    "Mexican": ["Enchilada", "Burrito", "Fajita", "Pozole", "Tostada",
                "Elote", "Chilaquiles", "Sope", "Menudo", "Barbacoa",
                "Chile Relleno", "Mole", "Birria"],
    "French": ["Quiche", "Crepe", "Gratin", "Nicoise", "Bisque",
               "Croque", "Cordon Bleu", "Blanquette", "Galette", "Pot au Feu",
               "Tartiflette", "Financier", "Madeleine"],
    "Chinese": ["Lo Mein", "Chow Mein", "Sweet and Sour", "General Tso",
                "Egg Roll", "Wonton", "Szechuan|Sichuan", "Orange Chicken",
                "Dan Dan", "Cashew Chicken", "Hot and Sour", "Dumpling", "Congee"],
    "Greek": ["Tzatziki", "Dolma", "Avgolemono", "Pastitsio", "Keftedes",
              "Souvlaki", "Gyro", "Tiropita", "Galaktoboureko", "Fasolada"],
    "Thai": ["Tom Kha", "Massaman", "Panang", "Satay", "Larb",
             "Drunken Noodle", "Papaya Salad", "Thai Basil", "Mango Sticky",
             "Pad See Ew", "Khao Soi"],
    "Japanese": ["Katsu", "Yakitori", "Gyoza", "Udon", "Donburi",
                 "Onigiri", "Sukiyaki", "Okonomiyaki", "Soba", "Yakisoba",
                 "Chicken Katsu", "Tonkatsu"],
    "Korean": ["Japchae", "Galbi", "Sundubu", "Kimbap", "Korean BBQ",
               "Gochujang", "Bibimbap", "Bulgogi", "Haemul", "Doenjang"],
    "Portuguese": ["Piri Piri|Peri Peri", "Portuguese", "Pastel", "Cataplana",
                   "Francesinha", "Bifana", "Linguica", "Chourico", "Bacalhau",
                   "Caldo Verde", "Piri-Piri"],
    "Indian": ["Curry", "Dal|Daal", "Naan", "Tandoori", "Korma",
               "Vindaloo", "Saag", "Chana", "Rogan Josh", "Aloo",
               "Palak", "Butter Chicken", "Pakora"],
    "Middle Eastern": ["Kebab", "Baba Ganoush", "Kofta", "Tagine", "Manakish",
                       "Fatteh", "Muhammara", "Kibbeh", "Mujadara", "Labneh",
                       "Harira", "Maqluba"],
    "Filipino": ["Adobo", "Lumpia", "Kare Kare", "Sisig", "Lechon",
                 "Tinola", "Longganisa", "Bicol Express", "Pancit", "Sinigang",
                 "Afritada", "Menudo Filipino"],
    "Other": ["Paella", "Pho", "Empanada", "Bratwurst", "Goulash",
              "Feijoada", "Poutine", "Jerk Chicken", "Borscht", "Pierogi",
              "Schnitzel", "Bibim", "Banh Mi", "Shepherd's Pie"],
}


def build_anchors(eval_names, toks):
    """Curated rare-class anchors + a couple added for cuisine spread."""
    pool = list(TIER1) + list(RARE_ANCHORS)
    keep = set(KEEP_ANCHOR_NAMES) | {"Peking Duck"}   # + Chinese Advanced spread
    raw = [a for a in pool if a[0] in keep] + list(NEW_ANCHORS) + [
        ("Chicken Mole Poblano",
         "dried ancho chiles | dried pasilla chiles | Mexican chocolate | tomatillos | almonds | raisins | sesame seeds | chicken | cinnamon | tortilla",
         "Mexican", "Advanced", "cheat day",
         "Toasting and grinding many dried chiles and nuts, balancing a chocolate-chile sauce over a long simmer is a classic Advanced technique. Rich chocolate-chile sauce -> cheat day.",
         "A sauce with two dozen souls - smoky, bitter-sweet, and worth the afternoon."),
    ]
    kept, dropped = [], []
    for a in raw:
        why = name_leak(a[0], eval_names, toks)
        (dropped if why else kept).append((a, why))
    return [a for a, _ in kept], [(a[0], w) for a, w in dropped]


def gather_pool(df, eval_ids, eval_names, toks):
    """One candidate row per (pattern) match, bucketed by intended cuisine."""
    buckets = defaultdict(list)
    used = set()
    for cuisine, patterns in CUISINE_PATTERNS.items():
        for pat in patterns:
            if len(buckets[cuisine]) >= CANDS_PER_CUISINE:
                break
            m = df[df["Name"].str.contains(pat, case=False, na=False, regex=True)]
            m = m[m["Ingredients"].astype(str).str.strip().ne("")]
            m = m[~m.index.isin(used)]
            m = m[~m.index.astype(str).isin(eval_ids)]
            for _, r in m.sort_values("Rating", ascending=False).head(2).iterrows():
                if len(buckets[cuisine]) >= CANDS_PER_CUISINE:
                    break
                if name_leak(str(r["Name"]), eval_names, toks):
                    continue
                used.add(r.name)
                buckets[cuisine].append((str(r["Name"]).strip(), str(r["Ingredients"]).strip()))
    return buckets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="selection only, no teacher")
    args = ap.parse_args()

    ev = pd.read_csv(EVAL, dtype={"id": str})
    eval_ids = set(ev["id"].astype(str))
    eval_names = {str(x).lower().strip() for x in ev["name"]}
    toks = eval_tokens(list(ev["name"]))
    df = pd.read_csv(DATASET)

    anchors, dropped = build_anchors(eval_names, toks)
    a_cx = Counter(a[3] for a in anchors)
    a_cu = Counter(a[2] for a in anchors)
    print(f"Anchors: kept {len(anchors)} (dropped {len(dropped)} for eval overlap)")
    print(f"  anchor complexity={dict(a_cx)}")
    print(f"  anchor cuisine={dict(a_cu)}\n")

    buckets = gather_pool(df, eval_ids, eval_names, toks)
    print("Candidate pool per intended cuisine:")
    for c in CUISINE_VALUES:
        print(f"  {c:16} {len(buckets.get(c, []))}")
    total_cands = sum(len(v) for v in buckets.values())
    print(f"  TOTAL candidates to label: {total_cands}\n")

    if args.dry_run:
        print("(dry run - stopping before teacher labeling)")
        return

    # --- teacher-label the pool ---
    print(f"Teacher-labeling {total_cands} candidates (several minutes)...")
    labeled = []  # (name, ing, cuisine, complexity, vibe, dict)
    done = 0
    for cuisine, items in buckets.items():
        for name, ing in items:
            d = teacher_label(name, ing)
            done += 1
            if done % 20 == 0:
                print(f"    [{done}/{total_cands}] labeled")
            if d is None:
                continue
            labeled.append((name, ing, d["cuisine"], d["complexity"], d["vibe"], d))

    # --- assemble: anchors, then round-robin by TEACHER cuisine w/ complexity caps ---
    examples, cu_ct, cx_ct, vb_ct = [], Counter(), Counter(), Counter()
    for a in anchors:
        examples.append(anchor_to_example(a))
        cu_ct[a[2]] += 1; cx_ct[a[3]] += 1; vb_ct[a[4]] += 1

    by_cui = defaultdict(list)
    for rec in labeled:
        by_cui[rec[2]].append(rec)
    for c in by_cui:
        by_cui[c].sort(key=lambda r: r[3] != "Intermediate")  # prefer Int (eval under-fills it)

    progress = True
    while progress:
        progress = False
        for c in CUISINE_VALUES:
            if cu_ct[c] >= CUISINE_MAX or not by_cui.get(c):
                continue
            # find next candidate for this cuisine that fits the complexity cap
            for i, rec in enumerate(by_cui[c]):
                name, ing, cui, cx, vb, d = rec
                if cx_ct[cx] >= CX_CAP[cx]:
                    continue
                examples.append(to_example(name, ing, d))
                cu_ct[c] += 1; cx_ct[cx] += 1; vb_ct[vb] += 1
                by_cui[c].pop(i)
                progress = True
                break

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(examples)} examples to {OUT}")
    print(f"CUISINE:    {dict(cu_ct)}")
    print(f"complexity: {dict(cx_ct)}  (caps {CX_CAP})")
    print(f"vibe:       {dict(vb_ct)}  (soft {VB_SOFT})")
    print("\nNEXT: uv run python scripts/train_week5.py  then  scripts/eval_week5.py")


if __name__ == "__main__":
    main()
