"""
Week 5 v2 - Rebuild the fine-tuning set with complexity MATCHED to the eval.

Why: the Week 5 adapter over-predicts complexity (68->50% on the 74-set) because
training was ~29% Advanced while the eval is only 9% Advanced (eureka #28). The
fix is to match the training class marginals to the eval distribution instead of
balancing to equal:

    complexity  Easy 34 / Int 33 / Adv 7   (eval: 46/45/9%)
    vibe        cheat 42 / healthy 21 / adventurous 11   (eval: 57/28/15%)

Anchors (the corrective core, since the teacher shares the bias) seed the rare
cells; the gemma4 teacher fills the common Easy/Intermediate cells (its Easy/Int
lean is now ALIGNED with the eval, so it helps rather than hurts).

Leakage guard (operationalizes eureka #27 - "check by NAME, every path in"):
  - teacher rows: excluded by the 74 prompt_eval_v2.csv ids.
  - EVERY row (anchor AND teacher): dropped if its name exactly matches, or
    shares a distinctive dish token with, any eval recipe name. This catches the
    hand-written anchors that now overlap the adventurous eval top-up (lengua,
    escargot, octopus, baklava, risotto, tikka masala, ...). Dropped anchors are
    printed so the overlap is auditable.

Run:  uv run python scripts/build_week5v2_finetune.py                 # full build
      uv run python scripts/build_week5v2_finetune.py --limit-teacher 4   # smoke test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import COMPLEXITY_VALUES, VIBE_VALUES  # noqa: E402
from build_week5_finetune import (  # noqa: E402
    TIER1, CANDIDATE_PATTERNS, teacher_label, to_example,
)
from rebalance_week5 import RARE_ANCHORS  # noqa: E402

# Curated v2 anchor set. RARE_ANCHORS/TIER1 were built to BOOST Advanced +
# adventurous for Week 5's balance goal; v2 wants the opposite (match the eval:
# few Advanced). So we keep only the non-eval-overlapping anchors that fit the
# target marginals - a handful of Advanced spread across vibe, and adventurous
# anchors weighted to Easy/Intermediate (eval's adventurous dishes are mostly
# Easy/Int). Teacher fill supplies the Easy/Int cheat-day + healthy volume.
KEEP_ANCHOR_NAMES = {
    # Advanced (5), vibe-spread, none overlapping the eval
    "Hollandaise Sauce", "Beef Wellington", "Clarified Consomme",
    "Sushi Nigiri Platter", "Crispy Veal Sweetbreads",
    # adventurous at Easy/Intermediate (unusual ingredient, NOT hard technique)
    "Natto Rice Bowl", "Uni Sea Urchin Toast", "Blood Sausage Hash",
    "Grilled Beef Heart Anticuchos",
    # corrective Easy/Int (foreign-but-easy, healthy!=vegetarian, cheat-day)
    "Grilled Greek Chicken Pita", "Grilled Lemon Herb Salmon",
    "Lentil and Vegetable Soup", "Baked Mac and Cheese",
    "Buttermilk Fried Chicken",
}
# Two new adventurous Int anchors to replace ones lost to eval overlap
# (kimchi jjigae, escargot, menudo, lengua all now in the eval).
NEW_ANCHORS = [
    ("Doenjang Jjigae",
     "doenjang (fermented soybean paste) | tofu | zucchini | potato | onion | green chili | anchovy stock | garlic",
     "Korean", "Intermediate", "adventurous",
     "Doenjang is a pungent fermented soybean paste unfamiliar to most Western cooks -> adventurous. Building the anchovy stock and staging tofu and vegetables into a simmered stew is Intermediate.",
     "Deep, funky, and comforting - fermentation's savory backbone in a bowl."),
    ("Frog Legs Provencal",
     "frog legs | garlic | parsley | butter | white wine | flour | lemon",
     "French", "Intermediate", "adventurous",
     "Frog legs are an unusual protein most home cooks never buy -> adventurous. Dredging and sauteing them to just-cooked in a garlic-parsley butter is Intermediate technique.",
     "Delicate, garlicky, and a little daring - the bistro plate that raises eyebrows."),
]

DATASET = Path("data/All_Recipe_Web_Scraping_Dataset_Labeled.csv")
EVAL = Path("data/prompt_eval_v2.csv")
OUT = Path("data/finetune_recipe.jsonl")

# Target class marginals = the eval distribution (n=74). Matching these is the
# whole point of v2.
CX_TARGET = {"Easy": 34, "Intermediate": 33, "Advanced": 7}
VB_TARGET = {"cheat day": 42, "healthy": 21, "adventurous": 11}

# Tokens that are NOT distinctive dish identity - excluded when building the
# eval-name token set (cuisines, cooking methods, generic descriptors, common
# proteins/forms). What remains is the identifying token (octopus, lengua,
# risotto, baklava, ...) we use to catch near-duplicate anchors.
STOP = {
    # cuisines / regions
    "greek", "thai", "indian", "italian", "french", "mexican", "korean",
    "japanese", "chinese", "filipino", "portuguese", "american", "other",
    "middle", "eastern", "spanish", "cuban", "belgian", "indonesian",
    "vietnamese", "puerto", "rican", "lebanese", "mediterranean",
    # methods / descriptors
    "easy", "slow", "cooker", "homemade", "classic", "best", "recipe", "style",
    "sheet", "instant", "pot", "fryer", "fried", "quick", "chef", "john",
    "authentic", "vegetarian", "vegan", "spicy", "sweet", "creamy", "baked",
    "grilled", "roasted", "braised", "steamed", "crispy", "super", "summer",
    "vegetable", "seasoned", "simple", "healthy", "flemish", "curry", "stand",
    # generic proteins / forms / very common nouns
    "chicken", "beef", "pork", "lamb", "fish", "shrimp", "salad", "soup",
    "stew", "sauce", "rice", "noodle", "noodles", "cheese", "bread", "cake",
    "pie", "tacos", "wings", "bowl", "sausage", "with", "and", "the", "sushi",
    "rolls", "roll", "cups", "nachos", "pate",
}


def eval_tokens(names: list[str]) -> set[str]:
    toks: set[str] = set()
    for n in names:
        for t in re.findall(r"[a-z]+", n.lower()):
            if len(t) >= 4 and t not in STOP:
                toks.add(t)
    return toks


def name_leak(name: str, eval_names: set[str], toks: set[str]) -> str | None:
    n = name.lower().strip()
    if n in eval_names:
        return "exact-name"
    hit = {t for t in re.findall(r"[a-z]+", n) if len(t) >= 4} & toks
    return f"token:{','.join(sorted(hit))}" if hit else None


def anchor_to_example(a):
    name, ing, cui, cx, vibe, reasoning, note = a
    ex = to_example(name, ing, {"reasoning": reasoning, "cuisine": cui,
                                "complexity": cx, "vibe": vibe, "chef_note": note})
    ex["_anchor"] = True
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-teacher", type=int, default=None)
    args = ap.parse_args()

    ev = pd.read_csv(EVAL, dtype={"id": str})
    eval_ids = set(ev["id"].astype(str))
    eval_names = {str(x).lower().strip() for x in ev["name"]}
    toks = eval_tokens(list(ev["name"]))
    print(f"Leakage guard: {len(eval_ids)} eval ids, "
          f"{len(eval_names)} names, {len(toks)} distinctive tokens.\n")

    # --- Anchors (corrective core), leakage-filtered by name/token ---
    pool_anchors = list(TIER1) + list(RARE_ANCHORS)
    raw = [a for a in pool_anchors if a[0] in KEEP_ANCHOR_NAMES] + NEW_ANCHORS
    anchors, dropped = [], []
    seen = set()
    for a in raw:
        name = a[0]
        if name.lower().strip() in seen:      # de-dup TIER1/RARE overlaps
            continue
        seen.add(name.lower().strip())
        why = name_leak(name, eval_names, toks)
        if why:
            dropped.append((name, a[3], a[4], why))
        else:
            anchors.append(a)
    print(f"Anchors: {len(raw)} candidates -> kept {len(anchors)}, "
          f"dropped {len(dropped)} for eval overlap:")
    for name, cx, vb, why in dropped:
        print(f"    DROP {name[:38]:<38} ({cx}/{vb})  [{why}]")

    cx_ct, vb_ct = Counter(), Counter()
    examples = []
    for a in anchors:
        examples.append(anchor_to_example(a))
        cx_ct[a[3]] += 1
        vb_ct[a[4]] += 1
    print(f"\nAfter anchors: complexity={dict(cx_ct)} vibe={dict(vb_ct)}")

    # --- Teacher fill toward the eval marginals ---
    df = pd.read_csv(DATASET)
    df = df[~df.index.astype(str).isin(eval_ids)]     # id leakage guard
    cands = []
    for pat in CANDIDATE_PATTERNS:
        m = df[df["Name"].str.contains(pat, case=False, na=False)]
        m = m[m["Ingredients"].astype(str).str.strip().ne("")]
        cands.append(m.sort_values("Rating", ascending=False).head(8))
    pool = pd.concat(cands).drop_duplicates(subset=["Name"]).sample(frac=1, random_state=11)
    print(f"\nTeacher fill from a {len(pool)}-recipe pool "
          f"(targets cx={CX_TARGET} vb={VB_TARGET}):")

    def done():
        return all(cx_ct[c] >= CX_TARGET[c] for c in COMPLEXITY_VALUES)

    labeled = 0
    for _, row in pool.iterrows():
        if done() or (args.limit_teacher and labeled >= args.limit_teacher):
            break
        name = str(row["Name"]).strip()
        if name_leak(name, eval_names, toks):     # name guard on teacher rows too
            continue
        d = teacher_label(name, str(row["Ingredients"]).strip())
        labeled += 1
        if d is None:
            continue
        cx, vb = d["complexity"], d["vibe"]
        # keep only if it fills an under-target complexity cell without
        # overshooting its vibe cell (approximate marginal match).
        if cx_ct[cx] >= CX_TARGET[cx] or vb_ct[vb] >= VB_TARGET[vb]:
            continue
        examples.append(to_example(name, str(row["Ingredients"]).strip(), d))
        cx_ct[cx] += 1
        vb_ct[vb] += 1
        if labeled % 10 == 0:
            print(f"    [{labeled} labeled] cx={dict(cx_ct)} vb={dict(vb_ct)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(examples)} examples to {OUT}")
    print(f"FINAL complexity: {dict(cx_ct)}  (target {CX_TARGET})")
    print(f"FINAL vibe:       {dict(vb_ct)}  (target {VB_TARGET})")
    print("\nNEXT: uv run python scripts/train_week5.py   then   scripts/eval_week5.py")


if __name__ == "__main__":
    main()
