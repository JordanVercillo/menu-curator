"""
Week 5 v2 - Adventurous vibe top-up.

The expanded eval is vibe-skewed (cheat day 41 / healthy 20 / adventurous 5).
adventurous n=5 is too thin to trust a per-class accuracy. This selects up to
MAX_SELECT genuinely-unusual dishes (offal, game, fermented, cephalopods) to
lift adventurous toward ~10-12 WITHOUT forcing a flat distribution. Adventurous
is scarce in this dataset (same wall we hit in Week 5 training), so we accept
whatever we can get and note the low-n caveat.

Excludes every id already in prompt_eval_v2.csv (leakage / no dupes), teacher-
labels, and APPENDS with verified=False. Then add these ids to CORR in
verify_week5v2_eval.py and re-run it to finalize the gold labels.

Run:  uv run python scripts/build_week5v2_adventurous.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import pandas as pd
import ollama

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import SYSTEM_PROMPT, build_prompt  # noqa: E402

DATASET = Path("data/All_Recipe_Web_Scraping_Dataset_Labeled.csv")
EVAL = Path("data/prompt_eval_v2.csv")
TEACHER_MODEL = "gemma4:12b"
MAX_SELECT = 8

# Adventurous-target patterns (ingredient-driven novelty). Ordered; first
# well-rated match per pattern is taken until MAX_SELECT is reached.
SELECTION = [
    ("Oxtail", "offal/unusual cut -> adventurous"),
    ("Tripe|Menudo", "offal (tripe) -> adventurous"),
    ("Beef Tongue|Lengua", "offal (tongue) -> adventurous"),
    ("Chicken Liver|Liver and Onions|Chopped Liver", "offal (liver) -> adventurous"),
    ("Escargot", "snails -> adventurous"),
    ("Rabbit", "game (rabbit) -> adventurous"),
    ("Venison", "game (venison) -> adventurous"),
    ("Frog Legs", "unusual protein -> adventurous"),
    ("Squid|Calamari", "cephalopod -> adventurous"),
    ("Blood Sausage|Boudin", "offal sausage -> adventurous"),
    ("Sardine|Anchovy", "pungent oily fish -> adventurous"),
    ("Bison|Alligator|Goat Curry|Goat Stew", "unusual meat -> adventurous"),
    ("Natto|Tempeh", "fermented -> adventurous"),
    ("Mussels", "shellfish -> adventurous-ish"),
]


def pick(df, exclude_ids):
    rows, used = [], set(exclude_ids)
    for pattern, why in SELECTION:
        if len(rows) >= MAX_SELECT:
            break
        m = df[df["Name"].str.contains(pattern, case=False, na=False)]
        m = m[m["Ingredients"].astype(str).str.strip().ne("")]
        m = m[~m.index.isin(used)]
        if len(m) == 0:
            print(f"  (no match: {pattern})")
            continue
        r = m.sort_values("Rating", ascending=False).iloc[0]
        used.add(r.name)
        rows.append({"index": r.name, "name": r["Name"],
                     "ingredients": r["Ingredients"], "why": why})
        print(f"  [{r.name:>6}] {str(r['Name'])[:46]:<46} | {why}")
    return pd.DataFrame(rows)


def teacher_label(name, ingredients):
    prompt = build_prompt(name, ingredients)
    resp = ollama.generate(model=TEACHER_MODEL, prompt=prompt,
                           system=SYSTEM_PROMPT, format="json")
    return json.loads(resp.response)


def main():
    df = pd.read_csv(DATASET)
    existing = pd.read_csv(EVAL, dtype={"id": str})
    exclude = set(int(x) for x in existing["id"])
    print(f"Loaded {len(df):,} recipes. Excluding {len(exclude)} existing eval ids.")
    print(f"Selecting up to {MAX_SELECT} adventurous-target recipes:\n")
    sel = pick(df, exclude)
    print(f"\nSelected {len(sel)}. Labeling with teacher {TEACHER_MODEL}...\n")

    records = []
    for i, row in sel.iterrows():
        try:
            t = teacher_label(row["name"], row["ingredients"])
        except Exception as exc:
            print(f"  TEACHER ERROR {row['name'][:32]!r}: {exc}")
            t = {"cuisine": "", "complexity": "", "vibe": ""}
        tc, tx, tv = t.get("cuisine", ""), t.get("complexity", ""), t.get("vibe", "")
        print(f"  [{row['index']:>6}] {str(row['name'])[:40]:<40} -> {tc}/{tx}/{tv}")
        records.append({
            "id": str(row["index"]), "name": row["name"],
            "ingredients": row["ingredients"], "why_selected": row["why"],
            "teacher_cuisine": tc, "teacher_complexity": tx, "teacher_vibe": tv,
            "gold_cuisine": tc, "gold_complexity": tx, "gold_vibe": tv,
            "verified": False, "notes": "",
        })

    combined = pd.concat([existing, pd.DataFrame(records)], ignore_index=True)
    combined.to_csv(EVAL, index=False, encoding="utf-8")
    print(f"\nAppended {len(records)} rows -> {EVAL} (now {len(combined)} total).")
    print("NEXT: add these ids to CORR in verify_week5v2_eval.py, then re-run it.")
    print("  ids: " + ", ".join(r["id"] for r in records))


if __name__ == "__main__":
    main()
