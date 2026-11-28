"""
Week 4 - Build the 15-recipe golden evaluation set.

Selects 15 stratified recipes that stress all three rubrics (cuisine spread,
complexity boundary cases, ambiguous vibe), labels each with the gemma4:12b
TEACHER model using the same rubric prompt the student model uses, and writes
data/prompt_eval.csv with BOTH the raw teacher labels and gold_* columns.

The gold_* columns start as copies of the teacher labels - the student then
hand-verifies/corrects ALL 15 before the eval runs (the gold set is the
answer key and must be fully trusted).

Run with:
    uv run python scripts/build_week4_eval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import ollama

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import SYSTEM_PROMPT, build_prompt  # noqa: E402

DATASET = Path("data/All_Recipe_Web_Scraping_Dataset_Labeled.csv")
OUT = Path("data/prompt_eval.csv")
TEACHER_MODEL = "gemma4:12b"

# Stratified selection: each pattern targets a cuisine, a complexity boundary,
# or an ambiguous vibe. First well-rated match per pattern is taken.
SELECTION = [
    ("Sushi|Teriyaki|Miso|Tempura|Ramen", "Japanese cuisine"),
    ("Taco|Enchilada|Fajita|Quesadilla", "Mexican cuisine"),
    ("Tikka|Masala|Biryani|Paneer|Tandoori", "Indian cuisine"),
    ("Pad Thai|Tom Yum|Tom Kha|Thai", "Thai cuisine"),
    ("Souvlaki|Gyro|Spanakopita|Greek Salad", "Greek cuisine"),
    ("Risotto", "boundary: few ingredients, hard technique (stirring/timing)"),
    ("Hollandaise|Souffle|Soufflé|Macaron", "boundary: advanced technique, French"),
    ("Carbonara|Lasagna|Gnocchi", "Italian cuisine"),
    ("Bibimbap|Bulgogi|Kimchi|Korean", "Korean cuisine"),
    ("Hummus|Falafel|Shawarma|Tabbouleh", "Middle Eastern cuisine"),
    ("Coq au Vin|Ratatouille|Quiche", "French cuisine"),
    ("Kung Pao|Lo Mein|Fried Rice|Dumpling", "Chinese cuisine"),
    ("Vegan", "ambiguous vibe: vegan can be light OR high-calorie indulgent"),
    ("Mac and Cheese|Fried Chicken|BBQ Ribs|Cheeseburger", "American cheat-day"),
    ("Smoothie|Kale Salad|Quinoa|Buddha Bowl", "clearly healthy"),
]


def pick(df: pd.DataFrame) -> pd.DataFrame:
    rows, used = [], set()
    for pattern, why in SELECTION:
        m = df[df["Name"].str.contains(pattern, case=False, na=False)]
        m = m[m["Ingredients"].astype(str).str.strip().ne("")]
        m = m[~m.index.isin(used)]
        if len(m) == 0:
            print(f"  (no match for: {pattern})")
            continue
        m = m.sort_values("Rating", ascending=False)
        r = m.iloc[0]
        used.add(r.name)
        rows.append({"index": r.name, "name": r["Name"], "ingredients": r["Ingredients"], "why": why})
        print(f"  [{r.name:>6}] {r['Name'][:48]:<48} | {why}")
    return pd.DataFrame(rows)


def teacher_label(name: str, ingredients: str) -> dict:
    prompt = build_prompt(name, ingredients)
    resp = ollama.generate(model=TEACHER_MODEL, prompt=prompt, system=SYSTEM_PROMPT, format="json")
    import json
    return json.loads(resp.response)


def main():
    df = pd.read_csv(DATASET)
    print(f"Loaded {len(df):,} recipes.\nSelecting 15 stratified stress-test recipes:\n")
    sel = pick(df)
    sel = sel.head(15).reset_index(drop=True)
    print(f"\nSelected {len(sel)} recipes. Labeling with teacher {TEACHER_MODEL} "
          f"(12B on CPU - this takes a few minutes)...\n")

    records = []
    for i, row in sel.iterrows():
        try:
            t = teacher_label(row["name"], row["ingredients"])
        except Exception as exc:
            print(f"  [{i+1:>2}/15] TEACHER ERROR {row['name'][:40]!r}: {exc}")
            t = {"cuisine": "", "complexity": "", "vibe": ""}
        tc, tx, tv = t.get("cuisine", ""), t.get("complexity", ""), t.get("vibe", "")
        print(f"  [{i+1:>2}/15] {row['name'][:42]:<42} -> {tc}/{tx}/{tv}")
        records.append({
            "id": str(row["index"]),
            "name": row["name"],
            "ingredients": row["ingredients"],
            "why_selected": row["why"],
            # raw teacher output (preserved)
            "teacher_cuisine": tc,
            "teacher_complexity": tx,
            "teacher_vibe": tv,
            # gold = answer key; starts as teacher copy, student VERIFIES all 15
            "gold_cuisine": tc,
            "gold_complexity": tx,
            "gold_vibe": tv,
            "verified": False,
            "notes": "",
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(OUT, index=False, encoding="utf-8")
    print(f"\nWrote {len(records)} rows to {OUT}")
    print("\nNEXT: hand-verify every gold_* value (the answer key), set verified=True,")
    print("then run eval_week4.py. The eval recipe ids below must be excluded from the store:")
    print("  " + ", ".join(r["id"] for r in records))


if __name__ == "__main__":
    main()
