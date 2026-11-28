"""
Week 5 v2 - Expand the gold evaluation set from 15 -> ~50 recipes.

Same method as Week 4 (scripts/build_week4_eval.py): stratified selection that
stresses cuisine x complexity x vibe, teacher-labeled by gemma4:12b using the
student's own rubric prompt, then HUMAN-VERIFIED before use.

What's different in v2 (why we're expanding):
  - n=15 is too small to measure anything (each recipe = 6.7%).
  - The old eval is complexity-skewed (Easy 10 / Intermediate 4 / Advanced 1),
    which drove the Week 5 complexity regression. v2 deliberately loads up on
    Intermediate + Advanced technique dishes so complexity is measurable.
  - Adds the two cuisines the old eval never covered (Portuguese, Filipino) and
    more vocab-gap / Other cases (Vietnamese pho, fusion).

Output: data/prompt_eval_v2.csv = the original 15 verified rows (verbatim,
verified=True) + the new teacher-labeled candidates (verified=False). The human
then verifies ONLY the new rows; once done, this becomes the eval set.

Run with:
    uv run python scripts/build_week5v2_eval.py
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
EXISTING = Path("data/prompt_eval.csv")
OUT = Path("data/prompt_eval_v2.csv")
TEACHER_MODEL = "gemma4:12b"

# Stratified selection. Each pattern targets a (cuisine x complexity x vibe)
# cell we want covered. "why_selected" records the design intent; the teacher
# proposes labels and the human verifies. Grouped by cuisine so coverage is
# obvious. Advanced/Intermediate technique dishes are over-represented on
# purpose to fix the complexity skew.
SELECTION = [
    # --- Japanese ---
    ("Ramen", "Japanese; Advanced broth technique"),
    ("Chicken Teriyaki|Teriyaki Chicken", "Japanese; Easy glaze; cheat-ish"),
    ("Tempura", "Japanese; Advanced (batter/fry temp control)"),
    ("Miso Soup", "Japanese; Easy; healthy"),
    # --- Chinese ---
    ("Kung Pao", "Chinese; Intermediate stir-fry"),
    ("Mapo Tofu", "Chinese; Intermediate; adventurous (doubanjiang/Sichuan)"),
    ("Char Siu|Peking Duck", "Chinese; Advanced roast"),
    ("Egg Drop Soup|Wonton Soup", "Chinese; Easy"),
    # --- Korean ---
    ("Bibimbap", "Korean; Intermediate assembly; healthy"),
    ("Bulgogi", "Korean; Intermediate marinade; cheat"),
    ("Kimchi", "Korean; adventurous (fermented)"),
    ("Korean Fried Chicken|Tteokbokki", "Korean; cheat day"),
    # --- Thai ---
    ("Pad Thai", "Thai; Intermediate"),
    ("Green Curry|Red Curry", "Thai; Intermediate curry paste"),
    ("Tom Kha|Tom Yum", "Thai; Intermediate soup; healthy-ish"),
    ("Mango Sticky Rice", "Thai; dessert; cheat day"),
    # --- Indian ---
    ("Chicken Tikka Masala|Butter Chicken", "Indian; Intermediate; cheat (cream)"),
    ("Biryani", "Indian; Advanced (layered/dum)"),
    ("Dal|Lentil Curry|Chana Masala", "Indian; Easy; healthy"),
    ("Samosa", "Indian; Intermediate; cheat (fried pastry)"),
    # --- Italian ---
    ("Carbonara", "Italian; Intermediate (emulsion timing); cheat"),
    ("Lasagna", "Italian; Intermediate; cheat"),
    ("Caprese|Bruschetta", "Italian; Easy; healthy"),
    ("Osso Buco|Homemade Ravioli|Fresh Pasta", "Italian; Advanced"),
    # --- French ---
    ("Coq au Vin", "French; Advanced braise"),
    ("Ratatouille", "French; Intermediate; healthy"),
    ("Croissant|Macaron", "French; Advanced (laminated/precise)"),
    ("French Onion Soup", "French; Intermediate; cheat (cheese/bread)"),
    # --- Mexican ---
    ("Mole", "Mexican; Advanced (complex sauce)"),
    ("Carnitas|Al Pastor", "Mexican; Intermediate; cheat"),
    ("Ceviche|Guacamole", "Mexican; Easy; healthy"),
    ("Tamale", "Mexican; Advanced (labor/masa)"),
    # --- Greek ---
    ("Moussaka", "Greek; Advanced (bechamel + layers)"),
    ("Greek Salad|Horiatiki", "Greek; Easy; healthy"),
    ("Spanakopita", "Greek; Intermediate (phyllo)"),
    ("Baklava", "Greek; Advanced (phyllo); cheat"),
    # --- Middle Eastern ---
    ("Falafel", "Middle Eastern; Intermediate (fried)"),
    ("Shawarma", "Middle Eastern; Intermediate"),
    ("Tabbouleh|Fattoush", "Middle Eastern; Easy; healthy"),
    ("Shakshuka", "Middle Eastern; Easy-Intermediate"),
    # --- American ---
    ("Buffalo Wings|Fried Chicken", "American; Intermediate; cheat"),
    ("Cobb Salad|Kale Salad", "American; Easy; healthy"),
    ("Clam Chowder|Gumbo", "American; Intermediate"),
    ("Cheesecake|Brownie", "American; dessert; cheat"),
    # --- Portuguese (MISSING from v1) ---
    ("Piri Piri|Peri Peri", "Portuguese; Intermediate"),
    ("Pastel de Nata|Portuguese Custard", "Portuguese; Advanced (custard tart)"),
    ("Caldo Verde|Bacalhau|Portuguese", "Portuguese; Easy-Intermediate"),
    # --- Filipino (MISSING from v1) ---
    ("Chicken Adobo|Pork Adobo|Filipino Adobo", "Filipino; Easy-Intermediate"),
    ("Sinigang", "Filipino; Intermediate; adventurous (sour tamarind)"),
    ("Lumpia|Pancit", "Filipino; Intermediate"),
    # --- Vocab-gap / Other / fusion ---
    ("Pho", "Vietnamese -> Other; Advanced broth"),
    ("Empanada", "Spanish/LatAm -> Other; Intermediate"),
    ("Sushi Burrito|Korean Taco|Ramen Burger", "Fusion -> Other; adventurous"),
    # --- Extra healthy / adventurous stress ---
    ("Buddha Bowl|Poke Bowl|Grain Bowl", "healthy stress; likely American/Other"),
    ("Octopus|Squid Ink|Escargot|Sweetbread", "adventurous stress (unusual protein)"),
]


def pick(df: pd.DataFrame, exclude_ids: set[int]) -> pd.DataFrame:
    rows, used = [], set(exclude_ids)
    for pattern, why in SELECTION:
        m = df[df["Name"].str.contains(pattern, case=False, na=False)]
        m = m[m["Ingredients"].astype(str).str.strip().ne("")]
        m = m[~m.index.isin(used)]
        if len(m) == 0:
            print(f"  (no match: {pattern})")
            continue
        m = m.sort_values("Rating", ascending=False)
        r = m.iloc[0]
        used.add(r.name)
        rows.append({"index": r.name, "name": r["Name"],
                     "ingredients": r["Ingredients"], "why": why})
        print(f"  [{r.name:>6}] {str(r['Name'])[:46]:<46} | {why}")
    return pd.DataFrame(rows)


def teacher_label(name: str, ingredients: str) -> dict:
    prompt = build_prompt(name, ingredients)
    resp = ollama.generate(model=TEACHER_MODEL, prompt=prompt,
                           system=SYSTEM_PROMPT, format="json")
    return json.loads(resp.response)


def main():
    df = pd.read_csv(DATASET)
    existing = pd.read_csv(EXISTING)
    exclude_ids = set(int(x) for x in existing["id"].tolist())
    print(f"Loaded {len(df):,} recipes. Excluding {len(exclude_ids)} v1 eval ids.\n")
    print("Selecting stratified stress-test recipes:\n")
    sel = pick(df, exclude_ids)
    print(f"\nSelected {len(sel)} NEW recipes. Labeling with teacher "
          f"{TEACHER_MODEL} (this takes several minutes)...\n")

    records = []
    n = len(sel)
    for i, row in sel.iterrows():
        try:
            t = teacher_label(row["name"], row["ingredients"])
        except Exception as exc:
            print(f"  [{i+1:>2}/{n}] TEACHER ERROR {row['name'][:36]!r}: {exc}")
            t = {"cuisine": "", "complexity": "", "vibe": ""}
        tc, tx, tv = t.get("cuisine", ""), t.get("complexity", ""), t.get("vibe", "")
        print(f"  [{i+1:>2}/{n}] {str(row['name'])[:40]:<40} -> {tc}/{tx}/{tv}")
        records.append({
            "id": str(row["index"]),
            "name": row["name"],
            "ingredients": row["ingredients"],
            "why_selected": row["why"],
            "teacher_cuisine": tc,
            "teacher_complexity": tx,
            "teacher_vibe": tv,
            "gold_cuisine": tc,
            "gold_complexity": tx,
            "gold_vibe": tv,
            "verified": False,
            "notes": "",
        })

    new_df = pd.DataFrame(records)
    # Combine: original 15 (verbatim, already verified) + new candidates.
    combined = pd.concat([existing, new_df], ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT, index=False, encoding="utf-8")
    print(f"\nWrote {len(combined)} rows to {OUT} "
          f"({len(existing)} original + {len(new_df)} new).")
    print("\nTeacher complexity distribution on the NEW rows:")
    print(new_df["teacher_complexity"].value_counts().to_string())
    print("\nNEXT: human-verify every NEW gold_* value, set verified=True, then")
    print("re-run the Week 5 eval against prompt_eval_v2.csv.")


if __name__ == "__main__":
    main()
