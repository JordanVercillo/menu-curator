"""
Week 5 v2 - Thicken the eval's noisy per-class cells.

The 74-recipe gold set is a real instrument, but three cells are too thin to
trust a per-class accuracy: Advanced (7), adventurous (11), Portuguese (2). This
selects a handful more of each (excluding the existing 74 ids), teacher-labels
them, and APPENDS with verified=False. Then add the ids to CORR in
verify_week5v2_eval.py, re-run it, and re-measure.

Run:  uv run python scripts/build_week5v2_thincells.py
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

# (pattern, why, per-group cap). Grouped by the thin cell we're filling.
GROUPS = [
    ("ADVANCED", 4, [
        ("Beef Wellington", "Advanced (duxelles + pastry wrap + precise roast)"),
        ("Bouillabaisse", "Advanced (multi-stage French seafood stew)"),
        ("Beef Bourguignon|Boeuf Bourguignon", "Advanced (lardons + wine braise)"),
        ("Duck Confit", "Advanced (cure + slow-poach in fat)"),
        ("Cassoulet", "Advanced (multi-day layered bean + meat)"),
        ("Napoleon|Mille.?Feuille|Croquembouche|Eclair", "Advanced (laminated/choux patisserie)"),
        ("Peking Duck", "Advanced (air-dry + lacquer + roast)"),
    ]),
    ("ADVENTUROUS", 4, [
        ("Frog Legs", "unusual protein -> adventurous"),
        ("Bone Marrow", "offal -> adventurous"),
        ("Sweetbread", "offal -> adventurous"),
        ("Goat Curry|Goat Stew|Curried Goat", "unusual meat -> adventurous"),
        ("Alligator|Bison Burger|Ostrich", "unusual meat -> adventurous"),
        ("Miso.?Glazed|Miso Cod|Black Cod", "fermented/refined -> adventurous"),
        ("Squid Ink", "unusual ingredient -> adventurous"),
    ]),
    ("PORTUGUESE", 3, [
        ("Bacalhau|Salt Cod", "Portuguese salt cod"),
        ("Caldo Verde", "Portuguese kale-potato soup"),
        ("Francesinha", "Portuguese sandwich"),
        ("Cataplana", "Portuguese seafood stew"),
        ("Portuguese", "Portuguese (generic)"),
        ("Peri.?Peri|Piri.?Piri", "Portuguese peri-peri"),
    ]),
]


def teacher_label(name, ingredients):
    resp = ollama.generate(model=TEACHER_MODEL, prompt=build_prompt(name, ingredients),
                           system=SYSTEM_PROMPT, format="json")
    return json.loads(resp.response)


def main():
    df = pd.read_csv(DATASET)
    existing = pd.read_csv(EVAL, dtype={"id": str})
    used = set(int(x) for x in existing["id"])
    print(f"Loaded {len(df):,} recipes. Excluding {len(used)} existing eval ids.\n")

    picks = []
    for group, cap, patterns in GROUPS:
        got = 0
        print(f"[{group}] target {cap}:")
        for pat, why in patterns:
            if got >= cap:
                break
            m = df[df["Name"].str.contains(pat, case=False, na=False, regex=True)]
            m = m[m["Ingredients"].astype(str).str.strip().ne("")]
            m = m[~m.index.isin(used)]
            if len(m) == 0:
                print(f"    (no match: {pat})")
                continue
            r = m.sort_values("Rating", ascending=False).iloc[0]
            used.add(r.name)
            picks.append({"index": r.name, "name": r["Name"],
                          "ingredients": r["Ingredients"], "why": f"{group}: {why}"})
            got += 1
            print(f"    [{r.name:>6}] {str(r['Name'])[:44]:<44} | {why}")
        print()

    print(f"Selected {len(picks)}. Labeling with teacher {TEACHER_MODEL}...\n")
    records = []
    for p in picks:
        try:
            t = teacher_label(p["name"], p["ingredients"])
        except Exception as exc:
            print(f"  ERROR {p['name'][:32]!r}: {exc}")
            t = {"cuisine": "", "complexity": "", "vibe": ""}
        tc, tx, tv = t.get("cuisine", ""), t.get("complexity", ""), t.get("vibe", "")
        print(f"  [{p['index']:>6}] {str(p['name'])[:40]:<40} -> {tc}/{tx}/{tv}")
        records.append({
            "id": str(p["index"]), "name": p["name"], "ingredients": p["ingredients"],
            "why_selected": p["why"], "teacher_cuisine": tc, "teacher_complexity": tx,
            "teacher_vibe": tv, "gold_cuisine": tc, "gold_complexity": tx,
            "gold_vibe": tv, "verified": False, "notes": "",
        })

    combined = pd.concat([existing, pd.DataFrame(records)], ignore_index=True)
    combined.to_csv(EVAL, index=False, encoding="utf-8")
    print(f"\nAppended {len(records)} rows -> {EVAL} (now {len(combined)} total).")
    print("NEXT: add these ids to CORR in verify_week5v2_eval.py, then re-run it.")
    print("  ids: " + ", ".join(r["id"] for r in records))


if __name__ == "__main__":
    main()
