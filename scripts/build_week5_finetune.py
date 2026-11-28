"""
Week 5 - Build the balanced, leakage-guarded fine-tuning dataset.

Produces data/finetune_recipe.jsonl: ChatML examples whose assistant target is
reasoning-FIRST JSON {reasoning, cuisine, complexity, vibe, chef_note}. The
reasoning conditions the labels (left-to-right generation), focusing on the two
broken dimensions (complexity, vibe).

Two tiers (per the Week 5 spec):
  Tier 1 - HAND-WRITTEN corrective anchors. These carry the FIXED judgments for
    the exact confusions (foreign-but-easy technique -> Easy; standard global
    ingredient != adventurous; creamy/fried -> cheat day; lean+veg -> healthy).
    They are the corrective core because the teacher SHARES the student's bias.
  Tier 2 - gemma4:12b teacher expansion for clean-case VOLUME, greedily balanced
    to ~target per class on complexity AND vibe. Gated by a 10% spot-check.

Leakage guard: the 15 prompt_eval.csv ids are excluded before any sampling.

Run:
    uv run python scripts/build_week5_finetune.py --target-per-class 16 --limit-teacher 2   # quick test
    uv run python scripts/build_week5_finetune.py --target-per-class 50                     # full build
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import ollama

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import (  # noqa: E402
    SYSTEM_PROMPT, build_prompt,
    CUISINE_VALUES, COMPLEXITY_VALUES, VIBE_VALUES,
)

DATASET = Path("data/All_Recipe_Web_Scraping_Dataset_Labeled.csv")
EVAL = Path("data/prompt_eval.csv")
OUT = Path("data/finetune_recipe.jsonl")
TEACHER = "gemma4:12b"


# ---------------------------------------------------------------------------
# Tier 1 - hand-written corrective anchors (the real teaching signal)
# Each: name, ingredients, cuisine, complexity, vibe, reasoning, chef_note
# ---------------------------------------------------------------------------
TIER1 = [
    # --- "foreign ingredient but EASY technique" (fixes complexity over-rating) ---
    # NOTE: anchor names must NOT collide with any name in data/prompt_eval.csv
    # (hand-written anchors bypass the id-based leakage guard).
    ("Tandoori Paneer Skewers", "yogurt | ginger-garlic paste | turmeric | cumin | garam masala | paneer | onion | bell pepper | vegetable oil",
     "Indian", "Easy", "healthy",
     "Paneer is a standard, globally-accessible fresh cheese in Indian cooking, so it does NOT trigger 'adventurous'. The technique is just marinate-and-grill skewers - basic, so complexity is Easy. Lean paneer protein plus peppers and onion makes it vegetable-forward, so vibe is healthy.",
     "Charred, spiced, and bright with chutney - a weeknight skewer that eats like a celebration."),
    ("Chicken Tikka Masala", "chicken breast | yogurt | garam masala | tomato puree | cream | onion | garlic | ginger",
     "Indian", "Intermediate", "cheat day",
     "Familiar global dish, not adventurous. Two-stage cooking (marinate + simmer a cream sauce) puts it at Intermediate. The cream-and-butter sauce is rich, so vibe is cheat day despite the spices.",
     "Velvety, spiced, and unapologetically rich - the takeaway classic, made with intention."),
    ("Vegetable Quesadilla", "flour tortillas | cheddar cheese | bell pepper | onion | corn | butter",
     "Mexican", "Easy", "cheat day",
     "Pan-frying a cheese-filled tortilla is basic technique, so Easy. 'Vegetarian' does not mean healthy - it is cheese-heavy and pan-fried in butter, so the vibe is cheat day.",
     "Crisp, molten, and built for a cozy night in - add salsa and don't look back."),
    ("Grilled Greek Chicken Pita", "chicken breast | lemon juice | olive oil | garlic | oregano | Greek yogurt | cucumber | dill | pita",
     "Greek", "Easy", "healthy",
     "Marinate-and-grill is basic technique -> Easy. Lean grilled chicken breast, a yogurt-cucumber sauce, and no fried element or heavy cheese -> healthy. Familiar dish, not adventurous.",
     "Lean, herby, and cooled by tzatziki - a holiday on a plate, ready on a Tuesday."),
    # --- genuinely ADVANCED technique (fixes under-rating of hard dishes) ---
    ("Classic Cheese Souffle", "butter | flour | milk | gruyere cheese | egg yolks | egg whites | nutmeg",
     "French", "Advanced", "cheat day",
     "A souffle demands a roux base, tempering, whipping whites to stiff peaks, careful folding, and a precise bake that collapses if mistimed - clearly Advanced. Butter-cheese-egg richness -> cheat day.",
     "All butter and bravado - the dish that rewards nerve and perfect timing."),
    ("Hollandaise Sauce", "egg yolks | butter | lemon juice | cayenne | salt",
     "French", "Advanced", "cheat day",
     "Few ingredients but the technique is unforgiving - emulsifying warm butter into yolks over gentle heat without breaking or scrambling. Judge by technique, not ingredient count -> Advanced. Pure butter and yolk -> cheat day.",
     "A silken, buttery emulsion - proof that three ingredients can still humble you."),
    ("Beef Wellington", "beef tenderloin | puff pastry | mushroom duxelles | prosciutto | egg wash | Dijon mustard",
     "French", "Advanced", "cheat day",
     "Multiple components (duxelles, searing, pastry wrap, precise roast to temperature) make this Advanced. Pastry-wrapped beef -> cheat day.",
     "The showpiece roast - pastry-cloaked, pink-centred, worth every minute."),
    # --- genuinely ADVENTUROUS (unusual ingredient/technique, NOT just foreign) ---
    ("Sea Urchin Uni Pasta", "fresh sea urchin (uni) | spaghetti | butter | garlic | white wine | bottarga",
     "Italian", "Advanced", "adventurous",
     "Sea urchin and bottarga are genuinely uncommon ingredients most home cooks never handle -> adventurous (this is what adventurous actually means, vs. merely foreign). Building an uni emulsion is Advanced.",
     "Briny, gold, and a little outrageous - the sea distilled into a forkful."),
    ("Beef Tongue Tacos (Lengua)", "beef tongue | bay leaf | onion | garlic | corn tortillas | cilantro | lime",
     "Mexican", "Intermediate", "adventurous",
     "Offal (tongue) is an unusual ingredient for most home cooks -> adventurous. Braising then peeling and crisping the tongue is Intermediate technique.",
     "Slow-braised, crisp-edged, deeply savoury - the taco for the curious."),
    ("Kimchi Jjigae", "aged kimchi | pork belly | tofu | gochujang | scallions | sesame oil",
     "Korean", "Intermediate", "adventurous",
     "Built on fermented aged kimchi and gochujang - bold, less-familiar fermented flavours push this to adventurous. A simmered stew with staged additions is Intermediate.",
     "Fiery, funky, and restorative - fermentation doing its best work."),
    # --- clearly HEALTHY (lean + veg, low added fat/sugar) ---
    ("Kale and Quinoa Power Bowl", "kale | cooked quinoa | chickpeas | cucumber | cherry tomatoes | lemon | olive oil",
     "American", "Easy", "healthy",
     "Vegetable-forward, whole-grain quinoa, legumes, minimal added fat -> healthy. Assembly only -> Easy.",
     "Green, grain, and a squeeze of lemon - everyday luxury that loves you back."),
    ("Grilled Lemon Herb Salmon", "salmon fillet | lemon | dill | olive oil | garlic | black pepper",
     "American", "Easy", "healthy",
     "Lean fish, herbs, a little olive oil, no heavy sauce -> healthy. Season-and-grill -> Easy.",
     "Bright, flaky, and barely-there effort - dinner that feels like a spa day."),
    ("Lentil and Vegetable Soup", "brown lentils | carrot | celery | onion | garlic | tomato | vegetable broth | cumin",
     "Middle Eastern", "Easy", "healthy",
     "Legume-and-vegetable base, no cream or frying -> healthy. Simmer-in-one-pot -> Easy.",
     "Humble, hearty, and quietly nourishing - a bowl that does the caring for you."),
    # --- clearly CHEAT DAY (fried/buttery/sugary/heavy) ---
    ("Baked Mac and Cheese", "elbow macaroni | cheddar | butter | flour | whole milk | breadcrumbs",
     "American", "Easy", "cheat day",
     "Butter, cheese, and pasta baked under a crumb crust -> cheat day. A bechamel-and-bake is borderline but achievable -> Easy.",
     "Golden, bubbling, and gloriously indulgent - comfort with a crust."),
    ("Buttermilk Fried Chicken", "chicken thighs | buttermilk | flour | paprika | cayenne | frying oil",
     "American", "Intermediate", "cheat day",
     "Deep-frying with a buttermilk brine and dredge is rich and a bit technical (oil temperature control) -> Intermediate. Fried -> cheat day.",
     "Shatteringly crisp, juicy within - the kind of indulgence worth the splatter."),
    ("Chocolate Lava Cake", "dark chocolate | butter | eggs | sugar | flour | vanilla",
     "French", "Intermediate", "cheat day",
     "A molten dessert needs precise timing so the centre stays liquid -> Intermediate. Chocolate, butter, sugar -> cheat day.",
     "A warm, oozing core of chocolate - restraint is not on tonight's menu."),
    # --- INTERMEDIATE technique anchors ---
    ("Mushroom Risotto", "arborio rice | mushrooms | onion | white wine | parmesan | butter | vegetable stock",
     "Italian", "Intermediate", "cheat day",
     "Short ingredient list but constant stirring and staged stock additions to reach the right creamy texture -> Intermediate (judge technique, not count). Butter-and-parmesan finish -> cheat day.",
     "Creamy, patient, and worth the wrist work - Italy's edible meditation."),
    ("Pad Thai", "rice noodles | tamarind paste | fish sauce | tofu | egg | peanuts | bean sprouts | lime",
     "Thai", "Intermediate", "cheat day",
     "Familiar global dish (not adventurous). Balancing the tamarind-fish-sauce-sugar sauce and timing the stir-fry is Intermediate. Sugary-savoury and rich -> cheat day.",
     "Sweet, sour, salty, and bright - the wok classic that keeps its balance."),
]


def teacher_label(name: str, ingredients: str) -> dict | None:
    """Ask the teacher for reasoning-first full-JSON labels."""
    user = build_prompt(name, ingredients) + (
        '\n\nIMPORTANT: respond with a JSON object whose FIRST key is "reasoning" '
        '(2-3 sentences explaining the complexity and vibe calls based on technique '
        'and ingredients), then "cuisine", "complexity", "vibe", "chef_note".'
    )
    try:
        resp = ollama.generate(model=TEACHER, prompt=user, system=SYSTEM_PROMPT, format="json")
        d = json.loads(resp.response)
    except Exception as exc:
        print(f"    teacher error on {name[:35]!r}: {exc}")
        return None
    # validity: in-vocab labels + has reasoning + chef_note
    if (d.get("cuisine") in CUISINE_VALUES and d.get("complexity") in COMPLEXITY_VALUES
            and d.get("vibe") in VIBE_VALUES and str(d.get("reasoning", "")).strip()
            and str(d.get("chef_note", "")).strip()):
        return d
    return None


def to_example(name, ingredients, d) -> dict:
    """Build a ChatML training row with a reasoning-first assistant target."""
    target = {
        "reasoning": d["reasoning"],
        "cuisine": d["cuisine"],
        "complexity": d["complexity"],
        "vibe": d["vibe"],
        "chef_note": d["chef_note"],
    }
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(name, ingredients)},
        {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
    ],
        # carried for the coverage/quality gates (not used in training text)
        "_name": name, "_cuisine": d["cuisine"], "_complexity": d["complexity"], "_vibe": d["vibe"]}


# Curated candidate pool for Tier 2: name-search patterns biased toward each
# class so the teacher pool can be balanced without labeling the whole dataset.
CANDIDATE_PATTERNS = [
    # likely Easy / healthy
    "Salad", "Smoothie", "Roasted Vegetable", "Grilled Chicken", "Steamed",
    "Quinoa", "Buddha Bowl", "Avocado", "Baked Salmon", "Slaw",
    # likely Easy / cheat day
    "Grilled Cheese", "Nachos", "Quesadilla", "Sloppy Joe", "Cheese Dip",
    # likely Intermediate
    "Risotto", "Curry", "Stir Fry", "Lasagna", "Dumpling", "Paella",
    "Enchilada", "Ramen", "Biryani", "Gnocchi", "Stew", "Braised",
    # likely Advanced
    "Souffle", "Croissant", "Macaron", "Wellington", "Hollandaise",
    "Confit", "Tart", "Terrine", "Profiterole", "Baklava",
    # likely cheat day / dessert
    "Brownie", "Cheesecake", "Fried", "Mac and Cheese", "Pizza", "Burger",
    "Cake", "Pie", "Donut", "Ice Cream",
]


def build(target_per_class: int, limit_teacher: int | None):
    df = pd.read_csv(DATASET)
    eval_ids = set(pd.read_csv(EVAL, dtype={"id": str})["id"].astype(str))
    before = len(df)
    df = df[~df.index.astype(str).isin(eval_ids)]  # LEAKAGE GUARD
    print(f"Leakage guard: dropped {before - len(df)} eval recipe(s); {len(df)} candidates remain.\n")

    examples = []
    cx_counts, vibe_counts = Counter(), Counter()

    # Tier 1 - always include (corrective core)
    print("Tier 1 (hand-written corrective anchors):")
    for name, ing, cui, cx, vibe, reasoning, note in TIER1:
        ex = to_example(name, ing, {"reasoning": reasoning, "cuisine": cui,
                                    "complexity": cx, "vibe": vibe, "chef_note": note})
        examples.append(ex)
        cx_counts[cx] += 1
        vibe_counts[vibe] += 1
    print(f"  added {len(TIER1)} anchors  (complexity={dict(cx_counts)}, vibe={dict(vibe_counts)})\n")

    # Tier 2 - teacher expansion with greedy balancing
    print(f"Tier 2 (gemma4 teacher, greedy-balanced to ~{target_per_class}/class):")
    candidates = []
    for pat in CANDIDATE_PATTERNS:
        m = df[df["Name"].str.contains(pat, case=False, na=False)]
        m = m[m["Ingredients"].astype(str).str.strip().ne("")]
        candidates.append(m.sort_values("Rating", ascending=False).head(6))
    pool = pd.concat(candidates).drop_duplicates(subset=["Name"]).sample(frac=1, random_state=11)
    print(f"  candidate pool: {len(pool)} recipes")

    labeled = 0
    for _, row in pool.iterrows():
        if limit_teacher is not None and labeled >= limit_teacher:
            break
        # stop once every class on both dims has reached the target
        if (all(cx_counts[c] >= target_per_class for c in COMPLEXITY_VALUES)
                and all(vibe_counts[v] >= target_per_class for v in VIBE_VALUES)):
            print("  all class quotas met - stopping early.")
            break
        name, ing = str(row["Name"]).strip(), str(row["Ingredients"]).strip()
        d = teacher_label(name, ing)
        labeled += 1
        if d is None:
            continue
        # greedy: only keep if it helps fill an under-target cell on either dim
        if cx_counts[d["complexity"]] >= target_per_class and vibe_counts[d["vibe"]] >= target_per_class:
            continue
        examples.append(to_example(name, ing, d))
        cx_counts[d["complexity"]] += 1
        vibe_counts[d["vibe"]] += 1
        if labeled % 10 == 0:
            print(f"    [{labeled} labeled] complexity={dict(cx_counts)} vibe={dict(vibe_counts)}")

    # write JSONL (strip helper keys from the saved training rows? keep them on a
    # sidecar for gates; SFT only reads messages, extra keys are ignored)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(examples)} examples to {OUT}")
    print(f"Final complexity: {dict(cx_counts)}")
    print(f"Final vibe:       {dict(vibe_counts)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-per-class", type=int, default=50)
    ap.add_argument("--limit-teacher", type=int, default=None, help="cap teacher calls (for quick tests)")
    args = ap.parse_args()
    build(args.target_per_class, args.limit_teacher)


if __name__ == "__main__":
    main()
