"""
Week 5 - Rebalance the fine-tuning dataset (Option B).

The teacher-built set was skewed (Easy/cheat-day overfilled; Advanced/adventurous
flatlined at 6) because the dataset lacks rare-class recipes and the biased
teacher cannot identify them. Fix it the principled way: HAND-AUTHOR the rare
classes, keep every anchor, and downsample the teacher rows to balance.

Reads data/finetune_recipe.jsonl, adds the rare-class anchors below, greedily
balances to ~target/class on BOTH complexity and vibe (keeping all anchors,
topping up with teacher rows), and writes the balanced set back.

Run: uv run python scripts/rebalance_week5.py --target-per-class 16
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import SYSTEM_PROMPT, build_prompt, COMPLEXITY_VALUES, VIBE_VALUES  # noqa: E402

OUT = Path("data/finetune_recipe.jsonl")

# Rare-class corrective anchors. Secondary labels are spread on purpose so the
# joint distribution can balance. Format: name, ingredients, cuisine, complexity,
# vibe, reasoning, chef_note
RARE_ANCHORS = [
    # --- ADVANCED (vary vibe: cheat day, healthy, adventurous) ---
    ("Butter Croissants", "bread flour | butter | milk | yeast | sugar | salt | egg wash",
     "French", "Advanced", "cheat day",
     "Laminating dough through repeated butter folds and chilling, then proofing and baking to a precise flake, is genuinely Advanced. All that butter -> cheat day.",
     "Hours of folding for that shatter - the croissant earns its butter."),
    ("French Macarons", "almond flour | powdered sugar | egg whites | granulated sugar | food coloring | ganache",
     "French", "Advanced", "cheat day",
     "Macaronage, precise meringue, resting for feet, and an exacting bake make this a classic Advanced challenge. Sugar-and-ganache -> cheat day.",
     "Fragile, glossy, and famously temperamental - patisserie's rite of passage."),
    ("Beef Bourguignon", "beef chuck | red wine | pearl onions | mushrooms | bacon lardons | carrot | beef stock | thyme",
     "French", "Advanced", "cheat day",
     "Multiple components (lardons, searing, braising in wine, glazing onions) over hours -> Advanced. Wine-and-bacon braise -> cheat day.",
     "The braise that converted a nation - deep, wine-dark, and patient."),
    ("Tarte Tatin", "puff pastry | apples | butter | sugar | vanilla",
     "French", "Advanced", "cheat day",
     "Building a stovetop caramel without burning, arranging apples, baking under pastry, then the risky inversion -> Advanced. Caramel-and-butter -> cheat day.",
     "An upside-down gamble in caramel - showmanship you can eat."),
    ("Baklava", "phyllo dough | walnuts | pistachios | butter | honey | sugar | cinnamon | lemon",
     "Middle Eastern", "Advanced", "cheat day",
     "Handling fragile phyllo, layering dozens of buttered sheets, and timing the syrup soak is Advanced. Honey-nut-butter -> cheat day.",
     "Crackling layers and honeyed restraint - patience measured in phyllo."),
    ("Sushi Nigiri Platter", "sushi rice | rice vinegar | fresh tuna | salmon | sea bream | wasabi | nori",
     "Japanese", "Advanced", "healthy",
     "Seasoning and handling sushi rice to the right texture plus precise fish knifework is Advanced. Lean raw fish and rice, no added fat or sugar -> healthy. Sushi is familiar, not adventurous.",
     "Cool rice, clean blade, lean fish - precision you can taste."),
    ("Clarified Consomme", "beef stock | egg whites | ground beef | mirepoix | tomato | herbs",
     "French", "Advanced", "healthy",
     "Building a 'raft' to clarify stock into a crystal-clear consomme is one of the most technical classical methods -> Advanced. A clear, fat-skimmed broth is light -> healthy.",
     "A broth polished to glass - the quiet flex of classical technique."),
    ("Crispy Veal Sweetbreads", "veal sweetbreads | butter | flour | lemon | capers | parsley",
     "French", "Advanced", "adventurous",
     "Sweetbreads (offal) are an unusual ingredient most cooks never touch -> adventurous. Soaking, poaching, pressing, peeling membranes, then crisping is Advanced technique.",
     "Crisp-edged, custardy within - offal for the open-minded."),
    ("Peking Duck", "whole duck | maltose syrup | five-spice | scallions | cucumber | hoisin | pancakes",
     "Chinese", "Advanced", "cheat day",
     "Air-drying, glazing, and roasting for lacquered skin across multi-day prep -> Advanced. Rich duck and hoisin -> cheat day.",
     "Lacquered, crackling, ceremonial - the duck worth the wait."),
    ("Octopus Carpaccio", "octopus | olive oil | lemon | parsley | chili flakes | sea salt",
     "Italian", "Advanced", "adventurous",
     "Octopus is an unusual protein for most home cooks -> adventurous. Tenderizing, slow-poaching, and slicing paper-thin is Advanced. Lean and barely dressed, but the ingredient itself drives the adventurous call.",
     "Translucent, briny, and quietly daring - the sea, sliced thin."),
    # --- ADVENTUROUS (vary complexity: Easy, Intermediate, Advanced) ---
    ("Natto Rice Bowl", "natto (fermented soybeans) | steamed rice | scallions | soy sauce | raw egg | nori",
     "Japanese", "Easy", "adventurous",
     "Natto (fermented soybeans) is a pungent, unusual ingredient most home cooks never use -> adventurous. But the dish is just stir-and-assemble over rice -> Easy. This is the key contrast: unusual ingredient does NOT mean hard technique.",
     "Sticky, funky, and unapologetic - breakfast for the bold, ready in minutes."),
    ("Uni Sea Urchin Toast", "fresh sea urchin (uni) | sourdough | butter | lemon | flaky salt",
     "Japanese", "Easy", "adventurous",
     "Sea urchin is a rare delicacy -> adventurous. The technique is just toast-and-top -> Easy. Adventurous ingredient, trivial method.",
     "Gold from the tide on warm toast - effortless indulgence for the curious."),
    ("Durian Sticky Rice", "durian | glutinous rice | coconut milk | sugar | salt",
     "Thai", "Easy", "adventurous",
     "Durian's intense aroma makes it one of the world's most polarizing, unusual fruits -> adventurous. Steaming rice and folding in coconut is Easy.",
     "Custardy, controversial, and gloriously over-the-top - love it or flee."),
    ("Escargots in Garlic Butter", "snails | butter | garlic | parsley | shallot | white wine | baguette",
     "French", "Intermediate", "adventurous",
     "Snails are an unusual protein for most -> adventurous. Preparing them and building a proper garlic-herb butter to bake is Intermediate.",
     "Garlicky, buttery, and a little brave - the bistro classic that dares you."),
    ("Menudo (Tripe Stew)", "beef tripe | hominy | red chiles | onion | garlic | oregano | lime",
     "Mexican", "Intermediate", "adventurous",
     "Tripe (stomach) is offal most home cooks avoid -> adventurous. Cleaning tripe and building the chile broth over a long simmer is Intermediate.",
     "Slow, restorative, and unafraid - the morning-after legend."),
    ("Fermented Black Bean Steamed Fish", "white fish fillet | fermented black beans | ginger | scallion | soy | sesame oil",
     "Chinese", "Intermediate", "adventurous",
     "Fermented black beans are a pungent, less-familiar ingredient -> adventurous. Steaming fish to just-done with aromatics is Intermediate technique.",
     "Salty, funky, and precise - fermentation framing a delicate fillet."),
    ("Blood Sausage Hash", "blood sausage (morcilla) | potato | onion | bell pepper | egg | paprika",
     "Other", "Intermediate", "adventurous",
     "Blood sausage is an unusual ingredient for most -> adventurous. Crisping the hash and timing a soft egg is Intermediate.",
     "Iron-rich, crisp, and bold - the brunch for the fearless."),
    ("Chicken Feet Dim Sum", "chicken feet | black bean sauce | garlic | ginger | soy | star anise | sugar",
     "Chinese", "Advanced", "adventurous",
     "Chicken feet are an unusual, off-putting-to-some ingredient -> adventurous. Deep-frying then braising to the right gelatinous texture is Advanced.",
     "Sticky, savory, and unabashedly authentic - dim sum's daring side."),
    ("Grilled Beef Heart Anticuchos", "beef heart | aji panca | garlic | cumin | vinegar | skewers",
     "Other", "Intermediate", "adventurous",
     "Beef heart is offal most home cooks never grill -> adventurous. Marinating and skewering to grill over high heat is Intermediate.",
     "Smoky, lean, and street-smart - the skewer that surprises."),
    ("Ceviche with Leche de Tigre", "raw white fish | lime | red onion | aji limo | cilantro | sweet potato",
     "Other", "Intermediate", "adventurous",
     "Curing raw fish in citrus (no heat) is an unusual method for many -> adventurous. Balancing the acid cure and timing it so the fish is just-firm is Intermediate. Lean fish, but the raw-cure technique drives the call.",
     "Bright, bracing, and alive - the sea cooked by citrus alone."),
]


def to_example(name, ing, cui, cx, vibe, reasoning, note) -> dict:
    target = {"reasoning": reasoning, "cuisine": cui, "complexity": cx, "vibe": vibe, "chef_note": note}
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(name, ing)},
        {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
    ], "_name": name, "_cuisine": cui, "_complexity": cx, "_vibe": vibe, "_anchor": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-per-class", type=int, default=16)
    args = ap.parse_args()
    target = args.target_per_class

    existing = [json.loads(l) for l in OUT.open(encoding="utf-8")]
    # split into anchors (first 18, flagged) and teacher rows
    anchors = [e for e in existing if e.get("_anchor")] or existing[:18]
    teacher = [e for e in existing if not e.get("_anchor")] and existing[18:] or existing[18:]
    # add the new rare-class anchors
    new_anchors = [to_example(*a) for a in RARE_ANCHORS]
    all_anchors = anchors + new_anchors

    cx, vb = Counter(), Counter()
    final = []
    # keep ALL anchors
    for e in all_anchors:
        final.append(e)
        cx[e["_complexity"]] += 1
        vb[e["_vibe"]] += 1
    print(f"Anchors kept: {len(all_anchors)}  complexity={dict(cx)} vibe={dict(vb)}")

    # greedily add teacher rows only where they help fill an under-target cell
    for e in teacher:
        if cx[e["_complexity"]] >= target and vb[e["_vibe"]] >= target:
            continue
        final.append(e)
        cx[e["_complexity"]] += 1
        vb[e["_vibe"]] += 1

    with OUT.open("w", encoding="utf-8") as f:
        for e in final:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(final)} examples to {OUT}")
    print(f"complexity: {dict(cx)}")
    print(f"vibe:       {dict(vb)}")


if __name__ == "__main__":
    main()
