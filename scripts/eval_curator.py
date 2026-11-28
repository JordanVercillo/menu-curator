"""
Curator evaluation — deterministic, LLM-free checks over the recommendation
pipeline (matching / filtering / ranking / relaxation). The classifier's
accuracy is measured elsewhere (scripts/eval_week6.py on the 84-recipe gold
set); here we verify the curator's plumbing with a FAKE classify_fn so the
checks run in seconds with no Ollama.

Run: uv run python scripts/eval_curator.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from curator import (  # noqa: E402
    ClassifyCache, coverage, find_candidates, normalize_ingredient, recommend,
)

FAILURES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILURES.append(label)


FRIDGE = ["chicken breast", "rice", "garlic", "lemon", "yogurt"]


def main() -> int:
    print("=== Curator deterministic checks (no LLM) ===\n")

    # 1. Normalization strips quantities/units/prep words
    print("[1] normalization")
    check("quantities stripped", normalize_ingredient("2 cups chopped fresh cilantro") == "cilantro")
    check("units stripped", "pound" not in normalize_ingredient("1 pound boneless, skinless chicken breast"))
    check("core kept", "garlic" in normalize_ingredient("3 cloves garlic, minced"))

    # 2. Coverage math + staples + generic-token guard
    print("[2] coverage")
    cov = coverage("salt | olive oil | chicken breast | rice", ["chicken breast", "rice"])
    check("staples never missing", cov["missing"] == [] and cov["score"] == 1.0, str(cov))
    cov = coverage("tomato sauce | pasta | ground beef | onion", ["soy sauce"])
    check("generic token can't match ('sauce')", "tomato sauce" in cov["missing"], str(cov))
    check("empty recipe handled", coverage("", FRIDGE)["score"] == 0.0)
    check("condiment guard: <4 ingredients scores 0",
          coverage("rice vinegar | sugar | salt", ["rice"])["score"] == 0.0)

    # 3. Coverage monotonicity: adding a fridge item never lowers a score
    print("[3] monotonicity")
    recipe = "chicken breast | rice | soy sauce | scallions | ginger"
    small = coverage(recipe, ["chicken breast", "rice"])["score"]
    bigger = coverage(recipe, ["chicken breast", "rice", "ginger"])["score"]
    check("adding items only helps", bigger >= small, f"{small} -> {bigger}")

    # 4. Candidates: time hard-filter + fridge-usage requirement
    print("[4] find_candidates (13k dataset)")
    cands = find_candidates(FRIDGE, time_budget=45)
    check("returns candidates", len(cands) > 0, "0 candidates for a 5-item fridge")
    check("time budget respected", all(c["total_mins"] <= 45 for c in cands))
    check("every candidate uses >=1 fridge item", all(len(c["matched"]) >= 1 for c in cands))
    check("coverage floor respected", all(c["coverage"] >= 0.5 for c in cands))
    tighter = find_candidates(FRIDGE, time_budget=20)
    check("tighter budget = subset in time", all(c["total_mins"] <= 20 for c in tighter))

    # 5. Empty / garbage input
    print("[5] degenerate inputs")
    check("empty fridge -> no candidates", find_candidates([], 45) == [])
    check("blank items ignored", find_candidates(["", "  "], 45) == [])
    check("garbage tokens -> no crash", isinstance(find_candidates(["qwzzk blorp"], 45), list))

    # 6. recommend() with a FAKE classifier: relaxation order vibe -> complexity -> cuisine
    print("[6] relaxation (fake classifier, temp cache)")
    fake_labels = {
        # name-keyed labels we control; everything else gets the default below
        "default": {"cuisine": "American", "complexity": "Easy", "vibe": "cheat day",
                    "meal_type": "main", "chef_note": "test", "reference": ""},
    }

    def fake_classify(name: str, ingredients: str) -> dict:
        return dict(fake_labels.get(name, fake_labels["default"]))

    tmp_cache = ClassifyCache(Path(tempfile.mkdtemp()) / "cache.json")
    specs_all_wrong = {"cuisine": "American", "complexity": "Easy", "vibe": "healthy"}
    cards = recommend(FRIDGE, 45, specs_all_wrong, classify_fn=fake_classify, cache=tmp_cache)
    check("still returns cards when vibe can't match", len(cards) > 0)
    check("vibe relaxed FIRST and tagged", all(c["relaxed_fields"] == ["vibe"] for c in cards),
          str([c["relaxed_fields"] for c in cards]))

    specs_cuisine_wrong = {"cuisine": "Thai", "complexity": "Easy", "vibe": "cheat day"}
    cards2 = recommend(FRIDGE, 45, specs_cuisine_wrong, classify_fn=fake_classify, cache=tmp_cache)
    check("cuisine relaxed LAST (vibe+complexity match)",
          all(c["relaxed_fields"] == ["cuisine"] for c in cards2),
          str([c["relaxed_fields"] for c in cards2]))

    specs_match = {"cuisine": "American", "complexity": "Easy", "vibe": "cheat day"}
    cards3 = recommend(FRIDGE, 45, specs_match, classify_fn=fake_classify, cache=tmp_cache)
    check("full match -> tier 0, nothing relaxed",
          all(c["tier"] == 0 and c["relaxed_fields"] == [] for c in cards3))
    check("'Any' specs never relax", all(
        c["relaxed_fields"] == [] for c in
        recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
                  classify_fn=fake_classify, cache=tmp_cache)))

    # 7. History affinity boost + note
    print("[7] history affinity")
    history = [{"name": "Mom's Meatloaf", "cuisine": "American", "vibe": "cheat day"}]
    cards4 = recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
                       history=history, classify_fn=fake_classify, cache=tmp_cache)
    check("affinity boost applied", all(c["affinity"] > 0 for c in cards4))
    check("'because you cooked' note present",
          any("Mom's Meatloaf" in c["affinity_note"] for c in cards4))

    # 8. Cache: memoizes, schema-versioned
    print("[8] cache")
    calls = {"n": 0}

    def counting_classify(name, ingredients):
        calls["n"] += 1
        return dict(fake_labels["default"])

    cpath = Path(tempfile.mkdtemp()) / "cache.json"
    c1 = ClassifyCache(cpath)
    recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
              classify_fn=counting_classify, cache=c1)
    first = calls["n"]
    recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
              classify_fn=counting_classify, cache=ClassifyCache(cpath))
    check("second run = all cache hits", calls["n"] == first, f"{first} -> {calls['n']}")
    cpath.write_text('{"version": 999, "entries": {"x": {}}}', encoding="utf-8")
    check("version mismatch discards cache", len(ClassifyCache(cpath)) == 0)

    # 9. REGRESSION (eureka #37): an explicitly-passed EMPTY cache must be USED,
    # not swapped for the production default. ClassifyCache defines __len__, so
    # `cache or ClassifyCache()` treated an empty temp cache as falsy and wrote
    # the suite's fake "test" labels into .cache/classify_cache.json — which
    # then served them to the real app ("test" chef notes on live cards).
    print("[9] cache isolation (the poisoning regression)")
    iso = ClassifyCache(Path(tempfile.mkdtemp()) / "iso.json")
    assert len(iso) == 0
    recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
              classify_fn=fake_classify, cache=iso)
    check("empty explicit cache receives the writes", len(iso) > 0,
          "entries went to the DEFAULT cache — the `or` bug is back")

    # 10. Variety + rotation
    print("[10] variety & rotation")
    import random as _random
    kw = dict(classify_fn=fake_classify, cache=tmp_cache)
    a = recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
                  rng=_random.Random(7), **kw)
    b = recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
                  rng=_random.Random(7), **kw)
    check("same seed -> same three", [c["name"] for c in a] == [c["name"] for c in b])
    det1 = recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
                     variety=0.0, **kw)
    det2 = recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
                     variety=0.0, **kw)
    check("variety=0 -> deterministic", [c["name"] for c in det1] == [c["name"] for c in det2])
    picked = det1[0]["name"]
    after = recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
                      history=[{"name": picked, "cuisine": "American", "vibe": "cheat day"}],
                      variety=0.0, **kw)
    check("rotation: picked meal never re-recommended",
          picked not in [c["name"] for c in after])

    # 11. Component filter covers the spice-blend family
    print("[11] component name filter")
    from curator import COMPONENT_HEADS
    cands_g = find_candidates(["garlic", "onion", "paprika", "chicken breast"], 60)
    heads = {c["name"].lower().rstrip(")").split()[-1] for c in cands_g}
    check("no salt/blend/powder 'dinners'", not (heads & COMPONENT_HEADS), str(heads & COMPONENT_HEADS))

    # 12. Discover mode (browse by mood — no fridge)
    print("[12] discover mode")
    from curator import discover_candidates
    disc = discover_candidates(45, n=16, rng=_random.Random(3))
    check("discover returns candidates without a fridge", len(disc) == 16)
    check("discover respects the time budget", all(c["total_mins"] <= 45 for c in disc))
    dheads = {c["name"].lower().rstrip(")").split()[-1] for c in disc}
    check("discover keeps the component guard", not (dheads & COMPONENT_HEADS))
    disc_it = discover_candidates(45, n=16, cuisine_hint="Italian", rng=_random.Random(3))
    n_hinted = sum(1 for c in disc_it if c["hinted"])
    check("cuisine hint biases the discover pool", n_hinted >= 8, f"only {n_hinted}/16 hinted")
    # empty-fridge recommend routes to discover
    disc_cards = recommend([], 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
                           classify_fn=fake_classify, cache=tmp_cache,
                           variety=0.0, rng=_random.Random(3))
    check("recommend([]) -> discover cards", len(disc_cards) == 3
          and all(c.get("discover") for c in disc_cards))

    # 13. Favorites: taste boost, note, and NOT rotated out
    print("[13] favorites")
    base = recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
                     variety=0.0, classify_fn=fake_classify, cache=tmp_cache)
    fav = [{"name": "Nonna's Lasagna", "cuisine": "American", "complexity": "Easy", "vibe": "cheat day"}]
    with_fav = recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
                         favorites=fav, variety=0.0, classify_fn=fake_classify, cache=tmp_cache)
    check("favorite taste boost applied", all(c["affinity"] > 0 for c in with_fav))
    check("'similar to your favorite' note", any("Nonna's Lasagna" in c["affinity_note"] for c in with_fav))
    fav_self = [{"name": base[0]["name"], "cuisine": "American", "complexity": "Easy", "vibe": "cheat day"}]
    again = recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
                      favorites=fav_self, variety=0.0, classify_fn=fake_classify, cache=tmp_cache)
    check("favorites NOT rotated out", base[0]["name"] in [c["name"] for c in again])

    # 13b. Meal type: filters on the label, and relaxes LAST (after cuisine)
    print("[13b] meal_type")
    cards_m = recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any",
                                     "vibe": "Any", "meal_type": "main"},
                        classify_fn=fake_classify, cache=tmp_cache, variety=0.0)
    check("meal_type full match -> tier 0",
          all(c["tier"] == 0 and c["relaxed_fields"] == [] for c in cards_m))
    cards_b = recommend(FRIDGE, 45, {"cuisine": "Any", "complexity": "Any",
                                     "vibe": "Any", "meal_type": "breakfast"},
                        classify_fn=fake_classify, cache=tmp_cache, variety=0.0)
    check("unmatchable meal_type relaxes LAST and is tagged",
          all(c["relaxed_fields"] == ["meal_type"] for c in cards_b),
          str([c["relaxed_fields"] for c in cards_b]))
    cards_bc = recommend(FRIDGE, 45, {"cuisine": "Thai", "complexity": "Any",
                                      "vibe": "Any", "meal_type": "breakfast"},
                         classify_fn=fake_classify, cache=tmp_cache, variety=0.0)
    check("cuisine relaxes BEFORE meal_type",
          all(c["relaxed_fields"] == ["cuisine", "meal_type"] for c in cards_bc),
          str([c["relaxed_fields"] for c in cards_bc]))

    # 13c. Semantic component filter: classifier-labeled components never card
    print("[13c] component filter (semantic)")
    base_names = [c["name"] for c in recommend(
        FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
        classify_fn=fake_classify, cache=tmp_cache, variety=0.0)]
    victim = base_names[0]

    def component_classify(name, ingredients):
        lab = dict(fake_labels["default"])
        if name == victim:
            lab["meal_type"] = "component"   # the classifier calls it a sauce/dip
        return lab

    comp_cache = ClassifyCache(Path(tempfile.mkdtemp()) / "comp.json")
    after_names = [c["name"] for c in recommend(
        FRIDGE, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
        classify_fn=component_classify, cache=comp_cache, variety=0.0)]
    check("component-labeled candidate never becomes a card", victim not in after_names)
    check("other candidates still recommended", len(after_names) == 3)

    # 14. Cuisine request widens the fridge-mode pool
    print("[14] cuisine-request pool widening")
    calls2 = {"n": 0}

    def counting2(name, ingredients):
        calls2["n"] += 1
        return dict(fake_labels["default"])

    wide_cache = ClassifyCache(Path(tempfile.mkdtemp()) / "w.json")
    recommend(FRIDGE, 60, {"cuisine": "Italian", "complexity": "Any", "vibe": "Any"},
              classify_fn=counting2, cache=wide_cache, variety=0.0)
    check("specific cuisine classifies a wider pool (>12)", calls2["n"] > 12, f"{calls2['n']} classified")

    print(f"\n{'ALL CHECKS PASS' if not FAILURES else f'{len(FAILURES)} FAILURE(S): {FAILURES}'}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
