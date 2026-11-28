"""
Menu Curator — fridge-to-dinner recommendation engine (app track, post-Week 6).

The Week-1 vision realized: the user says what's in their fridge and what
they're feeling (time / complexity / cuisine / vibe); the curator retrieves
real recipes from the 13k dataset by ingredient coverage, hard-filters by the
time COLUMN (never an LLM call — the Week-1 principle), classifies the top
candidates with the existing Layer-2-augmented classifier (memoized), filters
by the user's specs on REAL labels with graceful relaxation, and returns 3
recommendation cards.

Design (locked in specs/curator_app_implementation_specs.yaml):
  - Recipe source: data/All_Recipe_Web_Scraping_Dataset_Labeled.csv (12,690
    real recipes with total_mins after filtering). No LLM-generated recipes.
  - Ingredient match: best overlap + pantry staples; coverage =
    |recipe ∩ (fridge + STAPLES)| / |recipe|, with honest matched/missing lists.
  - Latency: instant pandas filtering → classify only the top ~12 candidates →
    memoize every classification to .cache/classify_cache.json (schema-
    versioned) so the app warms over time.
  - Relaxation: hard = time + coverage; soft = vibe → complexity → cuisine
    (weakest preference relaxed first; cuisine is the strongest stated intent).

The matching/filtering/ranking core is pure Python — importable and testable
WITHOUT Streamlit or Ollama (recommend() takes an injectable classify_fn).
"""
from __future__ import annotations

import json
import random
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

DATASET = Path("data/All_Recipe_Web_Scraping_Dataset_Labeled.csv")
CACHE_PATH = Path(".cache/classify_cache.json")
CACHE_VERSION = 4  # v4: classifications now from the v4 adapter — discard base entries

# Pantry staples assumed on hand — never counted as "missing".
STAPLES = {
    "salt", "pepper", "oil", "olive oil", "vegetable oil", "butter", "flour",
    "sugar", "water", "garlic powder", "onion powder", "dried oregano",
    "dried basil", "paprika", "cumin", "black pepper", "kosher salt",
}

# Measurement / prep words stripped during normalization.
_NOISE = {
    # units
    "cup", "cups", "tablespoon", "tablespoons", "tbsp", "teaspoon",
    "teaspoons", "tsp", "pound", "pounds", "lb", "lbs", "ounce", "ounces",
    "oz", "gram", "grams", "kg", "ml", "liter", "liters", "quart", "quarts",
    "pint", "pints", "gallon", "clove", "cloves", "can", "cans", "jar",
    "package", "packages", "pkg", "container", "bottle", "bag", "box",
    "pinch", "dash", "slice", "slices", "piece", "pieces", "stick", "sticks",
    "bunch", "head", "heads", "stalk", "stalks", "sprig", "sprigs", "inch",
    # prep descriptors
    "chopped", "minced", "diced", "sliced", "grated", "shredded", "peeled",
    "crushed", "melted", "softened", "beaten", "divided", "drained", "rinsed",
    "cubed", "halved", "quartered", "trimmed", "thawed", "cooked", "uncooked",
    "boneless", "skinless", "finely", "coarsely", "thinly", "roughly",
    "fresh", "freshly", "large", "small", "medium", "extra", "optional",
    "taste", "needed", "plus", "more", "into", "cut", "and", "with", "for",
    "such", "like", "about", "room", "temperature", "packed", "lightly",
    "very", "ripe", "whole", "half", "low", "sodium", "reduced", "fat",
    "unsalted", "salted", "the", "of", "or", "to", "all", "purpose",
}

# Recipes whose NAME ends in one of these are kitchen components (a gravy, a
# vinegar, a dressing), not dinners — a dinner recommender skips them. Crude but
# transparent; a few sauce-named dishes are acceptable casualties in 13k recipes.
COMPONENT_HEADS = {
    "vinegar", "gravy", "dressing", "seasoning", "marinade", "rub", "syrup",
    "frosting", "icing", "glaze", "mix", "spread", "broth", "stock", "sauce",
    "dip", "jam", "jelly", "brine", "butter",
    # spice-blend family ("Homemade Seasoned Salt" made it to Jordan's dinner list)
    "salt", "blend", "powder", "spices", "sugar", "ketchup", "mustard",
    "mayonnaise",
}

# Name-level cuisine hints — used to BIAS candidate selection toward a
# requested cuisine BEFORE classification (a nudge, never a hard filter: the
# classifier still produces the real label). Without this, a 12-candidate
# ingredient-ranked pool often contains zero recipes of a requested cuisine and
# everything relaxes to other cuisines.
CUISINE_HINTS = {
    "American": ["burger", "bbq", "barbecue", "meatloaf", "mac and cheese",
                 "fried chicken", "cornbread", "sloppy", "pot pie", "casserole"],
    "Italian": ["pasta", "spaghetti", "lasagna", "risotto", "alfredo",
                "parmesan", "carbonara", "gnocchi", "pizza", "linguine",
                "penne", "italian"],
    "Mexican": ["taco", "burrito", "enchilada", "quesadilla", "fajita",
                "tamale", "carnitas", "mexican", "pozole"],
    "French": ["coq au vin", "ratatouille", "quiche", "crepe", "souffle",
               "bourguignon", "provencal", "au gratin", "french"],
    "Chinese": ["stir fry", "stir-fry", "lo mein", "fried rice", "kung pao",
                "szechuan", "wonton", "chow mein", "dumpling", "chinese"],
    "Greek": ["greek", "souvlaki", "tzatziki", "gyro", "feta", "spanakopita",
              "moussaka"],
    "Thai": ["thai", "pad thai", "satay", "tom yum", "basil chicken"],
    "Japanese": ["teriyaki", "sushi", "ramen", "miso", "tempura", "udon",
                 "katsu", "yakitori", "japanese"],
    "Korean": ["korean", "kimchi", "bulgogi", "bibimbap", "gochujang"],
    "Portuguese": ["portuguese", "bacalhau", "caldo verde", "piri"],
    "Indian": ["indian", "curry", "masala", "tikka", "biryani", "dal",
               "tandoori", "paneer", "korma"],
    "Middle Eastern": ["hummus", "falafel", "shawarma", "kebab", "tahini",
                       "pita", "za'atar"],
    "Filipino": ["filipino", "adobo", "pancit", "lumpia", "sinigang"],
}


def _name_hint_match(name: str, cuisine: str | None) -> bool:
    if not cuisine or cuisine == "Any" or cuisine not in CUISINE_HINTS:
        return False
    low = str(name).lower()
    return any(k in low for k in CUISINE_HINTS[cuisine])


# Generic tokens too weak to establish a match on their own
# (prevents fridge "soy sauce" from matching recipe "tomato sauce" via "sauce").
_GENERIC = {
    "sauce", "powder", "paste", "broth", "stock", "juice", "oil", "cream",
    "seasoning", "mix", "dressing", "syrup", "extract", "vinegar", "wine",
    "cheese", "milk", "flakes", "leaves", "seeds", "ground", "white", "red",
    "green", "yellow", "black", "sweet", "hot", "baby", "light", "dark",
}


# -- Normalization & matching (pure) --------------------------------------------
def normalize_ingredient(raw: str) -> str:
    """'2 cups chopped fresh cilantro, divided' -> 'cilantro'.

    Lowercase, drop parentheticals/quantities/units/prep words. Without this,
    token matching against the dataset's messy Ingredients column is near-zero.
    """
    s = str(raw or "").lower()
    s = re.sub(r"\([^)]*\)", " ", s)          # parentheticals
    s = re.sub(r"[\d/.,;:!?*%½¼¾⅓⅔⅛-]+", " ", s)  # numbers, fractions, punct
    s = re.sub(r"[^a-z ]", " ", s)
    tokens = [t for t in s.split() if t not in _NOISE and len(t) > 2]
    return " ".join(tokens)


def _tokens(normalized: str) -> set[str]:
    return set(normalized.split())


def _specific(tokens: set[str]) -> set[str]:
    return tokens - _GENERIC


def ingredient_matches(recipe_ing_norm: str, have_norms: list[str]) -> bool:
    """Does any on-hand item cover this (normalized) recipe ingredient?

    Match = exact normalized equality, OR overlap on at least one SPECIFIC
    token (generic tokens like 'sauce'/'powder' can't establish a match alone).
    """
    r_toks = _tokens(recipe_ing_norm)
    r_spec = _specific(r_toks)
    for have in have_norms:
        if not have:
            continue
        if have == recipe_ing_norm:
            return True
        h_toks = _tokens(have)
        if r_spec & _specific(h_toks):
            return True
    return False


def coverage(recipe_ingredients_raw: str, fridge_items: list[str]) -> dict:
    """Score one recipe against the fridge (+staples).

    Returns {score, matched (fridge items that contributed), missing (recipe
    ingredients not covered, display-normalized)}. Staples cover silently and
    are NEVER reported missing.
    """
    recipe_parts = [p.strip() for p in str(recipe_ingredients_raw or "").split("|") if p.strip()]
    recipe_norms = [normalize_ingredient(p) for p in recipe_parts]
    recipe_norms = [n for n in recipe_norms if n]  # drop empty after normalization
    if len(recipe_norms) < 4:
        # Condiment/component guard: recipes with <4 real ingredients (sushi
        # vinegar, matzah, plain gravy) are not dinners — score them out.
        return {"score": 0.0, "matched": [], "missing": recipe_norms}

    fridge_norms = [normalize_ingredient(f) for f in fridge_items]
    staple_norms = [normalize_ingredient(s) for s in STAPLES]

    covered = 0
    missing: list[str] = []
    used_fridge: set[str] = set()
    for norm in recipe_norms:
        if ingredient_matches(norm, fridge_norms):
            covered += 1
            # record which fridge item(s) hit, for the card display
            for raw, fn in zip(fridge_items, fridge_norms):
                if fn and (fn == norm or _specific(_tokens(norm)) & _specific(_tokens(fn))):
                    used_fridge.add(raw.strip())
        elif ingredient_matches(norm, staple_norms):
            covered += 1  # staples cover silently
        else:
            missing.append(norm)

    return {
        "score": covered / len(recipe_norms),
        "matched": sorted(used_fridge),
        "missing": missing,
    }


# -- Dataset & candidates (pure) -------------------------------------------------
@lru_cache(maxsize=1)
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATASET, usecols=["Name", "Rating", "Ingredients", "total_mins", "Image URL"])
    df = df.dropna(subset=["Name", "Ingredients", "total_mins"])
    df = df[df["total_mins"] > 0]
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce").fillna(0.0)
    return df.reset_index(drop=True)


def find_candidates(fridge: list[str], time_budget: int, n: int = 12,
                    min_coverage: float = 0.5, cuisine_hint: str | None = None) -> list[dict]:
    """Instant pandas pass: time hard-filter (a COLUMN, not an LLM call) +
    coverage scoring; returns the top-n candidate dicts, unclassified.
    `cuisine_hint` nudges same-coverage candidates toward a requested cuisine
    (name keywords) so the pool actually CONTAINS matches to filter on."""
    fridge = [f for f in fridge if f and f.strip()]
    if not fridge:
        return []
    df = load_dataset()
    df = df[df["total_mins"] <= time_budget]

    rows = []
    for _, r in df.iterrows():
        # Skip components (a gravy, a vinegar) — we recommend dinners.
        # Parentheticals hide the head word ("Chicken Gravy (Reduced-Fat)").
        clean_name = re.sub(r"\([^)]*\)", " ", str(r["Name"]).lower()).strip()
        name_head = clean_name.split()[-1] if clean_name else ""
        if name_head in COMPONENT_HEADS:
            continue
        cov = coverage(r["Ingredients"], fridge)
        # Require at least ONE actual fridge item — otherwise all-staple recipes
        # (matzah, plain gravy) score 1.0 while using nothing of the user's food.
        if cov["score"] >= min_coverage and cov["matched"]:
            rows.append({
                "name": r["Name"], "rating": float(r["Rating"]),
                "total_mins": int(r["total_mins"]), "ingredients": r["Ingredients"],
                "image_url": r.get("Image URL", ""),
                "coverage": round(cov["score"], 3),
                "matched": cov["matched"], "missing": cov["missing"],
                "hinted": _name_hint_match(r["Name"], cuisine_hint),
            })
    # Rank: coverage (+ a nudge toward the requested cuisine), then HOW MUCH of
    # the fridge the recipe actually uses, then dataset rating.
    rows.sort(key=lambda x: (-(x["coverage"] + (0.15 if x["hinted"] else 0.0)),
                             -len(x["matched"]), -x["rating"]))
    return rows[:n]


def discover_candidates(time_budget: int, n: int = 16,
                        cuisine_hint: str | None = None,
                        rng: random.Random | None = None) -> list[dict]:
    """Browse-by-mood: candidates with NO fridge constraint. Time filter +
    component/ingredient-count guards still apply; hinted names float up hard
    when a cuisine is requested; otherwise rating + jitter for variety."""
    rng = rng or random.Random()
    df = load_dataset()
    df = df[df["total_mins"] <= time_budget]

    rows = []
    for _, r in df.iterrows():
        clean_name = re.sub(r"\([^)]*\)", " ", str(r["Name"]).lower()).strip()
        name_head = clean_name.split()[-1] if clean_name else ""
        if name_head in COMPONENT_HEADS:
            continue
        if str(r["Ingredients"]).count("|") + 1 < 4:  # condiment guard
            continue
        hinted = _name_hint_match(r["Name"], cuisine_hint)
        score = (10.0 if hinted else 0.0) + float(r["Rating"]) + rng.random() * 2.0
        rows.append(({
            "name": r["Name"], "rating": float(r["Rating"]),
            "total_mins": int(r["total_mins"]), "ingredients": r["Ingredients"],
            "image_url": r.get("Image URL", ""),
            "coverage": 0.0, "matched": [], "missing": [],
            "hinted": hinted, "discover": True,
        }, score))
    rows.sort(key=lambda x: -x[1])
    return [r for r, _ in rows[:n]]


# -- Classification cache ---------------------------------------------------------
class ClassifyCache:
    """JSON memo for classifications, keyed by recipe name. Schema-versioned:
    a format change discards the old cache instead of poisoning it."""

    def __init__(self, path: str | Path = CACHE_PATH):
        self.path = Path(path)
        self._data = {"version": CACHE_VERSION, "entries": {}}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if loaded.get("version") == CACHE_VERSION:
                    self._data = loaded
            except Exception:
                pass  # corrupt cache -> start fresh

    def get(self, name: str) -> dict | None:
        return self._data["entries"].get(name)

    def put(self, name: str, result: dict) -> None:
        self._data["entries"][name] = result
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")

    def __len__(self) -> int:
        return len(self._data["entries"])


def _default_classify(name: str, ingredients: str) -> dict:
    """Real classification via the Layer-2-augmented Ollama path (gate 0.50)."""
    from main import classify_recipe_with_reference
    out = classify_recipe_with_reference(name, ingredients, include_meal_type=True)
    ref = out.get("_reference")
    return {
        "cuisine": out.get("cuisine", ""), "complexity": out.get("complexity", ""),
        "vibe": out.get("vibe", ""), "meal_type": out.get("meal_type", ""),
        "chef_note": out.get("chef_note", ""),
        "reference": (ref or {}).get("concept", ""),
    }


# -- Recommendation (orchestrator) -------------------------------------------------
# Weakest preference relaxed first. meal_type relaxes LAST — recommending
# dessert to someone who asked for breakfast is the least acceptable swap, so
# it only happens when literally nothing else survives (and it's tagged).
RELAX_ORDER = ["vibe", "complexity", "cuisine", "meal_type"]


def recommend(fridge: list[str], time_budget: int, specs: dict,
              history: list[dict] | None = None, n: int = 3,
              n_candidates: int = 12, progress_cb=None,
              classify_fn=None, cache: ClassifyCache | None = None,
              variety: float = 0.25, rng: random.Random | None = None,
              favorites: list[dict] | None = None) -> list[dict]:
    """fridge + time + specs (+history +favorites) -> up to n recommendation cards.

    specs: {"cuisine": ..., "complexity": ..., "vibe": ...} — "Any" = wildcard.
    history: past picks [{"name", "cuisine", "vibe"}, ...] -> affinity boost,
    AND rotation: already-picked recipes are excluded (a curator doesn't
    recommend what you just cooked).
    favorites: saved favorites — a stronger taste signal. They boost similar
    recipes ("similar to your favorite X") but are NOT rotated out: something
    you love is allowed to come back.
    EMPTY fridge = discover mode ("browse by mood"): no ingredient constraint;
    candidates come from the whole time-filtered pool, biased toward the
    requested cuisine's name keywords.
    variety: quality-biased jitter (0 = fully deterministic, for tests). Jitter
    shuffles WITHIN a spec-match tier — a relaxed card can never jump ahead of
    a full match.
    classify_fn(name, ingredients) -> labels dict; injectable so the
    filtering/relaxation logic is testable without Ollama.
    """
    cuisine_req = specs.get("cuisine") if specs.get("cuisine") not in (None, "", "Any") else None
    fridge = [f for f in (fridge or []) if f and f.strip()]

    if fridge:
        # A specific cuisine needs a wider pool — 12 ingredient-ranked
        # candidates often contain ZERO of the requested cuisine, and then
        # everything silently relaxes to other cuisines.
        pool_n = max(n_candidates, 24) if cuisine_req else n_candidates
        candidates = find_candidates(fridge, time_budget, n=pool_n,
                                     cuisine_hint=cuisine_req)
    else:
        candidates = discover_candidates(time_budget, n=max(n_candidates, 16),
                                         cuisine_hint=cuisine_req, rng=rng)

    # Rotation: drop what the user already picked. Favorites are NOT excluded.
    past_names = {h.get("name") for h in (history or [])}
    candidates = [c for c in candidates if c["name"] not in past_names]
    if not candidates:
        return []

    if classify_fn is None:
        classify_fn = _default_classify
    if cache is None:
        # NOTE: must be an explicit None-check. `cache or ClassifyCache()` is a
        # trap — ClassifyCache defines __len__, so an EMPTY cache is falsy and
        # `or` silently swaps in the default production cache. That exact bug
        # let the eval suite's fake "test" labels poison the real cache
        # (eureka #37).
        cache = ClassifyCache()

    # Classify every candidate (cache first) — specs must FILTER real labels.
    for i, c in enumerate(candidates):
        if progress_cb:
            progress_cb(i, len(candidates), c["name"])
        labels = cache.get(c["name"])
        if labels is None:
            labels = classify_fn(c["name"], c["ingredients"])
            cache.put(c["name"], labels)
        c.update(labels)

    # Semantic component filter (the durable fix for name-heuristic whack-a-mole):
    # the classifier labels sauces/dips/condiments meal_type="component" — a
    # garlic sauce (Toum) or a pizza dip is never a meal, so it never becomes a
    # card, regardless of what its NAME looks like.
    candidates = [c for c in candidates
                  if str(c.get("meal_type", "")).strip().lower() != "component"]
    if not candidates:
        return []

    # Spec matching + relaxation: tier k = specs still enforced after relaxing
    # the first k fields of RELAX_ORDER. Lower tier = better match.
    # Label comparison is case-insensitive — the model sometimes returns
    # "Adventurous" for vocab "adventurous", which must still count as a match.
    requested = {d: v for d, v in specs.items() if v and v != "Any"}

    def _eq(a, b) -> bool:
        return str(a or "").strip().lower() == str(b or "").strip().lower()

    def tier(card: dict) -> int:
        for k in range(len(RELAX_ORDER) + 1):
            relaxed = set(RELAX_ORDER[:k])
            if all(_eq(card.get(d, ""), v) for d, v in requested.items() if d not in relaxed):
                return k
        return len(RELAX_ORDER)

    # Affinity: boost cards matching the cuisines/vibes of past picks and
    # (more strongly) saved favorites — the taste profile.
    def _vals(items, key):
        return {str(h.get(key) or "").strip().lower() for h in (items or [])} - {""}

    past_cuisines, past_vibes = _vals(history, "cuisine"), _vals(history, "vibe")
    fav_cuisines, fav_vibes = _vals(favorites, "cuisine"), _vals(favorites, "vibe")

    def _src(items, key, value):
        return next((h["name"] for h in (items or [])
                     if _eq(h.get(key), value) and h.get("name")), "")

    for c in candidates:
        c["tier"] = tier(c)
        c["relaxed_fields"] = [d for d in RELAX_ORDER[:c["tier"]]
                               if d in requested and not _eq(c.get(d, ""), requested[d])]
        boost, notes = 0.0, []
        cui = str(c.get("cuisine") or "").strip().lower()
        vib = str(c.get("vibe") or "").strip().lower()
        if cui in fav_cuisines:
            boost += 0.08
            src = _src(favorites, "cuisine", cui)
            notes.append(f"similar to your favorite {src}" if src else "matches a favorite cuisine")
        elif cui in past_cuisines:
            boost += 0.05
            src = _src(history, "cuisine", cui)
            notes.append(f"because you cooked {src}" if src else "matches your past cuisine")
        if vib in fav_vibes:
            boost += 0.05
        elif vib in past_vibes:
            boost += 0.03
        c["affinity"] = boost
        c["affinity_note"] = "; ".join(notes)

    # Rank with quality-biased jitter: within each tier, add a small random
    # bump so repeat queries surface fresh options — but a tier-1 (relaxed)
    # card can never outrank a tier-0 (full-match) card.
    rng = rng or random.Random()
    candidates.sort(key=lambda c: (
        c["tier"],
        -(c["coverage"] + c["affinity"] + c["rating"] / 10.0
          + (rng.random() * variety if variety > 0 else 0.0)),
    ))
    return candidates[:n]


if __name__ == "__main__":
    # Smoke: LLM-free candidate pass, then (if Ollama is up) a full recommend.
    fridge = ["chicken breast", "rice", "garlic", "lemon", "yogurt"]
    cands = find_candidates(fridge, time_budget=45)
    print(f"Candidates (time<=45, coverage>=0.5): {len(cands)}")
    for c in cands[:5]:
        print(f"  {c['coverage']:.2f}  {c['total_mins']:>3}min  {c['rating']:.1f}*  {c['name'][:50]}")
    print("\nFull recommend (classifies via Ollama)...")
    cards = recommend(fridge, 45, {"cuisine": "Any", "complexity": "Any", "vibe": "Any"},
                      progress_cb=lambda i, t, nm: print(f"  [{i+1}/{t}] {nm[:40]}"))
    for c in cards:
        print(f"\n-> {c['name']}  ({c['cuisine']}/{c['complexity']}/{c['vibe']}, "
              f"{c['total_mins']}min, cov {c['coverage']:.2f}, tier {c['tier']})")
        print(f"   needs: {', '.join(c['missing'][:3]) or 'nothing'}")
