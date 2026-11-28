"""
Week 1 — Recipe Theme Classifier (Aritzia "Everyday Luxury" Sous Chef)

The LLM plays two roles in a single call:
  1. CLASSIFY — read the recipe name + ingredients and pick one value from
                each closed vocabulary (cuisine, complexity, vibe).
  2. ENRICH   — write a short "chef's note" in the voice of a trendy sous
                chef for an Aritzia-style fashion brand whose operating
                philosophy is "everyday luxury."

This is the foundation layer for a larger HelloFresh-style themed menu
curator (Weeks 6+). Once recipes are tagged, future weeks can filter and
rotate themed weekly menus.

Run with:
    uv run python main.py                # classify the hardcoded sample
    uv run python main.py --eval         # run the 20-recipe evaluation
(Ollama must be running and gemma2:2b must be pulled.)
"""

import argparse
import json
import sys

import ollama


# --- Controlled vocabularies --------------------------------------------------
# Keeping these in one place so the prompt, the validator, and any future
# downstream consumer (e.g. the Week 6 recommender) share one source of truth.
CUISINE_VALUES = [
    "American",
    "Italian",
    "Mexican",
    "French",
    "Chinese",
    "Greek",
    "Thai",
    "Japanese",
    "Korean",
    "Portuguese",
    "Indian",
    "Middle Eastern",
    "Filipino",
    "Other",
]
COMPLEXITY_VALUES = ["Easy", "Intermediate", "Advanced"]
VIBE_VALUES = ["healthy", "cheat day", "adventurous"]
# Meal type (app-level, Tier 1): 3-way vocab chosen over breakfast/lunch/dinner
# because the lunch/dinner boundary barely exists in recipe data and splitting
# it broke easy cases in the spot-check (pancakes -> "dessert" under the 4-way
# vocab; 6/6 correct under this one). "main" covers lunch AND dinner.
# UNMEASURED for now — requested only when include_meal_type=True (the app
# path); the measured adapter evals never see it. Gold labels = Week 8.
# "component" (added Week 8): sauces/dips/condiments that are NOT a standalone
# meal (toum, gravy, pizza dip). The curator always filters these out — the
# durable fix for the name-heuristic whack-a-mole (Toum, "Pepperoni Pizza Dip").
MEAL_TYPE_VALUES = ["breakfast", "main", "dessert", "component"]

MODEL_NAME = "gemma2:2b"
# The v4 LoRA adapter, served via Ollama (llama.cpp GGUF conversion of the PEFT
# adapter). Trained on the 5-field target so it emits ALL FOUR dimensions +
# chef_note natively (meal_type included — no hybrid base call needed). On the
# 125-recipe gold (scripts/eval_v4.py) it holds cuisine/complexity and beats v3
# on vibe (76 vs 73), with meal_type 91% and breakfast 44->84% (eureka #42).
ADAPTER_MODEL = "recipe-classifier-v4"


def classify_meal_type(recipe_name: str, ingredients: str, model: str = MODEL_NAME) -> str:
    """meal_type only, from the base model (the adapter wasn't trained on it)."""
    prompt = (f"Recipe: {recipe_name}\nIngredients: {ingredients}\n\n"
              f'Return JSON {{"meal_type": one of {MEAL_TYPE_VALUES}}}. '
              "breakfast=morning food incl. savory egg dishes; main=lunch/dinner; "
              "dessert=sweets; component=a sauce/dip/condiment that is not a meal.")
    try:
        r = ollama.generate(model=model, prompt=prompt, format="json",
                            options={"temperature": 0})
        return str(json.loads(r.response).get("meal_type", "")).strip().lower()
    except Exception:
        return ""


# --- Persona ------------------------------------------------------------------
# The Aritzia trendy sous chef voice. Everything we do is filtered through
# "everyday luxury." This persona shapes:
#   1. How chef_note reads (the part the persona is most visible in)
#   2. How borderline classifications get decided (a chef has opinions —
#      a fast-food-style burger gets read as "cheat day" because of it)
SYSTEM_PROMPT = """You are the head sous chef for the in-house menu of a trendy fashion brand — think Aritzia. Your operating philosophy is "everyday luxury": food that feels considered and elevated but is grounded in real life. You write with restraint, confidence, and a light editorial polish — never gushing, never beige.

Your job is to classify recipes for the brand's recipe library. You always pick exactly one value per controlled-vocabulary field (no inventing new categories) and add a short chef's note that captures the dish through the everyday-luxury lens.

Respond only with the requested JSON object — no preamble, no commentary outside the chef_note."""


# --- Prompt builder -----------------------------------------------------------
def build_prompt(recipe_name: str, ingredients: str, include_meal_type: bool = False) -> str:
    """Build the per-recipe user prompt.

    include_meal_type=False is the MEASURED shape (Weeks 1-6 evals + the v3
    adapter were built against exactly this prompt — do not change it). The app
    passes True to additionally request the unmeasured meal_type field.
    """
    meal_field = ""
    if include_meal_type:
        meal_field = f"""
5. "meal_type" — pick exactly one of: {", ".join(MEAL_TYPE_VALUES)}
   - "breakfast" = food eaten in the MORNING. This INCLUDES savory breakfast:
     egg dishes (omelettes, frittatas, quiche, shakshuka, huevos rancheros,
     eggs benedict, breakfast casseroles), breakfast burritos/quesadillas/
     sandwiches, hash browns and corned-beef hash, grits, and congee — plus
     pancakes, waffles, French toast, oatmeal, granola, muffins, avocado toast,
     and cinnamon rolls. Choose breakfast for a classic breakfast dish even when
     it is savory or hearty — do NOT default to "main" for egg or brunch dishes.
   - "main" = a lunch or dinner dish NOT typically eaten at breakfast
     (dinner mains, hearty salads, soups, sandwiches, pasta, roasts, stir-fries).
   - "dessert" = sweets and baked treats (cookies, cakes, pies, ice cream, custards, pastries).
   - "component" = NOT a standalone meal: a sauce, dip, condiment, dressing,
     spice blend, dough, or side component (garlic sauce/toum, gravy, pizza dip,
     salsa, frosting, pie crust). If nobody would serve it alone as a meal, it
     is a component.
"""
    field_count = "five" if include_meal_type else "four"
    return f"""Classify the recipe below.

RECIPE NAME: {recipe_name}

INGREDIENTS:
{ingredients}

Return a JSON object with EXACTLY these {field_count} fields:

1. "cuisine" — pick exactly one of: {", ".join(CUISINE_VALUES)}
2. "complexity" — pick exactly one of: {", ".join(COMPLEXITY_VALUES)}
   - "Easy" = weeknight-friendly, simple techniques (boiling, basic sauté, sheet pan).
   - "Intermediate" = needs some technique or timing (risotto, braising, dough work).
   - "Advanced" = serious chef skills (multiple components, precise temps, fermentation).
   - Judge by TECHNIQUE, not by number of ingredients or total time.
3. "vibe" — pick exactly one of: {", ".join(VIBE_VALUES)}
   - "healthy" = light, vegetable-forward, lean protein, clean ingredients, low added sugar.
     Examples: kale Caesar with grilled chicken, lemon-herb baked salmon, lentil soup, quinoa bowl.
   - "cheat day" = indulgent, rich, comfort food. Butter, cheese, fried things, sugar, heavy carbs.
     Examples: mac and cheese, brownie sundae, fettuccine alfredo, deep-dish pizza, fried chicken.
   - "adventurous" = unusual ingredients or techniques most home cooks would not attempt.
     Examples: sea urchin pasta, beef tongue tacos, kimchi pancakes, duck confit, fermented black bean stew.
   You MUST use all three values across a varied set of recipes. Do NOT default
   to "cheat day" — a roasted vegetable side dish is "healthy", not "cheat day".
4. "chef_note" — 1-2 sentences in your everyday-luxury voice describing this dish. Editorial polish, not marketing fluff. No emoji.
{meal_field}
Do NOT invent new values for any field. If a recipe seems to fit none of the cuisines on the list, pick the closest match anyway.
"""


# --- Single-recipe classification (zero-shot) ---------------------------------
def classify_recipe(recipe_name: str, ingredients: str) -> dict:
    """Run one zero-shot classification call and return the parsed JSON dict."""
    user_prompt = build_prompt(recipe_name, ingredients)
    result = ollama.generate(
        model=MODEL_NAME,
        prompt=user_prompt,
        system=SYSTEM_PROMPT,
        format="json",
    )
    return json.loads(result.response)


# --- Static few-shot classification (Week 4, v2) ------------------------------
# Hand-picked, hand-labeled examples spanning the vocabulary. These are generic
# dishes chosen by hand - NOT drawn from the 15 golden eval recipes - so there
# is no leakage into the Week 4 comparison.
STATIC_FEWSHOT_EXAMPLES = [
    {"name": "Spaghetti Carbonara", "cuisine": "Italian", "complexity": "Intermediate", "vibe": "cheat day"},
    {"name": "Greek Salad", "cuisine": "Greek", "complexity": "Easy", "vibe": "healthy"},
    {"name": "Beef Wellington", "cuisine": "French", "complexity": "Advanced", "vibe": "cheat day"},
    {"name": "Kale and Quinoa Power Bowl", "cuisine": "American", "complexity": "Easy", "vibe": "healthy"},
    {"name": "Pad Thai", "cuisine": "Thai", "complexity": "Intermediate", "vibe": "cheat day"},
]


def build_fewshot_prompt(recipe_name: str, ingredients: str) -> str:
    """Prepend a fixed set of hand-labeled examples to the base prompt."""
    base = build_prompt(recipe_name, ingredients)
    lines = ["Here are reference classifications for some example dishes:"]
    for ex in STATIC_FEWSHOT_EXAMPLES:
        lines.append(
            f"- {ex['name']}: cuisine={ex['cuisine']}, "
            f"complexity={ex['complexity']}, vibe={ex['vibe']}"
        )
    return "\n".join(lines) + "\n\n" + base


def classify_recipe_fewshot(recipe_name: str, ingredients: str) -> dict:
    """v2: classification with static hand-picked few-shot examples."""
    user_prompt = build_fewshot_prompt(recipe_name, ingredients)
    result = ollama.generate(
        model=MODEL_NAME,
        prompt=user_prompt,
        system=SYSTEM_PROMPT,
        format="json",
    )
    return json.loads(result.response)


# --- Retrieval-augmented classification (Week 3) ------------------------------
def build_retrieval_prompt(recipe_name: str, ingredients: str, examples: list[dict]) -> str:
    """
    Build a few-shot prompt: prepend retrieved similar recipes (with their
    labels) as in-context examples, then ask for the new classification.

    The retrieved examples are guidance, NOT ground truth — the prompt tells
    the model to use them as reference but classify the new recipe on its
    own merits.
    """
    base = build_prompt(recipe_name, ingredients)
    if not examples:
        return base

    lines = ["Here are some SIMILAR recipes that were previously classified.",
             "Use them as reference for consistency, but classify the new recipe on its own merits.\n"]
    for ex in examples:
        lines.append(
            f"- {ex['name']}: cuisine={ex['cuisine']}, "
            f"complexity={ex['complexity']}, vibe={ex['vibe']}"
        )
    examples_block = "\n".join(lines)
    return f"{examples_block}\n\n{base}"


def classify_recipe_with_retrieval(
    recipe_name: str,
    ingredients: str,
    store=None,
    n_results: int = 3,
) -> dict:
    """
    Retrieval-augmented classification: embed the query recipe, retrieve N
    similar labeled recipes from the vector store, inject them as few-shot
    examples, then classify. Falls back to zero-shot if the store is empty.

    `store` is an optional RecipeVectorStore; if None, one is created lazily.
    """
    if store is None:
        from retrieval.vector_store import RecipeVectorStore
        store = RecipeVectorStore()

    examples = store.query(recipe_name, ingredients, n_results=n_results)
    user_prompt = build_retrieval_prompt(recipe_name, ingredients, examples)
    result = ollama.generate(
        model=MODEL_NAME,
        prompt=user_prompt,
        system=SYSTEM_PROMPT,
        format="json",
    )
    output = json.loads(result.response)
    # Attach what was retrieved so callers can inspect / compare.
    output["_retrieved"] = examples
    return output


# --- Reference-augmented classification (Week 6, Layer 2) ---------------------
# Unlike Week 3 retrieval (which injected whole labeled RECIPES as few-shot
# examples and HURT accuracy in Week 4 — the model copied labels), Layer 2
# injects a factual DEFINITION (a technique or exotic-ingredient reference chunk)
# for the model to REASON WITH. A similarity gate means most everyday recipes get
# nothing injected (falling back to the plain path), so only genuine edge cases —
# a soufflé, an offal dish — receive the world-knowledge the model lacks.
def format_reference_block(chunk: dict, max_chars: int = 600) -> str:
    """Render a retrieved reference chunk as a delimited knowledge block."""
    text = (chunk.get("text") or "").strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " ..."
    signal = chunk.get("target_signal", "")
    concept = chunk.get("concept", "")
    category = chunk.get("category", "")
    hint = f" Dishes built on this typically read as **{signal}**." if signal else ""
    return (
        "REFERENCE KNOWLEDGE (background to inform your reasoning — do NOT copy it "
        "blindly; decide whether it actually applies to THIS recipe):\n"
        f"- {concept} ({category}).{hint}\n"
        f"  {text}\n"
    )


def build_reference_prompt(recipe_name: str, ingredients: str, chunk: dict | None,
                           include_meal_type: bool = False) -> str:
    """Base prompt, optionally prefixed with one retrieved reference chunk."""
    base = build_prompt(recipe_name, ingredients, include_meal_type=include_meal_type)
    if not chunk:
        return base
    return f"{format_reference_block(chunk)}\n{base}"


def classify_recipe_with_reference(
    recipe_name: str,
    ingredients: str,
    store=None,
    threshold: float = 0.50,
    include_meal_type: bool = False,
    model: str = MODEL_NAME,
) -> dict:
    """
    Layer-2 reference-augmented classification (Ollama demo/CLI/app path).

    Embed name+ingredients, gate-retrieve the single best reference chunk, and if
    it clears `threshold`, inject its definition into the prompt before
    classifying; otherwise classify exactly as the plain zero-shot path (safe
    fallback). Attaches `_reference` (the injected chunk or None) so callers /
    the Streamlit app can show what was used.

    `store` is an optional ReferenceStore; if None, one is created lazily (and
    ingested if empty).
    """
    if store is None:
        from retrieval.reference_store import ReferenceStore
        store = ReferenceStore()
        if store.count() == 0:
            store.ingest(force=True)

    chunk = store.retrieve(recipe_name, ingredients, threshold=threshold)
    user_prompt = build_reference_prompt(recipe_name, ingredients, chunk,
                                         include_meal_type=include_meal_type)
    result = ollama.generate(
        model=model,
        prompt=user_prompt,
        system=SYSTEM_PROMPT,
        format="json",
    )
    output = json.loads(result.response)
    output["_reference"] = chunk  # None when nothing cleared the gate
    return output


# --- Validation ---------------------------------------------------------------
def validate_output(output: dict) -> dict:
    """
    Return a small report on which fields are present and which enum values
    landed in the controlled vocabulary. Does NOT mutate the output —
    out-of-vocab values are kept so the evaluation can count drift.
    """
    report = {
        "has_all_fields": all(k in output for k in ("cuisine", "complexity", "vibe", "chef_note")),
        "cuisine_in_vocab": output.get("cuisine") in CUISINE_VALUES,
        "complexity_in_vocab": output.get("complexity") in COMPLEXITY_VALUES,
        "vibe_in_vocab": output.get("vibe") in VIBE_VALUES,
        "chef_note_present": bool(output.get("chef_note", "").strip()),
    }
    # meal_type is opt-in (only the app path requests it); validate it on the
    # same footing as the other enums, but only when it was actually asked for.
    if "meal_type" in output:
        report["meal_type_in_vocab"] = output.get("meal_type") in MEAL_TYPE_VALUES
    return report


# --- Hardcoded sample (the smoke-test path) -----------------------------------
SAMPLE_RECIPE = {
    "name": "Chicken Souvlaki with Tzatziki Sauce",
    "ingredients": (
        "1/4 cup olive oil | 2 cloves garlic, minced | 2 tablespoons lemon juice | "
        "1 teaspoon dried oregano | 1/2 teaspoon salt | 1 1/2 pounds skinless, boneless "
        "chicken breast halves - cut into bite-sized pieces | 1 cup plain Greek yogurt | "
        "1/2 cucumber, grated and drained | 1 tablespoon chopped fresh dill | "
        "1 tablespoon lemon juice | 1 clove garlic, minced | salt and pepper to taste"
    ),
}


def run_smoke_test() -> None:
    """Classify the single hardcoded sample recipe and print the result."""
    print(f"Classifying: {SAMPLE_RECIPE['name']}")
    print(f"Using model: {MODEL_NAME}")
    print()

    output = classify_recipe(SAMPLE_RECIPE["name"], SAMPLE_RECIPE["ingredients"])
    report = validate_output(output)

    print("=== Classification ===")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    print()
    print("=== Validation ===")
    for k, v in report.items():
        marker = "OK" if v else "MISS"
        print(f"  [{marker}] {k}: {v}")


def run_retrieval_demo() -> None:
    """
    Week 3 pipeline demo: classify the sample recipe with retrieval, and show
    zero-shot vs retrieval side by side so the difference is visible.
    """
    from retrieval.vector_store import RecipeVectorStore

    store = RecipeVectorStore()
    if store.count() == 0:
        print("Vector store is empty. Seed it first:")
        print("  uv run python -m retrieval.seed_store --num 50")
        return

    name = SAMPLE_RECIPE["name"]
    ingredients = SAMPLE_RECIPE["ingredients"]
    print(f"Classifying: {name}")
    print(f"Store holds {store.count()} labeled recipes.\n")

    print("--- Retrieved neighbors ---")
    neighbors = store.query(name, ingredients, n_results=3)
    for ex in neighbors:
        print(f"  {ex['distance']:.3f}  {ex['name']} "
              f"({ex['cuisine']}/{ex['complexity']}/{ex['vibe']})")
    print()

    zero = classify_recipe(name, ingredients)
    rag = classify_recipe_with_retrieval(name, ingredients, store=store)
    rag_clean = {k: v for k, v in rag.items() if k != "_retrieved"}

    print("--- Zero-shot ---")
    print(json.dumps(zero, indent=2, ensure_ascii=False))
    print("\n--- Retrieval-augmented ---")
    print(json.dumps(rag_clean, indent=2, ensure_ascii=False))


def run_reference_demo() -> None:
    """
    Week 6 Layer-2 demo: classify an edge-case dish and a plain dish, showing
    what reference chunk (if any) got injected. Makes the gate visible.
    """
    from retrieval.reference_store import ReferenceStore

    store = ReferenceStore()
    if store.count() == 0:
        print("Reference store empty — building it...")
        store.ingest(force=True)
    print(f"Reference store holds {store.count()} chunks.\n")

    demos = [
        ("Chocolate Souffle Torte", "dark chocolate | eggs | sugar | butter | flour"),
        ("Classic Grilled Cheese", "bread | cheddar cheese | butter"),
    ]
    for name, ings in demos:
        out = classify_recipe_with_reference(name, ings, store=store)
        ref = out.pop("_reference", None)
        tag = (f"INJECTED [{ref['category']}] {ref['concept']} "
               f"(sim {ref['similarity']:.3f}, signals {ref['target_signal']})"
               if ref else "no reference injected (below gate)")
        print(f"--- {name} ---")
        print(f"  reference: {tag}")
        print(f"  -> {out.get('cuisine')}/{out.get('complexity')}/{out.get('vibe')}")
        print()


# --- Entry point --------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Recipe classifier (Weeks 1-6)")
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run the 20-recipe Week 1 evaluation harness.",
    )
    parser.add_argument(
        "--retrieval",
        action="store_true",
        help="Run the Week 3 retrieval-augmented pipeline demo (zero-shot vs RAG).",
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Run the Week 6 Layer-2 reference-augmented demo (gated injection).",
    )
    args = parser.parse_args()

    if args.eval:
        # Delegate to the separate eval module so this file stays focused.
        from eval_week1 import run_evaluation

        run_evaluation()
    elif args.retrieval:
        run_retrieval_demo()
    elif args.reference:
        run_reference_demo()
    else:
        run_smoke_test()
    return 0


if __name__ == "__main__":
    sys.exit(main())
