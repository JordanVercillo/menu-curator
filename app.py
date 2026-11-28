"""
Menu Curator — Streamlit app (Weeks 1–8: classifier → curator → multimodal → capstone)

Three tabs:
  1. 🥘 "What's for dinner?" — THE PRODUCT (the Week-1 vision): enter what's in
     your fridge and what you're feeling (time / complexity / cuisine / vibe /
     meal); the curator retrieves real recipes from the 13k dataset by ingredient
     coverage, hard-filters by the time COLUMN, classifies the top candidates
     (v4 adapter + Layer-2, memoized to .cache/), spec-filters on the real labels
     with graceful relaxation, and shows 3 cards personalized by your past picks.
  2. 📷 "Photo input" — Week 7 multimodal: photograph a grocery receipt,
     qwen2.5vl:7b extracts a clean ingredient list, you fix any misreads in the
     EDITABLE list, then the same curator finds you dinner.
  3. 🔍 "Classify a recipe" — the transparency/showcase surface: a searchable
     picker over the 10.3k recipes with directions, the Layer-1/Layer-2
     reasoning expander, a base-vs-v4 Compare view, and the recipe's real
     method restyled in the persona voice.

Run (in your own terminal, so it keeps running):
    uv run streamlit run app.py
Requires Ollama running with gemma2:2b pulled.

NOTE — the app serves the fine-tuned adapter (recipe-classifier-v4) via Ollama:
all four dimensions + meal_type + chef_note in ONE call (built by
scripts/build_adapter_gguf.sh; get_classify_model() falls back to base gemma2:2b
if it isn't built). Measured on the 125-recipe eval (eval_v4.py): cuisine 82 /
complexity 68 / vibe 76 / meal_type 91 / breakfast 84.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import ollama
import streamlit as st

from curator import ClassifyCache, recommend
from vision import ExtractionError, extract_ingredients_from_image
from main import (
    ADAPTER_MODEL, COMPLEXITY_VALUES, CUISINE_VALUES, MODEL_NAME, SYSTEM_PROMPT,
    VIBE_VALUES, build_reference_prompt, classify_recipe_with_reference,
)
from retrieval.reference_store import ReferenceStore
from recipes import get_recipe, recipe_names
from directions import DirectionsCache

GATE_RECOMMEND = 0.50  # calibrated zero-degradation gate; recommendations always use it
SKILL_GATE = 0.25      # Layer-1 floor: below this the history matches no profile
PROFILE_PATH = Path(".cache/user_profile.json")  # persists history + picks across sessions
DEMO_SOUFFLE = "The Best Chocolate Souffle Torte"  # Classify-tab default (Layer-2 -> Advanced)

# Reference "skill" profiles (Layer 1). Mirrors the Week 6 notebook seed set.
SKILL_PROFILES = [
    {"id": "novice",
     "history": "scrambled eggs, grilled cheese, pasta with jar sauce, sheet-pan chicken, boxed brownies",
     "skill": "confident beginner",
     "notes": "Comfortable with basic oven and stovetop; no technique-heavy attempts yet."},
    {"id": "intermediate",
     "history": "risotto, braised short ribs, homemade pasta, pan sauces, roast chicken, stir fry",
     "skill": "intermediate",
     "notes": "Comfortable with timing, braising and dough; not yet into precision pastry."},
    {"id": "advanced",
     "history": "croissants, beef wellington, hollandaise, souffle, tempered chocolate, consomme",
     "skill": "advanced",
     "notes": "Comfortable with lamination, emulsification and precision temperature work."},
]

SKILL_RANK = {"confident beginner": 1, "intermediate": 2, "advanced": 3}
COMPLEXITY_RANK = {"Easy": 1, "Intermediate": 2, "Advanced": 3}


# ---------------------------------------------------------------- resources ----
@st.cache_resource(show_spinner="Loading reference store…")
def get_store() -> ReferenceStore:
    store = ReferenceStore()
    if store.count() == 0:
        store.ingest(force=True)
    return store


@st.cache_resource(show_spinner=False)
def get_profile_embeddings() -> np.ndarray:
    """Embed the skill profiles ONCE, reusing the store's already-loaded model."""
    vecs = np.array(get_store().embed([p["history"] for p in SKILL_PROFILES]))
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


@st.cache_resource(show_spinner=False)
def get_cache() -> ClassifyCache:
    return ClassifyCache()


@st.cache_resource(show_spinner=False)
def get_classify_model() -> str:
    """Serve the v4 adapter if it's been built into Ollama, else base gemma2:2b.
    Keeps the app portable — a fresh clone works before `scripts/build_adapter_gguf.sh`."""
    try:
        if any(ADAPTER_MODEL in m.model for m in ollama.list().models):
            return ADAPTER_MODEL
    except Exception:
        pass
    return MODEL_NAME


@st.cache_resource(show_spinner=False)
def get_directions_cache() -> DirectionsCache:
    return DirectionsCache()


# ------------------------------------------------------------------ Layer 1 ----
def infer_skill(history: str) -> dict | None:
    """Nearest reference profile for the user's history; None if blank or too
    dissimilar (the same always-retrieve gate principle as Layer 2)."""
    history = (history or "").strip()
    if not history:
        return None
    q = np.array(get_store().embed([history])[0])
    q = q / np.linalg.norm(q)
    sims = get_profile_embeddings() @ q
    i = int(np.argmax(sims))
    if float(sims[i]) < SKILL_GATE:
        return None
    p = SKILL_PROFILES[i]
    return {"skill": p["skill"], "notes": p["notes"], "similarity": round(float(sims[i]), 3)}


def effective_history_text() -> str:
    """Sidebar history text + this session's picks — both feed Layer 1."""
    picks = ", ".join(m["name"] for m in st.session_state.get("past_meals", []))
    return f"{st.session_state.get('history_text', '')}, {picks}".strip(", ")


def readiness_note(complexity: str, profile: dict | None) -> str:
    if not profile:
        return "Add your cooking history in the sidebar for a personalised readiness read."
    c = COMPLEXITY_RANK.get(complexity, 2)
    s = SKILL_RANK.get(profile["skill"], 2)
    if c <= s:
        art = "an" if profile["skill"][0] in "aeiou" else "a"
        return f"Comfortably in your wheelhouse for {art} **{profile['skill']}** cook."
    if c == s + 1:
        return f"A good stretch — one notch above your usual **{profile['skill']}** range."
    return f"Ambitious — well beyond the typical **{profile['skill']}** comfort zone. Worth a careful read."


# ---------------------------------------------------------------- profile -----
def load_profile() -> None:
    """Seed session_state from disk ONCE per session (before widgets render).
    History, past meals AND favorites survive closing and reopening the app."""
    if st.session_state.get("_profile_loaded"):
        return
    st.session_state["_profile_loaded"] = True
    st.session_state.setdefault("past_meals", [])
    st.session_state.setdefault("favorites", [])
    if PROFILE_PATH.exists():
        try:
            saved = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
            st.session_state["past_meals"] = saved.get("past_meals", [])
            st.session_state["favorites"] = saved.get("favorites", [])
            st.session_state.setdefault("history_text", saved.get("history_text", ""))
        except Exception:
            pass  # corrupt profile -> start fresh


def save_profile() -> None:
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_PATH.write_text(json.dumps({
        "history_text": st.session_state.get("history_text", ""),
        "past_meals": st.session_state.get("past_meals", []),
        "favorites": st.session_state.get("favorites", []),
    }, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------ actions ----
def pick_meal(card: dict) -> None:
    """'I'll cook this' — past meals feed Layer 1, the affinity boost, and
    rotation (we won't recommend it again). Persisted to disk."""
    st.session_state.setdefault("past_meals", [])
    if card["name"] not in {m["name"] for m in st.session_state["past_meals"]}:
        st.session_state["past_meals"].append(
            {"name": card["name"], "cuisine": card.get("cuisine", ""), "vibe": card.get("vibe", "")}
        )
    save_profile()


def save_favorite(card: dict) -> None:
    """'⭐ Favorite' — a stronger, persistent taste signal: future
    recommendations boost recipes similar to your favorites."""
    st.session_state.setdefault("favorites", [])
    if card["name"] not in {f["name"] for f in st.session_state["favorites"]}:
        st.session_state["favorites"].append(
            {"name": card["name"], "cuisine": card.get("cuisine", ""),
             "complexity": card.get("complexity", ""), "vibe": card.get("vibe", "")}
        )
    save_profile()


# ------------------------------------------------------------------ UI shell ---
st.set_page_config(page_title="Menu Curator", page_icon="🍳", layout="centered")
st.title("🍳 Menu Curator")
st.caption(
    "Everyday-luxury dinner curation (Weeks 1–8). Served by the fine-tuned "
    "**recipe-classifier-v4** adapter — all four dimensions + meal_type in one "
    "call (falls back to base gemma2:2b if unbuilt) + Layer-2 reference retrieval."
)

load_profile()  # must run before the widgets that read these keys

with st.sidebar:
    st.header("Your profile")
    st.text_area(
        "Your cooking history",
        key="history_text",
        placeholder="e.g. risotto, roast chicken, homemade pasta, the occasional souffle…",
        height=130,
        help="Feeds Layer-1 skill inference. It never changes a recipe's labels.",
        on_change=save_profile,
    )
    if st.session_state.get("favorites"):
        st.markdown("**⭐ Favorites** (saved — recs lean toward these):")
        for f in st.session_state["favorites"]:
            st.markdown(f"- {f['name']} ({f['cuisine']}/{f['vibe']})")
        if st.button("Clear favorites"):
            st.session_state["favorites"] = []
            save_profile()
            st.rerun()
    if st.session_state.get("past_meals"):
        st.markdown("**Past meals** (saved — these rotate out of new recs):")
        for m in st.session_state["past_meals"]:
            st.markdown(f"- {m['name']} ({m['cuisine']}/{m['vibe']})")
        if st.button("Clear past meals"):
            st.session_state["past_meals"] = []
            save_profile()
            st.rerun()
    st.divider()
    gate2 = st.slider(
        "Layer-2 gate (Classify tab)", 0.30, 0.70, GATE_RECOMMEND, 0.01,
        help="Explore the injection threshold on the Classify tab. "
             "Recommendations always use the calibrated 0.50.",
    )

# ------------------------------------------------- shared recommendation ------
# Both the text (Tab 1) and photo (Tab 2) paths converge on these helpers, so
# the receipt path reuses the exact curator engine + card UI — a new entry
# point, zero recommendation-logic duplication.
MEAL_CHOICES = {"Any": "Any", "Breakfast": "breakfast",
                "Lunch or dinner": "main", "Dessert": "dessert"}


def preference_controls(key_prefix: str):
    """The time/complexity/cuisine/vibe/meal inputs shared by both recommend paths."""
    c1, c2 = st.columns(2)
    with c1:
        meal_label = st.selectbox("Which meal?", list(MEAL_CHOICES), key=f"{key_prefix}_meal")
        time_budget = st.select_slider(
            "How much time do you want to commit?", options=[15, 30, 45, 60, 90, 120],
            value=45, format_func=lambda m: f"{m} min", key=f"{key_prefix}_time")
        complexity = st.selectbox("How complex a meal?", ["Any"] + COMPLEXITY_VALUES,
                                  key=f"{key_prefix}_cx")
    with c2:
        cuisine = st.selectbox("What cuisine are you feeling?", ["Any"] + CUISINE_VALUES,
                               key=f"{key_prefix}_cui")
        vibe = st.selectbox("What's your vibe?", ["Any"] + VIBE_VALUES, key=f"{key_prefix}_vibe")
    return time_budget, {"cuisine": cuisine, "complexity": complexity, "vibe": vibe,
                         "meal_type": MEAL_CHOICES[meal_label]}


def _app_classify(name: str, ingredients: str) -> dict:
    # Use the v4 adapter (native meal_type + better labels, same speed as base;
    # falls back to base if unbuilt) so recommendations + the component filter
    # run on the fine-tuned classifier.
    def _once() -> dict:
        return classify_recipe_with_reference(name, ingredients, store=store,
                                              threshold=GATE_RECOMMEND, include_meal_type=True,
                                              model=get_classify_model())
    out = _once()
    # The v4 adapter intermittently drops the chef_note field under sampling
    # (concentrated on dessert/component classes) — it's the signature persona
    # output, so regenerate (up to 2x) if it's empty. No measured eval reads
    # chef_note, so this is app-only polish, and the result is cached once found.
    tries = 0
    while not out.get("chef_note") and tries < 2:
        tries += 1
        out = _once()
    ref = out.get("_reference")
    return {"cuisine": out.get("cuisine", ""), "complexity": out.get("complexity", ""),
            "vibe": out.get("vibe", ""), "meal_type": out.get("meal_type", ""),
            "chef_note": out.get("chef_note", ""), "reference": (ref or {}).get("concept", "")}


def run_recommendation(fridge, time_budget, specs, browse_mode=False):
    """Progress bar + classify top-N + recommend(). Returns (cards, error_str)."""
    prog = st.progress(0.0, text=("Browsing the library by your mood…" if browse_mode
                                  else "Matching against 12,690 recipes…"))

    def on_progress(i, total, name):
        prog.progress((i + 1) / total, text=f"Tasting candidate {i+1}/{total}: {name[:40]}")
    try:
        cards = recommend(fridge, time_budget, specs,
                          history=st.session_state.get("past_meals", []),
                          favorites=st.session_state.get("favorites", []),
                          progress_cb=on_progress, classify_fn=_app_classify, cache=get_cache())
    except Exception as e:
        prog.empty()
        return None, f"{type(e).__name__}: {e}"
    prog.empty()
    return cards, None


def _show_recommendation_error(err: str) -> None:
    """A missing recipe CSV is a data problem, not an Ollama problem: say which."""
    if err.startswith("FileNotFoundError"):
        st.error("The recipe library is missing. Put `All_Recipe_Web_Scraping_Dataset_Labeled.csv` "
                 f"in `data/` (columns in the README).\n\n`{err}`")
    else:
        st.error(f"Could not reach the classifier model.\n\n`{err}`\n\n"
                 "Is Ollama running? `ollama serve`, then `ollama pull gemma2:2b`.")


def render_recommendation_cards(cards, request, key_prefix: str):
    """The 3-card display shared by the dinner tab and the photo tab."""
    if cards == []:
        st.warning("Nothing fits — loosen the time budget or add a few more ingredients.")
        return
    if not cards:
        return
    profile = infer_skill(effective_history_text())
    st.subheader("Tonight's three")
    st.caption("Not feeling these? Ask again — the curator rotates fresh options.")
    n_full = sum(1 for c in cards if c.get("tier", 0) == 0)
    if n_full < len(cards):
        asked = ", ".join(f"{k}={v}" for k, v in request.items() if v != "Any")
        st.warning(f"Only **{n_full} of {len(cards)}** fully match your ask ({asked}). "
                   "The rest are the closest alternatives — each tagged with what differs.")
    for idx, card in enumerate(cards):
        with st.container(border=True):
            st.markdown(f"### {card['name']}")
            # Only chip the labels that are actually present — an empty field would
            # otherwise render as bare backticks on the card.
            chips = " · ".join(f"`{card[k]}`" for k in ("cuisine", "complexity", "vibe", "meal_type")
                               if card.get(k))
            st.markdown(f"⏱ {card['total_mins']} min · ⭐ {card['rating']:.1f}"
                        + (f" · {chips}" if chips else ""))
            if card.get("discover"):
                ings = [i.strip() for i in str(card["ingredients"]).split("|")][:6]
                st.markdown("🧺 Ingredients: " + ", ".join(ings)
                            + (" …" if str(card["ingredients"]).count("|") + 1 > 6 else ""))
            else:
                miss = card["missing"]
                st.markdown(
                    f"✓ Uses **{len(card['matched'])}** of your items ({', '.join(card['matched'])})"
                    + (f" — **needs {len(miss)} more:** {', '.join(miss[:4])}"
                       + (" …" if len(miss) > 4 else "") if miss else " — **you have everything.**"))
            if card.get("relaxed_fields"):
                diffs = ", ".join(f"{f} is {card.get(f)!r} not {request.get(f)!r}"
                                  for f in card["relaxed_fields"])
                st.caption(f"Closest match — {diffs}.")
            if card.get("affinity_note"):
                st.caption(f"💛 {card['affinity_note']}")
            if card.get("chef_note"):
                st.markdown(f"*{card['chef_note']}*")
            st.markdown(readiness_note(card.get("complexity", ""), profile))

            slug = f"{key_prefix}_{idx}_{card['name'][:16]}"
            b1, b2, b3 = st.columns([1, 1, 1])
            b1.button("I'll cook this", key=f"{slug}_pick",
                      on_click=pick_meal, args=(card,))
            b2.button("⭐ Favorite", key=f"{slug}_fav",
                      on_click=save_favorite, args=(card,))

            # "How to make it" — a recommendation without a method is only half the
            # product. Same enrichment as the Classify tab: the recipe's REAL dataset
            # directions restyled in the persona voice (gemma2:2b, polish-only), cached.
            # Rendered LAZILY behind a button: Streamlit executes expander bodies even
            # when collapsed, so eagerly styling all 3 cards would cost 3 model calls
            # per render that the user may never want.
            rec = get_recipe(card["name"])
            if rec:
                if b3.button("🍳 How to make it", key=f"{slug}_how"):
                    st.session_state[f"{slug}_show"] = True
                if st.session_state.get(f"{slug}_show"):
                    dc = get_directions_cache()
                    if dc.get(card["name"]) is None:
                        with st.spinner("Plating the method…"):
                            dc.styled_or_generate(card["name"], rec["directions"])
                    with st.expander("🍳 The everyday-luxury method", expanded=True):
                        st.markdown(dc.get(card["name"]) or rec["directions"])
            else:
                b3.caption("_method n/a_")


store = get_store()
tab_dinner, tab_photo, tab_classify = st.tabs(
    ["🥘 What's for dinner?", "📷 Photo input", "🔍 Classify a recipe"])


# ================================================================= TAB 1 =======
with tab_dinner:
    st.markdown("Tell me what you've got and what you're feeling — I'll find you three.")

    browse_mode = st.toggle(
        "🎲 Browse by mood — no ingredients in mind",
        help="Skip the fridge: explore the whole recipe library by time, "
             "complexity, cuisine and vibe. Favorites sharpen these picks.",
    )
    fridge_text = st.text_area(
        "What's in your fridge? (one ingredient per line or pipe-separated)",
        # Pantry default: this set reliably surfaces recipes that ship with
        # directions, so every card can show its method (only ~79% of the
        # recommendable pool has one).
        value="pasta | garlic | olive oil | parmesan | basil | tomato",
        height=90,
        disabled=browse_mode,
    )
    time_budget, specs = preference_controls("dinner")

    if st.button("Find my dinner", type="primary"):
        fridge = [] if browse_mode else [t.strip() for chunk in fridge_text.splitlines()
                                         for t in chunk.split("|") if t.strip()]
        if not fridge and not browse_mode:
            st.info("Add a few ingredients first — or flip on 🎲 Browse by mood.")
        else:
            cards, err = run_recommendation(fridge, time_budget, specs, browse_mode)
            if err:
                st.session_state["dinner_cards"] = None
                _show_recommendation_error(err)
            else:
                st.session_state["dinner_cards"] = cards
                st.session_state["dinner_request"] = specs

    render_recommendation_cards(st.session_state.get("dinner_cards"),
                                st.session_state.get("dinner_request", {}), "dinner")


# ================================================================= TAB PHOTO ===
with tab_photo:
    st.markdown("**Snap your groceries.** Upload a receipt — I'll read the "
                "ingredients, you fix any misreads, then I find you dinner.")

    uploaded = st.file_uploader("Receipt photo", type=["png", "jpg", "jpeg", "webp"])
    if uploaded is not None and st.button("📸 Read receipt", type="primary", key="read_receipt"):
        with st.spinner("Reading your receipt… (qwen2.5vl:7b — usually ~6s)"):
            st.session_state["receipt_img"] = uploaded.getvalue()
            try:
                items = extract_ingredients_from_image(uploaded.getvalue())
                st.session_state["receipt_box"] = "\n".join(items)   # pre-fill the editable list
                st.session_state["receipt_failed"] = False
            except ExtractionError:
                st.session_state["receipt_failed"] = True

    if st.session_state.get("receipt_failed"):
        st.warning("We couldn't quite read that receipt. Please type your ingredients "
                   "manually below and continue.")

    if st.session_state.get("receipt_img") is not None:
        col_img, col_list = st.columns([1, 1])
        with col_img:
            st.image(st.session_state["receipt_img"], caption="Your receipt",
                     use_container_width=True)
        with col_list:
            # The EDITABLE list is the human-in-the-loop safety valve for
            # precision/recall errors: delete a hallucinated item, add a missed one.
            st.session_state.setdefault("receipt_box", "")
            st.text_area("Ingredients — edit to fix any misreads (one per line)",
                         key="receipt_box", height=300)

        time_budget_p, specs_p = preference_controls("photo")
        if st.button("Find my dinner", key="photo_find", type="primary"):
            fridge = [t.strip() for t in st.session_state.get("receipt_box", "").splitlines()
                      if t.strip()]
            if not fridge:
                st.info("The ingredient list is empty — type a few in above.")
            else:
                cards, err = run_recommendation(fridge, time_budget_p, specs_p)
                if err:
                    st.session_state["photo_cards"] = None
                    _show_recommendation_error(err)
                else:
                    st.session_state["photo_cards"] = cards
                    st.session_state["photo_request"] = specs_p

        render_recommendation_cards(st.session_state.get("photo_cards"),
                                    st.session_state.get("photo_request", {}), "photo")
    else:
        st.caption("Upload a receipt and click **Read receipt** to auto-fill your ingredients — "
                   "or type them on the 🥘 What's for dinner? tab.")


# ================================================================= TAB 3 =======
with tab_classify:
    st.markdown("Pick any recipe from the library — the sous chef labels it, "
                "shows its reasoning, and plates the method.")

    # Searchable recipe picker over the ~10.3k dataset recipes that ship with real
    # directions. Type-to-filter = "autocorrect to the closest real recipe"; picking
    # one auto-fills its ingredients (and unlocks its real directions, styled below).
    _names = recipe_names()
    if _names:
        _default = _names.index(DEMO_SOUFFLE) if DEMO_SOUFFLE in _names else 0
        name = st.selectbox("Recipe (type to search the dataset)", _names, index=_default)
        ingredients = (get_recipe(name) or {}).get("ingredients", "")
        st.text_area("Ingredients (auto-filled from the dataset)", value=ingredients,
                     height=90, disabled=True)
    else:  # no directions CSV in data/: classify any recipe typed in by hand
        st.caption("No recipe library found in `data/` (see the README), so type a recipe in.")
        name = st.text_input("Recipe name", value=DEMO_SOUFFLE)
        ingredients = st.text_area("Ingredients (separate with |)", height=90,
                                   value="eggs | dark chocolate | sugar | butter | cocoa powder")

    # Week-5 base-vs-adapter comparison. Default is the v4 adapter (clean single
    # view); "Compare both" runs base AND adapter on the SAME prompt and highlights
    # where fine-tuning changed the answer — the adapter's wins cluster on hard cases.
    adapter_ready = get_classify_model() == ADAPTER_MODEL
    if adapter_ready:
        clf_mode = st.radio(
            "Model", ["v4 adapter", "Base gemma2:2b", "⚖️ Compare both"],
            horizontal=True,
            help="The fine-tuned LoRA adapter vs. base gemma2:2b on the same recipe.",
        )
    else:
        clf_mode = "Base gemma2:2b"
        st.caption("Adapter not built — running base gemma2:2b. Run "
                   "`scripts/build_adapter_gguf.sh` to enable the comparison.")

    if st.button("Classify", type="primary"):
        if not name.strip():
            st.warning("Enter a recipe name.")
        else:
            with st.spinner("Classifying… (first run loads the model — ~15s)"):
                hits = store.retrieve_topk(name, ingredients, k=1)
                nearest = hits[0] if hits else None
                injected = nearest if (nearest and nearest["similarity"] >= gate2) else None
                # Same Layer-2-augmented prompt for every model — only weights differ.
                prompt = build_reference_prompt(name, ingredients, injected,
                                                include_meal_type=True)

                def classify_once(model_id: str) -> dict:
                    # Regenerate up to 2x if the signature chef_note comes back empty
                    # (the adapter drops it ~1/3 of the time; app-only, unmeasured).
                    out = json.loads(ollama.generate(
                        model=model_id, prompt=prompt,
                        system=SYSTEM_PROMPT, format="json").response)
                    tries = 0
                    while not out.get("chef_note") and tries < 2:
                        tries += 1
                        out = json.loads(ollama.generate(
                            model=model_id, prompt=prompt,
                            system=SYSTEM_PROMPT, format="json").response)
                    return out

                run = ([("Base gemma2:2b", MODEL_NAME), ("v4 adapter", ADAPTER_MODEL)]
                       if clf_mode == "⚖️ Compare both"
                       else [(clf_mode, ADAPTER_MODEL if clf_mode == "v4 adapter" else MODEL_NAME)])
                try:
                    st.session_state["classify_last"] = {
                        "name": name, "gate": gate2, "mode": clf_mode,
                        "results": {label: classify_once(mid) for label, mid in run},
                        "injected": injected, "nearest": nearest,
                        "profile": infer_skill(effective_history_text()),
                    }
                except Exception as e:
                    st.session_state["classify_last"] = None
                    st.error(
                        f"Could not reach the classifier model.\n\n`{type(e).__name__}: {e}`\n\n"
                        "Is Ollama running? `ollama serve`, then `ollama pull gemma2:2b`."
                    )

    last = st.session_state.get("classify_last")
    if last:
        profile, injected, nearest = last["profile"], last["injected"], last["nearest"]
        results = last["results"]

        with st.expander("How the Curator Decided", expanded=True):
            st.markdown("**Layer 1 — who is cooking?**")
            if profile:
                st.write(f"Inferred skill: **{profile['skill']}** "
                         f"(match {profile['similarity']:.2f}) — {profile['notes']}")
            else:
                st.write("Inferred skill: **Unknown** (no usable cooking history — personalisation skipped).")

            st.markdown("**Layer 2 — what reference knowledge was used?**")
            if injected:
                st.success(f"Injected **{injected['concept']}** "
                           f"[{injected['category']}, signals *{injected['target_signal']}*] "
                           f"— similarity {injected['similarity']:.3f} ≥ gate {last['gate']:.2f}")
                st.caption(injected["text"][:400] + ("…" if len(injected["text"]) > 400 else ""))
            else:
                near = f" (nearest: {nearest['concept']} at {nearest['similarity']:.3f})" if nearest else ""
                st.info(f"No reference chunk needed — nothing cleared the {last['gate']:.2f} gate{near}.")

        if len(results) == 1:  # single-model view
            label, out = next(iter(results.items()))
            st.subheader(f"Classification — {last['name']}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Cuisine", out.get("cuisine", "?"))
            c2.metric("Complexity", out.get("complexity", "?"))
            c3.metric("Vibe", out.get("vibe", "?"))
            c4.metric("Meal", out.get("meal_type", "?"))
            if label == "v4 adapter":
                st.caption("All four dimensions by the **v4 LoRA adapter** (served via "
                           "Ollama GGUF; meal_type native, vibe 76 vs base 51, breakfast "
                           "84 vs 44 on the 125-recipe eval) + Layer-2 retrieval.")
            else:
                st.caption("Served by **base gemma2:2b** + Layer-2 retrieval (meal_type via "
                           "prompt cue). The v4 adapter improves vibe 51→76 and breakfast "
                           "44→84 on the 125-recipe eval.")
            if out.get("chef_note"):
                st.markdown(f"**Chef's note.** {out.get('chef_note')}")
            st.markdown(f"**Curator readiness.** {readiness_note(out.get('complexity', ''), profile)}")

        else:  # side-by-side base vs adapter (Week-5 comparison)
            st.subheader(f"Base vs. v4 adapter — {last['name']}")
            base_out, adapt_out = results["Base gemma2:2b"], results["v4 adapter"]
            dims = ["cuisine", "complexity", "vibe", "meal_type"]
            col_b, col_a = st.columns(2)
            for col, title, o in ((col_b, "Base gemma2:2b", base_out),
                                  (col_a, "v4 adapter", adapt_out)):
                with col:
                    st.markdown(f"**{title}**")
                    for d in dims:
                        st.write(f"{d.replace('_', ' ').title()}: **{o.get(d, '?')}**")
                    if o.get("chef_note"):
                        st.caption(o["chef_note"])
            diffs = [d for d in dims if base_out.get(d) != adapt_out.get(d)]
            if diffs:
                st.info("Fine-tuning changed " + " · ".join(
                    f"**{d.replace('_', ' ')}** ({base_out.get(d, '?')} → {adapt_out.get(d, '?')})"
                    for d in diffs))
            else:
                st.success("Base and adapter agreed on all four dimensions for this recipe.")
            st.caption("Same Layer-2 prompt for both — only the model weights differ. On "
                       "the 125-recipe eval the adapter improves vibe 51→76, breakfast 44→84.")
            st.markdown(f"**Curator readiness.** {readiness_note(adapt_out.get('complexity', ''), profile)}")

        # How to make it — the recipe's REAL dataset directions, restyled in the
        # everyday-luxury voice by gemma2:2b (polish only, steps/numbers preserved;
        # cached). Same served family as the classifier. Enrichment, not fabrication
        # (eureka #4/#6); gemma4:12b was benchmarked and rejected (eureka #44).
        _rec = get_recipe(last["name"])
        if _rec:
            st.divider()
            with st.expander("🍳 How to make it — the everyday-luxury method", expanded=False):
                _dc = get_directions_cache()
                if _dc.get(last["name"]) is None:
                    with st.spinner("Plating the method… (a few seconds, then instant)"):
                        _styled = _dc.styled_or_generate(last["name"], _rec["directions"])
                else:
                    _styled = _dc.get(last["name"])
                st.markdown(_styled)
