"""Polish-only styling of REAL recipe directions in the everyday-luxury voice.

The dataset already ships human-written directions (see recipes.py). This module does
NOT invent steps — it restyles the given directions in the Aritzia sous-chef persona,
preserving every step / quantity / time / temperature exactly. That is enrichment (the
same classify-and-enrich split as chef_note; eureka #6), with the facts staying grounded
in the column (eureka #4).

The styler is **gemma2:2b** — the project's own base model, which already writes this
persona (it authors the chef_notes) and does the job in ~1-4s. gemma4:12b was
benchmarked and rejected: 73-86s even on a clean GPU, plus a fidelity miss (eureka #44).
Keeping the styler in the gemma2 family also keeps the SERVED stack consistent with
everything the project measured. Results are still memoized to a versioned JSON cache.

`style_directions` returns FREE TEXT (not JSON) on purpose — do not json.loads() it. On
any model/parse error it falls back to the raw directions so the app never crashes.
"""
from __future__ import annotations

import json
from pathlib import Path

import ollama

# Persona-ONLY system prompt — NOT the classifier's SYSTEM_PROMPT (that one carries
# the vocab + JSON-output instructions, which make a model wrap styled prose in JSON).
# This is just the everyday-luxury voice, so the model returns plain text.
STYLE_SYSTEM = (
    "You are the head sous chef for the in-house menu of a trendy fashion brand — think "
    "Aritzia. Your operating philosophy is \"everyday luxury\": food that feels considered "
    "and elevated but grounded in real life. You write with restraint, confidence, and a "
    "light editorial polish — never gushing, never beige, no emoji. You return plain text."
)

# gemma2:2b is the styler: ~2-4x faster than gemma4:12b for this, fits the 12GB GPU
# with room to spare (2GB vs 8GB), and already writes this exact persona (it authors
# the chef_notes). Set to "gemma4:12b" for the larger model's prose (num_ctx cap below
# handles its 262k-default spill, eureka #43) — but it is ~35-90s and near-OOM here.
STYLE_MODEL = "gemma2:2b"
CACHE_PATH = Path(".cache/directions_cache.json")
CACHE_VERSION = 2  # v2: styler switched gemma4:12b -> gemma2:2b; discard v1 entries


def _build_prompt(name: str, directions: str) -> str:
    # Concatenate (not .format) so stray braces / fractions in the data never break it.
    return (
        f'You are the head sous chef writing the METHOD for "{name}" in your everyday-luxury voice.\n\n'
        "Below are the exact steps. Rewrite them as a numbered method. TWO rules matter equally:\n\n"
        "1. FAITHFUL — keep the SAME steps in the SAME order, and every temperature, time, "
        'quantity and count EXACTLY (350 degrees stays "350 degrees"; 30 minutes stays '
        '"30 minutes"). Never add, drop, merge, reorder, or invent steps, ingredients, or garnishes.\n\n'
        "2. ELEVATED — this is the point of the task: actually REWRITE the wording of each step "
        "in your voice — warm, confident, lightly editorial, everyday luxury. Do NOT copy the "
        "sentences verbatim; re-voice them while keeping the facts identical. No emoji, no filler "
        '("Indulge in...", "A perfect blend of...").\n\n'
        "FORMAT: open with ONE short scene-setting sentence in your voice, then the steps as "
        '"1. ", "2. ", ... one per line.\n\n'
        "STEPS:\n" + directions
    )


def style_directions(name: str, directions: str, model: str = STYLE_MODEL) -> str:
    """Restyle real directions in the persona voice, steps/numbers preserved.

    Falls back to the raw directions on any model error so the caller never crashes.
    """
    directions = (directions or "").strip()
    if not directions:
        return ""
    try:
        resp = ollama.generate(
            model=model,
            system=STYLE_SYSTEM,
            prompt=_build_prompt(name, directions),
            # Cap num_ctx WELL below gemma4:12b's 262k default: a paragraph of
            # directions + the styled output needs a few thousand tokens, and the
            # giant default KV-cache is what spills the 12B to CPU and stalls it
            # (eureka #40 — the Week-7 receipt disaster, same model, same cause).
            options={"temperature": 0.3, "num_ctx": 4096},
        )
        styled = (resp.response or "").strip()
        return styled if styled else directions
    except Exception:
        return directions  # graceful fallback: show the real directions, unstyled


class DirectionsCache:
    """Schema-versioned JSON memo for styled directions, keyed by recipe name.

    Mirrors curator.ClassifyCache: `if cache is None` defaulting (never `or`), a
    version stamp that discards stale entries, and __len__ so callers can report size.
    """

    def __init__(self, path: Path = CACHE_PATH):
        self.path = path
        self._data = {"version": CACHE_VERSION, "entries": {}}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if loaded.get("version") == CACHE_VERSION and isinstance(loaded.get("entries"), dict):
                    self._data = loaded
            except Exception:
                pass  # corrupt cache -> start fresh

    def get(self, name: str) -> str | None:
        return self._data["entries"].get(name)

    def set(self, name: str, styled: str) -> None:
        self._data["entries"][name] = styled
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")

    def styled_or_generate(self, name: str, directions: str, model: str = STYLE_MODEL) -> str:
        """Cache-first: return the cached styling, else generate it and store it."""
        hit = self.get(name)
        if hit is not None:
            return hit
        styled = style_directions(name, directions, model=model)
        self.set(name, styled)
        return styled

    def __len__(self) -> int:
        return len(self._data["entries"])


if __name__ == "__main__":
    from recipes import get_recipe
    r = get_recipe("Paneer Tikka Masala")
    if r:
        print(style_directions("Paneer Tikka Masala", r["directions"]))
