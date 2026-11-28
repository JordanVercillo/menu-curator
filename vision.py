"""
Week 7 — Vision entry point: receipt photo -> clean ingredient list.

The multimodal step for the Menu Curator. A user photographs a grocery receipt;
qwen2.5vl:7b reads it and returns a flat, food-only ingredient list that drops
straight into the curator's Tab-1 input (curator.normalize_ingredient +
coverage matching). Nothing downstream changes — the vision step just produces
the text the pipeline already consumes.

Design (specs/week7_implementation_specs.yaml):
  - ONE-SHOT: qwen2.5vl:7b with format="json" extracts AND cleans in a single call
    — drop non-food (cleaning supplies, toiletries, medicine, paper goods,
    alcohol), decode receipt abbreviations ("BRM THCK RLD OATS" -> "rolled oats",
    "KS ORG EVOO" -> "olive oil"), ignore prices/quantities/store/tax.
  - format="json" gives the structural JSON guarantee (no corrector model needed,
    unlike the notebook's raw-parse approach). The caller still guards the parse.
  - Extraction ONLY — this never runs recommendations (clean separation).

qwen2.5vl:7b is strong on printed receipts (~6s each, fits fully on a 12GB GPU);
faded thermal and foreign-language receipts are harder — the eval
(scripts/eval_extraction.py) measures precision/recall rather than assuming it works.
"""
from __future__ import annotations

import base64
import io
import json

import ollama
from PIL import Image

# qwen2.5vl:7b — a 7B vision model that fits fully on a 12GB GPU (fast), and is
# strong at document/receipt OCR. gemma4:12b was tried first but at 12B it
# offloads ~29% to CPU here -> ~3 min/receipt (unusable); this was measured, per
# the spec's flagged risk.
VISION_MODEL = "qwen2.5vl:7b"

# Downscale tall receipt photos before sending: fewer vision tokens = faster,
# and receipt text stays legible down to ~1400px on the long side.
MAX_DIM = 1400

EXTRACTION_PROMPT = """You are reading a photo of a grocery store receipt.

Extract ONLY the food and drink ingredients, as plain ENGLISH names.

Rules:
1. ENGLISH ONLY: if the receipt is in another language (Czech, French, Spanish,
   ...), TRANSLATE each food name into English. Never return foreign words.
2. DROP every non-food line. This includes: cleaning supplies (detergent, dish
   soap, wipes), laundry (dryer sheets, fabric softener), toiletries (shampoo,
   conditioner, toothpaste, toothbrushes), medicine/vitamins (ibuprofen, cold
   medicine), paper goods, pet supplies, alcohol (wine, beer, spirits), gift
   cards, bags, deposits, fees, discounts.
3. DECODE abbreviations into full plain-English food names, and STRIP brand or
   store prefixes (KS, GV, PC, 365, etc.). Never return a raw abbreviated token.
   Examples:
     "BRM THCK RLD OATS" -> "rolled oats"
     "BC NF VAN GRK YGRT" -> "vanilla greek yogurt"
     "KS ORG EVOO" -> "olive oil"
     "KS CRMB BCN" -> "crumbled bacon"
     "TIDEOXIPODS" -> (omit - laundry)
     "KS IBU 2X500" -> (omit - medicine)
     "WOODBRG MERL" -> (omit - wine)
4. IGNORE prices, quantities, weights, tax, store name, member numbers, dates.
5. Plain ingredient name only (no brand, no size). If you are unsure whether a
   line is food, leave it OUT.
6. FINAL CHECK before answering: re-read your list and DELETE anything that is
   not something a person would eat or drink, and re-write anything that is
   still abbreviated or not English.

Return JSON only, exactly this shape:
{"ingredients": ["ingredient one", "ingredient two", ...]}"""


class ExtractionError(Exception):
    """Raised when the vision model output can't be parsed into ingredients."""


def _prep_b64(image_bytes: bytes) -> str:
    """Downscale (long side <= MAX_DIM) + re-encode to JPEG, then base64.

    Falls back to the raw bytes if the image can't be decoded (still let the
    model try). Speeds up extraction a lot on tall high-res receipt photos.
    """
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        long_side = max(img.size)
        if long_side > MAX_DIM:
            scale = MAX_DIM / long_side
            img = img.resize((round(img.width * scale), round(img.height * scale)))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        image_bytes = buf.getvalue()
    except Exception:
        pass
    return base64.b64encode(image_bytes).decode("utf-8")


def extract_ingredients_from_image(image_bytes: bytes) -> list[str]:
    """Receipt image bytes -> deduped, lowercased list of food ingredient names.

    Raises ExtractionError on a model/parse failure so the caller (the app) can
    fall back gracefully rather than crash. Extraction only — no recommendation.
    """
    try:
        resp = ollama.chat(
            model=VISION_MODEL,
            messages=[{"role": "user", "content": EXTRACTION_PROMPT,
                       "images": [_prep_b64(image_bytes)]}],
            format="json",
            # Cap the KV-cache well below the model's default context window so
            # allocation is cheap; a receipt + prompt needs a few thousand tokens.
            options={"temperature": 0, "num_ctx": 8192},
        )
        data = json.loads(resp.message.content)
    except json.JSONDecodeError as e:
        raise ExtractionError(f"model did not return valid JSON: {e}") from e
    except Exception as e:  # ollama/network/model errors
        raise ExtractionError(f"vision extraction failed: {e}") from e

    items = data.get("ingredients")
    if not isinstance(items, list):
        raise ExtractionError(f'expected an "ingredients" list, got: {data!r}')

    # Normalize: lowercase, strip, drop blanks, dedupe (order-preserving).
    seen, out = set(), []
    for it in items:
        name = str(it).strip().lower()
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


if __name__ == "__main__":
    # Dev smoke: uv run python vision.py path/to/your_receipt.jpg
    import sys
    from pathlib import Path

    if len(sys.argv) < 2:
        sys.exit("usage: uv run python vision.py path/to/receipt.jpg")
    path = Path(sys.argv[1])
    print(f"Extracting from {path} with {VISION_MODEL}...")
    ingredients = extract_ingredients_from_image(path.read_bytes())
    print(f"\n{len(ingredients)} ingredients:")
    for i in ingredients:
        print(f"  - {i}")
