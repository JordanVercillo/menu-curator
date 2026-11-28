"""Loader for dataset recipes that ship with cooking directions.

Powers the Classify tab's searchable recipe picker: pick a real recipe and its
ingredients auto-fill and its (real, human-written) directions become available to
style. Only rows with a non-empty Name + Ingredients + directions are included, so
every pick cleanly yields BOTH ingredients and directions (10,338 of 13,057 rows).
Read-only over data/ — never modifies the dataset.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

DATASET = Path("data/All_Recipe_Web_Scraping_Dataset_With_Directions.csv")


@lru_cache(maxsize=1)
def load_recipes_with_directions() -> dict[str, dict[str, str]]:
    """name -> {"ingredients": ..., "directions": ...} for recipes that have all three.

    First occurrence of a name wins (the dataset has a few duplicate names).
    """
    if not DATASET.exists():  # bring-your-own-data: the Classify tab falls back to free text
        return {}
    df = pd.read_csv(DATASET, usecols=["Name", "Ingredients", "directions"])
    df = df.dropna(subset=["Name", "Ingredients", "directions"])
    df["Name"] = df["Name"].astype(str).str.strip()
    df = df[(df["Name"] != "")
            & (df["Ingredients"].astype(str).str.strip() != "")
            & (df["directions"].astype(str).str.strip() != "")]
    out: dict[str, dict[str, str]] = {}
    for _, r in df.iterrows():
        name = r["Name"]
        if name not in out:
            out[name] = {"ingredients": str(r["Ingredients"]).strip(),
                         "directions": str(r["directions"]).strip()}
    return out


@lru_cache(maxsize=1)
def recipe_names() -> list[str]:
    """Sorted recipe names for the searchable selectbox."""
    return sorted(load_recipes_with_directions().keys())


def get_recipe(name: str) -> dict[str, str] | None:
    """{"ingredients", "directions"} for a recipe name, or None if not present."""
    return load_recipes_with_directions().get(name)


if __name__ == "__main__":
    recs = load_recipes_with_directions()
    print(f"{len(recs)} recipes with ingredients + directions")
    for demo in ("Paneer Tikka Masala", "The Best Chocolate Souffle Torte", "Easy Huevos Rancheros"):
        r = get_recipe(demo)
        print(f"  {demo:<34} {'FOUND' if r else 'MISSING'}")
