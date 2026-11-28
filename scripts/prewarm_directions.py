"""Pre-generate styled directions for the demo recipes so they render instantly.

OPTIONAL now: the styler is gemma2:2b (~1-4s), so live styling is already fast — the
"pre-warm is mandatory" assumption dissolved with the gemma4:12b -> gemma2:2b switch
(eureka #44). Still handy to warm the cache before recording so there's no spinner:

    uv run python scripts/prewarm_directions.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from directions import DirectionsCache  # noqa: E402
from recipes import get_recipe  # noqa: E402

# The recipes shown in the demo (must be exact dataset names with directions).
DEMO_RECIPES = [
    "Chocolate Soufflé",       # Layer-2 gate-toggle beat (chunk 0.645) + two-user beat
    "Homemade Lasagna",        # cuisine-bias control (both models say Italian)
    "Easy Lasagna",            # cuisine-bias payoff (base Italian -> v4 American)
    "Beef Wellington",         # 8/8 fallback: vibe adventurous -> cheat day
]


def main() -> None:
    cache = DirectionsCache()
    for name in DEMO_RECIPES:
        rec = get_recipe(name)
        if not rec:
            print(f"  [skip] {name!r} not in the with-directions dataset")
            continue
        if cache.get(name) is not None:
            print(f"  [have] {name} (already cached)")
            continue
        t = time.time()
        print(f"  [warm] {name} ...", end=" ", flush=True)
        styled = cache.styled_or_generate(name, rec["directions"])
        print(f"OK ({len(styled)} chars, {time.time() - t:.0f}s)")
    print(f"\ndirections cache now holds {len(cache)} entries -> {cache.path}")


if __name__ == "__main__":
    main()
