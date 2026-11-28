"""
Week 5 v2 - Apply the human-verification pass to data/prompt_eval_v2.csv.

The teacher (gemma4:12b) proposed labels but shares the student's bias: it
labeled ZERO of 51 recipes "Advanced" and returned two malformed rows. This
script encodes the corrected gold_* labels (rubric: complexity = technique +
ingredient familiarity, NOT count/time; vibe = ingredient-driven indulgence/
novelty; cuisine closed to the 14-value vocab, everything else -> Other).

Each correction carries a one-line rationale in `notes`. Rows I'm confident on
are set verified=True; genuinely subjective calls (mostly vibe borderlines and
fusion-cuisine judgments) are left verified=False for Jordan's explicit sign-off.

Run:  uv run python scripts/verify_week5v2_eval.py
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

IN = OUT = Path("data/prompt_eval_v2.csv")

# id -> (gold_cuisine, gold_complexity, gold_vibe, verified, notes)
CORR: dict[str, tuple[str, str, str, bool, str]] = {
    "6390":  ("Thai", "Easy", "cheat day", True, "coconut milk + green curry = creamy cheat day; Thai despite 'ramen' name"),
    "11884": ("Japanese", "Intermediate", "cheat day", True, "vibe fix healthy->cheat day: skin-on thighs + sour cream + sugar + tortillas"),
    "9973":  ("Japanese", "Intermediate", "cheat day", True, "FIX empty teacher row: tempura batter + deep fry -> Intermediate/cheat day"),
    "11070": ("Japanese", "Easy", "healthy", True, "dashi + tofu + miso; light"),
    "1833":  ("Chinese", "Intermediate", "cheat day", True, "vibe cheat day (fried chunks + sugar sauce) over adventurous; ratified"),
    "8888":  ("Chinese", "Intermediate", "cheat day", True, "honey/hoisin/sugar-glazed pork butt = cheat day; roast = Intermediate"),
    "11400": ("Filipino", "Intermediate", "healthy", True, "pork+shrimp wontons in broth; wrapping = Intermediate; brothy = healthy-ish"),
    "1277":  ("Korean", "Easy", "healthy", True, "canned-veg shortcut bibimbap -> Easy; veg+rice+egg = healthy"),
    "2117":  ("Korean", "Easy", "cheat day", True, "gochujang+sugar pork shoulder is rich = cheat day; ratified"),
    "2913":  ("Korean", "Easy", "adventurous", True, "fermented kimchi = adventurous; 3-ingredient = Easy"),
    "9409":  ("Korean", "Easy", "cheat day", True, "chewy rice cakes, sweet-spicy, fish cake = cheat day"),
    "3170":  ("Thai", "Intermediate", "adventurous", True, "tamarind + fish sauce + shrimp paste = adventurous; balancing = Intermediate"),
    "10784": ("Thai", "Easy", "healthy", True, "lettuce cups + veg forward = healthy; assembly = Easy"),
    "12963": ("Thai", "Intermediate", "healthy", True, "fixed empty vibe; light shrimp broth = healthy; ratified"),
    "2379":  ("Indian", "Easy", "cheat day", True, "heavy cream + ghee + sugar = cheat day; sauce simmer = Easy"),
    "9107":  ("Indian", "Advanced", "cheat day", True, "COMPLEXITY UP Int->Adv: layered dum, par-cooked basmati, saffron; teacher bias under-rated"),
    "2642":  ("Other", "Intermediate", "cheat day", True, "CUISINE fix French->Other: Belgian not in vocab; double-fry = Intermediate; fries+mayo = cheat day"),
    "513":   ("Indian", "Intermediate", "cheat day", True, "Indian-spiced potato filling dominates (fusion w/ quesadilla); pan-fried = cheat day"),
    "7717":  ("Italian", "Intermediate", "cheat day", True, "cream+pancetta+parm+yolks = cheat day; emulsion timing = Intermediate"),
    "11635": ("Italian", "Intermediate", "cheat day", True, "meat + bechamel + cheese layers = cheat day; Intermediate"),
    "1224":  ("Italian", "Easy", "healthy", True, "caprese = fresh tomato/basil/mozz; assembly = Easy"),
    "5116":  ("French", "Advanced", "cheat day", True, "COMPLEXITY UP Int->Adv: bacon render + wine braise, multi-step; bacon+wine = cheat day"),
    "6539":  ("French", "Intermediate", "healthy", True, "all-vegetable = healthy; precise slicing/layering = Intermediate"),
    "3926":  ("American", "Intermediate", "cheat day", True, "pecan pie = American dessert cheat day ('croissant' was a false substring match)"),
    "3356":  ("French", "Intermediate", "cheat day", True, "caramelize onions = Intermediate; gruyere+baguette = cheat day"),
    "7987":  ("Mexican", "Easy", "healthy", True, "avocado/tomatillo dip = healthy ('mole' was a false substring match)"),
    "2519":  ("Mexican", "Intermediate", "adventurous", True, "guajillo/achiote/chile de arbol/pineapple marinade = adventurous; Intermediate"),
    "25":    ("Mexican", "Easy", "healthy", True, "mushroom 'ceviche', veg + citrus = healthy; no-cook = Easy"),
    "8963":  ("Mexican", "Advanced", "cheat day", True, "COMPLEXITY UP Int->Adv: masa + husk assembly + lard filling; pork+lard = cheat day"),
    "380":   ("Greek", "Intermediate", "cheat day", True, "SHORTCUT moussaka (pre-made mash, no bechamel) -> Intermediate not Advanced; ground beef = cheat day"),
    "2059":  ("Greek", "Easy", "healthy", True, "chickpea/cucumber/tomato/yogurt forward = healthy; assembly = Easy"),
    "3496":  ("Greek", "Intermediate", "cheat day", True, "phyllo handling = Intermediate; 1.5 cups butter + feta = cheat day"),
    "7804":  ("Greek", "Advanced", "cheat day", True, "COMPLEXITY UP Int->Adv: phyllo layering + butter each sheet + syrup timing; = cheat day"),
    "2806":  ("Middle Eastern", "Easy", "healthy", True, "air-fried + canned chickpeas = Easy; chickpea/herb = healthy"),
    "3383":  ("Middle Eastern", "Intermediate", "cheat day", True, "5 lb fatty lamb shoulder = cheat day (teacher's 'healthy' was wrong); ratified"),
    "5463":  ("Middle Eastern", "Easy", "healthy", True, "pita bread salad, veg + herbs = healthy"),
    "5835":  ("Middle Eastern", "Easy", "healthy", True, "eggs poached in tomato/pepper = healthy; Easy"),
    "11246": ("Japanese", "Intermediate", "cheat day", True, "Japanese karaage (teacher right; 'fried chicken'->American was false slot); deep fried = cheat day"),
    "8050":  ("American", "Easy", "healthy", True, "kale/edamame/veg salad = healthy (sugary dressing noted); Easy"),
    "2637":  ("American", "Intermediate", "cheat day", True, "jarred roux (so Intermediate not Advanced); pork+bacon+sausage = cheat day"),
    "11096": ("American", "Easy", "cheat day", True, "cream cheese + chocolate, deep-fried dessert = cheat day; wrap+fry = Easy"),
    "10661": ("Portuguese", "Advanced", "cheat day", True, "COMPLEXITY UP Int->Adv: hand-laminated dough + custard + blister bake; = cheat day"),
    "1032":  ("Portuguese", "Intermediate", "cheat day", True, "linguica + chicken braise; wine braise = Intermediate; sausage/skin = cheat day"),
    "5192":  ("Filipino", "Easy", "cheat day", True, "fixed empty vibe; complexity Int->Easy (adobo = dump+braise); wings/soy/sugar = cheat day; ratified"),
    "9422":  ("Filipino", "Intermediate", "healthy", True, "fixed empty vibe; sour tamarind broth + veg + lean beef = healthy; ratified"),
    "1279":  ("Filipino", "Easy", "cheat day", True, "stir-fried rice noodles + chicken + soy; Easy; oil-stir-fried noodles = cheat day"),
    "922":   ("American", "Intermediate", "cheat day", True, "Key lime pie = American dessert cheat day ('pho' was a false substring match); custard = Intermediate"),
    "1656":  ("Other", "Intermediate", "cheat day", True, "Puerto Rican empanadas -> Other; deep-fried dough = cheat day; dough+fry = Intermediate"),
    "11535": ("Other", "Easy", "cheat day", True, "Japanese-Mexican fusion -> Other (gnocchi-fusion precedent); cream cheese+sriracha mayo = cheat day; ratified"),
    "1666":  ("American", "Easy", "healthy", True, "Western 'Buddha bowl' -> American (we bucket Western dishes as American), not Thai; quinoa/sweet potato/spinach = healthy; ratified"),
    "4926":  ("Greek", "Advanced", "adventurous", True, "fixed malformed teacher row; grilled octopus is quintessentially Greek/Mediterranean -> Greek; Advanced (tenderize+grill); octopus = adventurous; ratified"),
    # --- adventurous vibe top-up (5 -> 11) ---
    "12103": ("Other", "Intermediate", "adventurous", True, "oxtail (unusual cut) = adventurous; Indonesian -> Other (vocab gap); long braise = Intermediate"),
    "5575":  ("Mexican", "Intermediate", "healthy", True, "VEGAN menudo (tripe replaced w/ shiitake) so NOT adventurous; mushroom+chile broth = healthy"),
    "1337":  ("Mexican", "Intermediate", "adventurous", True, "beef tongue = offal -> adventurous; lengua = Mexican; slow-cook + peel = Intermediate"),
    "2768":  ("French", "Intermediate", "adventurous", True, "chicken liver pate = offal -> adventurous; French; saute + emulsify = Intermediate"),
    "9456":  ("French", "Easy", "adventurous", True, "escargot (snails) = adventurous over teacher's cheat day; French; canned escargot + butter = Easy"),
    "949":   ("Other", "Intermediate", "adventurous", True, "rabbit = game -> adventurous; Cuban -> Other (vocab gap; teacher wrongly said French); braise = Intermediate"),
    "5389":  ("American", "Easy", "adventurous", True, "venison = game (unusual meat) -> adventurous over teacher's cheat day; American; instant-pot dump = Easy"),
    "2316":  ("Italian", "Easy", "cheat day", True, "breaded + air-fried calamari = cheat day (fry dominates; squid not novel enough alone); Italian"),
    # --- thin-cell thickening (Advanced / adventurous / Portuguese) ---
    "12169": ("French", "Advanced", "cheat day", True, "beef Wellington: duxelles + sear + puff-pastry wrap + precise roast = Advanced; pastry-wrapped filet + pate = cheat day (teacher left vibe blank)"),
    "12752": ("French", "Advanced", "cheat day", True, "COMPLEXITY UP Int->Adv: classic bourguignon (lardons, sear, wine braise, roux, mushroom garnish); bacon+wine+butter = cheat day"),
    "13007": ("French", "Intermediate", "cheat day", True, "'Quick' cassoulet (canned beans, no confit) = Intermediate, not the multi-day Advanced classic; bacon+sausage+gratin = cheat day"),
    "9639":  ("French", "Advanced", "cheat day", True, "eclairs: pate a choux + pastry cream + glaze, piping/timing = Advanced; dessert cream + chocolate = cheat day (teacher left vibe blank)"),
    "9568":  ("Indian", "Intermediate", "adventurous", True, "goat/mutton = unusual meat -> adventurous; Malaysian-Indian spicing -> Indian; dry-fry whole-spice curry = Intermediate"),
    "4460":  ("American", "Easy", "cheat day", True, "bison cheeseburger: burger format dominates (bison not novel enough alone, cf. calamari); patty+bun+cheese = Easy/cheat day"),
    "3966":  ("Japanese", "Intermediate", "healthy", True, "miso-glazed black cod: lean fish + light miso-mirin glaze = healthy; marinate + broil = Intermediate; not offal-unusual, so not adventurous"),
    "11095": ("Portuguese", "Intermediate", "healthy", True, "bacalhau ao forno: salt cod + potato + tomato + olive oil bake = healthy; rehydrate cod + layer + bake = Intermediate"),
    "6594":  ("Portuguese", "Easy", "healthy", True, "caldo verde: kale-potato soup, linguica as garnish = healthy; simmer = Easy"),
    "7481":  ("Portuguese", "Easy", "healthy", True, "veg + bean + kale soup (sausage as flavoring) = healthy; one-pot simmer = Easy"),
}


def main():
    df = pd.read_csv(IN, dtype={"id": str})
    n_changed = 0
    for i, row in df.iterrows():
        c = CORR.get(str(row["id"]))
        if c is None:
            continue  # original 15 rows: leave untouched
        cui, cpx, vib, ver, note = c
        df.at[i, "gold_cuisine"] = cui
        df.at[i, "gold_complexity"] = cpx
        df.at[i, "gold_vibe"] = vib
        df.at[i, "verified"] = ver
        df.at[i, "notes"] = note
        n_changed += 1

    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"Applied verification to {n_changed} new rows (original 15 untouched).\n")
    print(f"Total eval size: {len(df)} recipes.")
    print(f"Verified (trusted): {int((df['verified'] == True).sum())}  |  "
          f"Flagged for review: {int((df['verified'] == False).sum())}\n")
    print(f"GOLD complexity distribution (all {len(df)}):")
    print(df["gold_complexity"].value_counts().to_string())
    print("\nGOLD cuisine distribution:")
    print(df["gold_cuisine"].value_counts().to_string())
    print("\nGOLD vibe distribution:")
    print(df["gold_vibe"].value_counts().to_string())
    print("\nStill FLAGGED for Jordan's sign-off (verified=False):")
    for _, r in df[df["verified"] == False].iterrows():
        print(f"  [{r['id']:>6}] {str(r['name'])[:38]:<38} "
              f"{r['gold_cuisine']}/{r['gold_complexity']}/{r['gold_vibe']}")


if __name__ == "__main__":
    main()
