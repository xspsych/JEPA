"""Choose among WA-JEPA actions using the scene review IDs available at the planning origin."""
import argparse
from collections import Counter
from pathlib import Path

from actor_native_choice import choose
from early_signal_data import FUSION, digest, read_json, save


DEST = FUSION / "motion-plan-v1"
NATIVE = FUSION / "actor-native-v1"
RADIUS = FUSION / "motion-radius-v1"
EXECUTED = FUSION / "executed-scene-v1"
RULES = ("exact", "class", "motion")
INDEXES = {str(i) for i in range(5)}


def choose_bank(paths, default, alerts):
    if set(alerts) != INDEXES:
        raise ValueError("A complete bank contains four native actions and one extra yield action")
    for action in alerts.values():
        if set(action) != set(RULES) or any(len(action[m]) != 8 for m in RULES):
            raise ValueError("Expected the three signed eight-tick alert grids")
    choices = {"baseline": default}
    status = {}
    for arm, rule in (("exact", "exact"), ("class_radius", "class"), ("motion", "motion"),
                      ("near_motion", "motion")):
        grids = []
        for i in range(5):
            action = alerts[str(i)]
            grid = (action["motion"][:2] + action["exact"][2:]) if arm == "near_motion" else action[rule]
            grids.append(grid)
        native, expanded = choose(paths, default, grids[:4], grids[4])
        choices[arm] = native
        status[arm] = dict(default_flagged=any(grids[default]),
                           clear_native_count=sum(not any(grid) for grid in grids[:4]))
        if arm == "motion":
            choices["motion_yield"] = expanded
    return choices, status


def issue(include_extended):
    orig = NATIVE / "forecasts.json"
    ext = NATIVE / "extended" / "signed.json"
    scene_path = RADIUS / "issued.json"
    new_path = DEST / "extra-banks.json"
    paths = dict(original=orig, extended=ext, alerts=scene_path, protocol=DEST/"PROTOCOL.md",
                 selector=Path(__file__).with_name("actor_native_choice.py"))
    if include_extended:
        paths["supplement"] = new_path
    hashes = {k:digest(p) for k,p in paths.items()}
    scene = read_json(scene_path)
    ego_path = EXECUTED/"ego.json"
    if scene["inputs"]["ego"] != digest(ego_path) or read_json(ego_path)["sources"] != {
            "forecasts.json":hashes["original"], "extended/signed.json":hashes["extended"]}:
        raise ValueError("Alert geometry does not belong to these candidate paths")
    grids = {(r["group"],r["token"]):r for r in scene["rows"] if include_extended or r["group"] != "extended"}
    origins = read_json(orig)["rows"]
    supplement = {}
    if include_extended:
        filled = read_json(new_path)["rows"]
        supplement = {r["token"]:r for r in filled}
        if len(filled) != 54 or len(supplement) != len(filled):
            raise ValueError("Expected the 54 missing native action banks")
        origins += [dict(r,group="extended",baseline_index=0) for r in read_json(ext)["rows"]]
    decisions = []
    for row in origins:
        group, token = row["group"], row["token"]
        signed = grids.pop((group,token))
        if signed["t"] != row["t"]:
            raise ValueError("Cutoff mismatch")
        curves = row["paths"]
        alerts = signed["candidates"].copy()
        if len(curves) == 1 and group == "extended":
            extra = supplement.pop(token)
            if extra["paths"][0] != curves[0] or extra["alerts"]["0"] != alerts["0"]:
                raise ValueError("Seed 1 or its signed alerts differ from the archived input")
            curves = [curves[0], *extra["paths"][1:]]
            for idx in ("1", "2", "3"):
                alerts[idx] = extra["alerts"][idx]
        choices, status = choose_bank(curves, row["baseline_index"], alerts)
        bank = {str(idx):curve for idx,curve in enumerate(curves)}
        bank["4"] = row["yield_path"]
        keys = ("group","token","log","drive","t","i")
        decisions.append(dict(**{k:row[k] for k in keys}, paths=bank, indices=choices, alerts_summary=status))
    counts = Counter(r["group"] for r in decisions)
    if grids or supplement or counts != dict(shadow19=12,shadow15=24,final=33,stable=33,
                                             **({"extended":79} if include_extended else {})):
        raise ValueError(f"Incomplete experiment or mismatched action membership: {counts}")
    name = "decisions.json" if include_extended else "original-decisions.json"
    save(DEST/name,dict(inputs=hashes,source=digest(Path(__file__)),rows=decisions))
    print(f"Sealed {len(decisions)} candidate banks to {name}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-only", action="store_true", help="Sign the 69 original and 33 stable banks")
    args = parser.parse_args()
    issue(not args.original_only)
