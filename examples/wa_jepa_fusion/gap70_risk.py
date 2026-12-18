"""CPU-only comparison of saved risk scores on identical QinMeng candidates.

The operating points are retrospective diagnostics. This script does not train,
issue actions, change policy cutoffs or call either model.
"""
from pathlib import Path
import hashlib
import json
import os

import numpy as np


LAB = Path(__file__).resolve().parents[2] / "outputs/wa-jepa-fusion"
OUT = LAB / "gap70-v1"
V3 = LAB / "value70-v3"
NATIVE = LAB / "predict70-v1/native-reference"
ADV = LAB / "advantage70-v1"
CF = LAB / "failure70-v1"
EPS = 1.e-10
CAPS = (0, 11)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    paths = [V3/"labels.json", V3/"roster.json", NATIVE/"sealed.json",
             NATIVE/"protocol.json", NATIVE/"predicted.npz", NATIVE.parent/"risk.json"]
    labels = read(V3/"labels.json")
    assert sha(V3/"roster.json") == labels["roster"]
    rows = [r for r in read(V3/"roster.json")["samples"] if r["split"] == "test"]
    tokens = [r["token"] for r in rows]
    assert len(tokens) == len(set(tokens)) == 183 and len({r["drive"] for r in rows}) == 3
    seal, protocol = read(NATIVE/"sealed.json"), read(NATIVE/"protocol.json")
    assert sha(NATIVE/"protocol.json") == seal["protocol"]
    assert sha(NATIVE/"predicted.npz") == seal["data"]
    assert not any(protocol[k] for k in ("stage_lookup", "blending", "generator", "refinement"))
    names = protocol["heads"][:3]
    assert names == labels["metrics"][:3]
    for folder in (ADV, CF):
        paths.extend(folder/k for k in ("test.npz", "test.json", "locked.json"))
        info = read(folder/"test.json")
        assert sha(folder/"test.npz") == info["data"]
        assert sha(folder/"locked.json") == info["locked"]

    with (np.load(NATIVE/"predicted.npz") as n, np.load(ADV/"test.npz") as a,
          np.load(CF/"test.npz") as b):
        assert list(n["token"]) == list(a["token"]) == list(b["token"]) == tokens
        trajectories = n["paths"]
        np.testing.assert_array_equal(b["risk"], np.maximum(a["wa_risk"], a["joint_risk"]))
        scores = {
            "fpd": 1./(1.+np.exp(n["logits"][:, :, :3].astype(float))),
            "dual": b["risk"][:, :, :3],
            "wa": a["wa_risk"][:, :, :3],
            "student": a["joint_risk"][:, :, :3],
            "cf": b["cf_current_metrics"][:, :, 1:4],
        }
    for risk in scores.values():
        assert risk.shape == (183, 25, 3) and ((risk >= 0.) & (risk <= 1.)).all()
    truth = []
    for j, token in enumerate(tokens):
        path = V3 / "training" / (token+".npz")
        assert sha(path) == labels["files"][token]
        with np.load(path) as z:
            assert z["token"].item() == token
            np.testing.assert_allclose(z["paths"], trajectories[j], atol=1.e-10, rtol=0)
            truth.append(z["metrics"][:, :3])
    h = np.asarray(truth)
    assert h.shape == (183, 25, 3) and ((h >= 0.) & (h <= 1.)).all()
    return names, scores, h >= 1.-EPS, {Path(os.path.relpath(p, OUT)).as_posix(): sha(p) for p in paths}


def retention(harm, risk, cap):
    """Accept whole equal-score groups below the (cap + 1)st error."""
    errors = np.sort(risk[harm])
    if cap < 0:
        raise ValueError("Negative budget")
    if cap >= len(errors):
        keep = np.ones_like(harm)
        tied = np.zeros_like(harm)
    else:
        keep = risk < errors[cap]
        tied = risk == errors[cap]
        assert (keep & harm).sum() <= cap < ((keep | tied) & harm).sum()
    passed = int((keep & ~harm).sum())
    return dict(wrong_pass=int((keep & harm).sum()), good_pass=passed,
                good_rate=passed/int((~harm).sum()) if (~harm).any() else None,
                next_group=int(tied.sum()), next_group_harm=int((tied & harm).sum()))


def measure(harm, risk):
    """One vote per window with both classes, one half for each risk tie."""
    assert harm.shape == risk.shape and harm.dtype == bool and np.isfinite(risk).all()
    auc = []
    for wrong, r in zip(harm, risk, strict=True):
        if wrong.any() and not wrong.all():
            delta = r[wrong, None] - r[~wrong][None, :]
            auc.append(float(((delta > 0) + .5*(delta == 0)).mean()))
    return dict(windows=len(harm), mixed=len(auc), good=int((~harm).sum()), harm=int(harm.sum()),
                paired_auc=float(np.mean(auc)) if auc else None,
                budgets={str(k): retention(harm, risk, k) for k in CAPS})


def main():
    # A tied score straddling the budget cannot be partially admitted.
    check = measure(np.array([[False, True, False, True]]), np.array([[.1, .2, .2, .2]]))
    assert check["paired_auc"] == .75 and check["budgets"]["0"]["good_pass"] == 1
    assert retention(np.array([False, True, True]), np.array([.1, .2, .2]), 1)["wrong_pass"] == 0
    names, scores, full, refs = inputs()
    common = full[:, 0].all(-1)
    assert common.sum() == 179
    report = {}
    for key, risk in scores.items():
        # On a full reference, absolute failure and relative harm coincide.
        row = {"any": measure(~full[common, 1:].all(-1), risk[common, 1:].max(-1))}
        for j, name in enumerate(names):
            valid = full[:, 0, j]
            row[name] = measure(~full[valid, 1:, j], risk[valid, 1:, j])
        report[key] = row
        print(key, "AUC", round(row["any"]["paired_auc"], 6),
              "retained", [r["good_pass"] for r in row["any"]["budgets"].values()])
    archived = read(NATIVE.parent/"risk.json")["arms"]["native"]
    for name, v in report["fpd"].items():
        assert all(v[k] == archived[name][k] for k in ("windows", "mixed", "paired_auc"))
        assert v["harm"] == archived[name]["positive"]
    meta = dict(source=sha(Path(__file__)), refs=refs, samples=len(full), drives=3,
                heads=names, alternatives=24, caps=list(CAPS), arms=report,
                labels="NAVTrain holdout. Each head requires a full reference on that head. "
                       "The combined metric requires all three reference heads full (179 windows). "
                       "Any loss uses maximum risk. Traffic lights excluded for all models.",
                comparison="Pooled retention at retrospective false-acceptance caps, whole ties. "
                           "AUC is the mean over mixed windows with half credit for ties. "
                           "No Hard score, operating threshold, deployment policy or causal attribution.",
                models=dict(fpd="Released Pro V2 student on QinMeng paths rounded to bfloat16",
                            dual="Current componentwise maximum of WA and distilled risk",
                            wa="WA risk gate", student="Distilled risk gate",
                            cf="Direct auxiliary risk predictions, unused in the deployment gate"),
                limitations="Four reference failures excluded from the combined diagnostic. "
                            "The released model may have seen some NAVTrain drives in pretraining.")
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT/"risk.json"
    if dest.exists():
        assert read(dest) == meta, "Risk audit differs from archive"
    else:
        with dest.open("x", encoding="utf-8") as f:
            f.write(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    print("verified", sha(dest))


if __name__ == "__main__":
    main()
