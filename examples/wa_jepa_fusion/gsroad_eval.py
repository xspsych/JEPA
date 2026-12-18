"""Evaluate frozen road fields at identical tracked vehicle corners, without choosing any path."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "outputs/wa-jepa-fusion/gsroad-v1"
ORIGINS = {64: (-4., -16.), 112: (-4., -24.), 128: (-4., -32.)}
DEFAULT_STEP = .5
SPLITS = ("fit", "cal", "test")
GRID = "map_grid"


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ratio(a, b):
    return float(a / b) if b else None


def average(x):
    return float(np.mean(x, dtype=np.float64)) if len(x) else None


class Sample:
    """Bilinear interpolation on grid *centres*, with both terminal edges included."""
    def __init__(self, xy, origin, step, shape):
        assert np.isfinite(xy).all() and xy.shape[-1] == 2
        idx = (xy.astype(np.float64) - origin) / step
        hi = np.array(shape) - 1
        self.shape = (len(xy), *shape)
        self.inside = ((idx >= 0) & (idx <= hi)).all(-1)
        idx = np.clip(idx, 0., hi)
        base = np.minimum(np.floor(idx).astype(np.int32), hi - 1)
        self.id = np.arange(len(xy)).reshape((-1,) + (1,) * (idx.ndim-2))
        self.i, self.j = base[..., 0], base[..., 1]
        self.u, self.v = (idx-base)[..., 0], (idx-base)[..., 1]

    def __call__(self, grid):
        assert grid.shape == self.shape and np.isfinite(grid).all()
        # Never use a clamped value as evidence outside the domain.
        a, b, i, j, n = self.u, self.v, self.i, self.j, self.id
        value = ((1-a) * ((1-b)*grid[n, i, j] + b*grid[n, i, j+1])
                 + a * ((1-b)*grid[n, i+1, j] + b*grid[n, i+1, j+1]))
        return np.where(self.inside, value, np.nan)


def threshold(negatives):
    """At most floor(n/100) false alarms. Ties at the cut are all rejected."""
    assert negatives.ndim == 1 and len(negatives) and np.isfinite(negatives).all()
    budget = len(negatives)//100
    cut = float(np.sort(negatives)[-1-budget])
    assert int((negatives > cut).sum()) <= budget
    return cut


def balanced(inside, predicted):
    if not inside.any() or inside.all():
        return None
    return .5 * (float(predicted[inside].mean()) + float((~predicted[~inside]).mean()))


def ranking(truth, risk, valid):
    # A candidate pair may only be compared within its own scene.
    pos = (truth & valid)[:, :, None]
    neg = (~truth & valid)[:, None, :]
    pairs = pos & neg
    n = pairs.sum(axis=(1, 2))
    eligible = n > 0
    a, b = risk[:, :, None], risk[:, None, :]
    wins = ((a > b) & pairs).sum(axis=(1, 2))
    ties = ((a == b) & pairs).sum(axis=(1, 2))
    return dict(auc=average((wins[eligible]+.5*ties[eligible])/n[eligible]),
                auc_windows=int(eligible.sum()), auc_pairs=int(n.sum()))


def alerts(truth, risk, valid, cut):
    assert truth.shape == risk.shape == valid.shape
    assert np.isfinite(risk[valid]).all()
    pos = truth & valid
    neg = ~truth & valid
    fire = (risk > cut) & valid
    tp, fp = int((fire & pos).sum()), int((fire & neg).sum())
    p, n = int(pos.sum()), int(neg.sum())
    return dict(total=truth.size, covered=p+n, out_of_grid=truth.size-p-n,
                out_of_grid_positives=int((truth & ~valid).sum()), positives=p, negatives=n,
                tp=tp, fp=fp, fn=p-tp, tn=n-fp, tpr=ratio(tp, p), fpr=ratio(fp, n))


def metrics(distance, fail, inside, pred, logits, valid, risk, cut):
    # Geometry is assessed at each covered corner. A trajectory needs all 32 corners.
    edge = inside & (np.abs(distance) <= 1.)
    sign = distance[edge] >= 0.
    error = np.abs(pred[edge]-distance[edge])
    result = dict(windows=len(fail), corner_total=inside.size, corner_covered=int(inside.sum()),
                  band_n=len(sign), band_inside=int(sign.sum()), band_outside=int((~sign).sum()),
                  band_mae_m=average(error), band_bacc=balanced(sign, logits[edge] >= 0),
                  band_sdf_bacc=balanced(sign, pred[edge] >= 0),
                  **ranking(fail, risk, valid),
                  original=alerts(fail[:, 0], risk[:, 0], valid[:, 0], cut),
                  candidates=alerts(fail, risk, valid, cut))
    return result


def sampling_limits(half, raw_dac, official_failure, split):
    """Separate temporal subsampling from the native human-trajectory exemption."""
    raw_failure = ~np.asarray(raw_dac, dtype=bool)
    seen = (half < 0.).any(axis=(2,3))
    assert raw_failure.shape == official_failure.shape == seen.shape
    assert not (official_failure & ~raw_failure).any()
    result = {}
    for part in SPLITS:
        result[part] = {}
        for col, use in (("original", 0), ("candidates", slice(None))):
            selected = (split==part, use)
            raw, official, half_hit = [x[selected] for x in (raw_failure, official_failure, seen)]
            result[part][col] = dict(raw_failures=int(raw.sum()), official_failures=int(official.sum()),
                exempt=int((raw & ~official).sum()), missed_raw=int((raw & ~half_hit).sum()),
                missed_official=int((official & ~half_hit).sum()))
    return result


def summarize(inputs, sample, margins, fail, split, drive):
    results = {}
    valid = sample.inside.all(axis=(2, 3))
    for name, (sdf, logit) in inputs.items():
        values = sample(sdf)
        logits = values if name == GRID else sample(logit)
        risk = -logits.min(axis=(2, 3))
        negatives = risk[(split == "cal") & valid[:, 0] & ~fail[:, 0], 0]
        cut = threshold(negatives)
        def subset(mask):
            return metrics(margins[mask], fail[mask], sample.inside[mask], values[mask],
                           logits[mask], valid[mask], risk[mask], cut)
        result = dict(cut=cut, calibration_negatives=len(negatives), fp_budget=len(negatives)//100,
                      splits={}, drives={})
        for part in SPLITS:
            use = split == part
            result["splits"][part] = subset(use)
            if name == GRID:
                result["splits"][part]["raw_zero_cut"] = alerts(fail[use], risk[use], valid[use], 0.)
            result["drives"][part] = {str(k): subset(use & (drive == k)) for k in np.unique(drive[use])}
        assert result["splits"]["cal"]["original"]["fp"] <= result["fp_budget"]
        results[name] = result
    return results


def differences(results):
    """Positive differences consistently denote improvements. No ordering by best result."""
    out = {}
    models = [a for a in results if a != GRID]
    for i, name in enumerate(models):
        for ref in models[:i]:
            block = out[name+"-vs-"+ref] = {}
            for part in SPLITS:
                compare = block[part] = {}
                for metric, direction in (("band_mae_m", -1.), ("band_bacc", 1.), ("auc", 1.)):
                    a, b = (results[k]["drives"][part] for k in (name, ref))
                    diff = {k: direction*(a[k][metric]-b[k][metric]) for k in a
                            if a[k][metric] is not None and b[k][metric] is not None}
                    v = np.asarray(list(diff.values()))
                    compare[metric] = dict(per_drive=diff, mean_improvement=average(v),
                        wins=int((v > 1.e-10).sum()), losses=int((v < -1.e-10).sum()),
                        ties=int((abs(v) <= 1.e-10).sum()),
                        without_best=average(np.sort(v)[:-1]))
    return out


def csv_report(results):
    stream = io.StringIO(newline="")
    writer = None
    for name, item in results.items():
        for part in SPLITS:
            split = item["splits"][part]
            for drive, stats in [("", split), *item["drives"][part].items()]:
                row = dict(arm=name, split=part, drive=drive, cut=item["cut"])
                row.update((k,v) for k,v in stats.items() if not isinstance(v,dict))
                for key in ("original","candidates"):
                    row.update((key+"_"+k,v) for k,v in stats[key].items())
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
    return stream.getvalue().encode("utf-8")


def self_test():
    test = Sample(np.array([[[0.,0.],[1.,1.],[.3,.9],[1.01,.3]]]), (0,0), 1., (2,2))
    out = test(np.array([[[0.,1.],[10.,11.]]]))
    np.testing.assert_allclose(out[0,:3],[0.,11.,3.9])
    assert np.isnan(out[0,3])
    assert threshold(np.arange(100)) == 98.
    assert threshold(np.arange(99)) == 98.
    assert threshold(np.ones(175)) == 1.
    y = np.array([[1,0,1,0],[1,1,1,1]],bool)
    z = np.array([[2.,1.,1.,np.nan],[1.,2.,1.,1.]])
    assert ranking(y,z,np.isfinite(z)) == dict(auc=.75,auc_windows=1,auc_pairs=2)
    alert = alerts(y,z,np.isfinite(z),1.)
    assert alert["tp"]==2 and alert["fp"]==0 and alert["out_of_grid"]==1


def run():
    label_file = "labels_wide.npz" if (OUT/"labels_wide.npz").is_file() else "labels.npz"
    files = ["roster.json", "inputs.npz", "predictions.npz", label_file]
    files += [f.replace(".npz", ".json") for f in files[1:] if (OUT/f).with_suffix(".json").exists()]
    if (OUT/"PROTOCOL.md").exists():
        files.append("PROTOCOL.md")
    refs = {f:sha(OUT/f) for f in files}
    rows = json.loads((OUT/"roster.json").read_bytes())["rows"]
    token = [r["token"] for r in rows]
    split = np.array([r["split"] for r in rows])
    drive = np.array([r["drive"] for r in rows])
    n = len(token)
    assert len(set(token)) == n == 1149
    assert [int((split==s).sum()) for s in SPLITS] == [791,175,183]
    assert [len(set(drive[split==s])) for s in SPLITS] == [13,3,3] and len(set(drive)) == 19
    with np.load(OUT/"inputs.npz",allow_pickle=False) as x, np.load(OUT/label_file,allow_pickle=False) as y, \
         np.load(OUT/"predictions.npz",allow_pickle=False) as z:
        for source in (x,y,z):
            np.testing.assert_array_equal(source["token"],token)
        xy = x["xy"]
        hard = y["hard"]
        truth = y["sdf"]
        margins = y["distance"]
        fail = hard[:,:,1]<1.-1.e-10
        sampling = sampling_limits(margins,y["raw_dac"],fail,split) if "raw_dac" in y else None
        shape = truth.shape[1:]
        assert xy.shape == (n,25,8,4,2) and margins.shape == xy.shape[:-1]
        assert hard.shape == (n,25,4) and np.isfinite(hard).all() and np.isfinite(margins).all()
        assert truth.shape == (n,128,shape[1])
        label_meta = (OUT/label_file).with_suffix(".json")
        meta = json.loads(label_meta.read_bytes()) if label_meta.exists() else {}
        grid = meta.get("sdf", {})
        if not isinstance(grid,dict):
            grid = {}
        origin = grid.get("origin_m", ORIGINS[shape[1]])
        step = grid.get("spacing_m",DEFAULT_STEP)
        assert tuple(origin)==ORIGINS[shape[1]] and step==DEFAULT_STEP
        if "data" in meta:
            assert refs[label_file]==meta["data"]
        sample = Sample(xy,origin,step,shape)
        names = sorted(k[:-4] for k in z.files if k.endswith("_sdf") and k[:-4]+"_logit" in z)
        assert {"A","B","C"} <= set(names) and GRID not in names
        inputs = {k:(z[k+"_sdf"],z[k+"_logit"]) for k in names}
        inputs[GRID] = (truth,truth)
    results = summarize(inputs,sample,margins,fail,split,drive)
    report = csv_report(results)
    info = dict(source=sha(Path(__file__)), refs=refs, csv_sha256=hashlib.sha256(report).hexdigest(),
        grid=dict(shape=list(shape),origin=origin,step=step), arms=results, paired=differences(results),
        sampling=sampling,
        scope=[
          "Regression on exact planar corner distances, bilinear samples at eight half-second ticks per action.",
          "Band = covered corners with absolute true distance <= 1 m. band_bacc uses inside logits >= 0.",
          "AUC is mean within-window ordering of official DAC failures over passes. Ties earn 0.5.",
          "Risk = minus minimum inside logit. Out-of-grid paths are excluded from AUC and alarms and counted.",
          "One calibration cut per arm using only fully covered compliant original actions, strict > cut.",
          "The 1% false alarm budget applies only to calibration originals. Same cut for all candidates.",
          "Fit predictions are out of fold for the learned head. Fit and calibration results are diagnostic.",
          "Map_grid uses signed distances as logits for a geometric reference, never a policy. It may miss",
          "between-sample excursions or disagree with human exemptions. It is not a strict upper bound.",
          "Drives with undefined paired metrics are skipped. Positive paired numbers denote improvement."])
    assert refs == {f:sha(OUT/f) for f in files}
    for key,value in (("metrics.csv",report),("eval.json",(json.dumps(info,indent=2,allow_nan=False)+"\n").encode())):
        path = OUT/key
        if path.exists():
            assert path.read_bytes()==value, "Existing evaluation has different inputs: "+key
        else:
            path.write_bytes(value)
    for name,r in results.items():
        for split_name in ("fit","test"):
            s=r["splits"][split_name]
            a=s["original"]
            print(name,split_name,"MAE,BAcc,AUC",*[round(s[k],5) if s[k] is not None else "-" for k in ("band_mae_m","band_bacc","auc")],
                  "TP/P,FP/N",f"{a['tp']}/{a['positives']}",f"{a['fp']}/{a['negatives']}","skipped",s["candidates"]["out_of_grid"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--self-test",action="store_true",help="Only check interpolation, ties, masks and thresholds.")
    self_test()
    if not cli.parse_args().self_test:
        run()
