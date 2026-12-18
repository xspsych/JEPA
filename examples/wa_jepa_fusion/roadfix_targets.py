"""Post-hoc roster only. Never imported by the fit, calibration or decision scripts."""
import csv
import json
from pathlib import Path
import numpy as np
from gsroad_eval import OUT as GS,sha

LAB=GS.parent
OUT=LAB/"roadfix-v1"
OLD=LAB/"roadmargin-v1"
CF=LAB/"failure70-v1"
ADV=LAB/"advantage70-v1"


def read(f):
    return json.loads(f.read_bytes())


def main():
    OUT.mkdir(exist_ok=True)
    table=OLD/"hard_cf.csv"
    assert sha(table)==read(OLD/"MANIFEST.json")["hashes"][table.name]
    hard={r["token"]:r for r in csv.DictReader(table.read_text().splitlines())}
    refs=[table,OLD/"MANIFEST.json"]
    tokens=[]
    for tag in ("","panel"):
        f=CF/tag/"issued.json"
        d=read(f)
        assert sha(f)==read(CF/"signatures.json")[f.relative_to(CF).as_posix()]
        p=ADV/tag/"predicted.npz"
        assert sha(p)==read(p.with_name("issued.json"))["refs"]["predicted.npz"]
        refs.extend([f,p])
        with np.load(p) as z:
            np.testing.assert_array_equal(z["token"],list(d["rows"]))
            blocked=(z["wa_risk"][:,1:,1]>.05).all(1)
        for i,(t,row) in enumerate(d["rows"].items()):
            if (t in hard and float(hard[t]["drivable_area_compliance"])<1.-1.e-10
                and row["choices"]["history"]["action"]==0 and blocked[i]):
                assert int(hard[t]["action"])==row["choices"]["cf"]["action"]==0
                tokens.append(t)
    assert len(tokens)==len(set(tokens))==106
    packet=dict(tokens=tokens,refs={p.relative_to(LAB).as_posix():sha(p) for p in refs},
                source=sha(Path(__file__)),purpose="Diagnostic only. Enumerate actions 1 to 24.")
    dest=OUT/"targets.json"
    if dest.exists():
        assert read(dest)==packet
    else:
        dest.write_text(json.dumps(packet,indent=2)+"\n",encoding="utf-8")
    print(len(tokens),sha(dest),flush=True)


if __name__=="__main__":
    main()
