"""The four fixed trajectories used exclusively in the event-ranking diagnostic."""
from pathlib import Path
import json,hashlib,math

ROOT=Path(__file__).resolve().parents[2]
LAB=ROOT/"outputs/wa-jepa-fusion"
HARD=LAB/"navhard-local-v1"
A=LAB/"navhard-qinmeng-adapt-v1/innovation_only"
DEST=LAB/"peer-ranking-v5"
PANEL=ROOT/"refine-logs/wa-jepa-qinmeng/navhard-recovery/hard-and-navtest/BASELINE_AUDIT.json"
RATES=(1.,.75,.4,0.)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checksum(path):
    return hashlib.sha256(json.dumps(path,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def groups():
    return {tuple(g["original"]):[tuple(pair) for pair in g["branches"]] for g in read(PANEL)["pilot_groups"]}


def variants(path):
    assert len(path)==8 and all(len(v)==3 and all(map(math.isfinite,v)) for v in path)
    rows=[[0.,0.,0.]]+path
    paths=[path]
    for rate in RATES[1:]:
        curve=[]
        for j in range(1,9):
            q=j-(1.-rate)*j*j/16.
            i=int(q)
            frac=q-i
            a,b=rows[i],rows[i+1]
            yaw=a[2]+frac*math.remainder(b[2]-a[2],2*math.pi)
            curve.append([a[k]+frac*(b[k]-a[k]) for k in (0,1)]+[math.remainder(yaw,2*math.pi)])
        paths.append(curve)
    return paths
