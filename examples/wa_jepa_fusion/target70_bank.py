"""Small-bank terminal and lateral corrections defined entirely from the frozen ego proposal."""
import math
from pathlib import Path
import numpy as np
from peer_rank_paths import LAB,A,HARD,DEST as PRIOR,PANEL,groups,sha,variants,checksum,read

DEST = LAB/"target70-v1"
OFFSETS = [(0.,s) for s in (-.7,.7,-1.4,1.4)]+[(s,0.) for s in (-3.,-1.5,1.5,3.)]+[
    (ds,dy) for ds in (-2.,2.) for dy in (-1.8,-.9,.9,1.8)]
N = 4+len(OFFSETS)


def curve(path,ds,dy):
    ref=np.asarray(path,float)
    if ref.shape!=(8,3) or not np.isfinite(ref).all():
        raise ValueError("Expected eight finite ego poses")
    segment=np.diff(np.vstack([[0.,0.],ref[:,:2]]),axis=0)
    length=np.linalg.norm(segment,axis=1)
    total=length.sum()
    if total<.05:
        return ref.tolist()
    u=np.cumsum(length)/total
    ramp=u**3*(10.-15.*u+6.*u*u)
    slope=30.*(u*(1.-u))**2/total
    yaw=np.unwrap(np.r_[0.,ref[:,2]])
    curvature=np.divide(np.diff(yaw),length,out=np.zeros(8),where=length>.05)
    curvature=np.clip(curvature,-.3,.3)
    ds=float(np.clip(ds,-.21*total,.21*total))
    dy=float(np.clip(dy,-.009*total*total,.009*total*total))
    c,s=np.cos(yaw[1:]),np.sin(yaw[1:])
    result=ref.copy()
    result[:,0]+=ramp*(ds*c-dy*s)
    result[:,1]+=ramp*(ds*s+dy*c)
    direction=yaw[1:]+np.arctan2(dy*slope+curvature*ds*ramp,1.+ds*slope-curvature*dy*ramp)
    result[:,2]=np.arctan2(np.sin(direction),np.cos(direction))
    return result.tolist()


def bank(path):
    return variants(path)+[curve(path,*v) for v in OFFSETS]


def main():
    import navhard_score as ns
    stages,full=ns.split()
    pred=ns.read_predictions(A,stages)
    rows={}
    for pair,children in groups().items():
        assert full[pair]==children
        for t in (*pair,*(v for p in children for v in p)):
            stage,path,digest=pred[t]
            paths=bank(path)
            assert len(paths)==N and paths[0]==path
            rows[t]=dict(stage=stage,source=digest,paths=paths)
    assert len(rows)==218
    ns.write_json(DEST/"bank.json",dict(rows=rows,source=sha(Path(__file__)),panel=sha(PANEL),
      protocol=sha(DEST/"PROTOCOL.md"),origins=[sha(A/f"stage_{s}.jsonl") for s in ("one","two")]))
    print(len(rows),N)


if __name__=="__main__":
    main()
