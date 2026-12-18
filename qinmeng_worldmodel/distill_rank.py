"""Discrete trajectory distillation, labels and a portable sensor-only scoring policy."""
import numpy as np
from . import trajectory_value as tv


def teacher_set(paths,metrics,count=4,min_ade=1.):
    """Replay an offline teacher, then select diverse, fully feasible targets."""
    n=len(paths)
    paths=tv.finite("teacher paths",paths,(n,8,3))
    metrics=tv.finite("teacher metrics",metrics,(n,8))
    if count<1 or min_ade<=0 or np.any((metrics<0)|(metrics>1.+1.e-10)):
        raise ValueError("Invalid replay target or diversity budget")
    pool=np.flatnonzero(metrics[:,:4].min(1)>=1.-1.e-10)
    if not len(pool):
        return []
    quality=metrics[:,4:]@np.array([5.,5.,2.,2.])/14.
    chosen=[int(pool[np.argmax(quality[pool])])]
    while len(chosen)<count:
        d=np.linalg.norm(paths[pool,None,:,:2]-paths[None,chosen,:,:2],axis=-1).mean(2).min(1)
        if d.max()<min_ade:
            break
        chosen.append(int(pool[np.argmax(d)]))
    return chosen


def assign(targets,student,hard):
    """Use full-pass training labels only here. Retain the primary target if slots run out."""
    from scipy.optimize import linear_sum_assignment
    tv.finite("student",student,(25,8,3))
    tv.finite("hard",hard,(25,4))
    tv.finite("targets",targets,(len(targets),8,3))
    valid=np.flatnonzero(hard.min(1)>=1.-1.e-10)
    if not len(valid) or not len(targets):
        return [],[]
    distance=np.linalg.norm(targets[:len(valid),None,:,:2]-student[None,valid,:,:2],axis=-1).mean(2)
    r,c=linear_sum_assignment(distance)
    assert len(r)==min(len(valid),len(targets))
    return valid[c].tolist(),distance[r,c].tolist()


def adjacent(paths,hard):
    """Nearest safe counterexample for each unsafe trajectory under ADE and final-distance caps."""
    n=len(paths)
    tv.finite("paths",paths,(n,25,8,3))
    tv.finite("metrics",hard,(n,25,4))
    safe=(hard>=1.-1.e-10).all(2)
    out=np.full((n,25),-1,dtype=int)
    for i in range(n):
        good=np.flatnonzero(safe[i])
        bad=np.flatnonzero(~safe[i])
        if not len(good) or not len(bad):
            continue
        dist=np.linalg.norm(paths[i,bad,None,:,:2]-paths[i,None,good,:,:2].reshape(1,len(good),8,2),axis=-1)
        ade=dist.mean(2)
        score=np.where((ade<=2.)&(dist[:,:, -1]<=4.),ade,np.inf)
        ok=np.isfinite(score.min(1))
        out[i,bad[ok]]=good[score.argmin(1)[ok]]
    return out


def features(paths,camera,history):
    state=tv.descriptors(paths,camera,history)
    return np.concatenate([state,state-state[:,:1]],axis=2)


def predict(data,x):
    """Read exported arrays without PyTorch or sklearn. One head per task and seed."""
    x=np.asarray(x,dtype=np.float32)
    tv.finite("features",x,(len(x),25,len(data["mean"])))
    z=np.clip((x-data["mean"])/data["std"],-6.,6.)
    out={}
    for head in ("single","multi","plain","corrected"):
        prob=[]
        for i in range(int(data["seeds"].size)):
            y=z
            for j in range(3):
                name=f"{head}_{i}_{j}"
                y=y@data[name+"_W"]+data[name+"_b"]
                if j<2:
                    y=np.maximum(y,0.)
            if head in ("single","multi"):
                y=y[:,:,0].astype(float)
                a=np.exp(y-y.max(axis=1,keepdims=True))
                prob.append(a/a.sum(axis=1,keepdims=True))
            else:
                prob.append(1./(1.+np.exp(-np.clip(y.astype(float),-50.,50.))))
        out[head]=np.mean(prob,axis=0)
    return out


def shortlist(probs):
    if probs.ndim!=2 or probs.shape[1]!=25 or not np.isfinite(probs).all():
        raise ValueError("Expected 25 nomination probabilities")
    return np.argsort(-probs[:,1:],axis=1,kind="stable")[:,:4]+1


def decide(paths,scores,ids=None):
    """All legal inputs come from sensor observations, trajectories and predicted scores."""
    n=len(paths)
    tv.finite("paths",paths,(n,25,8,3))
    tv.finite("predictions",scores,(n,25,5))
    if np.any((scores<0)|(scores>1.)):
        raise ValueError("Predictions must be probabilities")
    eligible=(scores[:,:,:4]>=scores[:,:1,:4]-.05).all(axis=2)
    if ids is not None:
        if (ids.shape!=(n,4) or ids.dtype.kind not in "iu" or (ids<1).any() or (ids>24).any()
                or (np.diff(np.sort(ids,axis=1),axis=1)==0).any()):
            raise ValueError("Expected four distinct alternative actions")
        allowed=np.zeros((n,25),bool)
        allowed[:,0]=True
        allowed[np.arange(n)[:,None],ids]=True
        eligible &= allowed
    distance=np.linalg.norm(paths[:,:,:,:2]-paths[:,:1,:,:2],axis=-1)
    utility=scores.prod(2)-.004*distance[:,:,-1]-.006*distance.mean(2)
    utility=utility-utility[:,:1]
    a=np.where(eligible,utility,-np.inf).argmax(axis=1)
    return tv.Proposal(a,utility[np.arange(n),a],eligible,utility)


def proposals(paths,p):
    return {**{k+suffix:decide(paths,p[source],shortlist(p[k])) for k in ("single","multi")
               for source,suffix in (("plain",""),("corrected","_corrected"))},
            "full_plain":decide(paths,p["plain"]),"full_corrected":decide(paths,p["corrected"])}
