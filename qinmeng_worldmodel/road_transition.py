"""Pure functions for a relative road-loss head and a paired immediate-value head."""
import numpy as np

from . import failure_world as cf

MODES=("risk","value","both")
SEEDS=(731,732)


def describe(d,paths):
    """One vector per footprint sequence, with no action index, drive or stage field."""
    d,paths=np.asarray(d,np.float32),np.asarray(paths,np.float32)
    if (d.shape!=(len(paths),25,41,4) or paths.shape!=(len(paths),25,8,3)
            or not np.isfinite(d).all() or not np.isfinite(paths).all()):
        raise ValueError("Expected finite 10 Hz distances and 25 eight-knot paths")
    nearest=d.min(-1)
    # The current pose supplies context. Caution exposure is only accrued in the future.
    future=nearest[...,1:]
    quarter=future.reshape(len(d),25,4,10)
    gap=np.maximum(.2-future,0.)
    points=paths[...,:2]
    velocity=np.diff(points,axis=-2,prepend=np.zeros_like(points[:,:,:1]))*2
    speeds=np.linalg.norm(velocity,axis=-1)
    yaw=paths[...,2]
    v=[d[:,:,0],d[:,:,1:].min(2),d[:,:,-1],nearest.min(-1,keepdims=True),
       future.argmin(-1,keepdims=True)/40.,quarter.min(-1),quarter.mean(-1),
       (future<0).mean(-1,keepdims=True),(gap>0).mean(-1,keepdims=True),
       gap.mean(-1,keepdims=True),gap.max(-1,keepdims=True),
       points[:,:,1::2].reshape(len(d),25,8),speeds[:,:,1::2],
       np.sin(yaw[:,:,1::2]),np.cos(yaw[:,:,1::2])]
    return np.concatenate(v,axis=-1).astype(np.float32)


def pairs(x,reverse=False):
    b=x[:,1:]
    a=np.broadcast_to(x[:,:1],b.shape)
    if reverse:
        a,b=b,a
    return np.concatenate((a,b,b-a),axis=-1).reshape(len(x)*24,-1)


def targets(road,q):
    if (road.shape!=q.shape or road.shape!=(len(q),25)
            or not np.isfinite(q).all() or not np.isin(road,[0,1]).all()):
        raise ValueError("Expected binary DAC and aligned immediate scores")
    loss=road[:,1:]<road[:,:1]
    repair=road[:,1:]>road[:,:1]
    return np.stack([loss,repair,np.broadcast_to(q[:,:1],loss.shape),q[:,1:]],-1).reshape(-1,4)


def fit(x,road,q,drive):
    from sklearn.ensemble import ExtraTreesRegressor
    _,index,counts=np.unique(drive,return_counts=True,return_inverse=True)
    weight=np.tile(np.repeat(1./counts[index],24),2)
    y=targets(road,q)
    y=np.vstack([y,y[:,[1,0,3,2]]])
    xp=np.vstack([pairs(x),pairs(x,True)])
    models=[]
    for seed in SEEDS:
        model=ExtraTreesRegressor(n_estimators=64,max_depth=16,min_samples_leaf=16,
                                  max_features=.28,n_jobs=2,random_state=seed)
        models.append(model.fit(xp,y,sample_weight=weight))
    return models


def infer(models,x):
    raw=pairs(x)
    v=np.mean([m.predict(raw) for m in models],axis=0).reshape(len(x),24,4)
    values=np.column_stack([v[:,:,2].mean(1),v[:,:,3]])
    return np.pad(v[:,:,0],((0,0),(1,0))),np.pad(v[:,:,1],((0,0),(1,0))),values


def calibrator(raw,road):
    from sklearn.isotonic import IsotonicRegression
    loss=road[:,1:]<road[:,:1]
    model=IsotonicRegression(y_min=0.,y_max=1.,out_of_bounds="clip")
    model.fit(raw[:,1:].ravel(),loss.ravel().astype(float))
    return dict(x=model.X_thresholds_.tolist(),y=model.y_thresholds_.tolist())


def calibrate_probability(raw,curve):
    r=np.interp(raw,curve["x"],curve["y"])
    r[:,0]=0.
    return r


def revised(mode,paths,base,road,values):
    """Replace exactly one WA risk or update immediate value, or perform both."""
    if (mode not in MODES or values.shape!=road.shape or values.shape!=paths.shape[:2]
            or not np.isfinite(road).all() or (road<0).any() or (road>1).any()
            or not np.isfinite(values).all() or (values<0).any() or (values>1).any()):
        raise ValueError("Invalid mode or road forecast")
    risk=base["risk"].copy()
    if mode in ("risk","both"):
        risk[:,:,1]=np.maximum(base["student"][:,:,1],road)
    joint=base["joint"]
    if mode in ("value","both"):
        joint=cf.backup(.5*(base["now"]+values),base["future"],"cf")
    return cf.propose(paths,joint,risk)


def anchored(proposal,cut,anchor,complete):
    if (anchor.shape!=proposal.action.shape or complete.shape!=anchor.shape or complete.dtype!=bool
            or not np.issubdtype(anchor.dtype,np.integer) or np.any((anchor<0)|(anchor>=25))):
        raise ValueError("Invalid reference action or map coverage")
    return np.where((anchor==0)&complete,proposal.select(cut),anchor)
