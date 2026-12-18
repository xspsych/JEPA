"""Motion-compensated temporal decomposition, separate encoders, and independent vehicle supervision."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .hierarchical_return import TIMES, DIM, SLOW, mlp
from .wide_horizon import WideHorizon

CELLS=16
BRANCHES=("wa","dino")
# split route, compensate ego, use vehicle targets, predict both future latents
SPECS={
    "split":(True,True,True,True),
    "no_ego":(True,False,True,True),
    "no_actors":(True,True,False,True),
    "joint":(False,True,True,True),
    "split_wa":(True,True,True,False),
    "delta":(False,False,False,True),
}


def ego_features(history):
    """Historical velocities only. Approximate displacement between centers of two frame pairs."""
    h=np.asarray(history,dtype=float)
    if h.ndim!=3 or h.shape[1:]!=(25,40) or not np.isfinite(h[:,:,:9]).all():
        raise ValueError("Expected four-frame ego history")
    if not np.allclose(h[:,:,:9],h[:,:1,:9],atol=1.e-6,rtol=0):
        raise ValueError("Ego history must be independent of candidate")
    a=h[:,0,:9].reshape(-1,3,3)
    x,y,r=(a@np.array([.25,.5,.25])).T
    return np.stack([x,y,r,np.abs(r),x*r,x*x,np.hypot(x,y)*np.abs(r)],1)


def fit_ego(history,packet,penalty=.05):
    """Fit an additive drift using only observations and egomotion on fitting drives."""
    command=ego_features(history)
    scale=np.sqrt((command**2).mean(0)).clip(1.e-5)
    x=np.clip(command/scale,-6,6)
    out={"scale":scale}
    for name in BRANCHES:
        z=packet[name+"24"]
        if z.shape!=(len(x),2,DIM) or not np.isfinite(z).all():
            raise ValueError("Unexpected visual packet")
        # No intercept. Zero measured movement gives zero correction.
        change=z[:,1].astype(float)-z[:,0]
        out[name]=np.linalg.solve(x.T@x+penalty*len(x)*np.eye(x.shape[1]),x.T@change)
    return out


def separate(history,packet,alignment,compensate=True):
    """For each encoder, decompose current = stable + 0.5 * change exactly before normalization."""
    x=np.clip(ego_features(history)/alignment["scale"],-6,6)
    stable,change,current=[],[],[]
    for name in BRANCHES:
        z=packet[name+"24"]
        if z.shape!=(len(x),2,DIM) or not np.isfinite(z).all():
            raise ValueError("Invalid channel shape or value")
        correction=(x@alignment[name]).astype(np.float32) if compensate else 0.
        earlier=z[:,0]+correction
        stable.append(.5*(z[:,1]+earlier))
        change.append(z[:,1]-earlier)
        current.append(z[:,1])
    return tuple(np.concatenate(v,axis=1).astype(np.float32) for v in (stable,change,current))


def observed(d,p,alignment,mode):
    """The historical shared input takes S, while the memory's final difference takes R."""
    if mode=="delta":
        return np.concatenate([p["wa24"],p["dino24"]],axis=-1)
    s,r,_=separate(d["history"],p,alignment,SPECS[mode][1])
    return np.stack([s-r,s],axis=1)


def vehicle_cells(frame):
    """Two independent binary presence maps, for training or held-out diagnostics only."""
    ann=frame["anns"]
    classes=np.asarray(ann["gt_names"])
    boxes=np.asarray(ann["gt_boxes"],float).reshape(-1,7)
    velocity=np.asarray(ann["gt_velocity_3d"],float).reshape(-1,3)
    if not len(boxes)==len(velocity)==len(classes):
        raise ValueError("Vehicle annotations misaligned")
    keep=(classes=="vehicle")&np.isfinite(boxes[:,:2]).all(1)&np.isfinite(velocity[:,:2]).all(1)
    xy=boxes[keep,:2]
    speed=np.linalg.norm(velocity[keep,:2],axis=1)
    dist=np.linalg.norm(xy,axis=1)
    index=np.floor((np.arctan2(xy[:,1],xy[:,0])+np.pi/8)/(np.pi/4)).astype(int)%8
    index+=(dist>=20).astype(int)*8
    flags=np.zeros((2,CELLS),np.float32)
    counts=[]
    for j,kind in enumerate((speed>=1.,speed<=.3)):
        active=kind&(dist<=40)
        flags[j,index[active]]=1
        counts.append(int(active.sum()))
    return flags,counts


def actor_weight(labels):
    freq=labels.float().mean(0)
    return ((1-freq)/freq.clamp_min(.01)).clamp(1.,8.)


class SeparateHorizon(WideHorizon):
    """Fast and slow initial states read disjoint visual slices. Physical inputs remain shared."""
    def __init__(self,widths,mode="memory",*,variant):
        routed,_,actors,dual=SPECS[variant]
        super().__init__(widths,mode,hidden=192,dual=dual)
        self.variant=variant
        self.routed=routed
        self.actors=actors
        if (widths["shared"],widths["memory"])!=(153,62):
            raise ValueError("Requires 24 WA + 24 DINO features")
        if routed:
            del self.state
            self.fast_start=mlp(119+48,192,128)
            self.slow_start=mlp(119+48,96,64)
        if actors:
            self.moving=nn.Linear(128,CELLS)
            self.stopped=nn.Linear(64,CELLS)

    def start(self,shared,memory):
        if not self.routed:
            return super().start(shared,memory)
        common=torch.cat([shared[:,48:],memory[:,:-48]],dim=-1)
        fast=self.fast_start(torch.cat([memory[:,-48:],common],dim=-1))
        slow=self.slow_start(torch.cat([shared[:,:48],common],dim=-1))
        return torch.cat([fast,slow],dim=-1)

    def rollout(self,state,u,targets=False):
        if not self.routed:
            return super().rollout(state,u,targets)
        if u.ndim!=3 or u.shape[-1]!=3 or u.shape[1]%4 or not u.shape[1] or state.shape!=(len(u),192):
            raise ValueError("Invalid latent or action sequence")
        action=self.motion(u)
        fast,slow=state.split(self.sizes,-1)
        fine,coarse={},{}
        for step,cmd in enumerate(action.unbind(1),1):
            fast=self.fine(cmd,fast)
            if step%4==0:
                avg=action[:,step-4:step].mean(1)
                slow=self.coarse(torch.cat([torch.zeros_like(fast),avg],-1),slow)
                if targets:
                    coarse[step]=(self.slow_out(slow),self.dino_slow(slow)) if self.dual else (self.slow_out(slow),)
            if targets and step in TIMES:
                fine[step]=(self.fine_out(fast),self.dino_fine(fast)) if self.dual else (self.fine_out(fast),)
        return torch.cat([fast,slow],-1),fine,coarse

    def vehicles(self,state):
        if not self.actors:
            raise ValueError("This ablation has no vehicle supervision")
        a,b=state.split(self.sizes,-1)
        return torch.stack([self.moving(a),self.stopped(b)],1)


def loss(net,x,z,recorded,links,i):
    """Supervise change from current z, future stable observations, and current vehicle presence."""
    state=net.start(x["shared"][i],x["memory"][i])
    _,fine,coarse=net.rollout(state,recorded[i],True)
    errors=[]
    for col,k in enumerate(TIMES):
        dst=links[i,col]
        ok=dst>=0
        if not ok.any():
            continue
        idx=dst[ok]
        change=z["current"][idx]-z["current"][i[ok]]
        fast=[(pred[ok]-change[:,j]).square().mean() for j,pred in enumerate(fine[k])]
        errors.append(torch.stack(fast).mean())
        if k in coarse:
            slow=[(pred[ok]-z["stable"][idx,j,:SLOW]).square().mean() for j,pred in enumerate(coarse[k])]
            errors.append(torch.stack(slow).mean())
    visual=torch.stack(errors).mean() if errors else state.sum()*0.
    if net.actors:
        logits=net.vehicles(state)
        presence=F.binary_cross_entropy_with_logits(logits,z["labels"][i],pos_weight=z["weight"])
        return visual+.5*presence
    return visual
