"""Action-conditioned, failure-weighted latent rollout and finite counterfactual backups."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .hierarchical_return import actions,mlp
from .trajectory_value import Proposal

VARIANTS=("cf","uniform","sparse","no_state")
SEEDS=(721,722)
LIMIT=.05


def commands(paths):
    if paths.shape[-2:]!=(8,3):
        raise ValueError("Each plan requires eight half-second poses")
    v=actions(paths)/np.array([6.,1.5,.2])
    return np.clip(v,-6.,6.).astype(np.float32).reshape(*paths.shape[:-2],4,6)


class World(nn.Module):
    """One common prior per scene, 25 action-conditioned states, then six controls per state."""
    def __init__(self):
        super().__init__()
        self.initial=mlp(215,112,64)
        self.first=nn.GRUCell(6,64)
        self.observation=mlp(64,48,8)
        self.local=mlp(565,128,64)
        self.endpoint=mlp(64+64+8,96,48)
        self.immediate=nn.Linear(48,8)
        self.second=nn.GRUCell(6,48)
        self.terminal=mlp(48,48,8)

    def reach(self,context,controls,branch):
        n,k=controls.shape[:2]
        if context.shape!=(n,215) or controls.shape!=(n,k,4,6) or branch.shape!=(n,k,565):
            raise ValueError("Incompatible history and first-stage inputs")
        state=self.initial(context)[:,None].expand(-1,k,-1).reshape(-1,64)
        seq=[]
        for a in controls.unbind(2):
            state=self.first(a.reshape(-1,6),state)
            seq.append(state.reshape(n,k,64))
        future=self.observation(torch.stack(seq,2)).sigmoid()
        end=self.endpoint(torch.cat([seq[-1],future[:,:,-1],self.local(branch)],-1))
        return end,self.immediate(end),future

    def extend(self,end,requested):
        n,k=end.shape[:2]
        if requested.shape!=(n,6,4,6) or end.shape!=(n,k,48):
            raise ValueError("Expected 6 local successor requests per scene")
        h=end[:,:,None].expand(-1,-1,6,-1).reshape(-1,48)
        for a in requested.unbind(2):
            u=a[:,None].expand(-1,k,-1,-1).reshape(-1,6)
            h=self.second(u,h)
        return self.terminal(h).reshape(n,k,6,8)


def world_weights(drives,failure,valid,extra=.25):
    """Equal drive mass, plus extra mass only for observed failure windows."""
    if len(drives)!=len(failure) or len(valid)!=len(failure) or not 0<=extra<1:
        raise ValueError("Invalid weights")
    def equal(mask):
        base=np.zeros(len(mask))
        if mask.any():
            _,idx,count=np.unique(drives[mask],return_inverse=True,return_counts=True)
            base[mask]=len(mask)/(len(count)*count[idx])
        return base
    special=failure&valid
    frac=extra if special.any() else 0.
    return torch.tensor((1-frac)*equal(valid)+frac*equal(special),dtype=torch.float32)


def masked_mean(x,mask):
    y=torch.where(mask,x,torch.zeros_like(x))
    return y.flatten(1).sum(1)/mask.flatten(1).sum(1).clamp_min(1)


def physical_loss(pred,truth,valid):
    diff=pred-truth
    pairs=valid[:,1:]&valid[:,:1]
    return masked_mean(diff.square(),valid)+masked_mean((diff[:,1:]-diff[:,:1]).square(),pairs)


def step_loss(logits,truth):
    """Native utility and separate predictions of 4 adverse events and 3 soft metrics."""
    pred=logits.sigmoid()
    q=pred[...,0]
    actual=truth[...,0]
    risk=F.binary_cross_entropy_with_logits(logits[...,1:5],1.-truth[...,1:5],reduction="none").mean(-1)
    soft=(pred[...,5:]-truth[...,5:]).square().mean(-1)
    return ((q-actual).square()+.5*risk+.25*soft).flatten(1).mean(1)


def contrast(pred,truth):
    delta=pred[:,1:]-pred[:,:1]
    change=truth[:,1:]-truth[:,:1]
    return ((delta-change).square()+.25*F.relu(change.abs().clamp_max(.10)-change.sign()*delta)).mean(1)


def loss(model,data,idx,weights,mode):
    current,continuation=weights
    state,now,aux=model.reach(*(data[k][idx] for k in ("context","first","x")))
    y=data["now"][idx]
    q=now[...,0].sigmoid()
    local=step_loss(now,y)+contrast(q,y[...,0])
    if mode!="no_state":
        local=local+1.5*physical_loss(aux,data["state"][idx],data["mask"][idx])
    total=(local*current[idx]).sum()
    # A training window can have two distinct simulated action banks. Give the window
    # one total weight, splitting that weight across its available banks.
    w=continuation[idx]
    rows,types=torch.where(w>0)
    if len(rows):
        dest=idx[rows]
        requested=data["requests"][dest,types]
        target=data["labels"][dest,types]
        tail=model.extend(state[rows],requested)
        joint=q[rows,:,None]*tail[...,0].sigmoid()
        actual=y[rows,:,None,0]*target[...,0]
        ahead=step_loss(tail,target)+(joint-actual).square().mean((1,2))
        ahead=ahead+contrast(joint.amax(2),actual.amax(2))
        total=total+(w[rows,types]*ahead).sum()
    return total/len(idx)


def backup(now,future,method):
    """Keep the first-stage predictions identical across the four inference ablations."""
    if now.ndim!=2 or now.shape[1]!=25 or future.shape!=(*now.shape,6):
        raise ValueError("Invalid branch dimensions")
    if not all(np.isfinite(z).all() and z.min()>=0 and z.max()<=1 for z in (now,future)):
        raise ValueError("Invalid value predictions")
    if method=="now":
        factor=np.ones_like(future)
    elif method=="shuffle":
        factor=np.roll(future,7,axis=1)
    elif method=="shared":
        factor=np.broadcast_to(future.mean(1,keepdims=True),future.shape)
    elif method=="cf":
        factor=future
    else:
        raise ValueError("Unknown backup")
    return now[...,None]*factor


def propose(paths,joint,risk):
    n=len(paths)
    if (paths.shape!=(n,25,8,3) or risk.shape!=(n,25,4) or joint.shape!=(n,25,6)
            or not all(np.isfinite(z).all() for z in (paths,joint,risk))
            or (risk<0).any() or (risk>1).any()):
        raise ValueError("Malformed policy input")
    distance=np.linalg.norm(paths[...,:2]-paths[:,:1,:,:2],axis=-1)
    cost=.004*distance[:,:,-1]+.006*distance.mean(-1)
    feasible=(risk<=LIMIT).all(-1)
    feasible[:,0]=True
    benefit=joint.max(2)-cost
    gain=benefit-benefit[:,:1]
    k=np.where(feasible,gain,-np.inf).argmax(1)
    return Proposal(k,gain[np.arange(n),k],feasible,gain)
