"""Paired supervision on one fixed action set, separate from all selection and data loading."""
from itertools import product
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .trajectory_value import Proposal

SEEDS=(721,722,723)
HEADS={"control":("truth","absolute"),"distill":("teacher","absolute"),
       "relative":("truth","relative"),"joint":("teacher","relative")}
MIX=.35
LIMIT=.05


def labels(hard,logits,fraction=MIX):
    """Only when the reference fully complies does noncompliance imply a relative loss."""
    if (hard.ndim!=3 or hard.shape[1:]!=(25,4) or logits.shape!=hard[:,:,:3].shape
            or not 0<=fraction<=1 or not torch.isfinite(logits).all() or not torch.isfinite(hard).all()
            or (hard<0).any() or (hard>1).any()):
        raise ValueError("Need aligned finite ground truth and three compliance logits")
    truth=(hard<hard[:,:1]-1.e-10).float()
    eligible=hard[:,:1,:3]>=1.-1.e-10
    mixed=truth.clone()
    soft=(-logits[:,1:]).sigmoid()
    mixed[:,1:,:3]=torch.where(eligible,truth[:,1:,:3].lerp(soft.float(),fraction),truth[:,1:,:3])
    return truth,mixed


def pair(h):
    ref=h[:,:1].expand_as(h)
    return torch.cat((h,ref,h-ref),-1)


def encode(width):
    return nn.Sequential(nn.Linear(width,160),nn.SiLU(),nn.Linear(160,96),nn.SiLU())


class Risk(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.base=encode(width)
        self.score=nn.Sequential(nn.Linear(288,128),nn.SiLU(),nn.Linear(128,4))

    def forward(self,x):
        return self.score(pair(self.base(x)))


class Return(nn.Module):
    """Predicted immediate score times a conditional score for each possible next plan."""
    def __init__(self,width):
        super().__init__()
        self.base=encode(width)
        self.condition=nn.Sequential(nn.Linear(288,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
        self.now=nn.Linear(64,1)
        self.tail=nn.Sequential(nn.Linear(64+24+6,64),nn.SiLU(),nn.Linear(64,1))
        self.register_buffer("intent",torch.eye(6))

    def forward(self,x,next_step):
        h=self.condition(pair(self.base(x)))
        n,k=h.shape[:2]
        if next_step.shape!=(n,k,6,24):
            raise ValueError("One descriptor per continuation required")
        stage=h[:,:,None].expand(-1,-1,6,-1)
        u=self.intent[None,None].expand(n,k,-1,-1)
        now=self.now(h).sigmoid().squeeze(-1)
        tail=self.tail(torch.cat((stage,next_step,u),-1)).sigmoid().squeeze(-1)
        return now,now[:,:,None]*tail


def delta(q):
    return q[:,1:]-q[:,:1]


def relative_loss(p,y):
    gain=delta(p)
    observed=delta(y)
    margin=observed.abs().clamp_max(.08)
    wrong=F.relu(margin-observed.sign()*gain)
    return ((gain-observed).square()+.25*wrong).mean(1)


def objective(scores,truth,weight,tail_weight,relative):
    current,future=scores
    y,z=truth
    valid=tail_weight>0
    loss=(current-y).square().mean(1)
    if relative:
        loss=loss+relative_loss(current,y)
    total=(weight*loss).mean()
    if valid.any():
        q,r=future[valid],z[valid]
        term=(q-r).square().mean((1,2))
        if relative:
            term=term+relative_loss(q.amax(2),r.amax(2))
            term=term+.25*(delta(q)-delta(r)).square().mean((1,2))
        total=total+(tail_weight[valid]*term).sum()/len(current)
    return total


def propose(paths,instant,joint,risk):
    n=len(paths)
    if (paths.shape!=(n,25,8,3) or instant.shape!=(n,25) or joint.shape!=(n,25,6)
            or risk.shape!=(n,25,4) or not all(np.isfinite(v).all() for v in (paths,instant,joint,risk))
            or (risk<0).any() or (risk>1).any() or (joint<0).any() or (joint>instant[...,None]+1.e-6).any()
            or (instant<0).any() or (instant>1).any()):
        raise ValueError("Invalid trajectory or probability")
    dist=np.linalg.norm(paths[...,:2]-paths[:,:1,:,:2],axis=-1)
    cost=.004*dist[:,:,-1]+.006*dist.mean(2)
    best=joint.max(2)
    utility=best-best[:,:1]-cost
    eligible=(risk.max(-1)<=LIMIT)&(instant>=instant[:,:1]-.01)
    eligible[:,0]=True
    selected=np.where(eligible,utility,-np.inf).argmax(1)
    return Proposal(selected,utility[np.arange(n),selected],eligible,utility)


def enumerate_pairs(paths,instant,joint,risk):
    """Independent evaluation in candidate-major order; first tied candidate wins."""
    n=len(paths)
    win=np.zeros(n,dtype=int)
    value=joint[:,0].max(1).copy()
    baseline=value.copy()
    for a,k in product(range(1,25),range(6)):
        ok=(risk[:,a]<=LIMIT).all(-1)&(instant[:,a]>=instant[:,0]-.01)
        distance=np.sqrt(((paths[:,a,:,:2]-paths[:,0,:,:2])**2).sum(2))
        q=joint[:,a,k]-(.004*distance[:,-1]+.006*distance.mean(1))
        improves=ok&(q>value)
        win[improves]=a
        value[improves]=q[improves]
    return win,value-baseline
