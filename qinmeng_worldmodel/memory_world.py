"""Shared-capacity readouts for forward-only scene memory, action and map queries."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TASKS=("clearance","lead","dac","hard","joint","near_path")
SIZES=(4,2,2,2,4,8)
WIDTH=sum(SIZES)
SEEDS=(421,422,423)
VIEWS=("B8","C8")
MODES=("static","memory","history")
POLICY=tuple(f"{v}_{m}" for m in MODES for v in VIEWS)
DIAGNOSTIC=("state","current","B8_bare","C8_bare","B8_links","B8_filter","B8_shuffle","C8_shuffle")
FIELDS=("prior","current","ema","past","action","static","dynamic","B8","C8")


def design(cache,arm,index,permutation=None):
    """Ablate complete information blocks, always leaving the same parameter shapes."""
    if arm not in (*POLICY,*DIAGNOSTIC):
        raise ValueError("Unknown memory configuration")
    v,_,mode=arm.partition("_")
    enabled={"prior","action"}
    if arm!="state":
        enabled.add("current")
    if mode:
        enabled.add(v)
    if mode in ("static","memory","links","filter","history","shuffle"):
        enabled.add("static")
    if mode in ("memory","history","shuffle","links"):
        enabled.add("dynamic")
    if mode in ("memory","history","shuffle","filter"):
        enabled.add("ema")
    if mode in ("history","shuffle"):
        enabled.add("past")
    if mode=="shuffle" and permutation is None:
        raise ValueError("Need a within-drive control")
    def field(k):
        loc=permutation[index] if mode=="shuffle" and k=="past" else index
        src=cache[k]
        return src[loc] if k in enabled else np.zeros((len(index),*src.shape[1:]),np.float32)
    scene=np.concatenate([field(k) for k in FIELDS[:4]],1)
    motion=np.concatenate([field(k) for k in FIELDS[4:7]],2)
    road=field(v if v in VIEWS else "B8")
    return scene,motion,road


def scale(data,fit):
    stats={}
    for key in FIELDS:
        a=data[key][fit]
        a=a.reshape(-1,a.shape[-1]).astype(np.float64)
        if not np.isfinite(a).all():
            raise ValueError("Missing feature in fitted packet")
        stats[key+"_mean"]=a.mean(0).astype(np.float32)
        stats[key+"_std"]=a.std(0).clip(.001).astype(np.float32)
    return stats


def normalize(data,stats):
    return {k:np.clip((data[k]-stats[k+"_mean"])/stats[k+"_std"],-6.,6.).astype(np.float32)
            for k in FIELDS}


def trunk(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Dropout(.1),nn.Linear(b,c),nn.SiLU())


class Readout(nn.Module):
    """One shared scene vector; action-specific geometry is evaluated only after observation."""
    def __init__(self,scene_width):
        super().__init__()
        self.scene=trunk(scene_width,96,32)
        self.traffic=trunk(32+48+56+56,96,48)
        self.spatial=trunk(32+48+28,80,40)
        self.flow=nn.Linear(48,14) # clearance, lead and three-time near-event distribution
        self.dac=nn.Linear(40,2)
        self.shared=trunk(88,64,32)
        self.events=nn.Linear(32,7) # any hard, joint near/DAC and immediate return
        self.change=trunk(3*32,48,2) # loss and restoration relative to action zero

    def forward(self,scene,motion,road):
        h=self.scene(scene)[:,None].expand(-1,motion.shape[1],-1)
        objects=self.traffic(torch.cat([h,motion],-1))
        geom=self.spatial(torch.cat([h,motion[:,:,:48],road],-1))
        c=self.shared(torch.cat([objects,geom],-1))
        origin=c[:,:1].expand_as(c)
        transition=self.change(torch.cat([origin,c,c-origin],-1))
        y=self.flow(objects)
        z=self.events(c)
        return torch.cat([y[:,:,:6],self.dac(geom),z[:,:,:6],y[:,:,6:],z[:,:,6:],transition],-1)


def logprob(raw):
    return torch.cat([a.log_softmax(-1) for a in raw[...,:WIDTH].split(SIZES,dim=-1)],-1)


def predict(raw):
    return torch.cat((logprob(raw).exp(),raw[...,WIDTH:].sigmoid()),-1)


def loss(raw,target):
    y=target[...,:WIDTH]
    distribution=-(logprob(raw)*y).sum()/y.sum().clamp(min=1.)
    estimate=F.binary_cross_entropy_with_logits(raw[...,WIDTH],target[...,WIDTH])
    transition=F.binary_cross_entropy_with_logits(raw[:,1:,WIDTH+1:],target[:,1:,WIDTH+1:])
    return distribution+.25*estimate+.25*transition
