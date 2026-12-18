"""WA features -> action-conditioned two-rate latent transitions -> finite lookahead."""
import numpy as np
import torch
from torch import nn
from . import trajectory_value as tv

TIMES=(1,2,4,8,16)
DIM=24
SLOW=12


def actions(paths):
    """Local half-second increments, independent of absolute map pose."""
    p=np.asarray(paths,dtype=float)
    if p.shape[-1]!=3 or not np.isfinite(p).all():
        raise ValueError("Invalid relative poses")
    starts=np.concatenate((np.zeros_like(p[...,:1,:]),p[...,:-1,:]),axis=-2)
    d=p-starts
    c,s=np.cos(starts[...,2]),np.sin(starts[...,2])
    return np.stack([c*d[...,0]+s*d[...,1],-s*d[...,0]+c*d[...,1],
                     np.arctan2(np.sin(d[...,2]),np.cos(d[...,2]))],axis=-1)


def moments(series):
    """Two finite exponential filters, reset at the start of an allowed observation packet."""
    v=np.asarray(series,dtype=float)
    if v.ndim!=3 or v.shape[1]<1 or not np.isfinite(v).all():
        raise ValueError("Expected finite time series")
    out=[]
    for decay in (.35,.8):
        state=v[:,0].copy()
        for step in v[:,1:].transpose(1,0,2):
            state=state*decay+step*(1.-decay)
        out.append(state)
    return np.concatenate(out,axis=1)


def compress(context,params):
    x=np.asarray(context,dtype=np.float32)
    tv.finite("WA pooled context",x,(len(x),4,2,512))
    frame=x.transpose(0,2,1,3).reshape(len(x),2,-1)
    z=((frame-params["center"])@params["basis"])/params["scale"]
    return np.clip(z,-6.,6.)


def raw(d,z):
    # The bottom layer always receives WA features and the frozen WA-based path.
    p,x,h=d["paths"],d["camera"],d["history"]
    n=len(p)
    tv.finite("history",h,(n,25,40))
    base=tv.descriptors(p,x,None)
    shared=np.concatenate([z[:,1],base[:,0],h[:,0,15:19]],axis=1)
    series=h[:,0,:9].reshape(n,3,3).transpose(0,2,1)
    memory=np.concatenate([moments(series),h[:,0,9:15],h[:,0,19:21],z[:,1]-z[:,0]],axis=1)
    return dict(shared=shared,memory=memory,local=np.concatenate([base,base-base[:,:1]],axis=2),
                commands=actions(p))


def normalize(x,name,stats):
    return np.clip((x-stats[name+"_m"])/stats[name+"_s"],-6.,6.).astype(np.float32)


def prepare(d,z,stats):
    return {k:torch.from_numpy(normalize(v,k,stats)) for k,v in raw(d,z).items()}


def mlp(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))


class Horizon(nn.Module):
    """Frozen WA targets on real trajectories, joint reward supervision on simulated branches."""
    def __init__(self,widths,mode):
        super().__init__()
        if mode not in ("flat","hier","memory"):
            raise ValueError("Unknown mode")
        self.mode=mode
        self.state=mlp(widths["shared"]+widths["memory"],72,48)
        self.local=mlp(widths["local"],64,40)
        self.motion=mlp(3,16,12)
        self.fine=nn.GRUCell(12,32)
        self.coarse=nn.GRUCell(32+12,16)
        self.fine_out=nn.Linear(32,DIM)
        self.slow_out=nn.Linear(16,SLOW)
        self.fuse=mlp(48+40+48,72,48)
        self.now=nn.Linear(48,5)
        self.passed=nn.Linear(48,1)
        self.goal=nn.Parameter(torch.randn(6,12)*.1)
        self.next_state=nn.GRUCell(12,48)
        self.future=mlp(48,32,2)

    def start(self,shared,memory):
        if self.mode!="memory":
            memory=torch.zeros_like(memory)
        return self.state(torch.cat([shared,memory],-1))

    def rollout(self,state,u,targets=False):
        """The state at step k can use only the first k commands."""
        if u.ndim!=3 or u.shape[-1]!=3 or len(u)!=len(state) or u.shape[1]%4:
            raise ValueError("Expected groups of four half-second increments")
        a=self.motion(u)
        fast,slow=state.split((32,16),dim=-1)
        fine,coarse={},{}
        for step,x in enumerate(a.unbind(1),1):
            fast=self.fine(x,fast)
            if step%4==0:
                pooled=a[:,step-4:step].mean(1)
                slow=self.coarse(torch.cat([fast,pooled],-1),slow)
                if targets:
                    coarse[step]=self.slow_out(slow)
            if targets and step in TIMES:
                fine[step]=self.fine_out(fast)
        return torch.cat([fast,slow],-1),fine,coarse

    def forward(self,shared,memory,local,commands):
        n,k=local.shape[:2]
        s=self.start(shared,memory)[:,None].expand(n,k,48)
        if self.mode=="flat":
            end=s
        else:
            end=self.rollout(s.reshape(n*k,48),commands.reshape(n*k,8,3))[0].reshape(n,k,48)
        f=self.fuse(torch.cat([s,self.local(local),end],dim=-1))
        current=self.now(f)
        goals=self.goal[None].expand(n*k,6,12).reshape(-1,12)
        next_state=self.next_state(goals,f.reshape(-1,1,48).expand(-1,6,48).reshape(-1,48))
        # Parameterize the joint return as E[r0] times an r0-weighted continuation
        # ratio, and joint success as P(pass0) times P(pass1 | pass0).
        # The first output is NOT the product of unconditional marginal means.
        passed=self.passed(f).squeeze(-1)
        prefix=torch.stack((current[:,:,0],passed),-1).sigmoid()
        joint=prefix[:,:,None]*self.future(next_state).reshape(n,k,6,2).sigmoid()
        return current,joint,passed


def back_up(values):
    """Return exact finite-set argmax for each parent, including deterministic ties."""
    if values.ndim!=3 or values.shape[1:]!=(25,6) or not np.isfinite(values).all():
        raise ValueError("Expected 25 x 6 finite Q values per scene")
    k=values.argmax(2)
    return np.take_along_axis(values,k[:,:,None],2)[:,:,0],k


def pick(paths,now,tail,kind,allowed=None):
    n=len(paths)
    tv.finite("paths",paths,(n,25,8,3))
    tv.finite("first",now,(n,25,5))
    tv.finite("second",tail,(n,25,6,2))
    if np.any((now<0)|(now>1)) or np.any((tail<0)|(tail>1)):
        raise ValueError("Invalid risk or return values")
    q=tail[:,:,:,0]
    if kind=="present":
        value=now[:,:,0]
    elif kind=="fixed":
        value=q[:,:,0]
    elif kind=="replan":
        value=back_up(q)[0]
    else:
        raise ValueError("Unknown lookahead")
    dist=np.linalg.norm(paths[:,:,:,:2]-paths[:,:1,:,:2],axis=-1)
    signal=value-value[:,:1]-.004*dist[:,:,-1]-.006*dist.mean(2)
    passed=now[:,:,1:].max(2)<=.05
    if allowed is not None:
        if (allowed.shape!=(n,4) or allowed.dtype.kind not in "iu" or np.any((allowed<1)|(allowed>24))
                or (np.diff(np.sort(allowed,axis=1),axis=1)==0).any()):
            raise ValueError("Invalid nomination")
        eligible=np.zeros((n,25),bool)
        eligible[np.arange(n)[:,None],allowed]=True
        passed &= eligible
    passed[:,0]=True
    k=np.where(passed,signal,-np.inf).argmax(1)
    return tv.Proposal(k,signal[np.arange(n),k],passed,signal)
