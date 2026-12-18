"""Swap just the action-conditioned transition of the QinMeng two-stream predictor."""
from pathlib import Path
from types import SimpleNamespace
import importlib
import sys
import torch
from torch import nn
from torch.nn import functional as F
from .separate_horizon import SeparateHorizon
from .hierarchical_return import TIMES, mlp

MODES=("hjepa","fpd","cnn","mlp")
FPD=Path("external/FPD-Drive")
DECODER=FPD/"diffsynth/planning/fpd_planner/transformer_decoder.py"


def official_decoder():
    # Use the released implementation directly, leaving the external checkout unmodified.
    sys.path.insert(0,str(FPD))
    try:
        module=importlib.import_module("diffsynth.planning.fpd_planner.transformer_decoder")
        if Path(module.__file__).resolve()!=DECODER.resolve():
            raise ImportError("Unexpected FPD scorer implementation")
        return module.TransformerDecoderScorer
    finally:
        sys.path.pop(0)


def prefix(commands):
    """Mask missing half-second slots separately from actual zero commands."""
    if commands.ndim!=3 or commands.shape[-1]!=12 or not 0<commands.shape[1]<=16:
        raise ValueError("Expected 1 to 16 embedded commands")
    values=F.pad(commands,(0,1),value=1.)
    return F.pad(values,(0,0,0,16-commands.shape[1])).flatten(1)


class DenseTransition(nn.Module):
    def __init__(self):
        super().__init__()
        self.transition=mlp(192+16*13,158,192)

    def forward(self,state,action,count):
        return self.transition(torch.cat([state,prefix(action)],-1))


class TemporalConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial=nn.Linear(192,75)
        self.project=nn.Linear(12,75)
        self.blocks=nn.ModuleList(nn.Conv1d(75,75,3,dilation=d) for d in (1,2,4,8))
        self.out=nn.Linear(75,192)

    def forward(self,state,action,count):
        x=(self.initial(state)[:,None]+self.project(action)).transpose(1,2)
        for conv in self.blocks:
            x=x+F.silu(conv(F.pad(x,(2*conv.dilation[0],0))))
        return self.out(x[:,:,-1])


class StudentTransition(nn.Module):
    """FPD-Drive student scorer decoder, trained at reduced width with the same QinMeng heads."""
    def __init__(self):
        super().__init__()
        self.pos_embed=nn.Sequential(nn.Linear(16*13,64),nn.ReLU(),nn.Linear(64,32))
        settings=SimpleNamespace(refiner_num_heads=1,refiner_ls_values=0.)
        self.scorer_attention=official_decoder()(num_layers=4,d_model=32,proj_drop=.1,config=settings)
        self.context=nn.Linear(192,32)
        self.out=nn.Linear(32,192)

    def forward(self,state,action,count):
        # The shared initial state already contains the separately concatenated camera channels.
        # Only trajectory queries interact here. No WA-to-DINO attention is introduced.
        scene=state.reshape(-1,count,192)[:,0]
        query=self.pos_embed(prefix(action)).reshape(-1,count,32)
        updated=self.scorer_attention(query,scene.reshape(-1,6,32))
        return self.out(updated+self.context(scene)[:,None]).reshape(-1,192)


class ComparisonHorizon(SeparateHorizon):
    """Identical start state, output projections, instant head, continuation head and loss."""
    def __init__(self,widths,mode="memory",*,predictor):
        super().__init__(widths,mode,variant="no_actors")
        if predictor not in MODES[1:]:
            raise ValueError("Use the archived SeparateHorizon for hjepa")
        self.predictor=predictor
        del self.fine,self.coarse
        self.transition={"fpd":StudentTransition,"cnn":TemporalConv,"mlp":DenseTransition}[predictor]()

    def rollout(self,state,u,targets=False):
        if (u.ndim!=3 or u.shape[-1]!=3 or u.shape[1] not in (4,8,16)
                or state.shape!=(len(u),192)):
            raise ValueError("Invalid action horizon")
        action=self.motion(u)
        fine,coarse={},{}
        # The logged path is a single observation, with no competing demonstrations.
        steps=[t for t in TIMES if t<=u.shape[1]] if targets else [u.shape[1]]
        for t in steps:
            end=self.transition(state,action[:,:t],1)
            if targets:
                fast,slow=end.split(self.sizes,-1)
                fine[t]=(self.fine_out(fast),self.dino_fine(fast))
                if t%4==0:
                    coarse[t]=(self.slow_out(slow),self.dino_slow(slow))
        return end,fine,coarse

    def predict_bank(self,start,commands):
        n,k=commands.shape[:2]
        if commands.shape!=(n,k,8,3) or k<1 or start.shape!=(n,192):
            raise ValueError("Malformed trajectory bank")
        expanded=start[:,None].expand(-1,k,-1).reshape(n*k,192)
        a=self.motion(commands.reshape(n*k,8,3))
        return self.transition(expanded,a,k).reshape(n,k,192)

    def forward(self,shared,memory,local,commands):
        n,k=local.shape[:2]
        state=self.start(shared,memory)
        end=self.predict_bank(state,commands)
        f=self.fuse(torch.cat([state[:,None].expand(-1,k,-1),self.local(local),end],dim=-1))
        current=self.now(f)
        goals=self.goal[None].expand(n*k,6,12).reshape(-1,12)
        second=self.next_state(goals,f.reshape(-1,1,48).expand(-1,6,48).reshape(-1,48))
        passed=self.passed(f).squeeze(-1)
        prefix_value=torch.stack((current[:,:,0],passed),-1).sigmoid()
        joint=prefix_value[:,:,None]*self.future(second).reshape(n,k,6,2).sigmoid()
        return current,joint,passed


@torch.inference_mode()
def bank(net,x):
    parts=[]
    for j in range(0,len(x["shared"]),48):
        sel=slice(j,j+48)
        start=net.start(x["shared"][sel],x["memory"][sel])
        u=x["commands"][sel]
        if isinstance(net,ComparisonHorizon):
            end=net.predict_bank(start,u)
        else:
            n,k=u.shape[:2]
            flat=start[:,None].expand(-1,k,-1).reshape(n*k,192)
            end=net.rollout(flat,u.reshape(n*k,8,3))[0].reshape(n,k,192)
        parts.append(end)
    return torch.cat(parts).numpy()
