"""Two-rate latent dynamics with independent WA and DINO future targets."""
import torch
from torch import nn
from .hierarchical_return import mlp, TIMES, DIM, SLOW


def residual_projection(x, base, raw_width, count=104):
    """Extend an archived 24-D projection using only within-encoder residuals."""
    import numpy as np
    from .concat_context import fit_projection
    channels = x.shape[-1]//4
    if channels != raw_width or x.shape[1:] != (2,4*raw_width):
        raise ValueError("Inconsistent view layout")
    basis=base["basis"].reshape(4,-1,DIM)[:,:raw_width].reshape(-1,DIM).astype(np.float64)
    np.testing.assert_allclose(basis.T@basis,np.eye(DIM),atol=2.e-5)
    centered=x.astype(np.float64)-x[:,1].mean(0,dtype=np.float64)
    residual=centered-(centered@basis)@basis.T
    extra=fit_projection(residual,count)
    np.testing.assert_allclose(basis.T@extra["basis"],0.,atol=5.e-5)
    # The additional columns are orthogonal to the archived basis.
    extra["center"]=x[:,1].mean(0,dtype=np.float64).astype(np.float32)
    return extra


def inputs(p,proj,width):
    """Return two contiguous channel blocks. Both prefixes are preserved exactly."""
    import numpy as np
    from .concat_context import concatenate,project
    if width not in (48,128,256):
        raise ValueError("Invalid input width")
    blocks=[]
    for name in ("wa","dino"):
        z=p[name+"24"]
        if width>48:
            extra=project(p[name],proj[name])
            z=np.concatenate([z,extra[:,:,:width//2-DIM]],axis=-1)
        if z.shape[-1]!=width//2:
            raise ValueError("Missing independent projection channels")
        blocks.append(z)
    return concatenate(*blocks)


class WideHorizon(nn.Module):
    """Keep the action readout fixed and widen the predictor's initial state and two GRUs."""
    def __init__(self, widths, mode="memory", *, hidden=48, dual=True):
        super().__init__()
        if mode != "memory" or hidden not in (48,96,192,384):
            raise ValueError("A memory predictor of width 48, 96, 192 or 384 is required")
        self.hidden = hidden
        self.dual = dual
        self.sizes = (hidden*2//3,hidden//3)
        fast,slow = self.sizes
        # At h=48 preserve the historical model's construction order and all parameter shapes.
        self.state = mlp(widths["shared"]+widths["memory"],3*hidden//2,hidden)
        self.local = mlp(widths["local"],64,40)
        self.motion = mlp(3,16,12)
        self.fine = nn.GRUCell(12,fast)
        self.coarse = nn.GRUCell(fast+12,slow)
        self.fine_out = nn.Linear(fast,DIM)
        self.slow_out = nn.Linear(slow,SLOW)
        self.fuse = mlp(2*hidden+40,72,48)
        self.now = nn.Linear(48,5)
        self.passed = nn.Linear(48,1)
        self.goal = nn.Parameter(torch.randn(6,12)*.1)
        self.next_state = nn.GRUCell(12,48)
        self.future = mlp(48,32,2)
        # Append the DINO projections last to preserve initialization of all shared parameters.
        if dual:
            self.dino_fine = nn.Linear(fast,DIM)
            self.dino_slow = nn.Linear(slow,SLOW)

    def start(self, shared, memory):
        return self.state(torch.cat([shared,memory],-1))

    def rollout(self, state, u, targets=False):
        if (u.ndim!=3 or u.shape[-1]!=3 or not u.shape[1] or u.shape[1]%4 or
                state.shape!=(len(u),self.hidden)):
            raise ValueError("Expected a state and groups of four half-second commands")
        a = self.motion(u)
        fast,slow = state.split(self.sizes,dim=-1)
        fine,coarse = {},{}
        for step,command in enumerate(a.unbind(1),1):
            fast = self.fine(command,fast)
            if step%4==0:
                summary = a[:,step-4:step].mean(1)
                slow = self.coarse(torch.cat([fast,summary],-1),slow)
                if targets:
                    wa = self.slow_out(slow)
                    coarse[step] = (wa,self.dino_slow(slow)) if self.dual else (wa,)
            if targets and step in TIMES:
                wa = self.fine_out(fast)
                fine[step] = (wa,self.dino_fine(fast)) if self.dual else (wa,)
        return torch.cat([fast,slow],-1),fine,coarse

    def forward(self, shared, memory, local, commands):
        n,k=local.shape[:2]
        s=self.start(shared,memory)[:,None].expand(n,k,self.hidden)
        end=self.rollout(s.reshape(n*k,self.hidden),commands.reshape(n*k,8,3))[0].reshape(n,k,self.hidden)
        f=self.fuse(torch.cat([s,self.local(local),end],dim=-1))
        current=self.now(f)
        goals=self.goal[None].expand(n*k,6,12).reshape(-1,12)
        next_state=self.next_state(goals,f.reshape(-1,1,48).expand(-1,6,48).reshape(-1,48))
        passed=self.passed(f).squeeze(-1)
        prefix=torch.stack((current[:,:,0],passed),-1).sigmoid()
        joint=prefix[:,:,None]*self.future(next_state).reshape(n,k,6,2).sigmoid()
        return current,joint,passed


def visual_loss(net,x,z,recorded,links,i):
    """Average over encoders at each observed horizon, retaining the historical loss scale."""
    if z.ndim!=3 or z.shape[1:]!=(2,DIM) or len(z)!=len(links) or links.shape[1]!=len(TIMES):
        raise ValueError("Targets must contain independent WA and DINO states and horizon links")
    start=net.start(x["shared"][i],x["memory"][i])
    _,fine,coarse=net.rollout(start,recorded[i],True)
    errors=[]
    for col,offset in enumerate(TIMES):
        dest=links[i,col]
        ok=dest>=0
        if not ok.any():
            continue
        future=z[dest[ok]]
        for mapping,width in ((fine,DIM),(coarse,SLOW)):
            if offset not in mapping:
                continue
            losses=[(v[ok]-future[:,branch,:width]).square().mean()
                    for branch,v in enumerate(mapping[offset])]
            errors.append(torch.stack(losses).mean() if net.dual else losses[0])
    return torch.stack(errors).mean() if errors else start.sum()*0.
