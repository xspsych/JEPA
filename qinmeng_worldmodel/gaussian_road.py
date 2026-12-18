"""Fixed metric road hypotheses and normalized 3D semantic Gaussian accumulation.

All coordinates are in the latest ego frame. Depth evidence comes only from the
history, not simulator distances. The splats are queried on a local height field.
"""
import torch
from torch.nn import functional as F

SIZE=(128,112)
START=(-4.,-24.)
STEP=.5
LEVELS=(-.60,-.45,-.30,-.15,0.,.15,.30,.45,.60)
ARMS=("A","B","C","iso")


def mesh(device):
    x,y=torch.meshgrid(*[torch.arange(n,device=device)*STEP+o for n,o in zip(SIZE,START)],indexing="ij")
    return torch.stack([x,y],-1)


def project(P,xy,z):
    """Half-pixel full-FOV pinhole projection for grid_sample(align_corners=False)."""
    n,v=P.shape[:2]
    assert P.shape==(n,v,3,4)
    base=torch.einsum("nvij,hwj->nvhwi",P[...,:2],xy)+P[:,:,None,None,:,3]
    pix=base+P[:,:,None,None,:,2]*z[:,None,:,:,None]
    uv=(pix[...,:2]/pix[...,2:].clamp_min(1.e-5)+.5)/pix.new_tensor([1920.,1080.])
    mask=(pix[...,2]>.05)&((uv>=0)&(uv<1)).all(-1)
    return (2*uv-1).clamp(-2.,2.),mask


def sample(view,grid):
    b,v=view.shape[:2]
    return F.grid_sample(view.flatten(0,1),grid.flatten(0,1),align_corners=False,
                         padding_mode="border").reshape(b,v,-1,*grid.shape[2:4])


def avg(x,k=3):
    return F.avg_pool2d(x,k,stride=1,padding=k//2,count_include_pad=False)


def planes(rgb,P,xy,levels=LEVELS):
    """Compare the same camera across time using a common in-frustum set.

    Compare all levels without dropping difficult observations at individual
    heights. No usable motion, no texture or fewer than two observations -> z=0.
    """
    n,v=rgb.shape[:2]
    assert v%4==0 and v>=8 and rgb.shape[2]==3
    hist=v//4
    def layer(z):
        return project(P,xy,xy.new_full((n,*SIZE),z))
    inside=layer(levels[0])[1]&layer(levels[-1])[1]
    c2e=-torch.linalg.solve(P[...,:3],P[...,3:])
    base=c2e.squeeze(-1).reshape(n,hist,4,3)
    # The perpendicular component, not forward travel alone, gives parallax.
    centers=base.permute(0,2,1,3)
    points=torch.cat([xy,xy.new_zeros(*SIZE,1)],-1)
    rays=F.normalize(points[None,None,None]-centers[:,:,:,None,None,:],dim=-1)
    seen=inside.reshape(n,hist,4,*SIZE).transpose(1,2)
    angle2=xy.new_zeros(n,4,*SIZE)
    for i in range(hist):
        for j in range(i):
            ok=seen[:,:,i]&seen[:,:,j]
            angle2=torch.maximum(angle2,(rays[:,:,i]-rays[:,:,j]).square().sum(-1)*ok)
    parallax=(angle2/.003).clamp(0,1)
    mask=inside.reshape(n,hist,4,*SIZE)[:,:,:,None].float()
    count=mask.sum(1)
    gray=rgb.mean(2,keepdim=True)
    high=gray-avg(gray.flatten(0,1),7).reshape_as(gray)
    photo=torch.cat([rgb,high*2.],2)
    def fields(z):
        x=sample(photo,layer(z)[0]).view(n,hist,4,4,*SIZE)
        return x
    x=fields(0.)
    texture=((x[:,:,:,3].abs()*mask.squeeze(3)).sum(1)/count.squeeze(2).clamp_min(1))
    weight=parallax*(count.squeeze(2)>=2)*(.15+texture/.07).clamp_max(1.)
    denom=avg(weight.sum(1,keepdim=True)).clamp_min(.001)
    def cost(x):
        mean=(x*mask).sum(1)/count.clamp_min(1)
        error=((x-mean[:,None]).abs()*mask).sum(1)/count.clamp_min(1)
        return avg((error.mean(2)*weight).sum(1,keepdim=True))/denom
    loss=torch.cat([cost(x if z==0 else fields(z)) for z in levels],1)
    hs=xy.new_tensor(levels)[None,:,None,None]
    prior=-.5*(hs/.35)**2
    prob=torch.softmax(-loss/.009+prior,dim=1)
    est=(prob*hs).sum(1,keepdim=True)
    trust=(weight.sum(1,keepdim=True)*2.).clamp_max(1)
    trust=trust*((loss.amax(1,keepdim=True)-loss.amin(1,keepdim=True))/.024).clamp(0,1)
    smoothed=avg(est*trust,5)/avg(trust,5).clamp_min(.02)
    elev=(.6*est+.4*smoothed)*trust
    spread=(prob*(hs-est).square()).sum(1,keepdim=True).sqrt()
    return elev,trust,spread


def lift(rgb,patches,P,xy,z,confidence,spread):
    """Fuse independent image samples at a shared W x H height surface."""
    grid,ok=project(P,xy,z[:,0])
    m=ok[:,:,None].float()
    count=m.sum(1)
    colors=sample(rgb,grid)
    mean=(colors*m).sum(1)/count.clamp_min(1)
    deviation=((colors-mean[:,None]).abs()*m).sum(1)/count.clamp_min(1)
    feat=sample(patches,grid)
    sem=(feat*m).sum(1)/count.clamp_min(1)
    current=m[:,-4:].amax(1)
    return torch.cat([mean,sem,count/16.,current,deviation.mean(1,keepdim=True),z,confidence,spread],1)


def scales(xy,trust,spread):
    """Gaussian sigmas in metres in radial, tangential, vertical axes."""
    d=xy.norm(dim=-1)[None,None]
    radial=.29+(.11+.24*(d/38.).clamp_max(1))*(1-.65*trust)
    lateral=.255+.055*(d/38.).clamp_max(1)+torch.zeros_like(trust)
    vertical=.065+.52*spread+.07*(1.-trust)
    return torch.cat([radial,lateral,vertical],1)


def splat(feature,xy,elev,sigma,isotropic=False):
    """Evaluate a normalized sum of local ellipsoids on the height surface.

    Each visible source has its own position, orientation, scales, appearance and
    feature. Use a compact 5 x 5 footprint. No hidden or unseen point is marked
    observed by borrowing neighbors' visibility flags.
    """
    n,c,h,w=feature.shape
    assert xy.shape==(h,w,2) and sigma.shape==(n,3,h,w) and elev.shape==(n,1,h,w)
    angle=torch.atan2(xy[...,1],xy[...,0])
    src=F.pad(torch.cat([feature,elev,sigma,torch.cos(angle)[None,None].expand(n,-1,-1,-1),
                         torch.sin(angle)[None,None].expand(n,-1,-1,-1)],1),(2,2,2,2))
    num=torch.zeros_like(feature[:,:c-6])
    denom=torch.zeros_like(elev)
    for i in range(-2,3):
        for j in range(-2,3):
            a=src[:,:,2+i:2+i+h,2+j:2+j+w]
            z,r,t,v,cos,sin=a[:,c:].split(1,dim=1)
            if isotropic:
                dist=(i*i+j*j)*(STEP/.36)**2+0.*z
            else:
                dr=STEP*(i*cos+j*sin)
                dt=STEP*(j*cos-i*sin)
                dist=(dr/r.clamp_min(.01)).square()+(dt/t.clamp_min(.01)).square()
                dist=dist+((z-elev)/v.clamp_min(.01)).square()
            observed=a[:,c-6:c-5]>0
            weight=torch.exp(-.5*dist)*observed
            num+=weight*a[:,:c-6]
            denom+=weight
    return torch.cat([num/denom.clamp_min(1.e-7),feature[:,c-6:]],1)
