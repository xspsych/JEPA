"""Single-sided sleep: finite stress-panel screening and responsive longitudinal probes."""
import sys
import numpy as np
from panel import REPO
sys.path.insert(0,str(REPO))
from worldmodel.action_screening import screen_actions

def nearby(frame):
    annotations=frame["anns"]
    boxes=np.asarray(annotations["gt_boxes"])
    if not len(boxes):
        return None,None
    vx=np.asarray(annotations["gt_velocity_3d"])[:,0]
    mask=(np.asarray(annotations["gt_names"])=="vehicle") & (np.abs(boxes[:,1])<2.5) & (np.cos(boxes[:,6])>.7) & np.isfinite(vx)
    neighbors=[]
    for side in (1,-1):
        ix=np.where(mask & (side*boxes[:,0]>2) & (side*boxes[:,0]<65))[0]
        if not ix.size:
            neighbors.append(None)
        else:
            j=ix[np.argmin(side*boxes[ix,0])]
            neighbors.append([float(boxes[j,0]),float(max(vx[j],0)),float(boxes[j,3])])
    return neighbors

def probe(path,neighbors,params,clock_scale=1.):
    # The follower observes this action and brakes or accelerates in response.
    # Ranges describe the finite stress model, not probabilities of real traffic.
    n=len(params)
    times=np.arange(1,41)*.1
    waypoint_times=np.arange(9)*.5
    xy=np.vstack(([0.,0.],path[:,:2]))
    ex=np.interp(np.minimum(times*clock_scale,4.),waypoint_times,xy[:,0])
    ey=np.interp(np.minimum(times*clock_scale,4.),waypoint_times,xy[:,1])
    ev=np.gradient(ex,.1)
    lead,following=neighbors
    lx,lv,ll=lead if lead else (1e4,0.,4.5)
    fx,fv,fl=following if following else (-1e4,0.,4.5)
    lx=np.full(n,lx); lv=np.full(n,lv); fx=np.full(n,fx); fv=np.full(n,fv)
    mingap=np.full(n,1e4)
    for j,t in enumerate(times):
        lv=np.maximum(0,lv+np.where(t>params[:,1],params[:,0],0)*.1)
        lx+=lv*.1
        fg=ex[j]-fx-(fl/2+1.2)
        safe=2+fv*params[:,2]+fv*np.maximum(fv-ev[j],0)/4
        accel=np.clip(1.5*(1-(fv/20)**4-(safe/np.maximum(fg,.1))**2),-6,2)
        fv=np.maximum(0,fv+accel*.1)
        fx+=fv*.1
        if abs(ey[j])<=2.5:
            mingap=np.minimum(mingap,np.minimum(lx-ex[j]-(ll/2+3.6),fg))
    return np.clip(mingap/4,0,1)

def curate(token,frame,paths):
    rng=np.random.default_rng(int(token[:12],16))
    params=np.column_stack([rng.choice([0.,-1.5,-4.],32,p=[.5,.35,.15]),
                            rng.uniform(.2,1.4,32),rng.uniform(.7,2.,32)])
    # Reserve one rare, adverse case irrespective of the random draw.
    params[-1]=[-5.0,.2,1.8]
    neighbors=nearby(frame)
    quick=np.array([probe(p,neighbors,params[:4]) for p in paths])
    risk=(quick.min(1)<.25)
    # Remove consistently dangerous branches from the positive teaching pool.
    # Their negative examples and deep safety stress traces are kept.
    screened=(quick<.25).mean(1)>=.75
    # Deep probes retain the adverse stratum; compare all four native plans as well as
    # a slower timing of the most disputed plan under identical external draws.
    scores=np.array([probe(p,neighbors,params) for p in paths])
    disputed=int(np.argmax(np.std(scores,axis=1)+risk*.01))
    slow=probe(paths[disputed],neighbors,params,clock_scale=.82)
    integer_scores=np.rint(scores*1000).astype(int)
    bounds=[[(0,1000)]*len(params) for _ in paths]
    certificate=screen_actions([[1]*len(params) for _ in paths],bounds,lambda a,k:int(integer_scores[a,k]),
                               model_id="longitudinal-response-v1",input_id=token,scope="finite-32-stress-draws",trace=False)
    assert certificate.certified and certificate.action==int(np.argmax(integer_scores.sum(1)))
    return dict(risk=(1-scores.mean(1)).tolist(),quick_negative=np.where(risk)[0].tolist(),
                excluded_positive=np.where(screened)[0].tolist(),
                slow_probe_delta=float((slow-scores[disputed]).mean()),nearby=sum(v is not None for v in neighbors),
                finite_best=int(certificate.action),draws=32,finite_gap=float(certificate.gap),
                evaluated_terms=len(certificate.evaluated),remaining_mass=[float(x) for x in certificate.remaining_mass],
                physical_compression_error_bound=None)
