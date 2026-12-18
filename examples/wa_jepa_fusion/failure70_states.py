"""Offline action-conditioned interaction labels, restricted to the navtrain V3 whitelist."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np

import social70_labels as source
from social70_labels import LAB, V3, read, sha, check


OUT = LAB / "failure70-v1"
SOC = LAB / "social70-v2"
CAR = LAB.parent / "wa-jepa-official/nuplan-v1.2/nuplan/common/actor_state/vehicle_parameters.py"
FRONT, REAR, SIDE = 4.049, 1.127, 1.1485
CENTER, HALF = (FRONT-REAR)/2., (FRONT+REAR)/2.
TIMES = np.arange(1, 5)
FIELDS = ("clearance", "near_2m", "overlap", "has_lead", "lead_x", "lead_y",
          "lead_speed", "closing_speed")
RAW = ("clearance_m", "lead_x_m", "lead_y_m", "lead_speed_mps", "closing_speed_mps")


def rectangles(x, y, yaw, length, width):
    """Exact planar edge distance. Four separating axes also detect crossing rectangles."""
    x = x - CENTER
    c, s = np.cos(yaw), np.sin(yaw)
    ac, ass = np.abs(c), np.abs(s)
    l, w = .5*length, .5*width
    # Cartesian coordinates of the ego center relative to the other box's axes.
    u, v = -x*c-y*s, x*s-y*c
    # A contact (including a crossing with all vertices outside) has distance zero.
    hit = ((abs(x) <= HALF+l*ac+w*ass) & (abs(y) <= SIDE+l*ass+w*ac)
           & (abs(u) <= l+HALF*ac+SIDE*ass) & (abs(v) <= w+HALF*ass+SIDE*ac))
    # For disjoint closed rectangles, a nearest pair includes at least one vertex.
    best = np.full_like(x, np.inf, dtype=float)
    for a,b in ((-1,-1), (-1,1), (1,-1), (1,1)):
        dx = np.maximum(0., np.abs(x+a*l*c-b*w*s)-HALF)
        dy = np.maximum(0., np.abs(y+a*l*s+b*w*c)-SIDE)
        du = np.maximum(0., np.abs(u+a*HALF*c+b*SIDE*s)-l)
        dv = np.maximum(0., np.abs(v-a*HALF*s+b*SIDE*c)-w)
        best = np.minimum(best, np.minimum(dx*dx+dy*dy, du*du+dv*dv))
    return np.where(hit, 0., np.sqrt(best)), hit


def window(ego, boxes, visible, dt):
    """Counterfactual ego branches share logged external vehicle motion in the t0 frame."""
    check(ego.shape == (25,8,3), "Incorrect sample count")
    raw = np.zeros((25,4,5))
    y = np.zeros((25,4,8), dtype=np.float32)
    mask = np.zeros(y.shape, dtype=bool)
    idx = 3+2*TIMES
    counts = visible[:,idx].sum(axis=0)
    lead = np.full((25,4), -1, dtype=np.int32)
    if not len(boxes):
        return y,mask,raw,counts,lead
    # Last half-second displacement of each track, never using a later frame.
    peer = boxes[:,idx].transpose(1,0,2)[None]
    vel = (boxes[:,idx,:2]-boxes[:,idx-1,:2])/(dt[:,idx]-dt[:,idx-1])[...,None]
    vel = vel.transpose(1,0,2)[None]
    valid = visible[:,idx].T[None]
    moving_known = visible[:,idx-1].T[None]
    pose = ego[:,1::2,None,:]
    ego_v = (pose[...,:2]-ego[:,0::2,None,:2])/.5
    dx,dy = peer[...,0]-pose[...,0], peer[...,1]-pose[...,1]
    c,s = np.cos(pose[...,2]), np.sin(pose[...,2])
    x,ypos = dx*c+dy*s, dy*c-dx*s
    angle = peer[...,2]-pose[...,2]
    gaps,hits = rectangles(x,ypos,angle,peer[...,3],peer[...,4])
    available = np.broadcast_to(valid.any(-1), (25,4))
    gap = np.min(np.where(valid,gaps,np.inf), axis=-1)
    raw[...,0] = np.where(available,gap,0.)
    mask[...,:4] = available[...,None]
    y[...,0] = raw[...,0]/20.
    y[...,1] = 1.-raw[...,0]/2.
    y[...,2] = (hits & valid).any(-1)
    # Straight-ahead geometric corridor, not a lane ID. Vehicle centers must be ahead.
    side = .5*(np.abs(np.sin(angle))*peer[...,3]+np.abs(np.cos(angle))*peer[...,4])
    within = valid & (x>CENTER) & (x<=80.) & (abs(ypos)<=SIDE+side)
    found = within.any(-1)
    choice = np.argmin(np.where(within,x,np.inf),-1)
    lead[found] = choice[found]
    def selected(v):
        return np.take_along_axis(np.broadcast_to(v,x.shape),choice[...,None],axis=-1)[...,0]
    known = found & selected(moving_known)
    speed = np.linalg.norm(vel,axis=-1)
    closing = (ego_v[...,0]-vel[...,0])*c + (ego_v[...,1]-vel[...,1])*s
    mask[...,4:6] = found[...,None]
    mask[...,6:8] = known[...,None]
    for j,v in enumerate((x,ypos,speed,closing)):
        raw[...,j+1] = np.where(mask[...,j+4],selected(v),0.)
    y[...,3] = found
    y[...,4] = raw[...,1]/80.
    y[...,5] = raw[...,2]/20.+.5
    y[...,6] = raw[...,3]/40.
    y[...,7] = raw[...,4]/60.+.5
    np.clip(y,0.,1.,out=y)
    y[~mask] = 0.
    return y,mask,raw,counts,lead


def checks():
    x=np.array([FRONT+2.,FRONT+1.+3.,FRONT+1.+3.,CENTER,-REAR-1.-4.,CENTER])
    y=np.array([0.,0.,SIDE+1.+4.,0.,0.,SIDE+2.+1.])
    d,h=rectangles(x,y,np.array([0.,0.,0.,np.pi/2,0.,np.pi/2]),
                   np.array([4.,2.,2.,10.,2.,4.]),np.array([2.,2.,2.,.6,2.,2.]))
    np.testing.assert_allclose(d,[0.,3.,5.,0.,4.,1.],atol=1.e-12)
    check(h[3],"Crossed boxes wrongly classified")
    ego=np.zeros((25,8,3))
    box=np.zeros((1,20,5))
    t=(np.arange(20)[None]-3.)*.5
    box[...,0]=10.+t
    box[...,3:]=[4.,2.]
    visible=np.ones((1,20),bool)
    visible[0,4]=False
    visible[0,9]=False
    lab,mask,raw,_,_=window(ego,box,visible,t)
    check(not mask[:,0,6:].any() and not mask[:,2].any() and not lab[:,2].any(),"Invalid mask")
    np.testing.assert_allclose(raw[:,1],[*[[12.-FRONT-2.,12.,0.,1.,-1.]]*25],atol=1.e-12)
    a=.83
    rot=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    for v in (box,ego):
        v[...,:2]=v[...,:2]@rot+[5.,2.]
        v[...,2]+=a
    transformed=window(ego,box,visible,t)
    np.testing.assert_array_equal(mask,transformed[1])
    np.testing.assert_allclose(raw,transformed[2],atol=1.e-10)
    empty=window(ego,box[:0],visible[:0],t[:0])
    check(not empty[0].any() and not empty[1].any() and (empty[4]<0).all(),"Empty-track mask")


def verify_tracks(rows, manifest, data, lookup):
    """Re-run only original navtrain log transforms, including the global-frame round trip."""
    grouped=defaultdict(list)
    for row in rows:
        grouped[row["log"]].append(row)
    worst=0.
    for log,subset in grouped.items():
        path=Path(manifest[log]["file"]).resolve()
        check(path.is_relative_to(LAB) and path.stem==log,"Unexpected log")
        blob=path.read_bytes()
        check(hashlib.sha256(blob).hexdigest()==manifest[log]["sha"],"Log mismatch")
        frames=pickle.loads(blob)
        actors={j:source.vehicles(frames[j]) for j in {r["i"]+t-3 for r in subset for t in range(20)}}
        for row in subset:
            track,b,ok,dt,error=source.extract(frames,actors,row)
            ids=lookup[row["token"]]
            check(track==list(data["track"][ids]),"Inconsistent vehicle identity")
            np.testing.assert_allclose(b,data["boxes"][ids],atol=1.e-9,rtol=0.)
            np.testing.assert_array_equal(ok,data["valid"][ids])
            np.testing.assert_array_equal(np.broadcast_to(dt,(len(ids),20)),data["dt"][ids])
            worst=max(worst,error)
        del frames,actors,blob
    return worst


def main():
    checks()
    OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/"locked.json").exists():
        raise FileExistsError("Use the frozen archive")
    rows,manifest=source.roster()
    tokens=np.array([r["token"] for r in rows])
    ctl=read(SOC/"control.json")
    meta=read(SOC/"truth.json")
    check(meta["source"]==sha(Path(source.__file__)) and meta["current"]==3 and meta["radius_m"]==80.,
          "Unexpected labels")
    check(meta["data"]==sha(SOC/"truth.npz") and meta["roster"]==sha(V3/"roster.json")
          and meta["labels"]==sha(V3/"labels.json"),"Unsealed supervision")
    check(ctl["data"]==sha(SOC/"control.npz") and ctl["code"]==sha(Path(__file__).with_name("social70_control.py"))
          and ctl["sampling_s"]==.5 and ctl["first_times_s"]==[.5,4.],"Inconsistent simulator")
    check(ctl["refs"]["outputs/wa-jepa-fusion/value70-v3/labels.json"]==meta["labels"],"Control labels mismatch")
    check(ctl["frame"].startswith("local rear axle at t=0, x forward and y left") and
          meta["coordinates"]=="V3 planar current ego rear axle, x forward, y left","Mismatched coordinates")
    car_source=CAR.read_text(encoding="utf-8")
    check(all(s in car_source for s in ("width=1.1485 * 2.0","front_length=4.049","rear_length=1.127")),
          "Unexpected Pacifica geometry")
    with np.load(SOC/"truth.npz",allow_pickle=False) as z:
        data=dict(z)
    with np.load(SOC/"control.npz",allow_pickle=False) as z:
        source_tokens=z["token"][:len(rows)]
        check(set(source_tokens)==set(tokens),"Selected controls outside V3")
        where={t:i for i,t in enumerate(source_tokens)}
        ego=z["first"][:len(rows)][[where[t] for t in tokens]].astype(float)
    lookup=defaultdict(list)
    for j,t in enumerate(data["token"]):
        lookup[t].append(j)
    check(set(lookup)<=set(tokens) and data["valid"][:,3].all(),"Invalid eligibility")
    check(data["boxes"].shape==(meta["rows"],20,5),"Unexpected vehicle axes")
    check((np.linalg.norm(data["boxes"][:,3,:2],axis=-1)<=80.).all(),"Source radius mismatch")
    max_time=float(np.max(abs(data["dt"][:,3+2*TIMES]-TIMES)))
    check(max_time<.02,"Observed sample too far from nominated time")
    roundtrip=verify_tracks(rows,manifest,data,lookup)
    print("validated",len(rows),"navtrain anchors",len(data["token"]),"vehicle tracks",roundtrip,flush=True)
    labels=read(V3/"labels.json")
    outputs=[]
    endpoint=0.
    for j,t in enumerate(tokens):
        file=V3/"training"/(t+".npz")
        check(sha(file)==labels["files"][t],"Candidate file changed")
        with np.load(file,allow_pickle=False) as z:
            check(z["token"].item()==t and z["paths"].shape==(25,8,3),"Token mismatch")
            np.testing.assert_array_equal(np.array(rows[j]["path"]),z["paths"][0])
            endpoint=max(endpoint,float(np.abs(z["x"][:,11:14]-ego[j,:,-1]).max()))
        ids=np.asarray(lookup[t],int)
        vals=window(ego[j],data["boxes"][ids],data["valid"][ids],data["dt"][ids])
        lead=vals[-1]
        lead[lead>=0]=ids[lead[lead>=0]]
        outputs.append(vals)
    check(endpoint<=1.e-4,"Unexpected rear axle endpoint")
    y,mask,raw,counts,lead=[np.stack(a) for a in zip(*outputs,strict=True)]
    check(y.shape==mask.shape==(1149,25,4,8),"Bad output shape")
    check(np.isfinite(y).all() and np.isfinite(raw).all() and (y>=0).all() and (y<=1).all()
          and not y[~mask].any(),"Unmasked or nonfinite values")
    np.testing.assert_array_equal(mask[...,4],lead>=0)
    np.testing.assert_array_equal(mask[...,0],np.broadcast_to(counts[:,None]>0,mask[...,0].shape))
    split=np.array([r["split"] for r in rows])
    drive=np.array([r["drive"] for r in rows])
    counts0=np.array([len(lookup[t]) for t in tokens])
    arrays=dict(token=tokens,split=split,drive=drive,y=y,mask=mask,raw=raw.astype(np.float32),times=TIMES,
                observed=counts,current=counts0,lead_truth_index=lead,fields=np.array(FIELDS),raw_fields=np.array(RAW))
    per_split={}
    for name in ("fit","cal","test"):
        i=split==name
        ok=mask[i,...,0]
        available=ok.any(1)
        h=y[i]
        per_split[name]=dict(windows=int(i.sum()),drives=len(set(drive[i])),
            observed_windows=available.sum(0).tolist(),empty_current=int((counts0[i]==0).sum()),
            observed_vehicles=counts[i].sum(0).tolist(),valid_targets=mask[i].sum((0,1)).tolist(),
            near=(h[...,1]>0).sum((0,1)).tolist(),overlap=h[...,2].sum((0,1),dtype=int).tolist(),
            lead=h[...,3].sum((0,1),dtype=int).tolist(),
            clearance_diff_gt_1m=int((np.ptp(raw[i,...,0],axis=1)>1.).any(1).sum()),
            near_class_diff=int((np.ptp((h[...,1]>0).astype(int),axis=1)>0).any(1).sum()),
            overlap_class_diff=int((np.ptp(h[...,2],axis=1)>0).any(1).sum()))
    dest=OUT/"states.npz"
    tmp=dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    with np.load(tmp,allow_pickle=False) as z:
        for k,v in arrays.items():
            np.testing.assert_array_equal(z[k],v)
    tmp.replace(dest)
    files=[SOC/"control.npz",SOC/"control.json",SOC/"truth.npz",SOC/"truth.json",V3/"roster.json",
           V3/"labels.json",source.COHORT,source.NAVTRAIN,CAR,Path(source.__file__),
           Path(__file__).with_name("social70_control.py")]
    import os
    refs={Path(os.path.relpath(f.resolve(),OUT)).as_posix():sha(f) for f in files}
    result=dict(source=sha(Path(__file__)),data=sha(dest),refs=refs,splits=per_split,
        scope="Offline V3 supervision only. No Hard labels, no policy features.",
        conventions="Current ego rear axle frame, x forward y left, meters and radians. Pacifica front 4.049 m, rear 1.127 m, half-width 1.1485 m.",
        dimensions=list(y.shape),times_s=TIMES.tolist(),fields=list(FIELDS),raw_fields=list(RAW),
        definition=["Exact oriented rectangle Euclidean distance divided by 20 m",
                    "1 minus distance divided by 2 m, clipped below at zero",
                    "Footprint contact or intersection at sample time, no fault assignment",
                    "Vehicle in front corridor of observed vehicle set",
                    "Leading center longitudinal distance from rear axle divided by 80 m",
                    "Leading center lateral distance divided by 20 m plus 0.5",
                    "Leading center planar speed divided by 40 m/s",
                    "Ego minus lead longitudinal speed divided by 60 m/s plus 0.5"],
        lead="Nearest vehicle center ahead of ego geometric center with x <=80 m in local ego coordinates, projected lateral footprint intersects ego-width strip. Not lane membership.",
        velocities="Backward half-second differences in the fixed t0 frame. Peer uses measured dt. Closing projects both into candidate heading at endpoint.",
        validity="Masked y entries are zero. First 4 channels need at least one observed eligible vehicle. Position needs a lead. Velocity needs the same lead at the preceding sample. All y clipped to [0,1].",
        limitations="Observed vehicles within 80m at anchor only. Missing tracks and later arrivals excluded. Peers follow fixed logs, with no reaction to changed ego plans. Sparse samples may miss between-step encounters. Proximity and overlap are not native collision scores.",
        max_dt_error_s=max_time,max_endpoint_error_m_or_rad=endpoint,max_world_roundtrip_m=roundtrip,
        checks=["geometry, crossing and diagonal separation","rigid transform invariance","missing vehicle and speed masks",
                "all V3 log transforms and track identities","25 native LQR endpoints per window","archive reload"])
    temp=OUT/"states.pending"
    temp.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(OUT/"states.json")
    print(result["dimensions"],result["max_dt_error_s"],result["max_endpoint_error_m_or_rad"],per_split,flush=True)


if __name__=="__main__":
    main()
