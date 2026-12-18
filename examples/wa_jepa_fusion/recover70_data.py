"""Training-only two-stage dynamics and label generation, plus evaluation-time observations."""
from pathlib import Path
import pickle
from recover70_sim import DEST,OLD,LAB,sha,read,ns
from target70_features import (np,CameraRoadPlanner,packets,features,threadpool_limits,
    absolute,relative,poses,polygons,observed,passes)
from qinmeng_worldmodel import recovery_actions as actions
from nuplan.common.actor_state.state_representation import TimePoint,TimeDuration
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration


class Capture:
    def __init__(self,sim):
        self.sim=sim

    def simulate_proposals(self,states,start):
        self.states=self.sim.simulate_proposals(states,start)
        self.reference=states
        return self.states


def propagate(sim,start,reference):
    """Continue each proposal from its own 11-component terminal vehicle state."""
    dt=TimeDuration.from_s(.1)
    sim._tracker.update(reference)
    assert reference.shape==(len(start),41,11) and start.shape==(len(start),11)
    np.testing.assert_allclose(reference[:,0,:3],start[:,:3],atol=1.e-8,rtol=0.)
    states=np.zeros_like(reference)
    states[:,0]=start
    for j in range(40):
        a=SimulationIteration(TimePoint(j*100000),j)
        b=SimulationIteration(TimePoint((j+1)*100000),j+1)
        cmd=sim._tracker.track_trajectory(a,b,states[:,j])
        states[:,j+1]=sim._motion_model.propagate_state(states=states[:,j],command_states=cmd,sampling_time=dt)
    assert np.isfinite(states).all()
    return states


def tail_rollout(capture,tail):
    moves=np.concatenate([tail[None],actions.recover(tail)])
    # Keep heading continuous during resampling. Wrap only after interpolation.
    z=np.zeros((6,9,3))
    z[:,1:]=moves
    z[:,:,2]=np.unwrap(z[:,:,2],axis=1)
    index=np.arange(40)//5
    frac=(np.arange(40)%5)/5.
    interp=z[:,index,:]*(1.-frac[None,:,None])+z[:,index+1,:]*frac[None,:,None]
    interp=np.concatenate((interp,z[:,-1:,:]),axis=1)
    ends=capture.states[:,-1]
    start=np.repeat(ends,6,axis=0)
    desired=np.zeros((len(start),41,11))
    desired[:,:,:3]=np.concatenate([absolute(interp,p[:3]) for p in ends])
    desired[:,:,2]=np.arctan2(np.sin(desired[:,:,2]),np.cos(desired[:,:,2]))
    desired[:,0]=start
    return propagate(capture.sim,start,desired)[:,5::5,:3]


def travel(poses,start):
    return np.linalg.norm(np.diff(np.concatenate([start[:,None,:2],poses[:,:,:2]],axis=1),axis=1),axis=-1).sum(1)


def reward(valid,length,reference):
    return valid*(.6+.4*np.minimum(1.,(length+.1)/(reference+.1)))


def labels(capture,frames,xyz,i):
    now=capture.states[:,5::5,:3]
    origin=xyz[i]
    tail=relative(xyz[i+9:i+17],xyz[i+8]).astype(float)
    end=tail_rollout(capture,tail)
    road=polygons(frames[i]["map_location"],*np.round(origin[:2]/50.)*50.)
    boxes=observed(frames,xyz,i)
    safe=passes(absolute(now,origin),road,boxes[:8])
    next_ok=passes(absolute(end,origin),road,boxes[8:])
    length=np.linalg.norm(np.diff(xyz[i:i+17,:2],axis=0),axis=1)
    r=reward(safe,travel(now,np.zeros((len(now),3))),length[:8].sum())
    future=reward(next_ok,travel(end,np.repeat(now[:,-1],6,axis=0)),length[8:].sum()).reshape(-1,6)
    assert len(now)==25
    losses=1.-np.column_stack((r,r*future[:,0],r*future.max(axis=1)))
    return losses,safe,next_ok.reshape(-1,6),future


def save(name,records,fields):
    arrays={k:np.asarray(column) for k,column in zip(fields,zip(*records),strict=True)}
    assert len(set(arrays["token"]))==len(records) and np.isfinite(arrays["x"]).all()
    path=DEST/(name+".npz")
    np.savez_compressed(path,**arrays)
    ns.write_json(DEST/(name+".json"),dict(sha=sha(path),source=sha(Path(__file__)),
        actions=sha(Path(actions.__file__)),protocol=sha(DEST/"TRAIN.md"),parent=sha(OLD/(name+".npz"))))
    print(name,len(records),arrays["x"].shape,flush=True)


def collect():
    planner=CameraRoadPlanner(LAB/"navtrain-camera-road-v1/segformer-b0.onnx",
        LAB/"navtrain-semantic-road-v1/camera-road.pkl","526e37cb7d0a8b5c031b1749dd44331c2954c4351a0822bb90971f48f11dfd32")
    planner.sim=Capture(planner.sim)
    meta=read(DEST/"bank.json")
    assert meta["source"]==sha(Path(actions.__file__)) and meta["original"]==sha(OLD/"bank.json")
    for name in ("training","observations"):
        assert read(OLD/(name+".json"))["data"]==sha(OLD/(name+".npz"))
    with np.load(OLD/"training.npz") as f:
        old=dict(f)
    ids={str(t):i for i,t in enumerate(old["token"])}
    if not (DEST/"training.json").exists():
        rows=[]
        for log,record in read(LAB/"navhard-turn-v1/calibration.json")["log_sources"].items():
            file=LAB/"data/logs"/(log+".pkl")
            assert sha(file)==record["sha256"]
            frames=pickle.loads(file.read_bytes())
            xyz=poses(frames)
            for i,f in enumerate(frames):
                if f["token"] not in ids:
                    continue
                j=ids[f["token"]]
                assert old["drive"][j]=="_".join(log.split("_")[:2])
                cam=f["cams"]["CAM_F0"]
                img=next(d/cam["data_path"] for d in (LAB/"navtrain-camera-road-v1/train-images",LAB/"data/images",ns.BASE/"data/images")
                         if (d/cam["data_path"]).is_file())
                paths=np.concatenate((old["paths"][j],actions.recover(old["paths"][j,0])))
                v=f["ego_dynamic_state"]
                x,_=features(planner,paths,cam,img,v[:2],v[2:4])
                if len(rows)%50==0:
                    cap=planner.sim
                    check=propagate(cap.sim,cap.states[:,0],cap.reference)
                    np.testing.assert_allclose(check,cap.states,atol=1.e-9,rtol=0.)
                y,safe,possible,value=labels(planner.sim,frames,xyz,i)
                np.testing.assert_array_equal(~safe[:20],old["y"][j,:,0])
                rows.append((f["token"],old["drive"][j],old["fit"][j],paths,x,y,safe,possible,value))
            print("train",len(rows),flush=True)
        assert len(rows)==len(ids)==356
        save("training",rows,("token","drive","fit","paths","x","y","safe","possible","value"))
    assert read(DEST/"training.json")["source"]==sha(Path(__file__))
    rows=[]
    for group,t,cam,name,v,acc,paths in packets():
        extended=paths+actions.recover(paths[0]).tolist()
        if group=="hard":
            assert extended==meta["rows"][t]["paths"]
        assert t not in ids
        x,_=features(planner,extended,cam,name,v,acc)
        rows.append((t,group,extended,x))
        if len(rows)%100==0:
            print("observations",len(rows),flush=True)
    assert len(rows)==376
    save("observations",rows,("token","panel","paths","x"))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        collect()
