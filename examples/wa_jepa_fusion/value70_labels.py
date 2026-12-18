"""Native navtrain rollouts for learning differential risk and value; no benchmark labels."""
import os,time,pickle,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from peer_rank_paths import LAB,read,sha,checksum
from target70_sim import initialize,ns
from peer_rank_score import HARD_KEYS,SOFT

DEST=LAB/"value70-v3"
METRICS=HARD_KEYS+SOFT[:4]


def start():
    global np,nav,processor,traffic,planner,cap,limit,bank,recover,features,propagate,absolute,transform,as_array
    initialize()
    nav=ns.nav
    np=nav.np
    from recover70_data import Capture,CameraRoadPlanner,features,propagate,absolute,threadpool_limits
    from target70_bank import bank
    from qinmeng_worldmodel.recovery_actions import recover
    from navsim.evaluate.pdm_score import transform_trajectory as transform,get_trajectory_as_array as as_array
    limit=threadpool_limits(limits=1)
    planner=CameraRoadPlanner(LAB/"navtrain-camera-road-v1/segformer-b0.onnx",
            LAB/"navtrain-semantic-road-v1/camera-road.pkl","526e37cb7d0a8b5c031b1749dd44331c2954c4351a0822bb90971f48f11dfd32")
    cap=planner.sim=Capture(planner.sim)
    processor=nav.MetricCacheProcessor(None,False,planner.ticks)
    traffic=nav.LogReplayTrafficAgents(planner.ticks)


@lru_cache(maxsize=1)
def load(file):
    return pickle.loads(Path(file).read_bytes())


def cache_for(frames,i):
    scene=nav.Scene.from_scene_dict_list(frames[i-3:i+11],None,4,10,nav.SensorConfig.build_no_sensors())
    scenario=nav.NavSimScenario(scene,str(nav.MAPS),nav.MAPS.name)
    assert scenario.token==frames[i]["token"]
    return processor.compute_metric_cache(scenario)


def template(cache):
    init=cache.ego_state
    def path(t):
        return as_array(t,planner.ticks,init.time_point)
    return path(cache.trajectory),path(transform(cache.human_trajectory,init))


def components(cache,states,history):
    tracks=traffic.simulate_environment(states[0],cache)
    result=ns.scorer.score_proposals(states,cache.observation,cache.centerline,cache.route_lane_ids,
        cache.drivable_area_map,cache.map_parameters,tracks,cache.past_human_trajectory if history else None)
    metrics=nav.pd.concat(result,ignore_index=True)[list(METRICS)].to_numpy(float)
    raw=ns.scorer._progress_raw.copy()
    # NAVSIM normalizes each candidate only against the reference, not its siblings.
    progress=raw*metrics[:,:4].prod(axis=1)
    den=np.maximum(progress[0],progress)
    metrics[:,4]=np.where(den>ns.scorer._config.progress_distance_threshold,np.clip(raw/np.maximum(den,1.e-9),0.,1.),1.)
    return metrics


def evaluate_now(cache,paths,check):
    start=cache.ego_state
    ref,human=template(cache)
    plans=[as_array(transform(nav.Trajectory(x,ns.model_sampling),start),planner.ticks,start.time_point) for x in paths]
    states=ns.simulator.simulate_proposals(np.stack([ref,*plans,human]),start)
    raw=components(cache,states,True)
    values=raw[1:-1].copy()
    if ns.scorer._config.human_penalty_filter:
        # The native filter evaluates the human alone and without history padding.
        human_values=components(cache,states[-1:],False)[0]
        values[:,human_values==0.]=1.
    error=0.
    if check:
        for k in (0,5,24):
            response,_=nav.pdm_score(cache,nav.Trajectory(paths[k],ns.model_sampling),planner.ticks,
                                     ns.simulator,ns.scorer,traffic)
            target=response[list(METRICS)].to_numpy(float)[0]
            error=max(error,float(np.max(abs(target-values[k]))))
        if error>1.e-7:
            raise ValueError(("Native component mismatch",error))
    return values,states[1:-1],error


def evaluate_next(cache,states,tail):
    # Off-policy teacher. Place the next cached WA prediction in each reached vehicle frame.
    knots=np.zeros((6,9,3))
    knots[0,1:]=tail
    knots[1:,1:]=recover(tail)
    knots[:,:,2]=np.unwrap(knots[:,:,2],axis=1)
    idx=np.arange(40)//5
    frac=(np.arange(40)%5)/5.
    interp=knots[:,idx,:]*(1.-frac[None,:,None])+knots[:,idx+1,:]*frac[None,:,None]
    poses=np.concatenate([interp,knots[:,-1:,:]],axis=1)
    ends=states[:,-1]
    initial=np.repeat(ends,6,axis=0)
    target=np.zeros((len(initial),41,11))
    target[:,:,:3]=np.concatenate([absolute(poses,pose[:3]) for pose in ends])
    target[:,:,2]=np.arctan2(np.sin(target[:,:,2]),np.cos(target[:,:,2]))
    target[:,0]=initial
    continued=propagate(ns.simulator,initial,target)
    ref,_=template(cache)
    base=ns.simulator.simulate_proposals(ref[None],cache.ego_state)
    # No original human exemption, and no unobserved human history pasted onto an altered endpoint.
    m=components(cache,np.concatenate([base,continued]),False)[1:]
    return m.reshape(len(states),6,len(METRICS))


def work(job):
    r,verify,version=job
    t=r["token"]
    file=DEST/"training"/(t+".npz")
    if file.exists():
        with np.load(file) as saved:
            assert saved["id"].item()==version
            return bool(saved["valid_next"]),float(saved["error"]),False
    frames=load(r["file"])
    i=r["i"]
    frame=frames[i]
    assert frame["token"]==t and i>=3 and i+16<len(frames)
    paths=np.array(bank(r["path"])+recover(r["path"]).tolist())
    cam=frame["cams"]["CAM_F0"]
    v=np.asarray(frame["ego_dynamic_state"])
    x,executed=features(planner,paths,cam,r["image"],v[:2],v[2:4])
    metrics,states,error=evaluate_now(cache_for(frames,i),paths,verify)
    valid_next=(r["next_path"] is not None and i+18<len(frames) and bool(frames[i+8]["roadblock_ids"])
        and all(.4<(b["timestamp"]-a["timestamp"])/1.e6<.55 for a,b in zip(frames[i+16:i+18],frames[i+17:i+19])))
    if valid_next:
        after=evaluate_next(cache_for(frames,i+8),states,np.asarray(r["next_path"],float))
    else:
        after=np.zeros((25,6,len(METRICS)))
    assert np.isfinite(metrics).all() and np.isfinite(after).all() and np.isfinite(x).all()
    goal=np.array(frames[i+8]["ego2global_translation"][:2])
    fde=np.linalg.norm(states[:,-1,:2]-goal,axis=1)
    tmp=file.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream,token=t,paths=paths,x=x,metrics=metrics,valid_next=valid_next,
                tail=after,error=error,checked=verify,fde=fde,id=version)
    tmp.replace(file)
    return valid_next,error,True


def main():
    source=DEST/"roster.json"
    partial=not source.is_file()
    if partial:
        source=DEST/"provisional.json"
    rows=read(source)["samples"]
    assert len({r["token"] for r in rows})==len(rows)
    identity=checksum([sha(Path(__file__)),sha(LAB.parents[1]/"qinmeng_worldmodel/recovery_actions.py")])
    (DEST/"training").mkdir(exist_ok=True,parents=True)
    checked=set()
    jobs=[]
    for r in rows:
        if r["path"] is not None:
            jobs.append((r,r["log"] not in checked,checksum([identity,r])))
        elif not partial:
            raise ValueError("Unresolved training anchor")
        checked.add(r["log"])
    jobs.sort(key=lambda job: (not job[1],job[0]["log"],job[0]["i"]))
    tick=time.monotonic()
    count=new=0
    error=0.
    with ProcessPoolExecutor(max_workers=3,initializer=start) as pool:
        for j,(valid,e,fresh) in enumerate(pool.map(work,jobs,chunksize=2),1):
            error=max(error,e)
            count+=int(valid)
            new+=int(fresh)
            if j%50==0 or j==len(jobs):
                print(j,len(rows),"successors",count,"new",new,"error",error,"s",round(time.monotonic()-tick,1),flush=True)
    if partial:
        print("Unfinished adaptation rows require the sealed roster",flush=True)
        return
    ns.write_json(DEST/"labels.json",dict(id=identity,code=sha(Path(__file__)),roster=sha(source),
        rows=len(rows),next_rows=count,metrics=METRICS,max_error=error,
        files={r["token"]:sha(DEST/"training"/(r["token"]+".npz")) for r in rows}))


if __name__=="__main__":
    main()
