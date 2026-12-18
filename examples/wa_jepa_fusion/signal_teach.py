"""Replay a pair of local paths through the official controller and recover mature action labels."""
import pickle
from pathlib import Path

import numpy as np
from component_cohort import read
from component_score import METRICS
from continual_inputs import save,digest
from navhard_score import CFG,native
from navtest_qinmeng_score import score_row
from signal_mine import DEST,freeze,rank,load_split


def kinematic(packet):
    from continual_sleep import alternatives
    ego=packet.ego_statuses
    speed=float(np.linalg.norm(ego[-1].ego_velocity))
    yaw=np.unwrap([e.ego_pose[2] for e in ego])
    omega=float(np.clip((yaw[-1]-yaw[-3]),-.5,.5))
    times=np.arange(1,9)*.5
    angles=times*omega
    x=speed*times*np.sinc(angles/np.pi)
    y=speed*times*np.sin(angles/2)*np.sinc(angles/(2*np.pi))
    raw=np.column_stack((x,y,angles)).astype(np.float32)
    return np.asarray(alternatives(raw,False)[:2],dtype=np.float32)


def inputs(packet,raw,slow):
    hist=packet.ego_statuses
    speed=np.asarray([np.linalg.norm(s.ego_velocity) for s in hist])
    accel=np.asarray([s.ego_acceleration for s in hist])
    yaw=np.unwrap([s.ego_pose[2] for s in hist])
    def movement(p):
        p=np.asarray(p)
        dist=np.linalg.norm(np.diff(p[:,:2],axis=0,prepend=[[0,0]]),axis=1)
        return [dist.sum(),dist[:4].sum(),dist[-2:].sum(),p[-1,1],p[-1,2]]
    return np.r_[speed[-1],speed[-1]-speed[-3],accel[-1],accel.mean(0),yaw[-1]-yaw[-3],
                 movement(raw),movement(slow),hist[-1].driving_command].tolist()


class Judge:
    def __init__(self):
        self.nav=native()
        n=self.nav
        self.sample=n.TrajectorySampling(num_poses=40,interval_length=.1)
        self.sim=n.PDMSimulator(self.sample)
        self.traffic=n.LogReplayTrafficAgents(self.sample)
        self.scorer=n.PDMScorer(self.sample,n.instantiate(n.OmegaConf.load(CFG/"pdm_scoring/scorer/pdm_scorer.yaml").config))
        self.processor=n.MetricCacheProcessor(None,False,self.sample)

    def rows(self,frames,r,paths):
        n=self.nav
        i=r["frame"]
        scene=n.Scene.from_scene_dict_list(frames[i-3:i+11],None,4,10,n.SensorConfig.build_no_sensors())
        sc=n.NavSimScenario(scene,str(n.MAPS),n.MAPS.name)
        if sc.token!=r["token"]:
            raise ValueError("Wrong outcome")
        cache=self.processor.compute_metric_cache(sc)
        return [score_row(n,cache,p,r["token"],self.sample,self.sim,self.scorer,self.traffic) for p in paths]

    def labels(self,rows):
        return [[float(row.iloc[0][m]) for m in METRICS[:8]] for row in rows]


def run():
    judge=Judge()
    from navsim.common.dataclasses import AgentInput,SensorConfig
    mine=read(DEST/"mine.json")
    le=set(load_split("navtrain")["tokens"])
    sources={r["log"]:r["file"] for r in mine["candidates"]}
    seen={r["token"] for r in mine["candidates"]}
    ordinary_tokens=le-seen
    result=[]
    for name,file in sorted(sources.items()):
        frames=pickle.loads(Path(file).read_bytes())
        chosen=[dict(r,kind="approach") for r in mine["candidates"] if r["log"]==name]
        ordinary=[i for i in range(3,len(frames)-10) if frames[i]["token"] in ordinary_tokens and frames[i]["roadblock_ids"]
                  and all(400000<frames[j+1]["timestamp"]-frames[j]["timestamp"]<550000 for j in range(i-3,i+10))]
        for i in sorted(ordinary,key=lambda i:rank(frames[i]["token"]))[:min(12,len(chosen))]:
            chosen.append(dict(log=name,file=file,frame=i,token=frames[i]["token"],cutoff=int(frames[i]["timestamp"]),
                mature=int(frames[i+10]["timestamp"]),shard=chosen[0]["shard"],kind="ordinary"))
        for r in chosen:
            target=DEST/"kinematic"/(r["token"]+".json")
            if not target.exists():
                i=r["frame"]
                packet=AgentInput.from_scene_dict_list(frames[i-3:i+1],Path("."),4,SensorConfig.build_no_sensors())
                paths=kinematic(packet)
                y=judge.labels(judge.rows(frames,r,paths))
                save(target,dict(**r,source="causal_constant_turn",x=inputs(packet,*paths),metrics=y))
            result.append(read(target))
        print("Teacher",name,len(result),flush=True)
    freeze(DEST/"teacher.json",dict(mine=digest(DEST/"mine.json"),rows=result))


if __name__=="__main__":
    run()
