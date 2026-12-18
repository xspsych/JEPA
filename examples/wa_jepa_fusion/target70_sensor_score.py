"""Evaluate committed sensor actions and controls on the three local panels."""
from pathlib import Path
import pickle,lzma
import peer_rank_score as panel
from navtest_qinmeng_score import score_row
from peer_rank_paths import LAB,A
from target70_sim import ns,initialize,fetch,read,sha,PRIOR,DEST,checksum


def regular(rows,collection):
    root=LAB/"navtest-qinmeng-v1/shard30"
    if collection=="regular":
        meta=read(PRIOR/"regular.json")
        indices={t:(LAB.parent/r["source"],r["i"]) for t,r in meta.items()}
        cache=PRIOR/"normal-rows"
    else:
        indices={r["token"]:(ns.BASE/"data/logs"/(r["log"]+".pkl"),r["index"])
                 for r in read(root/"predictions.json")}
        cache=PRIOR/"shard-rows"
    nav=ns.nav
    sampler=panel.sample
    sim,traffic=nav.PDMSimulator(sampler),nav.LogReplayTrafficAgents(sampler)
    scorer=nav.PDMScorer(sampler,nav.instantiate(nav.OmegaConf.load(ns.CFG/"pdm_scoring/scorer/pdm_scorer.yaml").config))
    processor=nav.MetricCacheProcessor(None,False,sampler)
    result={}
    for t,(file,i) in indices.items():
        r=rows[t]
        assert r["panel"]==collection
        saved=pickle.loads((cache/(t+".pkl")).read_bytes())
        assert saved.get("sha",saved.get("paths"))==checksum(r["paths"][:4])
        options=[None]*len(r["paths"])
        options[0]=saved["rows"][0]
        for k in {c["action"] for c in r["choices"].values()}-{0}:
            target=DEST/"regular"/str(k)/(t+".pkl")
            target.parent.mkdir(exist_ok=True,parents=True)
            path=r["paths"][k]
            if not target.is_file():
                frames=pickle.loads(file.read_bytes())
                assert frames[i]["token"]==t
                scene=nav.Scene.from_scene_dict_list(frames[i-3:i+11],None,4,10,nav.SensorConfig.build_no_sensors())
                metric=processor.compute_metric_cache(nav.NavSimScenario(scene,str(nav.MAPS),nav.MAPS.name))
                row=score_row(nav,metric,path,t,sampler,sim,scorer,traffic)
                pending=target.with_suffix(".part")
                pending.write_bytes(pickle.dumps(dict(row=row,sha=checksum(path))))
                pending.replace(target)
            data=pickle.loads(target.read_bytes())
            assert data["sha"]==checksum(path)
            options[k]=data["row"]
        result[t]=options
    assert len(result)==79
    return result


def evaluate_regular(data,policy):
    nav=ns.nav
    raw=panel.collect(data,policy)
    prev=nav.infer_start_adjacent_mapping(raw)
    result=nav.compute_final_scores(nav.create_scene_aggregators(prev,raw,panel.sample))
    return float(result.score.mean()*100),result.set_index("token"),prev


def run():
    initialize()
    panel.nav,panel.official,panel.sample=ns.nav,ns.official,ns.simulator.proposal_sampling
    source=read(DEST/"sensor.json")
    assert source["bank"]==sha(DEST/"bank.json")
    assert source["protocol"]==sha(DEST/"SENSOR.md")
    rows=source["rows"]
    results={}
    for label in ("hard","regular","shard"):
        if label=="hard":
            data={}
            for t,info in read(DEST/"bank.json")["rows"].items():
                assert info["paths"]==rows[t]["paths"]
                needed={0}|{c["action"] for c in rows[t]["choices"].values()}
                data[t]=[fetch(t,k,info) if k in needed else None for k in range(len(info["paths"]))]
            evaluate=panel.evaluate_hard
        else:
            data=regular(rows,label)
            evaluate=evaluate_regular
        _,ref,_=evaluate(data,{})
        results[label]=out={}
        for a in ("A","local","lookahead"):
            action={t:0 if a=="A" else rows[t]["choices"][a]["action"] for t in data}
            s=panel.measure(data,action,ref,evaluate)
            out[a]=s
            print(label,a,s["score"],len(s["changed"]),s["hard_pass"],
                  [len(v["lost"]) for v in s["violations"].values()],flush=True)
        expected=read(PRIOR/"confirm-results.json")["panels"][label]["methods"]["A"]["score"]
        assert abs(out["A"]["score"]-expected)<1.e-8
    ns.write_json(DEST/"sensor-results.json",dict(panels=results,issued=sha(DEST/"sensor.json"),source=sha(Path(__file__))))


if __name__=="__main__":
    run()
