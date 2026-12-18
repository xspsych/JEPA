"""Compare native alternatives with each frozen gate. Never imported by a policy."""
from pathlib import Path
import csv
from roadfix_train import (OUT,BASE,LAB,ARMS,OLD_CUT,VIEWS,fw,align,np,
                           sha,check,read,save,previous,refs)


def load_native():
    old=LAB/"roadmargin-v1"
    original=old/"hard_cf.csv"
    assert sha(original)==read(old/"hard_cf.json")["data"]
    start={r["token"]:r for r in csv.DictReader(original.read_text().splitlines())}
    packets=[]
    sources=[original]
    for folder in (OUT,OUT/"complement"):
        meta=read(folder/"native.json")
        table,f=folder/"native.csv",folder/"targets.json"
        assert sha(table)==meta["data"] and sha(f)==meta["targets"]
        tokens=read(f)["tokens"]
        keys=meta["keys"]
        data=list(csv.DictReader(table.read_text().splitlines()))
        assert [(r["token"],int(r["action"])) for r in data]==[(t,k) for t in tokens for k in range(1,25)]
        repairs={tuple(v) for v in meta["numeric_repairs"]}
        for j,t in enumerate(tokens):
            assert int(start[t]["action"])==0 and float(start[t][keys[1]])==0
            alt=data[j*24:(j+1)*24]
            assert all(r["stage"]==start[t]["stage"] for r in alt)
            scores=[[float(r[k]) for k in keys] for r in (start[t],*alt)]
            packets.append((t,int(start[t]["stage"]),scores,[(t,i) in repairs for i in range(1,25)]))
        sources.extend([table,f,folder/"native.json"])
    t,stage,hard,repaired=map(np.asarray,zip(*packets))
    assert len(t)==len(set(t))==146
    return t,stage,hard,repaired,sources


def forecast(tokens):
    bank=[]
    for folder in ("","panel"):
        p=OUT/folder/"predicted.npz"
        with np.load(p) as z:
            rows=read(OUT/folder/"issued.json")["rows"]
            np.testing.assert_array_equal(z["token"],list(rows))
            base=previous((BASE/folder/p.name).relative_to(BASE).as_posix(),list(rows))
            paths=np.asarray([r["paths"] for r in rows.values()])
            cf=fw.propose(paths,base["joint"],base["risk"])
            vals={k:z[k] for k in z.files}
            vals.update(wa=base["wa"],student=base["student"],old_utility=cf.utility,old_allowed=cf.eligible)
            bank.append(vals)
    joined={k:np.concatenate([b[k] for b in bank]) for k in bank[0]}
    ix=align(joined["token"],tokens)
    return {k:v[ix] for k,v in joined.items()}


def run():
    signed=read(OUT/"signatures.json")
    check(signed)
    tokens,stage,hard,repaired,files=load_native()
    z=forecast(tokens)
    assert not z["cf"].any() and z["complete"].all()
    hh=hard[:,1:]
    dac=hh[:,:,1]>=1-1.e-10
    intact=dac & (hh>=hard[:,:1]-1.e-10).all(2)
    ok=(hh>=1.-1.e-10).all(2)
    wa=z["wa"][:,1:]<=fw.LIMIT
    student=(z["student"][:,1:]<=fw.LIMIT).all(2)
    other=wa[:,:,[0,2,3]].all(2)
    old=z["old_allowed"][:,1:]
    gain=z["old_utility"][:,1:]>OLD_CUT
    np.testing.assert_array_equal(old,student&wa.all(2))
    blocked=~wa[:,:,1].any(1)
    np.testing.assert_array_equal(blocked,np.arange(len(tokens))<106)
    mask=dict(dac=dac,intact=intact,all_hard=ok,no_numeric_repair=ok&~repaired,
              student=ok&student,wa_others=ok&other,without_wa_road=ok&student&other,
              without_wa_road_and_cut=ok&student&other&gain,old_eligible=ok&old,
              original=ok&old&gain,old_gain_only=ok&gain)
    cuts=read(OUT/"locked.json")["cuts"]
    for arm in ARMS:
        allowed=z[arm+"_allowed"][:,1:]
        u=z[arm+"_utility"][:,1:]
        idx=np.argmax(np.where(z[arm+"_allowed"],z[arm+"_utility"],-np.inf),axis=1)
        mask[arm+"_eligible"]=ok & allowed
        mask[arm+"_clears"]=ok & allowed & (u>cuts[arm])
        mask[arm+"_fixed"]=ok & allowed & (u>OLD_CUT)
        mask[arm+"_picked"]=mask[arm+"_clears"] & (idx[:,None]==np.arange(1,25))
        mask[arm+"_fixed_picked"]=ok & (z[arm+"_old"][:,None]==np.arange(1,25))
    segments=dict(wa_blocked=blocked,other=~blocked,combined=np.ones(len(tokens),bool),first=stage==0)
    output={}
    for name,group in segments.items():
        output[name]={k:dict(windows=int(v[group].any(1).sum()),actions=int(v[group].sum())) for k,v in mask.items()}
        output[name]["total"]=int(group.sum())
    by_token=[]
    for i,t in enumerate(tokens):
        row=dict(token=t,stage=int(stage[i]),wa_blocked=int(blocked[i]),
                 **{k:int(v[i].sum()) for k,v in mask.items()})
        row["full_action_ids"]=" ".join(str(int(v+1)) for v in np.flatnonzero(ok[i]))
        by_token.append(row)
    table=OUT/"audit.csv"
    with table.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(by_token[0]))
        w.writeheader()
        w.writerows(by_token)
    save(OUT/"audit.json",dict(source=sha(Path(__file__)),refs=refs(files+[OUT/"signatures.json",table]),
            counts=output,numeric_repairs=int(repaired.sum())))
    print({k:(v["windows"],v["actions"]) for k,v in output["combined"].items() if k in
        ("dac","intact","all_hard","no_numeric_repair","old_eligible","original","without_wa_road",
         "without_wa_road_and_cut","old_gain_only","student") or k.startswith("B8_both")})


if __name__=="__main__":
    run()
