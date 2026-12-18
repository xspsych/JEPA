"""Report the sealed thresholds, native paired results and independent NAVTrain holdout."""
from pathlib import Path
import csv
from threadpoolctl import threadpool_limits
from roadfix_issue import estimates
from roadfix_train import (OUT,ARMS,BASE,OLD_CUT,LAB,VIEWS,fw,rt,align,np,cohort,previous,evaluate,
                           sha,verified,check,read,save,refs)


def heldout(lock):
    d=cohort("test")
    base=previous("test.npz",d["token"])
    ref=fw.propose(d["paths"],base["joint"],base["risk"])
    anchor=ref.select(OLD_CUT)
    assert not anchor.any()
    target=d["hard"][:,1:,1]<d["hard"][:,:1,1]
    def metrics(risk):
        allow=risk[:,1:]<=fw.LIMIT
        return dict(retained=int((allow&~target).sum()),missed_loss=int((allow&target).sum()),
                    brier=float(np.mean((target-risk[:,1:])**2)))
    info=dict(windows=len(anchor),harm=int(target.sum()),no_harm=int((~target).sum()),
              cf=evaluate(d,ref,OLD_CUT),wa=metrics(base["wa"][:,:,1]),both_old=metrics(base["risk"][:,:,1]))
    with verified(OUT/"inputs.npz") as z:
        ix=align(z["token"],d["token"])
        assert z["valid"][ix].all()
        for v in VIEWS:
            est=estimates(v,z[v][ix],d["paths"],lock)
            info[v]=metrics(est["risk"])
            info[v+"_with_student"]=metrics(np.maximum(est["risk"],base["student"][:,:,1]))
            for m in rt.MODES:
                k=v+"_"+m
                prop=rt.revised(m,d["paths"],base,est["risk"],est["value"])
                info[k]=evaluate(d,prop,lock["cuts"][k])
    return info


def read_native(tag):
    folder=OUT/tag
    r=read(folder/"results.json")
    assert r["issued"]==sha(folder/"issued.json") and r["groups_csv"]==sha(folder/"groups.csv")
    assert r["roadfix_source"]==sha(Path(__file__).with_name("roadfix_score.py"))
    check({str(folder/k):h for k,h in read(folder/"issued.json")["refs"].items()})
    return r


def comparison(main,panel,key):
    a=main["results"]["all"][key]
    b=panel["results"]["all"][key]
    items=a["details"]+b["details"]
    assert len(items)==34
    ref=main["results"]["all"]["cf"]["details"]+panel["results"]["all"]["cf"]["details"]
    gains=np.subtract(items,ref)
    ans=dict(hard=float(np.mean(items)),first22=a["score"],next12=b["score"],
             full=a["hard_pass"]+b["hard_pass"],delta=float(gains.mean()),
             without_best=float((gains.sum()-gains.max())/33),max_group=float(gains.max()),
             **{k:main["results"][k][key]["score"] for k in ("regular","shard")})
    if key!="cf":
        m,p=[r["comparisons"][key]["cf"] for r in (main,panel)]
        loss=[t for tab in (m,p) for t in tab["lost"]["all"]]
        nonregression=not loss and not any(m["lost"][k] for k in ("regular","shard"))
        ans.update(lost_hard=loss,lost_ordinary=m["lost"]["regular"]+m["lost"]["shard"],
                   nonregression=nonregression and min(m["ordinary_delta"].values())>=-1.e-10)
    return ans


def trace():
    info={}
    for tag in ("","panel"):
        rows=read(OUT/tag/"issued.json")["rows"]
        base=previous((BASE/tag/"predicted.npz").relative_to(BASE).as_posix(),list(rows))
        with np.load(OUT/tag/"predicted.npz") as z:
            for i,(t,row) in enumerate(rows.items()):
                k=int(z["B8_both_old"][i])
                if k==row["choices"]["cf"]["action"]:
                    continue
                info[t]=dict(stage=row["stage"],panel=row["panel"],action=k,
                     wa=base["wa"][i,k].tolist(),student=base["student"][i,k].tolist(),
                     new_road={view:float(z[view+"_risk"][i,k]) for view in VIEWS},
                     net={view:float(z[view+"_both_utility"][i,k]) for view in VIEWS})
    return info


def run():
    lock=read(OUT/"locked.json")
    check(lock["refs"])
    check(read(OUT/"signatures.json"))
    check(read(OUT/"audit.json")["refs"])
    main,panel,fixed=map(read_native,("","panel","fixed"))
    held=heldout(lock)
    result=dict(reference=comparison(main,panel,"cf"),heldout=held,locked={},fixed={},trace=trace())
    rows=[]
    for name,tab in (("locked",main),("fixed",fixed)):
        for k in ARMS:
            scores=comparison(tab,panel,k)
            ch=dict(hard=0,regular=0,shard=0)
            for suffix in ("","panel"):
                with np.load(OUT/suffix/"predicted.npz") as z:
                    choices=read(OUT/("fixed" if not suffix and name=="fixed" else suffix)/"issued.json")["rows"]
                    chosen=np.array([r["choices"][k]["action"] for r in choices.values()])
                    np.testing.assert_array_equal(z["token"],list(choices))
                    if name=="fixed":
                        np.testing.assert_array_equal(chosen,z[k+"_old"])
                    for r,changed in zip(choices.values(),chosen!=z["cf"]):
                        ch[r["panel"]]+=int(changed)
            scores.update(changed=ch,threshold=OLD_CUT if name=="fixed" else lock["cuts"][k])
            result[name][k]=scores
            rows.append(dict(setting=name,arm=k,**{i:scores[i] for i in ("threshold","hard","first22","next12",
                "regular","shard","delta","without_best","max_group","full","nonregression")},
                hard_loss=len(scores["lost_hard"]),ordinary_loss=len(scores["lost_ordinary"]),
                **{i+"_changed":v for i,v in ch.items()}))
    dst=OUT/"scores.csv"
    with dst.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result["source"]=sha(Path(__file__))
    result["refs"]=refs([OUT/k for k in ("signatures.json","audit.json","results.json",
                         "panel/results.json","fixed/results.json","scores.csv")])
    save(OUT/"summary.json",result)
    print({k:held[k] for k in ("both_old","B8_with_student","C8_with_student")})
    print(result["fixed"]["B8_both"])


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        run()
