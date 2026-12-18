"""How much of the decision comes from assigning the right continuation to each parent?"""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from failure70_train import OUT,BASE,ARMS,SEEDS,fw,old,read,write,sha,checked,label_source
from encoder70_ranking import ordering


def split_info(d,labels):
    good=(labels["now"][:,:,1:5]>=1.-1.e-10).all(2)
    full=(labels["labels"][...,1:5]>=1.-1.e-10).all(-1)
    good_next=full.any(-1)&good[:,None]
    candidate=good[:,1:].any(-1)&~good[:,0]
    result=dict(windows=len(good),failure=int(labels["failure"].sum()),repair=int(candidate.sum()),
                legacy_repair=int((candidate&d["present"]).sum()),legacy_valid=int(d["present"].sum()))
    for j,k in enumerate(("observed_action","predicted_action")):
        valid=labels["valid"][:,j]
        q=labels["now"][:,:,0]
        joint=q[:,:,None]*labels["labels"][:,j,:,:,0]
        gains=(joint>joint[:,0].max(-1)[:,None,None]+.02)&full[:,j]&good[...,None]
        result[k]=dict(valid=int(valid.sum()),repair=int((candidate&valid).sum()),
            both=int((labels["failure"]&valid&good_next[:,j].any(1)).sum()),
            better=int((labels["failure"]&valid&gains.any((1,2))).sum()))
    return result


def diff(x):
    return x[:,1:]-x[:,:1]


def eval_actions(a,b):
    d=a-b
    return dict(mean=float(d.mean()*100),wins=int((d>1.e-8).sum()),losses=int((d< -1.e-8).sum()),
                ties=int((abs(d)<=1.e-8).sum()))


def probe(d,y,z,valid,cuts):
    ix=np.flatnonzero(valid)
    n=len(ix)
    r=np.arange(n)
    h=y["now"][ix,:,1:5]
    q=y["now"][ix,:,0]
    true_tail=y["labels"][ix,1]
    joint=q[...,None]*true_tail[...,0]
    true_best=joint.max(2)
    good=h.min(2)>=1.-1.e-10
    continuation=true_tail[...,1:5].min(-1)>=1.-1.e-10
    recoverable=good&continuation.any(2)
    failure=~good[:,0]
    risk=z["risk"][ix]
    paths=d["paths"][ix]
    ref=np.zeros(n,int)
    # For the retrieval-only comparison, hold the eventual second action fixed across first-action policies.
    # That shared choice is predicted by cf, never selected from labels.
    continuation_id=z["cf_future_metrics"][ix,...,0].argmax(2)
    fixed=np.take_along_axis(joint,continuation_id[...,None],2)[...,0]
    now=z["now_now"][ix].argmax(1)
    always=fixed[r,ref]
    safe=np.max(risk,2)<=.05
    safe[:,0]=True
    def evaluate(v):
        return dict(top1=float(fixed[r,v].mean()*100),with_best_successor=float(true_best[r,v].mean()*100),
             changes=int((v!=0).sum()),first_full=int((failure&good[r,v]).sum()),
             both_possible=int((failure&recoverable[r,v]).sum()),
             both_fixed=int((failure&good[r,v]&continuation[r,v,continuation_id[r,v]]).sum()),
             losses=int((h[r,v]<h[:,0]-1.e-10).any(1).sum()),
             versus_now=eval_actions(fixed[r,v],fixed[r,now]),versus_original=eval_actions(fixed[r,v],always))
    report={}
    for m in ARMS:
        pred=z[m+"_joint"][ix]
        best=pred.max(2)
        v=best.argmax(1)
        rank=np.argsort(-best,axis=1,kind="stable")
        proposal=fw.propose(paths,pred,risk)
        changed=(now!=v)
        row=dict(instant=ordering(z[m+"_now"][ix],q),order=ordering(best,true_best),
                 relative_mae=float(np.abs(diff(best)-diff(true_best)).mean()),
                 best_mae=float(abs(best-true_best).mean()),
                 retrieval=evaluate(v),changed_now=int(changed.sum()),
                 changed_only=eval_actions(fixed[r,v][changed],fixed[r,now][changed]) if changed.any() else None,
                 eligible=evaluate(proposal.action),common_cut=evaluate(proposal.select(cuts["cf"])),
                 calibrated=evaluate(proposal.select(cuts[m])),
                 top_repair={str(k):int((failure&np.take_along_axis(recoverable,rank[:,:k],1).any(1)).sum())
                             for k in (1,3,5)},
                 candidate_choices=[dict(token=str(d["token"][ix[j]]),best=int(v[j]),
                                    allowed=int(proposal.action[j]),picked=int(proposal.select(cuts[m])[j]),
                                    best_full=bool(recoverable[j,v[j]])) for j in np.flatnonzero(failure)])
        if m not in ("now","shared","shuffle"):
            row["joint_mae"]=float(abs(pred-joint).mean())
            row["tail_mae"]=float(abs(z[m+"_future_metrics"][ix,...,0]-true_tail[...,0]).mean()) if m in fw.VARIANTS else None
        report[m]=row
    a=z["cf_now"][ix]
    b=z["cf_future_metrics"][ix,...,0]
    shifts=[]
    for offset in range(1,25):
        swapped=a[...,None]*np.roll(b,offset,axis=1)
        best=swapped.max(-1)
        v=best.argmax(1)
        shifts.append(dict(shift=offset,order=ordering(best,true_best)["accuracy"],top1=evaluate(v)["top1"]))
    gap=abs(fixed[r,true_best.argmax(1)]-always)
    return dict(n=n,failed=int(failure.sum()),repair=int((failure&recoverable.any(1)).sum()),
        risk_survivors=int((failure&(recoverable&safe).any(1)).sum()),fixed_first=float(always.mean()*100),
        oracle=float(true_best.max(1).mean()*100),oracle_original=float(true_best[:,0].mean()*100),
        actual_flip=int((q.argmax(1)!=true_best.argmax(1)).sum()),arms=report,shifts=shifts,
        mean_shuffled_order=float(np.mean([s["order"] for s in shifts])),
        mean_shuffled_top1=float(np.mean([s["top1"] for s in shifts])))


def main():
    assert read(OUT/"test.json")["data"]==sha(OUT/"test.npz")
    assert all(sha(OUT/f)==v for f,v in read(OUT/"signatures.json").items())
    d=old.load_train()
    z=checked(OUT/"test.npz")
    np.testing.assert_array_equal(z["token"],d["test"]["token"])
    targets={k:label_source(v) for k,v in d.items()}
    sizes={k:split_info(d[k],v) for k,v in targets.items()}
    test=d["test"]
    y=targets["test"]
    valid=y["valid"][:,1]
    assert valid.sum()==181 and (y["failure"]&valid).sum()==4
    cuts=read(OUT/"locked.json")["cuts"]
    all_rows=probe(test,y,z,valid,cuts)
    drives={str(g):probe(test,y,z,valid&(test["drive"]==g),cuts) for g in np.unique(test["drive"])}
    records={}
    for m in ARMS:
        # Complementary performance on the old policy's original 60-window label bank.
        use=test["present"]
        records[m]=ordering(z[m+"_joint"][use].max(2),test["q"][use,:,2])
    write(OUT/"probe.json",dict(source=sha(Path(__file__)),cohort=sizes,stats=all_rows,drives=drives,
              earlier=records,refs={f:sha(OUT/f) for f in ("test.npz","locked.json","signatures.json",
                         "states.npz","branch/sealed.json","extension/summary.json")}))
    print("sizes",sizes,flush=True)
    for m,item in all_rows["arms"].items():
        print(m,round(item["order"]["accuracy"],4),round(item["retrieval"]["top1"],4),item["top_repair"],
               item["calibrated"]["both_fixed"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
