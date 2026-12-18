"""Exact finite-bank upper bound with paired comfort and candidate-dependent continuation weights."""
from pathlib import Path
import math
import navhard_score as ns
import peer_rank_score as panel
from target70_sim import initialize,fetch,DEST,PRIOR,read,sha
from peer_rank_paths import groups

MODES=("A","first","second","joint")
HARD=panel.HARD_KEYS


def start():
    global np,official,nav,comfort
    initialize()
    np,nav,official=ns.nav.np,ns.nav,ns.official
    panel.nav,panel.official,panel.sample=nav,official,ns.simulator.proposal_sampling
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
    comfort=ego_is_two_frame_extended_comfort


def pair_scores(left,right):
    # Evaluate all cross pairs in one batch with the same time slicing used by SceneAggregator.
    a=nav.pd.concat(left,ignore_index=True)
    b=nav.pd.concat(right,ignore_index=True)
    dt=a.start_time.iloc[0]-b.start_time.iloc[0]
    assert 0<dt<.55 and a.start_time.nunique()==b.start_time.nunique()==1
    shift=round(dt/.1)
    x=np.stack(a.ego_simulated_states)[:,:-shift]
    y=np.stack(b.ego_simulated_states)[:,shift:]
    values=comfort(np.repeat(x,len(b),axis=0),np.tile(y,(len(a),1,1)),np.arange(x.shape[1])*.1)
    compatible=values.astype(float).reshape(len(a),len(b))
    def fixed(df,score):
        return official.compute_final_scores(df.assign(two_frame_extended_comfort=score)).score.to_numpy(float)
    aa=np.where(compatible,fixed(a,1.)[:,None],fixed(a,0.)[:,None])
    bb=np.where(compatible,fixed(b,1.)[None,:],fixed(b,0.)[None,:])
    return aa,bb


def weight_options(parent,targets,data):
    ids=[parent]+targets
    child=nav.pd.concat([data[t][0] for t in targets],ignore_index=True).set_index("token")
    out=[]
    fallback=[]
    for row in data[parent]:
        p=row.iloc[0]
        agg=official.SceneAggregator(parent,parent,child,panel.sample)
        weights=agg.calculate_pseudo_closed_loop_weights(p,child).set_index("token").loc[targets,"weight"].to_numpy(float)
        d2=(child.start_point_x-p.endpoint_x)**2+(child.start_point_y-p.endpoint_y)**2
        fallback.append(bool(np.isclose(np.exp(-d2/.2).sum(),0.)))
        out.append(weights/weights.sum())
    return np.array(out),fallback


def load(extra=None):
    bank=read(DEST/"bank.json")
    rows=bank["rows"]
    extra=extra or {}
    ids,data,hard={},{},{}
    stages,roster=ns.split()
    predictions=ns.read_predictions(panel.A,stages)
    for t,r in rows.items():
        assert r["source"]==predictions[t][2] and r["paths"][0]==predictions[t][1]
        ids[t]=list(range(len(r["paths"]) if not r["stage"] else 4))
        ids[t].extend(extra.get(t,[]))
        assert len(set(ids[t]))==len(ids[t])
        data[t]=[fetch(t,k,r) for k in ids[t]]
        hard[t]=np.array([[float(row.iloc[0][col]) for col in HARD] for row in data[t]])
    assert all(roster[p]==v for p,v in groups().items())
    return rows,ids,data,hard


def solve(pair,pairs,data,hard,ids,model,mode,protect=True,forbid_floor=False):
    a,b=pair
    root=model["root"]
    children=model["children"]
    active1=mode in ("first","joint")
    active2=mode in ("second","joint")
    def mask(t,active):
        allowed=np.ones(len(data[t]),bool)
        if protect:
            allowed &= (hard[t]>=hard[t][0]-1.e-12).all(axis=1)
        if not active:
            allowed[1:]=False
        return allowed
    ok=mask(a,active1)[:,None]&mask(b,active1)[None,:]
    va,vb=root
    wa,wb=model["weights"]
    fa,fb=model["fallback"]
    if forbid_floor:
        ok &= (~np.array(fa)[:,None]|(np.arange(len(fa))[:,None]==0))
        ok &= (~np.array(fb)[None,:]|(np.arange(len(fb))[None,:]==0))
    total=np.zeros_like(va)
    best=[]
    for j,(l,r) in enumerate(pairs):
        sa,sb=children[j]
        permitted=mask(l,active2)[:,None]&mask(r,active2)[None,:]
        options=np.flatnonzero(permitted.ravel())
        gain=(va*wa[:,j,None])[:,:,None]*sa.ravel()[options]+(vb*wb[None,:,j])[:,:,None]*sb.ravel()[options]
        total+=50.*gain.max(axis=-1)
        best.append(options[gain.argmax(axis=-1)])
    i,k=np.unravel_index(int(np.argmax(np.where(ok,total,-np.inf))),total.shape)
    policy={a:int(i),b:int(k)}
    for j,(l,r) in enumerate(pairs):
        li,ri=divmod(int(best[j][i,k]),len(data[r]))
        policy[l],policy[r]=li,ri
    actual={t:ids[t][u] for t,u in policy.items()}
    return dict(value=float(total[i,k]),roots=[int(i),int(k)],parent_scores=[float(va[i,k]),float(vb[i,k])],
                fallback=[fa[i],fb[k]],policy=actual),policy,total


def main(extra=None,output="joint"):
    start()
    rows,ids,data,hard=load(extra)
    stored=read(PRIOR/"hard-grid.json")["scores"]
    templates={"A":("A",True,False),"first":("first",True,False),"second":("second",True,False),
               "joint":("joint",True,False),"unrestricted":("joint",False,False),
               "no_new_floor":("joint",True,True)}
    records={k:[] for k in templates}
    chosen={k:{} for k in templates}
    proof=[]
    for pair,pairs in groups().items():
        a,b=pair
        ra,rb=pair_scores(data[a],data[b])
        va,fa=weight_options(a,[t for t,_ in pairs],data)
        vb,fb=weight_options(b,[t for _,t in pairs],data)
        children=[]
        for l,r in pairs:
            aa,bb=pair_scores(data[l],data[r])
            np.testing.assert_allclose(aa[:4,:4],stored[l],rtol=0,atol=1.e-10)
            np.testing.assert_allclose(bb[:4,:4],stored[r],rtol=0,atol=1.e-10)
            children.append((aa,bb))
        model=dict(root=(ra,rb),weights=(va,vb),children=children,fallback=(fa,fb))
        for name,(mode,protect,exclude) in templates.items():
            item,policy,table=solve(pair,pairs,data,hard,ids,model,mode,protect,exclude)
            records[name].append(item)
            chosen[name].update(policy)
        proof.append(dict(pair=pair,pairs=pairs,root=[ra.tolist(),rb.tolist()],weights=[va.tolist(),vb.tolist()],
            children=[[u.tolist(),v.tolist()] for u,v in children],fallback=[fa,fb]))
        print(a[:6],{k:round(v[-1]["value"],4) for k,v in records.items()},flush=True)
    result={}
    before=panel.evaluate_hard(data,{})[1]
    for name,policy in chosen.items():
        s=panel.measure(data,policy,before,panel.evaluate_hard)
        np.testing.assert_allclose(s["details"],[r["value"] for r in records[name]],rtol=0,atol=1.e-8)
        if name!="unrestricted":
            assert not any(v["lost"] for v in s["violations"].values())
        first=sum(r["stage"]==0 and policy[t]!=0 for t,r in rows.items())
        fallback=sum(sum(r["fallback"]) for r in records[name])
        result[name]=dict(measure=s,records=records[name],first_changed=first,uniform_weights=fallback)
        print(name,round(s["score"],6),s["hard_pass"],first,fallback,flush=True)
    previous=read(PRIOR/"results.json")["panels"]["hard"]
    assert abs(result["A"]["measure"]["score"]-previous["methods"]["A"]["score"])<1.e-8
    if not extra:
        assert abs(result["second"]["measure"]["score"]-previous["oracle"]["nonregression"]["value"])<1.e-8
    missing=[t for t,v in hard.items() if not (v>=1.-1.e-12).all(axis=1).any()]
    grids=DEST/(output+"-tables.json")
    ns.write_json(grids,dict(groups=proof,ids=ids,hard={t:v.tolist() for t,v in hard.items()}))
    ns.write_json(DEST/(output+".json"),dict(results=result,no_full_pass=missing,
        bank=sha(DEST/"bank.json"),tables=sha(grids),source=sha(Path(__file__)),
        numpy=np.__version__,native_rows=sum(len(v) for v in ids.values())))


if __name__=="__main__":
    main()
