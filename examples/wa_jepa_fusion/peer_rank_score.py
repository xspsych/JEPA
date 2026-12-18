"""Official reaggregation plus a finite-bank ceiling with frozen first-stage parents."""
from pathlib import Path
import csv,itertools,math,pickle
import navhard_score as ns
from peer_rank_paths import A,HARD,DEST,PANEL,read,groups,variants,checksum,sha

HARD_KEYS=("no_at_fault_collisions","drivable_area_compliance","driving_direction_compliance","traffic_light_compliance")
SOFT=("ego_progress","time_to_collision_within_bound","lane_keeping","history_comfort","two_frame_extended_comfort")
METHODS=("A","cv","recent","event")


def rows(table):
    stages,official=ns.split()
    pred=ns.read_predictions(A,stages)
    data={}
    for roots,pairs in groups().items():
        assert official[roots]==pairs
        for t in (*roots,*(t for pair in pairs for t in pair)):
            initial=pickle.loads((A/"reactive-score-rows"/(t+".pkl")).read_bytes())
            assert initial["prediction_sha256"]==pred[t][2]
            data[t]=[initial["row"]]
            if t in roots:
                continue
            paths=variants(pred[t][1])
            assert paths==table[t]["paths"]
            for k in range(1,4):
                raw=pickle.loads((DEST/"hard"/str(k)/"rows"/(t+".pkl")).read_bytes())
                assert raw["prediction_sha256"]==checksum(paths[k])
                data[t].append(raw["row"])
    regular={}
    for t,r in read(DEST/"regular.json").items():
        item=pickle.loads((DEST/"normal-rows"/(t+".pkl")).read_bytes())
        assert item["sha"]==checksum(variants(r["poses"]))==table[t]["curves_sha"]
        regular[t]=item["rows"]
    for t,options in {**data,**regular}.items():
        for df in options:
            assert list(df.token)==[t] and bool(df.iloc[0].valid)
    assert len(data)==218 and len(regular)==79
    return data,regular


def collect(data,policy):
    return nav.pd.concat([c[policy.get(t,0)] for t,c in data.items()],ignore_index=True)


def evaluate_hard(data,policy):
    raw=collect(data,policy)
    result=official.compute_final_scores(official.create_scene_aggregators(groups(),raw,sample))
    scores=result[["token","score","weight"]]
    value=float(official.calculate_individual_mapping_scores(scores,groups())[0]["score"]*100)
    by=result.set_index("token")
    partial=[]
    for roots,pairs in groups().items():
        branch=0.
        for parent,ts in zip(roots,zip(*pairs)):
            sub=by.loc[list(ts)]
            branch+=50*float(by.loc[parent,"score"])*(sub.score*sub.weight).sum()/sub.weight.sum()
        partial.append(float(branch))
    assert math.isclose(value,sum(partial)/len(partial),abs_tol=1.e-8)
    return value,by,partial


def evaluate_regular(data,policy):
    raw=collect(data,policy)
    adjacent=nav.infer_start_adjacent_mapping(raw)
    result=nav.compute_final_scores(nav.create_scene_aggregators(adjacent,raw,sample))
    assert len(adjacent)==54
    return float(result.score.mean()*100),result.set_index("token"),adjacent


def measure(data,policy,base,evaluate):
    score,table,detail=evaluate(data,policy)
    changed=[t for t,k in policy.items() if k]
    violations={}
    for name in HARD_KEYS:
        violations[name]=dict(lost=[t for t in data if table.loc[t,name]<base.loc[t,name]-1.e-10],
                              gained=[t for t in data if table.loc[t,name]>base.loc[t,name]+1.e-10])
    was=(base[list(HARD_KEYS)].min(axis=1)>=1.-1.e-10)
    now=(table[list(HARD_KEYS)].min(axis=1)>=1.-1.e-10)
    delta=(table.score-base.score)*100
    diffs={t:float(delta[t]) for t in data if abs(delta[t])>1.e-8}
    result=dict(score=score,changed=changed,details=detail,hard_pass=int(now.sum()),
        rescues=[t for t in data if now[t] and not was[t]],new_failures=[t for t in data if was[t] and not now[t]],
        violations=violations,window_deltas=diffs,
        components={name:float(table[name].mean()) for name in (*HARD_KEYS,*SOFT)})
    assert all(math.isfinite(x) for x in result["components"].values())
    return result


def eligible(data,mode):
    records={}
    for t,options in data.items():
        def hard_vector(row):
            return [float(row.iloc[0][k]) for k in HARD_KEYS]
        base=hard_vector(options[0])
        options_ok=[]
        for i,row in enumerate(options):
            vector=hard_vector(row)
            if mode=="any" or all(a>=b-1.e-10 for a,b in zip(vector,base)):
                options_ok.append(i)
        records[t]=options_ok
    return records


def impossible(data):
    return [t for t,options in data.items() if not any(
        all(float(row.iloc[0][k])>=1.-1.e-10 for k in HARD_KEYS) for row in options)]


def hard_ceiling(data,base):
    # Disjoint continuation pairs. Tabulate every possible choice with official joint comfort.
    p=groups()
    grids={}
    coeff={}
    for roots,pairs in p.items():
        for i,t in enumerate(roots):
            den=sum(float(base.loc[pair[i],"weight"]) for pair in pairs)
            for pair in pairs:
                key=pair[i]
                coeff[key]=50*float(base.loc[t,"score"])*float(base.loc[key,"weight"])/den/len(p)
                grids[key]=nav.np.zeros((4,4))
    for i,j in itertools.product(range(4),repeat=2):
        policy={t:choice for pairs in p.values() for pair in pairs for t,choice in zip(pair,(i,j))}
        val,table,_=evaluate_hard(data,policy)
        for t in grids:
            assert abs(table.loc[t,"weight"]-base.loc[t,"weight"])<1.e-9
            grids[t][i,j]=float(table.loc[t,"score"])
        assert abs(sum(coeff[t]*g[i,j] for t,g in grids.items())-val)<1.e-8
    result={}
    for mode in ("any","nonregression"):
        allow=eligible(data,mode)
        policy={}
        bound=0.
        for pairs in p.values():
            for a,b in pairs:
                grid=coeff[a]*grids[a]+coeff[b]*grids[b]
                i,j=max(itertools.product(allow[a],allow[b]),key=lambda ij:(grid[ij],-sum(bool(u) for u in ij)))
                bound+=float(grid[i,j])
                policy[a],policy[b]=i,j
        summary=measure(data,policy,base,evaluate_hard)
        assert abs(bound-summary["score"])<1.e-8
        result[mode]=dict(value=bound,policy=policy,summary=summary)
    ns.write_json(DEST/"hard-grid.json",dict(coeff=coeff,scores={k:v.tolist() for k,v in grids.items()}))
    return result


def solve_chains(grids,prev,allow):
    # Each window score depends on its action and its immediate predecessor. Ties prefer index 0.
    successor={a:b for b,a in prev.items()}
    assert len(successor)==len(prev)
    policy={}
    bound=0.
    for t in grids:
        if t in prev:
            continue
        chain=[t]
        while chain[-1] in successor:
            chain.append(successor[chain[-1]])
        scores={j:(grids[t][0][j],(j,)) for j in allow[t]}
        for item in chain[1:]:
            scores={j:max(((v+grids[item][i][j],path+(j,)) for i,(v,path) in scores.items()),
                          key=lambda z:(z[0],-sum(bool(a) for a in z[1]))) for j in allow[item]}
        val,path=max(scores.values(),key=lambda z:(z[0],-sum(bool(a) for a in z[1])))
        bound+=val
        policy.update(zip(chain,path))
    assert set(policy)==set(grids)
    return policy,float(bound*100/len(grids))


def regular_ceiling(data,base,prev):
    grids={t:nav.np.zeros((4,4)) for t in data}
    for i,j in itertools.product(range(4),repeat=2):
        cur=collect(data,{t:j for t in data}).set_index("token")
        previous=collect(data,{t:i for t in data}).set_index("token")
        cur["two_frame_extended_comfort"]=nav.np.nan
        for now,prior in prev.items():
            pair=nav.pd.concat([cur.loc[[now]],previous.loc[[prior]]])
            agg=official.SceneAggregator(now,prior,pair,sample)
            cur.loc[now,"two_frame_extended_comfort"]=agg._compute_two_frame_comfort(now,prior)
        scored=nav.compute_final_scores(cur.reset_index()).set_index("token")
        for t in data:
            grids[t][i,j]=float(scored.loc[t,"score"])
    result={}
    for mode in ("any","nonregression"):
        policy,upper=solve_chains(grids,prev,eligible(data,mode))
        summary=measure(data,policy,base,evaluate_regular)
        assert abs(upper-summary["score"])<1.e-8
        result[mode]=dict(value=upper,policy=policy,summary=summary)
    ns.write_json(DEST/"regular-grid.json",dict(adjacent=prev,scores={t:g.tolist() for t,g in grids.items()}))
    return result


def run():
    global nav,official,sample
    nav=ns.native()
    from navsim.planning.script import run_pdm_score_from_submission as module
    official=module
    sample=nav.TrajectorySampling(num_poses=40,interval_length=.1)
    issued=read(DEST/"issued.json")
    assert issued["provenance"]["panel"]==sha(PANEL)
    output=dict(issued=sha(DEST/"issued.json"),code=sha(Path(__file__)),panels={})
    table=issued["table"]
    for panel,data,evaluate in zip(("hard","regular"),rows(table),(evaluate_hard,evaluate_regular)):
        value,base,detail=evaluate(data,{})
        if panel=="hard":
            with (A/"paired_reactive_epdms.csv").open(encoding="utf-8-sig") as src:
                frozen={r["token"]:r for r in csv.DictReader(src)}
            for t in data:
                for field in ("weight","score",*HARD_KEYS,*SOFT):
                    assert abs(float(frozen[t][field])-base.loc[t,field])<1.e-8
        result=output["panels"][panel]=dict(n=len(data),impossible=impossible(data),methods={})
        for name in METHODS:
            policy={t:r["choice"][name] for t,r in table.items() if r["panel"]==panel}
            s=measure(data,policy,base,evaluate)
            result["methods"][name]=s
            print(panel,name,s["score"],len(s["changed"]),s["hard_pass"],s["rescues"],s["new_failures"],flush=True)
        result["oracle"]=hard_ceiling(data,base) if panel=="hard" else regular_ceiling(data,base,detail)
        print(panel,"oracle",{k:v["value"] for k,v in result["oracle"].items()},"impossible",len(result["impossible"]),flush=True)
        result["grid_sha"]=sha(DEST/(panel+"-grid.json"))
        ns.write_json(DEST/(panel+"-result.json"),result)
    ns.write_json(DEST/"results.json",output)


if __name__=="__main__":
    run()
