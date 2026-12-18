"""Retrospective constrained selection on the scored QinMeng pilot bank, not a policy.

Read archived native scores only.  The three child actions outside the old common
grid are included for every counterfactual comparison. FPD contributes only its
independently measured reference score. The other 14 groups have no equivalent
balanced grid and are not extrapolated here.
"""
import argparse
import json
import os
from pathlib import Path
import pickle
from statistics import mean

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import target70_joint as joint
from target70_verify import best, rescore
from peer_rank_paths import A, DEST as PEER, HARD, LAB, ROOT, checksum, groups, read, sha
from target70_sim import DEST as V1
from recover70_sim import DEST as V2

MODEL = LAB/"failure70-v1"
RISK = LAB/"advantage70-v1"
REF = LAB/"distill70-v6/reference"
OUTPUT = LAB/"gap70-v1/ceiling.json"
TOL = 1.e-8
PRED_LIMIT = .05


def load():
    files = [Path(__file__), V2/"grids.json", V2/"oracle.json", V2/"bank.json",
             REF/"results.json", MODEL/"issued.json", MODEL/"predicted.npz", MODEL/"results.json",
             MODEL/"locked.json", RISK/"predicted.npz", Path(joint.__file__),
             Path(__file__).with_name("target70_verify.py")]
    refs = {f.relative_to(ROOT).as_posix():sha(f) for f in files}
    for base in (MODEL, RISK, V2, REF.parent):
        manifest = read(base/"MANIFEST.json")
        for f in files:
            if f.is_relative_to(base):
                key = f.relative_to(ROOT).as_posix()
                assert refs[key] == manifest[key], key
    table = read(V2/"grids.json")
    oracle = read(V2/"oracle.json")
    assert oracle["table"] == sha(V2/"grids.json") and oracle["bank"] == sha(V2/"bank.json")
    rows = read(MODEL/"issued.json")["rows"]
    scores = read(MODEL/"results.json")
    assert scores["issued"] == sha(MODEL/"issued.json")
    pilot = scores["results"]["pilot"]
    ref = read(REF/"results.json")["results"]["pilot"]
    np = joint.np
    np.testing.assert_allclose(pilot["A"]["details"], ref["A"]["details"], rtol=0., atol=TOL)
    bank = read(V2/"bank.json")["rows"]
    assert set(bank) == set(table["ids"]) == {t for t,r in rows.items() if r["fold"]=="pilot" and r["panel"]=="hard"}
    for t, r in bank.items():
        assert all(rows[t][k]==r[k] for k in ("paths","source","stage"))
    for rec,(pair,pairs) in zip(table["groups"], groups().items(), strict=True):
        assert rec["model"]["pair"]==list(pair) and rec["model"]["pairs"]==list(map(list,pairs))
    actions = {"A":{t:0 for t in bank}}
    for name in ("history","cf"):
        actions[name] = {t:rows[t]["choices"][name]["action"] for t in bank}
        assert {t:k for t,k in actions[name].items() if k} == pilot[name]["actions"]
    outcome = {key:pilot[key]["score"] for key in actions}
    outcome["fpd"] = ref["FPD"]["score"]
    return table, oracle, bank, rows, actions, pilot, outcome, refs


def extend(table, bank, actions, refs):
    """Supplement the original child scores, recomputing cross-pair comfort exactly."""
    np = joint.np
    ids, hard = table["ids"], table["hard"]
    caches = {t:HARD/file for t,file in read(HARD/"stage2-cache.json")["paths"].items()}
    added = {}
    for t, codes in ids.items():
        assert codes == ([0,1,2,3,20,21,22,23,24] if bank[t]["stage"] else list(range(25)))
        for a in actions.values():
            if a[t] not in codes:
                assert bank[t]["stage"]==1
                added[t] = a[t]
                codes.append(a[t])
    def lookup(t, k):
        if k==0:
            files = [A/"reactive-score-rows"/(t+".pkl")]
        elif k<=3:
            files = [PEER/"hard"/str(k)/"rows"/(t+".pkl")]
        else:
            files = [f/"native"/str(k)/"rows"/(t+".pkl") for f in (V2,V1,LAB/"wide70-v1")]
        digest = checksum(bank[t]["paths"][k]) if k else bank[t]["source"]
        for path in files:
            if not path.is_file():
                continue
            obj = pickle.loads(path.read_bytes())
            if obj["prediction_sha256"]!=digest or tuple(obj["cache_signature"])!=joint.ns.signature(caches[t]):
                continue
            row = obj["row"]
            assert list(row.token)==[t] and row.iloc[0].valid and int(row.iloc[0].frame_type)==1
            refs[path.relative_to(ROOT).as_posix()] = sha(path)
            return row
        raise FileNotFoundError((t,k))
    seen = set()
    for rec in table["groups"]:
        g = rec["model"]
        for j,pair in enumerate(g["pairs"]):
            if not set(pair).intersection(added):
                continue
            sides = []
            for t in pair:
                scores = [lookup(t,k) for k in ids[t]]
                vals = [[float(row.iloc[0][name]) for name in joint.HARD] for row in scores]
                np.testing.assert_allclose(vals[:9], hard[t], rtol=0., atol=TOL)
                hard[t] = vals
                sides.append(scores)
                seen.add(t)
            computed = joint.pair_scores(*sides)
            for old,new in zip(g["children"][j],computed,strict=True):
                np.testing.assert_allclose(new[:9,:9],old,rtol=0.,atol=TOL)
            g["children"][j] = [v.tolist() for v in computed]
    assert set(added)<=seen and len(added)==3
    return added


def predictions(table, rows):
    np = joint.np
    cut = read(MODEL/"locked.json")["cuts"]["cf"]
    with np.load(MODEL/"predicted.npz") as z, np.load(RISK/"predicted.npz") as old:
        assert list(rows)==list(z["token"])==list(old["token"])
        wa, student = old["wa_risk"], old["joint_risk"]
        risk, joint_q = z["risk"], z["cf_joint"]
        np.testing.assert_array_equal(risk, np.maximum(wa,student))
        assert np.isfinite(risk).all() and np.isfinite(joint_q).all()
    values = {}
    for i,(t,row) in enumerate(rows.items()):
        if t not in table["ids"]:
            continue
        p = np.asarray(row["paths"])
        dist = np.linalg.norm(p[...,:2]-p[:1,:,:2],axis=-1)
        score = joint_q[i].max(1)
        gain = score-score[0]-.004*dist[:,-1]-.006*dist.mean(1)
        feasible = risk[i].max(-1)<=PRED_LIMIT
        feasible[0] = True
        selected = int(np.where(feasible,gain,-np.inf).argmax())
        kept = row["choices"]["history"]["action"]
        assert (kept or (selected if gain[selected]>cut else 0)) == row["choices"]["cf"]["action"]
        ok = student[i].max(-1)<=PRED_LIMIT
        raw = score>score[0]
        values[t] = dict(wa=wa[i].max(-1)<=PRED_LIMIT, student=ok, both=feasible,
                         raw=feasible & raw, positive=feasible & (gain>0), threshold=feasible & (gain>cut),
                         student_raw=ok & raw, student_positive=ok & (gain>0), student_threshold=ok & (gain>cut),
                         none_raw=raw, none_positive=(gain>0), none_threshold=(gain>cut))
    return values, cut


def solve(g, legal):
    """Enumerate both roots and solve each child pair under its induced weights."""
    np = joint.np
    x,y = g["pair"]
    ix,iy = legal[x],legal[y]
    roots = np.asarray(g["root"])
    left,right = [v[np.ix_(ix,iy)] for v in roots]
    lx,ry = (np.asarray(w)[i] for w,i in zip(g["weights"], (ix,iy),strict=True))
    totals = np.zeros_like(left)
    witness = {}
    for h,((l,r),s) in enumerate(zip(g["pairs"],g["children"],strict=True)):
        a,b = legal[l],legal[r]
        sl,sr = [np.asarray(v)[np.ix_(a,b)].ravel() for v in s]
        scores = (left*lx[:,h,None])[...,None]*sl + (right*ry[None,:,h])[...,None]*sr
        totals += 50.*scores.max(-1)
        ai,bi = np.divmod(scores.argmax(-1),len(b))
        witness[l], witness[r] = np.asarray(a)[ai], np.asarray(b)[bi]
    i,j = np.unravel_index(totals.argmax(),totals.shape)
    policy = {k:int(v[i,j]) for k,v in witness.items()}
    policy.update({x:ix[i],y:iy[j]})
    assert all(a in legal[t] for t,a in policy.items())
    value = float(totals[i,j])
    assert abs(value-rescore(g,policy))<TOL
    return value,policy


def audit(table, actions, pred, cap, floor, hold, risk, allowed_stages):
    ids,hard = table["ids"],table["hard"]
    legal = {}
    for t,keys in ids.items():
        parent = t in table["errors"]
        ref = actions[floor][t]
        minimum = hard[t][keys.index(ref)]
        lock = actions[hold][t]
        if (hold!="A" and lock) or ("first" if parent else "second") not in allowed_stages:
            candidates = [keys.index(lock)]
        else:
            candidates = [i for i,k in enumerate(keys)
                          if (not parent or cap is None or table["errors"][t][i]<=table["errors"][t][0]+cap)
                          and (not k or risk=="none" or pred[t][risk][k])]
        legal[t] = [i for i in candidates if all(a>=b-1.e-12 for a,b in zip(hard[t][i],minimum,strict=True))]
        assert legal[t],t
    details = []
    policy = {}
    for rec in table["groups"]:
        g = rec["model"]
        value,choice = solve(g,legal)
        assert not set(policy).intersection(choice)
        policy.update(choice)
        details.append(value)
    assert set(policy)==set(ids)
    changed = {t:ids[t][i] for t,i in policy.items() if ids[t][i]!=actions[hold][t]}
    return dict(maximum=mean(details),groups=details,changes_from_anchor=changed,
                passed=sum(min(hard[t][i])>=1.-1.e-10 for t,i in policy.items()),
                eligible_total=sum(map(len,legal.values())),
                eligible_parents=sum(len(legal[t]) for t in table["errors"]),
                windows_with_options=sum(len(v)>1 for v in legal.values()))


def main(check):
    joint.start()
    table, oracle, bank, rows, actions, pilot, outcome, refs = load()
    np = joint.np
    original = table["ids"]
    roots = set(table["errors"])
    assert len(roots)==16 and len(original)==218
    before = {}
    for label,cap in (("one",1.),("free",None)):
        legal = {t:[i for i,h in enumerate(table["hard"][t])
                    if all(a>=b-1.e-12 for a,b in zip(h,table["hard"][t][0],strict=True))
                    and (t not in roots or cap is None or table["errors"][t][i]<=table["errors"][t][0]+cap)]
                 for t in original}
        before[label]=mean(best(rec["model"],legal,True,True) for rec in table["groups"])
        assert abs(before[label]-oracle["arms"]["both"][label]["maximum"])<TOL
    added = extend(table,bank,actions,refs)
    pred,cut = predictions(table,rows)
    for key,issued in actions.items():
        idx = {t:table["ids"][t].index(k) for t,k in issued.items()}
        checks = [rescore(rec["model"],idx) for rec in table["groups"]]
        np.testing.assert_allclose(checks,pilot[key]["details"],rtol=0.,atol=TOL)
        assert sum(min(table["hard"][t][i])>=1.-1.e-10 for t,i in idx.items())==pilot[key]["hard_pass"]
        assert not any(issued[t] for t in roots)
    print("actual",outcome,"original bounds",before,"extras",added,flush=True)
    outputs = {}
    for label,cap in (("one",1.),("free",None)):
        records = outputs[label] = {}
        for hold in ("A","history","cf"):
            floor = "cf" if hold=="cf" else "A"
            block = records[hold] = {}
            for risk in ("none","wa","student","both","raw","positive","threshold",
                         "student_raw","student_positive","student_threshold",
                         "none_raw","none_positive","none_threshold"):
                entry = block[risk] = {}
                for change,stages in (("first",{"first"}),("second",{"second"}),("both",{"first","second"})):
                    entry[change]=audit(table,actions,pred,cap,floor,hold,risk,stages)
                assert entry["both"]["maximum"]+TOL>=max(entry[k]["maximum"] for k in ("first","second"))
                if hold=="history":
                    print(label,hold,risk,*[round(v["maximum"],6) for v in entry.values()],flush=True)
            assert block["none"]["both"]["maximum"]+TOL>=max(v["both"]["maximum"] for v in block.values())
            assert block["both"]["both"]["maximum"]<=min(block[k]["both"]["maximum"] for k in ("wa","student"))+TOL
            for risk,prefix in (("both",""),("student","student_"),("none","none_")):
                order = [risk,prefix+"raw",prefix+"positive",prefix+"threshold"]
                for left,right in zip(order,order[1:]):
                    assert block[left]["both"]["maximum"]+TOL>=block[right]["both"]["maximum"]
        assert records["history"]["threshold"]["both"]["maximum"]>=outcome["cf"]-TOL
        assert records["A"]["none"]["both"]["maximum"]>=before[label]-TOL
    result = dict(refs=refs,actual=outcome,original_bounds=before,extra_actions=added,
          windows=len(original),parents=len(roots),scored_actions=sum(map(len,original.values())),
          limit=PRED_LIMIT,cut=cut,definition=[
          "Eight complete pilot groups, 16 parents x 25 and 202 children x 9 plus three observed extras.",
          "Uniformly shared measured bank across comparisons. Unmeasured alternatives are outside this bound.",
          "Only existing QinMeng trajectories. FPD independent actual has no extra QinMeng restrictions.",
          "Realized componentwise hard metrics cannot decline vs A. cf block instead protects achieved cf metrics.",
          "one additionally caps each tracked parent endpoint error vs expert at A error + 1 m. free removes that cap.",
          "A unlocks every window. history and cf retain all nonzero decisions of that anchor without rechecking risk.",
          "wa/student/both limit new nonzero actions to <=.05 predicted risk per metric. Original A is always available on unlocked windows.",
          "raw, positive and threshold add successively stricter independent gates: predicted CF joint value above A, net gain above zero, net gain above cut.",
          "Default gain gates include both predicted risks. Prefix student_ or none_ changes the risk filter before that gate.",
          "first or second permits changes only to that stage, holding the other at its anchor. both jointly optimizes.",
          "Ex post maxima use native paired comfort and action-dependent continuation weights. No deployment claims."],
          records=outputs)
    if check:
        assert read(OUTPUT)==result
    else:
        OUTPUT.parent.mkdir(exist_ok=True,parents=True)
        if OUTPUT.exists():
            previous=read(OUTPUT)
            assert previous["actual"]==result["actual"] and previous["extra_actions"]==result["extra_actions"]
            for label, blocks in previous["records"].items():
                for key, block in blocks.items():
                    assert all(outputs[label][key][m]==v for m,v in block.items())
        with OUTPUT.open("w",encoding="utf-8") as fp:
            fp.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("verified",sha(OUTPUT))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Read-only verification of the archived report")
    main(parser.parse_args().check)
