"""Fit paired action values on mature navtrain outcomes and seal holdout choices."""
import argparse
import pickle
from pathlib import Path

from component_cohort import DEST, MANIFEST, read
from component_score import METRICS, WEIGHTS
from continual_inputs import REPO, RUN, digest, save
from navhard_score import native

PROTOCOL = REPO/"refine-logs/wa-jepa-qinmeng/continual-openscene/COMPONENT_SELECTOR.md"
OLD = RUN/"joint-r3/frozen-policy.json"
WEIGHT_FILE = DEST/"rankers.pkl"
FROZEN = DEST/"rankers.json"
SEALED = DEST/"choices.json"
ARMS = ("raw","r3","scalar","component")


def bank_path(r):
    return DEST/"bank"/(r["token"]+".json")


def receipt_path(split,r):
    return DEST/(split+"-receipts")/(r["token"]+".json")


def metadata(data):
    return dict(cohort=digest(MANIFEST),protocol=digest(PROTOCOL),old=digest(OLD),model_code=digest(Path(__file__)),
                train_receipts={r["token"]:digest(receipt_path("train",r)) for r in data["train"]},
                train_banks={r["token"]:digest(bank_path(r)) for r in data["train"]})


def fit():
    data = read(MANIFEST)
    meta = metadata(data)
    if FROZEN.exists():
        if read(FROZEN)["sources"]!=meta or read(FROZEN)["weights"]!=digest(WEIGHT_FILE):
            raise ValueError("Changed frozen training package")
        return
    if SEALED.exists() or (DEST/"holdout-receipts").exists():
        raise ValueError("Outcome embargo already released")
    np = native().np
    from sklearn.ensemble import ExtraTreesRegressor
    samples,targets = [],[]
    for r in data["train"]:
        receipt=read(receipt_path("train",r))
        if receipt["bank"]!=meta["train_banks"][r["token"]]:
            raise ValueError("Training label and action bank differ")
        samples.append(read(bank_path(r))["x"])
        targets.append(receipt["values"][0])
    x,y=np.asarray(samples),np.asarray(targets,dtype=float)
    def tree(inputs,values):
        valid=np.isfinite(values)
        if not valid.any():
            raise ValueError("No mature labels")
        return ExtraTreesRegressor(n_estimators=96,min_samples_leaf=12,random_state=1,n_jobs=1).fit(inputs[valid],values[valid])
    gains=y-y[:,0:1,:]
    flat=x.reshape(-1,x.shape[-1])
    models=dict(scalar=tree(flat,gains[:,:,0].ravel()),base=[],delta=[])
    for j in range(1,len(METRICS)+1):
        models["base"].append(tree(x[:,0],y[:,0,j]))
        models["delta"].append(tree(flat,gains[:,:,j].ravel()))
    tmp=WEIGHT_FILE.with_suffix(".part")
    tmp.write_bytes(pickle.dumps(models,protocol=5))
    tmp.replace(WEIGHT_FILE)
    save(FROZEN,dict(sources=meta,weights=digest(WEIGHT_FILE),mature_through=max(r["mature"] for r in data["train"]),
                     count=len(y),valid_windows_by_component=dict(zip(METRICS,np.isfinite(y[:,0,1:]).sum(0).tolist()))))
    print("Froze scalar and component models on",len(y),"mature windows",flush=True)


def decide(bank,models,old,np):
    x=np.asarray(bank["x"])
    oldx=np.asarray(bank["old"])
    allowed=np.asarray(bank["allowed"])
    old_values=np.clip((oldx-oldx[0])/old["scale"],-6,6)@np.asarray(old["coef"])
    scalar=models["scalar"].predict(x)
    bases=np.array([t.predict(x[:1])[0] for t in models["base"]])
    delta=np.column_stack([t.predict(x) for t in models["delta"]])
    components=np.clip(bases+delta-delta[0],0,1)
    utility=components[:,:4].prod(1)*np.average(components[:,4:],axis=1,weights=WEIGHTS)
    def choose(val):
        pick=int(np.argmax(np.where(allowed,val,-np.inf)))
        return pick if val[pick]-val[0]>=.001 else 0
    actions=dict(raw=0,r3=int(np.argmax(np.where(allowed,old_values,-np.inf))),scalar=choose(scalar),component=choose(utility))
    return dict(actions=actions,scalar_gain=(scalar-scalar[0]).tolist(),
                component_gain=(utility-utility[0]).tolist(),predicted_components=components.tolist())


def seal():
    data=read(MANIFEST)
    if SEALED.is_file():
        verify_seal(data)
        return
    if (DEST/"holdout-receipts").exists():
        raise ValueError("Holdout outcomes already available")
    frozen=read(FROZEN)
    if frozen["sources"]!=metadata(data) or digest(WEIGHT_FILE)!=frozen["weights"]:
        raise ValueError("Invalid trained policy")
    np=native().np
    models=pickle.loads(WEIGHT_FILE.read_bytes())
    old=read(OLD)["models"]["dream"]
    rows={}
    for r in data["holdout"]:
        if r["cutoff"]-3*550000 <= frozen["mature_through"]:
            raise ValueError("Evaluation history precedes maturity")
        file=bank_path(r)
        rows[r["token"]]=dict(bank=digest(file),**decide(read(file),models,old,np))
    save(SEALED,dict(frozen=digest(FROZEN),rows=rows))
    print("Sealed all four policies on",len(rows),"windows",flush=True)


def verify_seal(data):
    plan=read(SEALED)
    frozen=read(FROZEN)
    if plan["frozen"]!=digest(FROZEN) or digest(WEIGHT_FILE)!=frozen["weights"] or metadata(data)!=frozen["sources"]:
        raise ValueError("Frozen package mismatch")
    rows=plan["rows"]
    if set(rows)!={r["token"] for r in data["holdout"]}:
        raise ValueError("Incomplete sealed holdout choices")
    for r in data["holdout"]:
        row=rows[r["token"]]
        file=bank_path(r)
        if row["bank"]!=digest(file) or set(row["actions"])!=set(ARMS):
            raise ValueError("Changed action bank")
        allowed=read(file)["allowed"]
        if any(i not in range(len(allowed)) or not allowed[i] for i in row["actions"].values()):
            raise ValueError("Policy chose an ineligible action")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["fit","seal"])
    {"fit":fit,"seal":seal}[parser.parse_args().stage]()
