"""Independent history probe, native pushforward check, and downstream four-plan selector."""
import json

import numpy as np

from policy import select
from scene_io import OUT, ROOT, decode, digest, file_for, rows, setup
from scene_state import GaussianModel, State, camera_basis, contiguous
from scene_replay import condition_from_root, load, open_state, record


def model_from_issue():
    with np.load(ROOT/"parameters.npz") as f:
        return GaussianModel(State(f["center"],f["driving_center"]), f["decay"], f["process"], f["sensor"])


def history_examples(records, model):
    previous = None
    for row in records:
        observation = load(row)
        if contiguous(previous, row):
            if chain_length >= 2:
                yield state.diff(model.center), older.diff(model.center), observation.diff(model.center)
            state, var = model.update(state, var, observation)
            chain_length += 1
        else:
            state, var, chain_length = observation, model.sensor, 1
        older = last_observation if chain_length > 1 else None
        last_observation = observation
        previous = row


def history_probe(train, test, model):
    size = len(model.decay)
    gram, rhs = np.zeros((size,2,2)), np.zeros((size,2))
    n = 0
    for current, past, y in history_examples(train, model):
        gram[:,0,0] += current.products(current)
        gram[:,1,1] += past.products(past)
        gram[:,0,1] += current.products(past)
        rhs[:,0] += current.products(y)
        rhs[:,1] += past.products(y)
        n += 1
    gram[:,1,0] = gram[:,0,1]
    penalty = np.maximum(.01*gram[:,0,0], 1e-9)
    gram[:,0,0] += penalty
    gram[:,1,1] += penalty
    single = rhs[:,0] / gram[:,0,0]
    both = np.linalg.solve(gram, rhs[:,:,None])[:,:,0]
    errors = []
    for current, past, y in history_examples(test, model):
        simple = single[:4,None,None,None,None]*current.scene
        extended = (both[:4,0,None,None,None,None]*current.scene
                    + both[:4,1,None,None,None,None]*past.scene)
        errors.append([np.mean((y.scene-q)**2) for q in (simple,extended)])
    return {"train_triples":n, "test_triples":len(errors),
            "next_full_context_rmse_state_only_and_extra_history":np.sqrt(np.mean(errors,axis=0)).tolist(),
            "extra_history_better_triples":sum(int(b<a) for a,b in errors)}


def held_history():
    manifest = rows()
    for r in manifest:
        with np.load(file_for(r)) as f:
            r["cmd"] = int(f["command"])
    train = [r for r in manifest if r["role"]=="train"]
    final = {r["physical"] for r in manifest if r["role"]=="final"}
    model = model_from_issue()
    cohorts = {}
    for shard in (19,15):
        holdout = [r for r in manifest if r["role"]=="shadow" and r["shard"]==shard]
        drives = {r["physical"] for r in holdout}
        if drives & (final | {r["physical"] for r in train}):
            raise ValueError("Overlap in held-history check")
        final.update(drives)
        cohorts[str(shard)] = dict(drives=len(drives), **history_probe(train,holdout,model))
    record(ROOT/"held_history.json", {"version": digest(ROOT/"version.json"), "by_shard":cohorts})
    return cohorts


def native_pushforward(net, test, entries, model):
    """For one issued target per drive sample the same future anchor under both conditional laws."""
    tested = {}
    for j, row in enumerate(test):
        if row["physical"] in tested or not entries[j]["parent"]:
            continue
        i = entries[j]["root"]
        old, pv = open_state(entries[i])
        fresh, fv = open_state(entries[j])
        old, ov, _ = condition_from_root(model, old, pv, [load(r) for r in test[i+1:j+1]])
        readouts = []
        for mean, var in ((old,ov),(fresh,fv)):
            path = model.sample_path(mean, var, steps=1, seed=1900+j)
            next(path)
            sample = next(path)
            net.flow_inference_seed = 1
            readouts.append(decode(net, camera_basis(sample.scene), sample.drive, row["cmd"]))
        errors = [float(np.max(np.abs(a-b))) for a,b in zip(*readouts)]
        if max(errors)>1e-5:
            raise ValueError(f"Native scene / plan mismatch for shared future anchor: {errors}")
        tested[row["physical"]] = {"from":test[i]["token"], "to":row["token"], "target_index":row["index"]+1,
                                    "scene_max_abs":errors[0],"trajectory_max_abs":errors[1]}
    return tested


def four_plan_issue(net, test, entries):
    frozen = json.loads((OUT/"v2.json").read_text())
    results = []
    previous, last = None, 0
    for row, entry in zip(test, entries):
        state, _ = open_state(entry)
        with np.load(OUT/"joint"/(row["token"]+".npz")) as archive:
            ego = archive["ego"]
            if not entry["parent"]:
                # These posterior means equal the exact native input at each root.
                paths, descriptors = archive["paths"], archive["latent"]
                previous, last = None, 0
            else:
                scene = camera_basis(state.scene)
                plans, descriptions = [], []
                for seed in (1,2,3,4):
                    net.flow_inference_seed = seed
                    _, plan, descriptor = decode(net, scene, state.drive, row["cmd"], with_descriptor=True)
                    plans.append(plan)
                    descriptions.append(descriptor)
                paths, descriptors = np.stack(plans), np.stack(descriptions)
        if not np.allclose(paths[0], entry["plan"], atol=1e-5, rtol=0):
            raise ValueError("Four-plan bundle disagrees with the full-state publication")
        sample = {"paths":paths,"latent":descriptors,"status":state.drive[12:],"cmd":row["cmd"],"ego":ego}
        last = select("fusion", frozen, sample, previous, last)
        results.append({"token":row["token"], "posterior_sha256":entry["sha256"], "index":last,
                        "paths":paths.tolist(), "plan":paths[last].tolist()})
        previous = sample
        if len(results)%10==0:
            print("Closed-state four-plan selection",len(results),flush=True)
    record(ROOT/"selected.json", {"selector":frozen["hash"], "scene_version":digest(ROOT/"version.json"),
                                 "entries":results})


def run():
    manifest = rows()
    for r in manifest:
        with np.load(file_for(r)) as f:
            r["cmd"] = int(f["command"])
    train = [r for r in manifest if r["role"]=="train"]
    test = [r for r in manifest if r["role"]=="final"]
    model = model_from_issue()
    entries = json.loads((ROOT/"publications.json").read_text())["entries"]
    checks = {"history_probe":history_probe(train, test, model)}
    net, _ = setup()
    checks["native_pushforward"] = native_pushforward(net, test, entries, model)
    four_plan_issue(net, test, entries)
    selected = json.loads((ROOT/"selected.json").read_text())["entries"]
    old = json.loads((OUT/"final_signed.json").read_text())["entries"]
    errors = []
    for row, new, baseline in zip(test,selected,old):
        if new["token"] != row["token"] or baseline["token"] != row["token"]:
            raise ValueError("Selector target mismatch")
        with np.load(OUT/"outcomes/final"/(row["token"]+".npz")) as f:
            target = f["target"][:,:2]
        errors.append([np.linalg.norm(np.array(p)[:,:2]-target,axis=-1).mean()
                       for p in (baseline["predictions"]["fusion"]["trajectory"],new["plan"])])
    checks["raw_and_closed_selector_ADE_m"] = np.mean(errors,axis=0).tolist()
    checks["selector_count_by_seed"] = np.bincount([r["index"] for r in selected],minlength=4).tolist()
    checks["selected_sha256"] = digest(ROOT/"selected.json")
    record(ROOT/"checks.json", checks)
    print(json.dumps(checks, indent=1), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-only", action="store_true")
    if parser.parse_args().history_only:
        print(json.dumps(held_history(), indent=1))
    else:
        run()
