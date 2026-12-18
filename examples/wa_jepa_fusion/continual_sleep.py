"""First-round observer ablation: organize mature L2 experiences and train after sleep."""
import argparse
import json
import os
from time import perf_counter

import numpy as np

from continual_inputs import RUN, SCHEDULE, digest, log_frames, save
from continual_observer import PARAMS, evaluate, load, measure, mse, stream
from dream import nearby, probe
from scene_state import contiguous, GaussianModel
from scene_two_innovations import TwoLagFilter
from scene_two_lag_stability import observer_radius
from worldmodel.action_screening import screen_actions


DIR = RUN / "observer-r1"
GRID = (1., .5, 2.)
JOINT = RUN / "joint-r3"


def training_block(log_id):
    schedule = json.loads(SCHEDULE.read_bytes())
    entry = next(e for e in schedule["log_order"] if e["id"]==log_id)
    if log_id=="L7":
        origins = [o for o in entry["origins"] if o["role"]=="learn_3"]
        end = max(o["frame"] for o in origins)+10
        frames = log_frames(entry)
        last = max(int(frames[end]["timestamp"]),schedule["gate3_training_receipts_available_no_earlier_us"])
        if last>=schedule["gate3_first_shadow_history_us"]:
            raise ValueError("Invalid third-round maturity boundary")
        return dict(entry,origins=origins,last_us=last),JOINT,end
    if log_id in ("L2","L5"):
        return entry, DIR if log_id=="L2" else RUN/"policy-r2", None
    raise ValueError("Not an authorized training block")


def alternatives(path, deep):
    extended = np.vstack((np.zeros(3), path))
    t = np.arange(1, 9)
    def edit(speed, offset):
        p = np.column_stack([np.interp(t*speed, np.arange(9), v) for v in extended.T])
        u = t/8
        delta = offset*(10*u**3-15*u**4+6*u**5)
        p[:, :2] += delta[:, None]*np.column_stack((-np.sin(p[:, 2]), np.cos(p[:, 2])))
        if offset:
            step = np.diff(np.vstack((np.zeros(2), p[:, :2])), axis=0)
            moving = np.linalg.norm(step, axis=1) > .02
            p[moving, 2] = np.arctan2(step[moving, 1], step[moving, 0])
        return p
    initial = [path, edit(.85, 0), edit(1., -.35), edit(1., .35)]
    return initial + [edit(.85, -.35), edit(.85, .35)] if deep else initial


def sleep(log_id="L2"):
    entries = json.loads(SCHEDULE.read_bytes())["log_order"]
    entry,folder,end = training_block(log_id)
    before = digest(PARAMS)
    prior_file = folder / "sleep.json"
    if prior_file.exists():
        record = json.loads(prior_file.read_bytes())
        if (record["parent_before"] != before or record["parent_after"] != before or
                record["sources"] != [entries[0]["sha256"],entry["sha256"]] or
                any(digest(RUN/"frozen-plans"/(r["token"]+".json")) != r["source_sha256"]
                    for r in record["experiences"])):
            raise ValueError("Previously frozen sleep inputs have changed")
        return
    seed = 1
    # L1 measured ego accelerations supply stress magnitudes, applied to a hypothetical lead vehicle.
    prior = log_frames(entries[0])
    accel = np.clip([f["ego_dynamic_state"][2] for f in prior], -6., 2.)
    frames = log_frames(entry)
    if end is not None:
        frames = frames[:end+1]
    experiences = []
    begin = perf_counter()
    for o in entry["origins"]:
        i, token = o["frame"], o["token"]
        source = RUN / "frozen-plans" / (token+".json")
        raw = json.loads(source.read_bytes())
        if (raw["token"],raw["cutoff_us"],raw["log"]) != (token,o["cutoff_us"],entry["log"]):
            raise ValueError("Mismatched baseline proposal")
        ready = max(int(frames[i+10]["timestamp"]), o["cutoff_us"]+4000000)
        if ready > entry["last_us"]:
            raise ValueError("Immature source in sleep")
        rng = np.random.default_rng([seed, int(token[:12],16)])
        draws = np.column_stack((rng.choice(accel, 64), rng.uniform(.2,1.4,64), rng.uniform(.7,2.,64)))
        draws[[31,63]] = [-5., .2, 1.8]
        neighbors = nearby(frames[i])  # Offline organizer only. These annotations never enter a serving packet.
        path = np.asarray(raw["poses"])
        quick = np.stack([probe(p,neighbors,draws[:32]) for p in alternatives(path,False)])
        screened = (quick < .25).mean(1) >= .75
        # Escalate when action rankings disagree across draws or screening removes a positive.
        deep = bool(len(set(np.argmax(quick,axis=0)))>1 or screened.any())
        count = 64 if deep else 32
        plans = alternatives(path, deep)
        values = np.stack([probe(p,neighbors,draws[:count]) for p in plans])
        negative = (values < .25).mean(1) >= .75
        integers = np.rint(values*1000).astype(int)
        bounds = [[(0,1000)]*count for _ in plans]
        certificate = screen_actions([[1]*count for _ in plans],bounds,lambda a,k:int(integers[a,k]),
                                     model_id="sleep-longitudinal-gap-v1",input_id=token,
                                     scope=f"finite-{count}-equal-weight",trace=False)
        if not certificate.certified:
            raise ValueError("Unresolved finite stress ranking")
        priority = float(1 + (1-values[0].mean()) + np.ptp(values,axis=0).mean() + negative.any())
        experiences.append(dict(token=token, frame=i, issued=o["cutoff_us"], available=ready, priority=priority,
                     source_sha256=digest(source), draws=count, initial_actions=4, actions=len(plans),
                     negative_positive_exclusions=np.flatnonzero(negative).tolist(),
                     finite_winner=int(certificate.action), finite_gap=float(certificate.gap),
                     finite_terms_evaluated=len(certificate.evaluated), conditional_risk=(1-values.mean(1)).tolist(),
                     source_kind="hypothetical longitudinal responses with annotated current neighbors",
                     true_kernel_error=None, true_initial_error=None))
    if before != digest(PARAMS):
        raise ValueError("Weights changed during sleep")
    budget = min({"L2":32,"L5":16,"L7":12}[log_id],len(experiences))
    tokens = [r["token"] for r in experiences]
    rng = np.random.default_rng(seed)
    weights = np.array([r["priority"] for r in experiences])
    # Reserve one ordinary success and one difficult case; keep every other experience sampleable.
    easy = int(np.argmin(weights))
    hard = next(j for j in np.argsort(-weights) if j != easy)
    rest = np.array([j for j in range(len(tokens)) if j not in (easy,hard)])
    dreamed = [easy,int(hard),*rng.choice(rest,budget-2,replace=False,p=weights[rest]/weights[rest].sum())]
    picks = dict(wake=tokens[-budget:],
                 random=[tokens[j] for j in np.random.default_rng(seed).choice(len(tokens),budget,replace=False)],
                 dream=[tokens[j] for j in dreamed])
    package = dict(stage="sleep organization with frozen parameters", sources=[entries[0]["sha256"],entry["sha256"]],
                   trained_through=entry["last_us"], parent_before=before, parent_after=digest(PARAMS),
                   pid=os.getpid(), seed=seed, seconds=perf_counter()-begin, selection=picks, experiences=experiences)
    save(folder / "sleep.json",package)
    print(log_id,"mature",len(tokens),"deep",sum(e["draws"]==64 for e in experiences),"per arm",budget,flush=True)


def scaled(base, factors):
    core = base.base
    return TwoLagFilter(GaussianModel(core.center, core.decay, core.process, core.sensor*factors),
                        base.feedback, base.second)


def wake(log_id="L2"):
    parent = load()
    entry,folder,end = training_block(log_id)
    report = json.loads((folder / "sleep.json").read_bytes())
    if report["parent_after"] != digest(PARAMS) or entry["last_us"] != report["trained_through"]:
        raise ValueError("Sleep/awake boundary mismatch")
    models = [scaled(parent, f) for f in GRID]
    target = {o["frame"]+1:o["token"] for o in entry["origins"]}
    likelihood = {}
    prev = None
    for row in stream(entry,end):
        y = measure(row)
        if contiguous(prev, row):
            token = target.get(row["index"])
            if token:
                scores = []
                for m, b in zip(models, beliefs, strict=True):
                    var = m.base.decay**2*b.variance + m.base.process + m.base.sensor
                    squares = mse(y.diff(m.forecast_mean(b,1)))
                    scores.append(.5*(np.log(2*np.pi*var)+squares/var))
                likelihood[token] = np.stack(scores)
            beliefs = [m.observe(b,y) for m,b in zip(models,beliefs,strict=True)]
        else:
            beliefs = [m.start(y) for m in models]
        prev = row
    ranked = report["selection"]
    # Remove censored examples before matching the real update budget across all arms.
    n = min(sum(t in likelihood for t in tokens) for tokens in ranked.values())
    if not n:
        raise ValueError("No common training budget")
    arms = {}
    for arm, tokens in ranked.items():
        used = [t for t in tokens if t in likelihood][:n]
        loss = np.mean([likelihood[t] for t in used], axis=0)
        choices = np.array(GRID)[np.argmin(loss,axis=0)]
        model = scaled(parent,choices)
        unstable = observer_radius(model) >= 1.
        choices[unstable] = 1.
        arms[arm] = dict(real_targets=used, count=n, sensor_factors=choices.tolist(),
                         stability_fallback=np.flatnonzero(unstable).tolist(),
                         maximum_radius=float(observer_radius(scaled(parent,choices)).max()))
    package = dict(parent=digest(PARAMS), sleep=digest(folder/"sleep.json"), trained_through=entry["last_us"],
                   source=entry["sha256"], stage="frozen observer candidates; no planning admission", arms=arms)
    frozen = folder/"frozen.json"
    if frozen.exists() and json.loads(frozen.read_bytes()) != package:
        raise ValueError("Cannot replace the candidate after opening its calibration stream")
    if not frozen.exists():
        save(frozen,package)
    print("Woke and froze",n,"observed one-step targets per arm",flush=True)


def state_gate(log_id="L2"):
    entry = json.loads(SCHEDULE.read_bytes())["log_order"][2]
    folder = DIR
    first_history = entry["first_us"]
    if log_id=="L7":
        schedule = json.loads(SCHEDULE.read_bytes())
        entry = schedule["log_order"][6]
        keep = [o for o in entry["origins"] if o["role"]=="gate_3"]
        entry = dict(entry,origins=keep,windows=len(keep))
        first_history = schedule["gate3_first_shadow_history_us"]
        folder = JOINT
    file = folder / "frozen.json"
    package = json.loads(file.read_bytes())
    if (digest(PARAMS) != package["parent"] or digest(folder/"sleep.json") != package["sleep"]
            or package["trained_through"] >= first_history):
        raise ValueError("Holdout overlaps training or frozen parent changed")
    parent = load()
    factors = {"fixed":np.ones(20)}
    factors.update({k:np.asarray(v["sensor_factors"]) for k,v in package["arms"].items()})
    scores = {}
    for arm, scale in factors.items():
        version = digest(file) + "/" + arm
        evaluate(scaled(parent,scale),entry,folder/arm,version)
        rows = json.loads((folder/arm/(entry["id"]+"-receipts.json")).read_bytes())
        scores[arm] = {t:np.mean(r["group_joint_nll_per_target"]) for t,r in rows.items()
                       if "group_joint_nll_per_target" in r}
    tokens = sorted(scores["fixed"])
    if not all(set(s)==set(tokens) for s in scores.values()) or not tokens:
        raise ValueError("Unpaired real state outcomes")
    differences = {}
    for arm,score in scores.items():
        delta = np.array([score[t]-scores["fixed"][t] for t in tokens])
        differences[arm] = dict(mean_group_joint_nll=float(np.mean(list(score.values()))),
                 delta_vs_fixed=float(delta.mean()), lower_windows=int((delta<0).sum()),
                 higher_windows=int((delta>0).sum()))
    benefit = np.mean([scores["dream"][t]-scores["random"][t] for t in tokens])
    save(folder/"state-gate.json",dict(gate=entry["id"], frozen=digest(file), official_origins=entry["windows"],
                matched_joint_windows=len(tokens), group_count=len(parent.feedback), horizons_seconds=[.5,2,4],
                results=differences, dream_minus_random_joint_nll=float(benefit),
                scope="observer ablation only; planning admission still requires paired trajectory scores"))
    print(entry["id"],"observed",len(tokens),differences,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sleep","wake","state-gate"])
    parser.add_argument("--log", choices=["L2","L5","L7"],default="L2")
    args=parser.parse_args()
    if args.stage=="sleep":
        sleep(args.log)
    elif args.log=="L5":
        parser.error("L5 trains the policy-only ablation")
    else:
        {"wake":wake,"state-gate":state_gate}[args.stage](args.log)
