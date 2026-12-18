"""Score short-lived traffic events from matched annotated vehicles in successive frames."""
import numpy as np

from scene_innovation_trial import DEST, digest, log_frames, read, record, restore, sealed
from scene_io import ROOT
from scene_memory_probe import clips, obs_path
from scene_replay import TASK_STEPS, open_state
from scene_state import fit_occupancy, observe_file

EVENTS = ("front_vehicle_decelerates", "side_vehicle_enters_front_corridor")


def tracked(frame):
    ann = frame["anns"]
    return {str(token):(box,np.linalg.norm(v[:2])) for token,box,v,kind in
            zip(ann["track_tokens"],ann["gt_boxes"],ann["gt_velocity_3d"],ann["gt_names"])
            if kind=="vehicle"}


def front(box):
    return 2 < box[0] < 40 and abs(box[1]) <= 2.5 and np.cos(box[6])>.7


def events(previous, now):
    dt = (now["timestamp"]-previous["timestamp"])/1e6
    if not .4 < dt < .55:
        return (None,None)
    before, after = tracked(previous), tracked(now)
    prior_front = [t for t,(box,_) in before.items() if front(box)]
    decelerated = False
    if prior_front:
        nearest = min(prior_front,key=lambda t:before[t][0][0])
        if nearest not in after or not np.isfinite([before[nearest][1],after[nearest][1]]).all():
            decelerated = None
        else:
            speed = before[nearest][1]
            decelerated = bool(speed>=2. and speed-after[nearest][1]>=1.*dt)
    new_front = [t for t,(box,_) in after.items() if front(box)]
    crossing = any(t in before and 2<before[t][0][0]<40 and 2.5<abs(before[t][0][1])<=8
                   and np.cos(before[t][0][6])>.7 for t in new_front)
    if not crossing and any(t not in before for t in new_front):
        crossing = None
    return decelerated,crossing


def run():
    model,pairs = sealed()
    train = [r for seq in clips() if seq[0]["role"]=="train" for r in seq]
    features, labels = [], []
    for r in train:
        frames = log_frames(r["log"])
        labels.append(events(frames[r["index"]-1],frames[r["index"]]))
        features.append(observe_file(obs_path(r)).features())
    heads, support = {}, {}
    for col,name in enumerate(EVENTS):
        mask = [i for i,y in enumerate(labels) if y[col] is not None]
        y = np.array([[float(labels[i][col])] for i in mask])
        support[name] = dict(known=len(mask),positive=int(y.sum()))
        if len(np.unique(y))==2:
            heads[name] = fit_occupancy([features[i] for i in mask],y,model.base.center.scene.shape)
    baseline = {e["token"]:e for e in read(ROOT/"publications.json")["entries"]}
    rows = []
    for entry,r in pairs:
        if r["role"]!="final":
            continue
        belief = restore(entry)
        old,pv = open_state(baseline[r["token"]])
        _,noise,_ = model.joint(belief.variance,max(TASK_STEPS))
        pred = {}
        for h in TASK_STEPS:
            raw = model.base.center.affine(old,model.base.decay**h).features()
            aug = model.forecast_mean(belief,h).features()
            var = (noise[h,:,0]**2).sum(axis=-1)
            pred[str(h)] = {name:[float(head.prevalence[0]),
                                  float(head.probability(raw,model.base.covariance(pv,h,h))[0]),
                                  float(head.probability(aug,var)[0])] for name,head in heads.items()}
        rows.append(dict(token=r["token"],predictions=pred))
    record(DEST/"traffic_forecasts.json",dict(train_tokens=[r["token"] for r in train],train_support=support,
           model=digest(DEST/"version.json"),arms=["training prevalence","original","innovation"],entries=rows))
    grouped = {name:[] for name in EVENTS}
    for signed,(_,r) in zip(rows,[(e,r) for e,r in pairs if r["role"]=="final"]):
        frames = log_frames(r["log"])
        for h in TASK_STEPS:
            idx = r["index"]+h
            if any(np.argmax(f["driving_command"])!=r["cmd"] for f in frames[r["index"]+1:idx+1]):
                continue
            truth = events(frames[idx-1],frames[idx])
            for name,event in zip(EVENTS,truth):
                grouped[name].append((r["log"],idx,event,signed["predictions"][str(h)].get(name)))
    stats = {}
    for name,values in grouped.items():
        known = [(bool(y),p) for _,_,y,p in values if y is not None]
        unique = {(log,idx) for log,idx,y,_ in values if y}
        stats[name] = dict(known=len(known),unknown=len(values)-len(known),positive=sum(y for y,_ in known),
                           distinct_positive_frames=len(unique),
                           brier=np.mean([(np.asarray(p)-y)**2 for y,p in known],axis=0).tolist()
                                 if name in heads and known else None)
    record(DEST/"traffic_results.json",dict(forecasts_sha256=digest(DEST/"traffic_forecasts.json"),
                                            train=support,final=stats))
    print(support,stats,flush=True)


def training_inventory():
    """Identify development episodes only. Consecutive positive frames form one episode."""
    train = {s[0]["log"]:s[0]["physical"] for s in clips() if s[0]["role"]=="train"}
    counts = {name:dict(known_frames=0,positive_frames=0,episodes=[]) for name in EVENTS}
    for log,drive in sorted(train.items()):
        frames = log_frames(log)
        previous_positive = [False,False]
        for i in range(3,len(frames)-1):
            labels = events(frames[i-1],frames[i])
            for col,(name,y) in enumerate(zip(EVENTS,labels)):
                stats = counts[name]
                stats["known_frames"] += int(y is not None)
                if y:
                    stats["positive_frames"] += 1
                    if not previous_positive[col]:
                        stats["episodes"].append(dict(log=log,drive=drive,start=i,end=i,first_token=frames[i]["token"]))
                    else:
                        stats["episodes"][-1]["end"] = i
                previous_positive[col] = bool(y)
    record(DEST/"training_event_inventory.json",dict(scope="training logs only, mining labels for development",
           drives=len(set(train.values())), events=counts))
    print({k:(v["positive_frames"],len(v["episodes"])) for k,v in counts.items()},flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-inventory", action="store_true")
    if parser.parse_args().training_inventory:
        training_inventory()
    else:
        run()
