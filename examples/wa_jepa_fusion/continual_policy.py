"""Train a camera-only selector on mature L2/L5 plans and sign the L6 policy ablation."""
import argparse
import json

from continual_inputs import OUT, REPO, RUN, SCHEDULE, digest, locate, log_frames, save
from navhard_score import native

nav = native()
from navhard_semantic_road import MODEL_SHA256, RoadSemantics
from navhard_semantic_planner import (EgoState, StateSE2, StateVector2D, TimePoint, get_pacifica_parameters,
                                     get_trajectory_as_array, transform_trajectory)
from navhard_qinmeng_agent import rank_features
from policy import fit_model
from PIL import Image
from run_navtest import poses, relative
from continual_sleep import alternatives, DIR, JOINT, training_block

np = nav.np
DEST = RUN/"policy-r2"
NETWORK = OUT/"navtrain-camera-road-v1/segformer-b0.onnx"
PROTOCOL = REPO/"refine-logs/wa-jepa-qinmeng/continual-openscene/POLICY_ABLATION.md"
ARMS = ("wake","random","dream")


class CameraFeatures:
    def __init__(self):
        if digest(NETWORK) != MODEL_SHA256:
            raise ValueError("Public semantic weights changed")
        self.seg = RoadSemantics(NETWORK)
        self.car = get_pacifica_parameters()
        self.ticks = nav.TrajectorySampling(num_poses=40, interval_length=.1)
        self.sampling = nav.TrajectorySampling(num_poses=8, interval_length=.5)
        self.sim = nav.PDMSimulator(self.ticks)

    def __call__(self, paths, dynamics, camera):
        with Image.open(locate(camera["data_path"])) as im:
            return self.from_image(paths, dynamics, np.asarray(im), camera)[:4]

    def from_image(self, paths, dynamics, rgb, camera):
        c = self.car
        start = EgoState.build_from_rear_axle(StateSE2(0.,0.,0.), StateVector2D(*dynamics[:2]),
                 StateVector2D(*dynamics[2:]),0.,TimePoint(0),c)
        refs = [get_trajectory_as_array(transform_trajectory(nav.Trajectory(p,self.sampling),start),
                                        self.ticks,start.time_point) for p in paths]
        xyz = self.sim.simulate_proposals(np.stack(refs),start)[:,5::5,:3]
        body = np.array([c.front_length+1j*c.width/2,c.front_length-1j*c.width/2,
                         -c.rear_length+1j*c.width/2,-c.rear_length-1j*c.width/2])
        corners = (xyz[...,0]+1j*xyz[...,1])[...,None] + np.exp(1j*xyz[...,2,None])*body
        xy = np.column_stack((corners.real.ravel(),corners.imag.ravel()))
        logits = self.seg.logits(rgb)
        seen, feat = self.seg.features(logits,rgb.shape,camera,xy)
        road = np.zeros(len(xy))
        actor = road.copy()
        road[seen],actor[seen] = 1-feat[:,2],feat[:,2+11:].sum(axis=1)
        seen = seen & (xy[:,0]>=5) & (xy[:,0]<=41) & (np.abs(xy[:,1])<=4)
        outside = (seen & (road>=.90)).reshape(corners.shape)
        objects = (seen & (actor>=.50)).reshape(corners.shape)
        known = seen.reshape(corners.shape)
        means = np.divide((road*seen).reshape(len(paths),-1).sum(1), np.maximum(1,seen.reshape(len(paths),-1).sum(1)))
        extras = np.column_stack((means,known.mean(axis=(1,2))))
        allowed = np.array([r.sum()<=outside[0].sum() and not (o & ~objects[0]).any()
                            and v[outside[0] | objects[0]].all()
                            for r,o,v in zip(outside,objects,known,strict=True)])
        allowed[0] = True
        return outside,objects,extras,allowed,xyz


def banks(entry,posterior=None):
    frames = log_frames(entry)
    extract = CameraFeatures()
    previous = None
    for o in entry["origins"]:
        i,t = o["frame"],o["token"]
        baseline = json.loads((RUN/"frozen-plans"/(t+".json")).read_bytes())
        if (baseline["token"],baseline["log"],baseline["frame"],baseline["cutoff_us"]) != (
               t,entry["log"],i,o["cutoff_us"]):
            raise ValueError("Illegal or misaligned path prefix")
        f = frames[i]
        d = np.asarray(f["ego_dynamic_state"])
        paths = np.asarray(alternatives(np.asarray(baseline["poses"]),True),dtype=np.float32)
        if posterior is not None:
            paths[-1] = posterior[t]
        camera = {k:f["cams"]["CAM_F0"][k] for k in
                  ("data_path","sensor2lidar_rotation","sensor2lidar_translation","cam_intrinsic")}
        road, actor, extras, allowed = extract(paths,d,camera)
        history = poses(frames[i-1:i+1])
        p = relative(history,history[-1])[0]
        adjacent = previous is not None and i==previous["frame"]+1 and o["cutoff_us"]-previous["cutoff_us"]<=550000
        yield o,baseline,paths,p,d[:2],road,actor,extras,allowed,adjacent
        previous = o


def features(paths,pose,velocity,road,actor,extras,prior):
    x = rank_features(paths,paths[0] if prior is None else prior,pose,velocity,road,actor)
    if prior is None:
        x[:,:3] = 0.
    return np.column_stack((x,extras))


def train(joint):
    entries = json.loads(SCHEDULE.read_bytes())["log_order"]
    data = {arm:([],[],[]) for arm in ARMS}
    samples = {arm:[] for arm in ARMS}
    sources = []
    blocks = [(entries[1],DIR),(entries[4],DEST)]
    protocol,directory,arms = PROTOCOL,DEST,ARMS
    if joint:
        entry,folder,_ = training_block("L7")
        blocks.append((entry,folder))
        protocol,directory,arms = PROTOCOL.with_name("JOINT_GATE.md"),JOINT,("dream",)
    for entry,folder in blocks:
        labels = json.loads((folder/"sleep-action-scores.json").read_bytes())
        sleep = json.loads((folder/"sleep.json").read_bytes())
        if sleep["trained_through"] != entry["last_us"]:
            raise ValueError("Mismatched maturity cutoff")
        if entry["id"] in ("L2","L7"):
            frozen = json.loads((folder/"frozen.json").read_bytes())
            picks = {arm:frozen["arms"][arm]["real_targets"] for arm in ARMS}
        else:
            picks = sleep["selection"]
        sources.extend(digest(folder/name) for name in ("sleep.json","sleep-action-scores.json","sleep-action-plans.json"))
        candidate_bank = json.loads((folder/"sleep-action-plans.json").read_bytes())
        post = json.loads((folder/"r3-fit-posterior.json").read_bytes())["plans"] if entry["id"]=="L7" else None
        prior = None
        for o,_,paths,p,v,road,actor,extra,allowed,adjacent in banks(entry,post):
            t = o["token"]
            if not np.array_equal(paths,candidate_bank[t]["choices"]):
                raise ValueError("The scored and served candidate sets differ")
            x = features(paths,p,v,road,actor,extra,prior if adjacent else None)
            scores = np.asarray(labels[t]["scores"])[0]  # The original policy served the preceding training window.
            for arm in arms:
                if t in picks[arm]:
                    xs,ys,ws = data[arm]
                    xs.append(x-x[0])
                    ys.append(scores-scores[0])
                    ws.append(np.full(len(paths),1/len(paths)))
                    samples[arm].append(t)
            prior = paths[0]
    if len({len(samples[arm]) for arm in arms})!=1:
        raise ValueError("Unequal real training budgets")
    result = dict(protocol=digest(protocol),encoder=MODEL_SHA256,source_hashes=sources,
                trained_through=blocks[-1][0]["last_us"],target_split="L7" if joint else "L6",
                samples={arm:samples[arm] for arm in arms},
                models={arm:fit_model(*data[arm]) for arm in arms},primary="dream",observer_update=joint)
    if joint:
        result["observer_package"] = digest(JOINT/"frozen.json")
        result["parent_policy"] = json.loads((RUN/"r2-raw-encode.json").read_bytes())["arm_version"]
        verdict = json.loads((DEST/"admission.json").read_bytes())
        if verdict["accepted"]:
            raise ValueError("Earlier approved policy differs from the joint experiment parent")
    file = directory/"frozen-policy.json"
    if file.exists() and json.loads(file.read_bytes())!=result:
        raise ValueError("Frozen ranker differs")
    save(file,result)
    print("Frozen",result["target_split"],"rankers", {k:len(v) for k,v in result["samples"].items()},flush=True)


def issue(joint):
    schedule = json.loads(SCHEDULE.read_bytes())
    entry = schedule["log_order"][6 if joint else 5]
    first_history = entry["first_us"]
    directory,protocol,arms,prefix,post = DEST,PROTOCOL,ARMS,"r2-",None
    if joint:
        origins = [o for o in entry["origins"] if o["role"]=="gate_3"]
        previous = [o for o in entry["origins"] if o["frame"]<origins[0]["frame"]][-1]
        if origins[0]["cutoff_us"]-previous["cutoff_us"]<=550000:
            raise ValueError("Gate requires the previous actual service path")
        entry = dict(entry,origins=origins,windows=len(origins))
        first_history = schedule["gate3_first_shadow_history_us"]
        directory,protocol,arms,prefix = JOINT,PROTOCOL.with_name("JOINT_GATE.md"),("dream",),"r3-"
        posterior = json.loads((JOINT/"r3-gate-posterior.json").read_bytes())
        if posterior["observer"]!=digest(JOINT/"frozen.json"):
            raise ValueError("Changed observer in joint bank")
        post = posterior["plans"]
    file = directory/"frozen-policy.json"
    frozen = json.loads(file.read_bytes())
    if entry["id"]!=frozen["target_split"] or frozen["trained_through"]>=first_history or digest(protocol)!=frozen["protocol"]:
        raise ValueError("Ranker is not frozen before the gate")
    previous = {}
    choices = {}
    members = {arm:{} for arm in ("raw",*arms)}
    for o,baseline,paths,p,v,road,actor,extra,allowed,adjacent in banks(entry,post):
        t = o["token"]
        choices[t] = {}
        for arm in members:
            selected = 0
            if arm!="raw":
                x = features(paths,p,v,road,actor,extra,previous.get(arm) if adjacent else None)
                m = frozen["models"][arm]
                gains = np.clip((x-x[0])/np.asarray(m["scale"]),-6,6)@np.asarray(m["coef"])
                selected = int(np.argmax(np.where(allowed,gains,-np.inf)))
            previous[arm] = paths[selected]
            version = baseline["checkpoint"] if arm=="raw" else digest(file)+"/"+arm
            plan = dict(baseline,version=version,poses=paths[selected].tolist())
            dest = RUN/(prefix+arm+"-plans")/(t+".json")
            save(dest,plan)
            members[arm][t] = digest(dest)
            choices[t][arm] = selected
    for arm,tokens in members.items():
        if len(tokens)!=entry["windows"]:
            raise ValueError("Incomplete R2 signatures")
        name = prefix+arm
        save(RUN/(name+"-encode.json"),dict(mode=name,manifest_sha256=digest(SCHEDULE),windows=len(tokens),subset=entry["id"],
             **({"role":"gate_3"} if joint else {}),
             plans=tokens,checkpoint={"checkpoint_sha256":baseline["checkpoint"]},
             arm_version=baseline["checkpoint"] if arm=="raw" else digest(file)+"/"+arm))
    save(directory/"gate-choices.json",choices)
    print("Sealed",entry["id"],len(choices),"origins on each policy",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["train","issue"])
    parser.add_argument("--joint", action="store_true")
    args=parser.parse_args()
    {"train":train,"issue":issue}[args.stage](args.joint)
