"""Enumerate complete cached navtrain shards and replay actual four-frame WA-JEPA predictions."""
import argparse
import pickle
import tarfile
from functools import lru_cache
from pathlib import Path,PurePosixPath

from component_cohort import read
from component_score import METRICS
from continual_inputs import OUT,REPO,RUN,SCHEDULE,digest,save
from navhard_score import BASE,native
from signal_gate import ROOTS,stage
from signal_mine import DEST as SIGNAL,freeze,load_split

DEST=OUT/"raw-signal-census-v1"
PANEL=DEST/"cohort.json"
PROTOCOL=REPO/"refine-logs/wa-jepa-qinmeng/continual-openscene/RAW_SIGNAL_CENSUS.md"
SHARDS=(142,144,146,148)


@lru_cache(maxsize=2)
def frames(file):
    return pickle.loads(Path(file).read_bytes())


def metadata_files(wanted):
    roots=[OUT/"data/logs",SIGNAL/"train-logs",DEST/"logs",*OUT.glob("*/data/logs"),OUT/"persistent-signal-v1/fresh/data/logs"]
    found={}
    for root in roots:
        for file in root.glob("*.pkl"):
            if file.stem in wanted:
                found.setdefault(file.stem,file)
    if set(found)!=wanted:
        folder=DEST/"logs"
        folder.mkdir(exist_ok=True,parents=True)
        with tarfile.open(OUT/"archives/openscene_metadata_trainval.tgz","r|gz") as archive:
            for member in archive:
                p=PurePosixPath(member.name)
                if not member.isfile() or p.suffix!=".pkl" or p.parent.as_posix()!="openscene-v1.1/meta_datas/trainval" or p.stem not in wanted or p.stem in found:
                    continue
                file=folder/p.name
                tmp=file.with_suffix(".part")
                tmp.write_bytes(archive.extractfile(member).read())
                tmp.replace(file)
                found[p.stem]=file
                if set(found)==wanted:
                    break
    if set(found)!=wanted:
        raise ValueError("Incomplete navtrain metadata")
    return found


def register():
    cfg=load_split("navtrain")
    legal=set(cfg["tokens"])
    shards=read(OUT/"archives/trainval_index.json")
    lookup={name:s for s in SHARDS for name in shards["openscene_sensor_trainval_"+str(s)] if name in cfg["log_names"]}
    files=metadata_files(set(lookup))
    expected=read(SIGNAL/"train-archives.json")
    archives={}
    for s in SHARDS:
        f=OUT/"archives"/f"openscene_sensor_trainval_camera_{s}.tgz"
        h=digest(f)
        if h!=expected[str(s)]["sha"]:
            raise ValueError("Camera archive mismatch")
        archives[str(s)]=h
    full=read(RUN/"full-scores-by-token.json")
    prior=read(SIGNAL/"frozen.json")["actual"]
    logs={}
    rows=[]
    rejected=[]
    for name,file in sorted(files.items()):
        logs[name]=dict(file=str(file),sha=digest(file),shard=lookup[name])
        seq=frames(str(file))
        for i,f in enumerate(seq):
            t=f["token"]
            if t not in legal:
                continue
            if i<3 or i+10>=len(seq) or not f["roadblock_ids"] or not all(400000<seq[j+1]["timestamp"]-seq[j]["timestamp"]<550000 for j in range(i-3,i+10)):
                rejected.append(t)
                continue
            source="gpu"
            if t in prior:
                source="paired_archive"
            elif t in full:
                source="baseline_archive"
            rows.append(dict(log=name,file=str(file),shard=lookup[name],token=t,frame=i,cutoff=int(f["timestamp"]),
                             mature=int(seq[i+10]["timestamp"]),source=source))
    tokens={r["token"] for r in rows}
    if len(tokens)!=len(rows) or not (set(prior)|set(full)).issubset(tokens):
        raise ValueError("Missing, repeated, or invalid prior origins")
    freeze(PANEL,dict(protocol=digest(PROTOCOL),archive_hashes=archives,logs=logs,rows=rows,rejected=rejected,
           full_scores=digest(RUN/"full-scores-by-token.json"),paired_archive=digest(SIGNAL/"frozen.json"),
           checkpoint=read(RUN/"full-encode.json")["checkpoint"]["checkpoint_sha256"]))
    print("Registered",len(rows),"windows,",sum(r["source"]=="gpu" for r in rows),"new GPU origins",flush=True)


def init_agent(nav):
    from eval.navsim_agent import WorldModelNavsimAgent
    nav.torch.set_num_threads(4)
    nav.torch.backends.cuda.matmul.allow_tf32=nav.torch.backends.cudnn.allow_tf32=True
    ckpt=BASE/"model_state_dict.pt"
    if digest(ckpt)!=read(PANEL)["checkpoint"]:
        raise ValueError("Different WA-JEPA checkpoint")
    agent=WorldModelNavsimAgent(str(BASE/"upstream/configs/wa_jepa_navsim_epdms.yaml"),checkpoint_path=str(ckpt),
        config_overrides=["model.vjepa2_ckpt=null","model.require_pretrained=false"],
        trajectory_sampling=nav.TrajectorySampling(time_horizon=4,interval_length=.5))
    agent.initialize()
    if agent.requires_scene or agent.model.flow_inference_seed!=1:
        raise ValueError("Unexpected input or inference seed")
    return agent


def infer():
    nav=native()
    from navhard_qinmeng_data import original_packet
    panel=read(PANEL)
    contract=digest(PANEL)
    agent=init_agent(nav)
    # Stage each shard once, then issue its new predictions in log order.
    for s in SHARDS:
        rows=[r for r in panel["rows"] if r["source"]=="gpu" and r["shard"]==s]
        stage(rows,OUT/"archives"/f"openscene_sensor_trainval_camera_{s}.tgz","trainval")
        for j,r in enumerate(rows,1):
            file=DEST/"predictions"/(r["token"]+".json")
            if file.exists():
                if read(file)["cohort"]!=contract:
                    raise ValueError("Different cached prediction")
                continue
            seq=frames(r["file"])
            if (seq[r["frame"]]["token"],seq[r["frame"]]["timestamp"])!=(r["token"],r["cutoff"]):
                raise ValueError("Wrong inference origin")
            packet=original_packet(seq,r["frame"],agent.get_sensor_config(),ROOTS)
            prediction=agent.compute_trajectory(packet).poses
            if prediction.shape!=(8,3) or not nav.np.isfinite(prediction).all():
                raise ValueError("Invalid raw trajectory")
            save(file,dict(cohort=contract,token=r["token"],history=[f["token"] for f in seq[r["frame"]-3:r["frame"]+1]],poses=prediction.tolist()))
            if j==1 or j%50==0 or j==len(rows):
                print("GPU shard",s,j,"/",len(rows),flush=True)


def raw_path(r):
    t=r["token"]
    if r["source"]=="paired_archive":
        return read(SIGNAL/"actual"/(t+".json"))["paths"][0]
    if r["source"]=="baseline_archive":
        return read(RUN/"frozen-plans"/(t+".json"))["poses"]
    return read(DEST/"predictions"/(t+".json"))["poses"]


def score(follow=False):
    from time import sleep,monotonic
    native()
    from signal_teach import Judge
    judge=Judge()
    panel=read(PANEL)
    contract=digest(PANEL)
    full=read(RUN/"full-scores-by-token.json")
    prior=read(SIGNAL/"frozen.json")["actual"]
    if digest(RUN/"full-scores-by-token.json")!=panel["full_scores"] or digest(SIGNAL/"frozen.json")!=panel["paired_archive"]:
        raise ValueError("Changed archive receipts")
    done=0
    # The input worker stages and issues new predictions in shard order.
    for r in sorted(panel["rows"],key=lambda r:(r["source"]=="gpu",r["shard"],r["log"],r["frame"])):
        t=r["token"]
        file=DEST/"receipts"/(t+".json")
        if file.exists():
            if read(file)["cohort"]!=contract:
                raise ValueError("Reused receipt from a different cohort")
        else:
            if r["source"]=="paired_archive":
                src=SIGNAL/"actual"/(t+".json")
                if digest(src)!=prior[t]:
                    raise ValueError("Changed paired training packet")
                entry=read(src)
                if (entry["token"],entry["log"],entry["frame"])!=(t,r["log"],r["frame"]):
                    raise ValueError("Wrong paired training identity")
                vals=entry["metrics"][0]
                if t in full and max(abs(v-full[t]["official_replay"][k]) for k,v in zip(METRICS,vals))>1e-10:
                    raise ValueError("Archived original paths disagree")
            elif r["source"]=="baseline_archive":
                src=RUN/"frozen-plans"/(t+".json")
                entry=read(src)
                if (entry["token"],entry["log"],entry["frame"],entry["checkpoint"],full[t]["cutoff_us"])!=(t,r["log"],r["frame"],panel["checkpoint"],r["cutoff"]):
                    raise ValueError("Wrong archived baseline identity")
                vals=[full[t]["official_replay"][k] for k in METRICS[:8]]
            else:
                src=DEST/"predictions"/(t+".json")
                start=monotonic()
                while follow and not src.exists() and monotonic()-start<1800:
                    sleep(1)
                entry=read(src)
                if (entry["cohort"],entry["token"])!=(contract,t):
                    raise ValueError("Wrong raw signature")
                vals=judge.labels(judge.rows(frames(r["file"]),r,[entry["poses"]]))[0]
            if len(vals)!=8 or not all(0<=v<=1 for v in vals):
                raise ValueError("Invalid official components")
            save(file,dict(cohort=contract,token=t,source=r["source"],path_source_sha256=digest(src),metrics=dict(zip(METRICS[:8],vals))))
        done+=1
        if done%100==0 or done==len(panel["rows"]):
            print("Scored",done,"/",len(panel["rows"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=["register","infer","score"])
    p.add_argument("--follow",action="store_true")
    args=p.parse_args()
    {"register":register,"infer":infer,"score":lambda:score(args.follow)}[args.step]()
