"""Issue standalone Pro V2 reference trajectories. No QinMeng or simulator features."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import time
import os
import sys
from peer_rank_paths import read, sha, LAB, HARD, checksum

DEST=LAB/"distill70-v6/reference"
V5=LAB/"rank70-v5"
EXT=Path("external")
BASE=LAB.parent/"wa-jepa-official"
SMOKE=EXT/"runs/fpd-pro-v2-smoke"
CONFIG=EXT/"FPD-Drive/configs/inference/pro_v2.yaml"
BUILDER=EXT/"DrivoR/navsim/agents/drivoR/drivor_features.py"


def save(file, data):
    tmp=file.with_suffix(".pending")
    tmp.write_text(json.dumps(data,allow_nan=False,indent=1),encoding="utf-8")
    tmp.replace(file)


def roster():
    manifest=read(V5/"MANIFEST.json")
    issue=V5/"issued.json"
    assert manifest[issue.relative_to(LAB.parents[1]).as_posix()]==sha(issue)
    rows={t:r["stage"] for t,r in read(issue)["rows"].items() if r["panel"]=="hard"}
    assert len(rows)==550 and list(rows.values()).count(0)==44
    return rows


def existing(identity, rows):
    saved={}
    refs={}
    for part in ("curb-factorial","speed-rank","cf-residual","safety-proposal"):
        folder=EXT/"runs"/("qinmeng-"+part+"-v1")/"fpd-reference"
        file=folder/"predictions.json"
        meta=read(file)
        assert read(folder/"score_seal.json")["predictions_sha256"]==sha(file)
        assert meta["inputs_sha256"]==sha(folder/"inputs.json")
        assert read(folder/"inputs.json")["feature_builder_sha256"]==identity["builder"]
        for k in ("config_sha256","model_sha256","selector_sha256","weights"):
            assert meta[k]==identity[k],k
        refs[part]=sha(file)
        for r in meta["rows"]:
            t=r["token"]
            if t in rows:
                assert t not in saved and rows[t]==r["stage"]-1
                saved[t]=(r["paths"]["released"],part)
    return saved,refs


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    folder=DEST/"trajectories"
    folder.mkdir(exist_ok=True)
    sys.path[:0]=[str(EXT/"FPD-Drive"),str(EXT/"cache/fpd-win"),str(BASE/"score-deps"),str(BASE/"runtime")]
    import torch
    import numpy as np
    from omegaconf import OmegaConf
    from fpd_drive import model,selection
    from fpd_drive.navsim import _move_features
    from navhard_qinmeng_data import packet_for
    from navhard_infer import SensorConfig
    torch.set_num_threads(1)
    cfg=OmegaConf.load(CONFIG)
    assert cfg.evaluation.selection_method=="adaptive_top8"
    spec=importlib.util.spec_from_file_location("drivor_release",BUILDER)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    builder=module.DrivoRFeatureBuilder(cfg.model.config)
    sensors=SensorConfig.build_no_sensors()
    for c in ("cam_f0","cam_l0","cam_r0","cam_b0"):
        setattr(sensors,c,[3])
    weights=read(SMOKE/"verified-summary.json")["weight_sha256"]
    for name,digest in weights.items():
        assert sha(EXT/"checkpoints"/name)==digest
    rows=roster()
    identity=dict(config_sha256=sha(CONFIG),model_sha256=sha(Path(model.__file__)),
        selector_sha256=sha(Path(selection.__file__)),builder=sha(BUILDER),weights=weights,
        script=sha(Path(__file__)),source=sha(V5/"issued.json"),
        torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),dtype="bf16",batch=1)
    archived,refs=existing(identity,rows)
    identity["archives"]=refs
    run=checksum(identity)
    save(DEST/"protocol.json",dict(identity=identity,version=run,roster=rows))
    print("Reference",len(rows),"archive",len(archived),"fresh",len(rows)-len(archived),flush=True)
    os.environ["BACKBONE_WEIGHTS"]=str(EXT/"checkpoints/model.safetensors")
    os.environ["NAVSIM_V2_ROOT"]=str(BASE/"navsim-v2.2")
    net=model.FPDDriveModel(cfg)
    model.load_checkpoint(net,EXT/"checkpoints/pro_v2.pt")
    device=torch.device("cuda")
    net.to(device,torch.bfloat16).eval()
    original=read(HARD/"original-image-manifest.json")
    needed={t for t,s in rows.items() if s==1}
    synthetic={}
    for file in (HARD/"stage2-cache-sources").glob("*.json"):
        r=read(file)
        if r["token"] in needed:
            synthetic[r["token"]]=r["source"]
    assert needed==synthetic.keys()
    def features(t):
        packet=packet_for(t,("one","two")[rows[t]],sensors,original,synthetic)
        return {k:v.unsqueeze(0) for k,v in builder.compute_features(packet).items()}
    def predict(t,x):
        assert net.stages[t]==rows[t]
        with torch.inference_mode(),torch.amp.autocast(device_type="cuda",dtype=torch.bfloat16):
            y=net(_move_features(x,device,torch.bfloat16),scenario_tokens=[t])[0].float().cpu().numpy()
        assert y.shape==(8,3) and np.isfinite(y).all()
        return y.tolist()
    done={}
    def put(t,poses,source):
        assert np.asarray(poses).shape==(8,3) and np.isfinite(poses).all()
        record=dict(token=t,stage=rows[t],poses=poses,source=source,version=run)
        save(folder/(t+".json"),record)
        done[t]=record
    controls=[]
    for stage in (0,1):
        t=next(t for t in archived if rows[t]==stage)
        v=predict(t,features(t))
        assert v==archived[t][0],t
        controls.append(t)
    print("Release controls exact",controls,flush=True)
    for t,(v,source) in archived.items():
        put(t,v,source)
    for t in rows:
        p=folder/(t+".json")
        if t not in done and p.is_file():
            r=read(p)
            if r["version"]==run and r["token"]==t and r["stage"]==rows[t]:
                done[t]=r
    pending=[t for t in rows if t not in done]
    started=time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        tasks={}
        for idx,t in enumerate(pending):
            for j in range(idx,min(idx+4,len(pending))):
                if j not in tasks:
                    tasks[j]=pool.submit(features,pending[j])
            y=predict(t,tasks.pop(idx).result())
            put(t,y,"live")
            if idx%25==0:
                print(len(done),"of",len(rows),"in",round(time.monotonic()-started,1),flush=True)
    assert done.keys()==rows.keys()
    replay=next(t for t in rows if t not in archived)
    assert predict(replay,features(replay))==done[replay]["poses"]
    save(DEST/"issued.json",dict(rows={t:done[t] for t in rows},count=len(done),archived=len(archived),
        controls=controls,replay=replay,protocol=sha(DEST/"protocol.json")))
    print("Issued",len(done),"elapsed",time.monotonic()-started,flush=True)


if __name__=="__main__":
    main()
