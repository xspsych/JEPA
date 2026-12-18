"""Isolate access to the visual token set in the frozen release. No action sharing."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import os
import sys
import importlib.util
import time
from distill70_reference import DEST as REF, EXT, BASE, BUILDER, CONFIG, save, read, sha, checksum, LAB, HARD

OUT=LAB/"gap70-v1"
QM=LAB/"failure70-v1"
ARMS=("full","pool_score","pool_gen","pool_both")


def main():
    folder=OUT/"trajectories"
    folder.mkdir(parents=True,exist_ok=True)
    sys.path[:0]=[str(EXT/"FPD-Drive"),str(EXT/"cache/fpd-win"),str(BASE/"score-deps"),str(BASE/"runtime")]
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["BACKBONE_WEIGHTS"]=str(EXT/"checkpoints/model.safetensors")
    os.environ["NAVSIM_V2_ROOT"]=str(BASE/"navsim-v2.2")
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from fpd_drive import model,selection
    from fpd_drive.navsim import _move_features
    from navhard_qinmeng_data import packet_for
    from navhard_infer import SensorConfig
    torch.set_num_threads(1)
    original=read(REF/"protocol.json")
    ref=original["identity"]
    arch=read(REF/"issued.json")
    assert arch["protocol"]==sha(REF/"protocol.json")
    assert ref["config_sha256"]==sha(CONFIG) and ref["builder"]==sha(BUILDER)
    assert ref["model_sha256"]==sha(Path(model.__file__)) and ref["selector_sha256"]==sha(Path(selection.__file__))
    assert all(sha(EXT/"checkpoints"/k)==v for k,v in ref["weights"].items())
    assert sha(QM/"issued.json")==read(QM/"signatures.json")["issued.json"]
    plans={k:r["paths"] for k,r in read(QM/"issued.json")["rows"].items() if r["panel"]=="hard"}
    rows=original["roster"]
    assert len(rows)==550 and rows.keys()==arch["rows"].keys()==plans.keys()
    cfg=OmegaConf.load(CONFIG)
    assert cfg.evaluation.selection_method=="adaptive_top8"
    spec=importlib.util.spec_from_file_location("drivor_release",BUILDER)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    builder=module.DrivoRFeatureBuilder(cfg.model.config)
    sensors=SensorConfig.build_no_sensors()
    for c in ("cam_f0","cam_l0","cam_r0","cam_b0"):
        setattr(sensors,c,[3])
    info=dict(source=sha(Path(__file__)),archive=sha(REF/"issued.json"),prior=sha(QM/"issued.json"),
        protocol=sha(REF/"protocol.json"),arms=list(ARMS),torch=str(torch.__version__),
        intervention="Mean over 64 visual tokens broadcast back to 64 positions at generation+DDIM and/or scoring.",
        fixed_paths="Only for logits diagnostics. No choice across systems.",heads=list(selection.WEIGHT_KEYS))
    run=checksum(info)
    protocol=dict(version=run,identity=info,roster=rows)
    if (OUT/"protocol.json").exists():
        assert read(OUT/"protocol.json")==protocol
    else:
        save(OUT/"protocol.json",protocol)
    net=model.FPDDriveModel(cfg)
    model.load_checkpoint(net,EXT/"checkpoints/pro_v2.pt")
    device=torch.device("cuda")
    net.to(device,torch.bfloat16).eval()
    obs=read(HARD/"original-image-manifest.json")
    missing={t for t,s in rows.items() if s}
    synthetic={}
    for file in (HARD/"stage2-cache-sources").glob("*.json"):
        r=read(file)
        if r["token"] in missing:
            synthetic[r["token"]]=r["source"]
    assert synthetic.keys()==missing
    def features(t):
        packet=packet_for(t,("one","two")[rows[t]],sensors,obs,synthetic)
        return {k:v.unsqueeze(0) for k,v in builder.compute_features(packet).items()}
    def capture(logits,proposals,stage,weights):
        assert stage is None and proposals.shape==(1,25,8,3)
        return torch.stack([logits[k] for k in selection.WEIGHT_KEYS],-1)
    @torch.inference_mode()
    def predict(t,features):
        assert net.stages[t]==rows[t]
        x=_move_features(features,device,torch.bfloat16)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            vis=net.fpd_planner.encode_scene_features(x)
            assert vis.shape==(1,64,256)
            flat=vis.float().mean(1,keepdim=True).to(vis.dtype).expand_as(vis).contiguous()
            def generate(context):
                raw=net.fpd_planner(x,scene_features=context)["proposals"]
                ego=x["ego_status"][:,-1,3:].to(raw)
                noise=model._stack_scenario_noise(raw,[t],27)
                refined=net.refiner.sample(raw,context.to(raw),ego,initial_residual=noise)
                return torch.cat([refined],dim=1)
            original_bank=generate(vis)
            reduced_bank=generate(flat)
            def score(choices,scene):
                return net._score_proposals(x,scene,choices,[rows[t]])[0].float().cpu().numpy()
            out=np.stack([score(bank,view) for bank in (original_bank,reduced_bank) for view in (vis,flat)])
            assert out.shape==(4,8,3) and np.isfinite(out).all()
            np.testing.assert_array_equal(out[0],arch["rows"][t]["poses"],err_msg=t)
            # Independent discrimination probe, no trajectory generation or decision via these logits.
            qm=torch.as_tensor(plans[t],device=device,dtype=torch.bfloat16)[None]
            with patch.object(model,"select_adaptive_top8",capture):
                logits=np.stack([net._score_proposals(x,scene,qm,None)[0].float().cpu().numpy() for scene in (vis,flat)])
            assert logits.shape==(2,25,6) and np.isfinite(logits).all()
        return dict(token=t,stage=rows[t],version=run,paths=dict(zip(ARMS,out.tolist())),diagnostic=logits.tolist())
    done={}
    for t in rows:
        f=folder/(t+".json")
        if f.exists():
            row=read(f)
            assert row["version"]==run and row["token"]==t and row["paths"]["full"]==arch["rows"][t]["poses"]
            done[t]=row
    pending=[t for t in rows if t not in done]
    start=time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        jobs={}
        for i,t in enumerate(pending):
            for j in range(i,min(len(pending),i+4)):
                key=pending[j]
                if key not in jobs:
                    jobs[key]=pool.submit(features,key)
            row=predict(t,jobs.pop(t).result())
            save(folder/(t+".json"),row)
            done[t]=row
            if i%40==0 or i==len(pending)-1:
                print(len(done),len(rows),"exact",round(time.monotonic()-start,1),flush=True)
    save(OUT/"issued.json",dict(rows={t:done[t] for t in rows},protocol=sha(OUT/"protocol.json")))
    print("sealed",len(done),flush=True)


if __name__=="__main__":
    if (OUT/"issued.json").exists():
        raise FileExistsError("Sealed")
    main()
