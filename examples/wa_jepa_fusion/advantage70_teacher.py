"""Offline FPD supervision on 791 fit windows only. No teacher action generation or ranking."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import time
from unittest.mock import patch
from peer_rank_paths import LAB,ROOT,read,sha

OUT=LAB/"advantage70-v1/teacher"
EXT=Path("external")
FPD=EXT/"FPD-Drive"
BASE=LAB.parent/"wa-jepa-official"
V3=LAB/"value70-v3"
CFG=FPD/"configs/inference/pro_v2.yaml"
BUILDER=EXT/"DrivoR/navsim/agents/drivoR/drivor_features.py"
PRIOR=LAB/"distill70-v6/teacher_jobs.json"
HEADS=("no_at_fault_collisions","drivable_area_compliance","driving_direction_compliance",
       "time_to_collision_within_bound","ego_progress","comfort")


def save(path,record):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def issue_digest():
    return hashlib.sha256(inspect.getsource(emit).encode()).hexdigest()


def emit():
    sys.path[:0]=[str(FPD),str(EXT/"cache/fpd-win"),str(BASE/"runtime"),str(ROOT)]
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["BACKBONE_WEIGHTS"]=str(EXT/"checkpoints/model.safetensors")
    import torch
    import numpy as np
    from omegaconf import OmegaConf
    from fpd_drive import model,selection
    from fpd_drive.navsim import _move_features
    from navhard_infer import SensorConfig,load_original
    from navhard_qinmeng_data import original_packet
    from signal_gate import ROOTS
    from target70_bank import bank
    from qinmeng_worldmodel.recovery_actions import recover
    torch.set_num_threads(2)
    device=torch.device("cuda")
    ref=read(PRIOR)["lock"]
    assert ref["config"]==sha(CFG) and ref["features"]==sha(BUILDER)
    assert ref["model"]==sha(Path(model.__file__)) and ref["selection"]==sha(Path(selection.__file__))
    assert all(sha(EXT/"checkpoints"/k)==v for k,v in ref["weights"].items())
    assert tuple(selection.WEIGHT_KEYS)==HEADS
    cfg=OmegaConf.load(CFG)
    assert cfg.evaluation.selection_method=="adaptive_top8" and not cfg.model.config.full_history_status
    cfg.evaluation.source="fixed_bank_without_stage"
    spec=importlib.util.spec_from_file_location("drivor_native_reference",BUILDER)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    builder=module.DrivoRFeatureBuilder(cfg.model.config)
    sensors=SensorConfig.build_no_sensors()
    for c in ("cam_f0","cam_b0","cam_l0","cam_r0"):
        setattr(sensors,c,[3])
    roster=read(V3/"roster.json")
    train=[r for r in roster["samples"] if r["split"]=="fit"]
    assert len(train)==791 and len({r["drive"] for r in train})==13
    assert set(ref["tokens"])<={r["token"] for r in train}
    assert not {r["drive"] for r in train}.intersection(r["drive"] for r in roster["samples"] if r["split"]!="fit")
    actions=np.stack([np.array(bank(r["path"])+recover(r["path"]).tolist()) for r in train])
    assert actions.shape==(791,25,8,3) and np.isfinite(actions).all()
    dependencies=[CFG,BUILDER,PRIOR,V3/"roster.json",ROOT/"qinmeng_worldmodel/recovery_actions.py",
        *[Path(__file__).with_name(n+".py") for n in ("peer_rank_paths","target70_bank","navhard_qinmeng_data","navhard_infer")],
        *[FPD/"fpd_drive"/(n+".py") for n in ("model","selection","navsim")],
        *[FPD/"diffsynth/planning/fpd_planner"/(n+".py") for n in ("model","transformer_decoder",
          "score_module/scorer","layers/image_encoder/dinov2_lora")],
        *[EXT/"checkpoints"/k for k in ref["weights"]]]
    locked=dict(source=issue_digest(),refs={str(p):sha(p) for p in dependencies},split="fit",
          heads=list(HEADS[:3]),precision_input="bf16",
          torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),stage_lookup=False,
          generator=False,refinement=False,blending=False,samples=791,actions=25,poses=8)
    save(OUT/"protocol.json",locked)
    net=model.FPDDriveModel(cfg)
    model.load_checkpoint(net,EXT/"checkpoints/pro_v2.pt")
    net.to(device,torch.bfloat16).eval()
    assert net.stages is None
    cache={}
    observations=hashlib.sha256()
    def capture(logits,proposals,stage,weights):
        assert stage is None and proposals.shape==(1,25,8,3)
        assert set(logits)==set(HEADS)
        return torch.stack([logits[k] for k in HEADS],-1)
    def infer(r,plan,repeat):
        if r["file"] not in cache:
            cache.clear()
            cache[r["file"]]=load_original(Path(r["file"]))
        f=cache[r["file"]]
        idx=r["i"]
        assert idx>=3 and f[idx]["token"]==r["token"]
        packet=original_packet(f,idx,sensors,ROOTS)
        features=builder.compute_features(packet)
        assert features["ego_status"].shape==(4,11)
        assert features["image"].shape==(4,3,672,1148)
        for k in ("image","ego_status"):
            observations.update(features[k].cpu().contiguous().numpy().tobytes())
        x=_move_features({k:v.unsqueeze(0) for k,v in features.items()},device,torch.bfloat16)
        value=torch.as_tensor(plan).unsqueeze(0).to(device,torch.bfloat16)
        with torch.inference_mode(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
            scene=net.fpd_planner.encode_scene_features(x)
            assert scene.shape==(1,64,256),tuple(scene.shape)
            logits=net._score_proposals(x,scene,value,None)
            if repeat:
                second=net._score_proposals(x,net.fpd_planner.encode_scene_features(x),value,None)
                torch.testing.assert_close(second,logits,rtol=0,atol=0)
        return logits[0].float().cpu().numpy(),value[0].float().cpu().numpy()
    start=time.monotonic()
    scores=[]
    rounded=[]
    with patch.object(model,"select_adaptive_top8",capture):
        for j,r in enumerate(train):
            logits,received=infer(r,actions[j],j==0)
            scores.append(logits)
            rounded.append(received)
            if j==0 or (j+1)%30==0 or j==len(train)-1:
                print("native",j+1,len(train),round(time.monotonic()-start,1),flush=True)
    logits=np.stack(scores)
    assert logits.shape==(791,25,6) and np.isfinite(logits).all()
    paths=np.stack(rounded)
    np.testing.assert_array_equal(paths,torch.as_tensor(actions).bfloat16().float().numpy())
    file=OUT/"predicted.npz"
    np.savez_compressed(file,token=np.array([r["token"] for r in train]),paths=actions,native_paths=paths,
              logits=logits[:,:,:3])
    save(OUT/"sealed.json",dict(data=sha(file),protocol=sha(OUT/"protocol.json"),
         inputs=observations.hexdigest(),repeated_first=True,seconds=time.monotonic()-start,
         max_bf16_abs_per_axis=np.max(abs(paths-actions),axis=(0,1,2)).tolist(),
         peak_vram_mib=torch.cuda.max_memory_allocated()/2**20))
    del net
    torch.cuda.empty_cache()



if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"sealed.json").exists():
        raise FileExistsError("Preserve fitted teacher")
    emit()
