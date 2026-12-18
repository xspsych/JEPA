#!/usr/bin/env python3
"""Evaluate HydraBEVAgent on official NAVSIM v2.2 warmup_two_stage or navhard_two_stage (Val / Test)."""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch

os.environ.setdefault("OPENSCENE_DATA_ROOT", "/mnt/cfs/jepa/data/navhard_dataset")
os.environ.setdefault("NUPLAN_MAPS_ROOT", "/mnt/cfs/jepa/data/maps/nuplan-maps-v1.0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, "/mnt/cfs/jepa/src")
from hydra.utils import instantiate
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from omegaconf import OmegaConf
from navsim.common.dataclasses import Trajectory
from navsim.common.enums import SceneFrameType
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

from model_hydra_bev import HydraBEVPlanner
from model_hydra_bev_v2 import HydraBEVPlannerV2
from model_hydra_bev_v4 import HydraBEVPlannerV4
from train_ego_only import EgoOnlyScorer
from train_ego_only_v2 import EgoOnlyScorerV2

CFG_DIR = Path("/mnt/cfs/jepa/src/navsim/navsim/planning/script/config")

_SIM, _SCORER, _TA_NR, _TA_R, _SAMP = None, None, None, None, None
def _init_pdm():
    global _SIM, _SCORER, _TA_NR, _TA_R, _SAMP
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    _SIM = PDMSimulator(sampling)
    sc_cfg = OmegaConf.load(CFG_DIR / "pdm_scoring/scorer/pdm_scorer.yaml")
    _SCORER = PDMScorer(sampling, instantiate(sc_cfg.config))
    _TA_NR = instantiate(OmegaConf.load(CFG_DIR / "common/traffic_agents_policy/log_replay_traffic_agents.yaml").non_reactive, sampling)
    _TA_R = instantiate(OmegaConf.load(CFG_DIR / "common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml").reactive, sampling)
    _SAMP = TrajectorySampling(num_poses=8, interval_length=0.5)

def _score_one(args):
    import lzma, pickle
    tok, cache_path, poses = args
    mc = pickle.load(lzma.open(cache_path, "rb"))
    ta = _TA_NR if mc.scene_type == SceneFrameType.ORIGINAL else _TA_R
    res, _ = pdm_score(mc, Trajectory(poses, _SAMP), _SIM.proposal_sampling, _SIM, _SCORER, ta)
    row = res.iloc[0].to_dict()
    row["token"] = tok
    row["scene_type"] = int(mc.scene_type)
    return row

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", choices=["v1", "v2", "v4"], default="v1")
    ap.add_argument("--backbone", choices=["resnet34", "resnet50", "convnext_tiny"], default="resnet34")
    ap.add_argument("--hd", action="store_true")
    ap.add_argument("--ego-ckpt", default="")
    ap.add_argument("--pow", type=float, default=2.0)
    ap.add_argument("--vocab", default="/mnt/cfs/jepa/configs/vocab_128.npy")
    ap.add_argument("--split", choices=["warmup", "val", "test"], required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    device = torch.device("cpu")  # keep GPUs free for training; 220-780 scenes run in <5s on 384-core CPU
    vocab = np.load(args.vocab)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    dim = ckpt.get("args", {}).get("dim", 256)
    if args.arch == "v2":
        model = HydraBEVPlannerV2(vocab=vocab, dim=dim, pretrained=False, img_h=(256 if args.hd else 128), img_w=(512 if args.hd else 256), backbone=args.backbone).to(device)
    elif args.arch == "v4":
        model = HydraBEVPlannerV4(vocab=vocab, dim=dim, pretrained=False, img_h=(256 if args.hd else 128), img_w=(512 if args.hd else 256), backbone=args.backbone).to(device)
    else:
        model = HydraBEVPlanner(vocab=vocab, dim=dim, pretrained=False).to(device)
    sd = {k: v for k, v in ckpt["model"].items() if k != "vocab"}
    model.load_state_dict(sd, strict=False)
    model.eval()

    m_ego = None
    if args.ego_ckpt:
        ego_sd = torch.load(args.ego_ckpt, map_location=device, weights_only=False)["model"]
        ego_sd = {k: v for k, v in ego_sd.items() if k not in ("vocab", "traj_feat")}
        if "v2" in args.ego_ckpt or "head.7.weight" in ego_sd:
            m_ego = EgoOnlyScorerV2(vocab=vocab, dim=256).to(device)
        else:
            m_ego = EgoOnlyScorer(vocab=vocab, dim=256).to(device)
        m_ego.load_state_dict(ego_sd, strict=False)
        m_ego.eval()

    if args.split == "warmup":
        cpath = "/mnt/cfs/jepa/data/sensor_cache/warmup_cache_hd.npz" if args.hd else "/mnt/cfs/jepa/data/sensor_cache/warmup_cache.npz"
        sensor_npz = np.load(cpath)
        cache_dir = Path("/mnt/cfs/jepa/data/metric_cache_warmup")
        allowed_logs = None
    else:
        cpath = "/mnt/cfs/jepa/data/sensor_cache/navhard_cache_hd.npz" if args.hd else "/mnt/cfs/jepa/data/sensor_cache/navhard_cache.npz"
        sensor_npz = np.load(cpath)
        cache_dir = Path("/mnt/cfs/jepa/data/metric_cache_navhard")
        splits = json.loads(Path("/mnt/cfs/jepa/configs/splits_navhard.json").read_text())
        allowed_logs = set(splits["val_logs"] if args.split == "val" else splits["test_logs"])

    cache_map = {}
    for p in cache_dir.glob("*/*/*/metric_cache.pkl"):
        if allowed_logs is None or p.parents[2].name in allowed_logs:
            cache_map[p.parent.name] = p

    tokens = sensor_npz["token"]
    idx = [i for i, t in enumerate(tokens) if t in cache_map]
    print(f"[eval:{args.split}] Evaluating {len(idx)} scenes...", flush=True)

    ego = torch.from_numpy(sensor_npz["ego"][idx]).float()
    imgs = sensor_npz["imgs"][idx]
    projs = torch.from_numpy(sensor_npz["projs"][idx]).float()
    has_cam = torch.from_numpy(sensor_npz["has_cam"][idx])

    chosen_poses = []
    bs = 64
    for s in range(0, len(idx), bs):
        e_b = ego[s:s+bs].to(device)
        i_b = torch.from_numpy(imgs[s:s+bs].copy()).to(device, dtype=torch.float32) / 255.0
        p_b = projs[s:s+bs].to(device)
        h_b = has_cam[s:s+bs].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred_logits, _ = model(e_b, i_b, p_b, h_b)
        probs = pred_logits.float().sigmoid()
        if m_ego is not None:
            ego_probs = m_ego(e_b).sigmoid()
            mask = (h_b == 0).view(-1, 1, 1)
            probs = torch.where(mask, ego_probs, probs)
        nc, dac, ddc, tlc = probs[:, :, 1], probs[:, :, 2], probs[:, :, 3], probs[:, :, 4]
        ep, ttc, hc = probs[:, :, 5], probs[:, :, 6], probs[:, :, 7]
        comb = (nc**args.pow) * (dac**args.pow) * ddc * tlc * (5.0 * ep + 5.0 * ttc + 2.0 * hc) / 12.0
        best_k = comb.argmax(dim=-1).cpu().numpy()
        for k in best_k:
            chosen_poses.append(vocab[int(k)])

    tasks = [(str(tokens[i]), cache_map[str(tokens[i])], chosen_poses[j]) for j, i in enumerate(idx)]
    with ProcessPoolExecutor(max_workers=48, initializer=_init_pdm) as pool:
        rows = list(pool.map(_score_one, tasks, chunksize=8))

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    print(
        f"[eval:{args.split}] EPDMS={df['pdm_score'].mean()*100:.2f} | "
        f"NC={df['no_at_fault_collisions'].mean():.3f} | DAC={df['drivable_area_compliance'].mean():.3f} | "
        f"DDC={df['driving_direction_compliance'].mean():.3f} | TLC={df['traffic_light_compliance'].mean():.3f} | "
        f"EP={df['ego_progress'].mean():.3f} | TTC={df['time_to_collision_within_bound'].mean():.3f} | "
        f"HC={df['history_comfort'].mean():.3f}",
        flush=True,
    )

if __name__ == "__main__":
    main()
