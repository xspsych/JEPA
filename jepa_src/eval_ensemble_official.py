#!/usr/bin/env python3
"""Official NAVSIM v2.2 evaluation of the final Hydra-BEV HD Ensemble (v2_hd + v4_hd + EgoV2)."""
import argparse, json, os, sys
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

from model_hydra_bev_v2 import HydraBEVPlannerV2
from model_hydra_bev_v4 import HydraBEVPlannerV4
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
def run_split(split, out_csv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = np.load("/mnt/cfs/jepa/configs/vocab_128.npy")

    m2 = HydraBEVPlannerV2(vocab=vocab, dim=256, pretrained=False, img_h=256, img_w=512).to(device)
    m2.load_state_dict(torch.load("/mnt/cfs/jepa/checkpoints/hydra_bev_v2_hd/best.pt", map_location=device, weights_only=False)["model"])
    m2.eval()

    m4 = HydraBEVPlannerV4(vocab=vocab, dim=256, pretrained=False, img_h=256, img_w=512).to(device)
    m4.load_state_dict(torch.load("/mnt/cfs/jepa/checkpoints/hydra_bev_v4_hd/best.pt", map_location=device, weights_only=False)["model"])
    m4.eval()

    m_ego = EgoOnlyScorerV2(vocab=vocab, dim=256).to(device)
    m_ego.load_state_dict(torch.load("/mnt/cfs/jepa/checkpoints/ego_only_v2_best.pt", map_location=device, weights_only=False)["model"])
    m_ego.eval()

    if split == "warmup":
        sensor_npz = np.load("/mnt/cfs/jepa/data/sensor_cache/warmup_cache_hd.npz")
        cache_dir = Path("/mnt/cfs/jepa/data/metric_cache_warmup")
        allowed_logs = None
    else:
        sensor_npz = np.load("/mnt/cfs/jepa/data/sensor_cache/navhard_cache_hd.npz")
        cache_dir = Path("/mnt/cfs/jepa/data/metric_cache_navhard")
        splits = json.loads(Path("/mnt/cfs/jepa/configs/splits_navhard.json").read_text())
        allowed_logs = set(splits["val_logs"] if split == "val" else splits["test_logs"])

    cache_map = {}
    for p in cache_dir.glob("*/*/*/metric_cache.pkl"):
        if allowed_logs is None or p.parent.parent.parent.name in allowed_logs:
            cache_map[p.parent.name] = p

    tokens = [str(t) for t in sensor_npz["token"]]
    keep_idx = [i for i, t in enumerate(tokens) if t in cache_map]
    ego = torch.from_numpy(sensor_npz["ego"][keep_idx]).float().to(device)
    imgs = sensor_npz["imgs"][keep_idx]
    projs = torch.from_numpy(sensor_npz["projs"][keep_idx]).float().to(device)
    hc = torch.from_numpy(sensor_npz["has_cam"][keep_idx]).to(device)

    tasks = []
    for i0 in range(0, len(keep_idx), 16):
        i1 = min(len(keep_idx), i0 + 16)
        ib = torch.from_numpy(imgs[i0:i1].copy()).to(device, dtype=torch.float32) / 255.0
        with torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
            l2, _ = m2(ego[i0:i1], ib, projs[i0:i1], hc[i0:i1])
            l4, _ = m4(ego[i0:i1], ib, projs[i0:i1], hc[i0:i1])
            p_ego = m_ego(ego[i0:i1]).sigmoid()
        p = (0.7 * l2.float() + 0.3 * l4.float()).sigmoid()
        p_ego = p_ego.float()
        nocam = (hc[i0:i1] == 0)
        if nocam.any():
            p[nocam] = p_ego[nocam]
        nc, dac, ddc, tlc = p[:,:,1], p[:,:,2], p[:,:,3], p[:,:,4]
        ep, ttc, hc_ = p[:,:,5], p[:,:,6], p[:,:,7]
        mult = (nc**2.5) * (dac**1.5) * ddc * tlc * (5*ep + 5*ttc + 2*hc_) / 12.0
        sc = 0.7 * mult + 0.3 * p[:,:,0]
        k_best = sc.argmax(dim=-1).cpu().numpy()
        for j, idx in enumerate(range(i0, i1)):
            tok = tokens[keep_idx[idx]]
            tasks.append((tok, cache_map[tok], vocab[int(k_best[j])].astype(np.float64)))

    print(f"[eval:{split}] Evaluating {len(tasks)} scenes...", flush=True)
    with ProcessPoolExecutor(max_workers=64, initializer=_init_pdm) as ex:
        rows = list(ex.map(_score_one, tasks, chunksize=4))
    df = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(
        f"[eval:{split}] EPDMS={df['pdm_score'].mean()*100:.2f} | "
        f"NC={df['no_at_fault_collisions'].mean():.3f} | "
        f"DAC={df['drivable_area_compliance'].mean():.3f} | "
        f"DDC={df['driving_direction_compliance'].mean():.3f} | "
        f"TLC={df['traffic_light_compliance'].mean():.3f} | "
        f"EP={df['ego_progress'].mean():.3f} | "
        f"TTC={df['time_to_collision_within_bound'].mean():.3f} | "
        f"HC={df['history_comfort'].mean():.3f}",
        flush=True,
    )

if __name__ == "__main__":
    run_split("warmup", "/mnt/cfs/jepa/results/eval_final_ens_warmup.csv")
    run_split("test", "/mnt/cfs/jepa/results/eval_final_ens_test.csv")
