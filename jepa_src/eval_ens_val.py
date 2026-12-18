#!/usr/bin/env python3
"""Evaluate current ensemble (v2_hd + v4_hd + v2_sd + v1_sd + ego_v2) on NavHard Val."""
import sys, numpy as np, torch
sys.path.insert(0, "/mnt/cfs/jepa/src")
from model_hydra_bev import HydraBEVPlanner
from model_hydra_bev_v2 import HydraBEVPlannerV2
from model_hydra_bev_v4 import HydraBEVPlannerV4
from train_ego_only_v2 import EgoOnlyScorerV2

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab = np.load("/mnt/cfs/jepa/configs/vocab_128.npy")
s_hd = np.load("/mnt/cfs/jepa/data/sensor_cache/navhard_cache_hd.npz")
s_sd = np.load("/mnt/cfs/jepa/data/sensor_cache/navhard_cache.npz")
vp = np.load("/mnt/cfs/jepa/data/val_pdm_targets_128.npz")

sm_hd = {str(t): i for i, t in enumerate(s_hd["token"])}
sm_sd = {str(t): i for i, t in enumerate(s_sd["token"])}
idx_hd = [sm_hd[str(t)] for t in vp["token"]]
idx_sd = [sm_sd[str(t)] for t in vp["token"]]

ego = torch.from_numpy(s_hd["ego"][idx_hd]).float().to(dev)
imgs_hd = s_hd["imgs"][idx_hd]
imgs_sd = s_sd["imgs"][idx_sd]
projs = torch.from_numpy(s_hd["projs"][idx_hd]).float().to(dev)
hc = torch.from_numpy(s_hd["has_cam"][idx_hd]).to(dev)
tgt = vp["scores"]
cam_mask = (hc.cpu().numpy() == 1)

def pred(cls, path, imgs_cpu, **kw):
    m = cls(vocab=vocab, dim=256, pretrained=False, **kw).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["model"])
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx_hd), 16):
            ib = torch.from_numpy(imgs_cpu[i:i+16].copy()).to(dev, dtype=torch.float32) / 255.0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p, _ = m(ego[i:i+16], ib, projs[i:i+16], hc[i:i+16])
            out.append(p.float().sigmoid().cpu().numpy())
    return np.concatenate(out, 0)

p1 = pred(HydraBEVPlanner, "/mnt/cfs/jepa/checkpoints/hydra_bev_v1_pretrain/best.pt", imgs_sd)
p2 = pred(HydraBEVPlannerV2, "/mnt/cfs/jepa/checkpoints/hydra_bev_v2/best.pt", imgs_sd)
p2_hd = pred(HydraBEVPlannerV2, "/mnt/cfs/jepa/checkpoints/hydra_bev_v2_hd/best.pt", imgs_hd, img_h=256, img_w=512)
p4_hd = pred(HydraBEVPlannerV4, "/mnt/cfs/jepa/checkpoints/hydra_bev_v4_hd/best.pt", imgs_hd, img_h=256, img_w=512)

m_ego = EgoOnlyScorerV2(vocab, dim=256).to(dev)
m_ego.load_state_dict(torch.load("/mnt/cfs/jepa/checkpoints/ego_only_v2_best.pt", map_location=dev, weights_only=False)["model"])
m_ego.eval()
with torch.no_grad():
    p_ego = m_ego(ego).sigmoid().cpu().numpy()

def eval_p(name, p):
    p = p.copy()
    p[~cam_mask] = p_ego[~cam_mask]
    nc, dac, ddc, tlc = p[:,:,1], p[:,:,2], p[:,:,3], p[:,:,4]
    ep, ttc, hc_ = p[:,:,5], p[:,:,6], p[:,:,7]
    for pw in [1.5, 2.0, 2.5]:
        sc = (nc**pw) * (dac**pw) * ddc * tlc * (5*ep + 5*ttc + 2*hc_)/12.0
        k = sc.argmax(1)
        ch = tgt[np.arange(len(k)), k]
        print(f"{name:28s} pow={pw:.1f} | ALL={ch[:,0].mean()*100:.2f} | S1={ch[~cam_mask,0].mean()*100:.2f} | S2={ch[cam_mask,0].mean()*100:.2f} | NC={ch[:,1].mean():.3f} DAC={ch[:,2].mean():.3f} EP={ch[:,5].mean():.3f}")

eval_p("v2_hd + EgoV2", p2_hd)
eval_p("v4_hd + EgoV2", p4_hd)
eval_p("0.6*v2_hd + 0.4*v4_hd", 0.6*p2_hd + 0.4*p4_hd)
eval_p("0.5*v2_hd+0.3*v4_hd+0.2*v2", 0.5*p2_hd + 0.3*p4_hd + 0.2*p2)
eval_p("0.45*v2hd+0.3*v4hd+0.15*v2+0.1*v1", 0.45*p2_hd + 0.30*p4_hd + 0.15*p2 + 0.10*p1)
