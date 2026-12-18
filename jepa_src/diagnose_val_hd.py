#!/usr/bin/env python3
import sys, numpy as np, torch
sys.path.insert(0, "/mnt/cfs/jepa/src")
from model_hydra_bev import HydraBEVPlanner
from model_hydra_bev_v2 import HydraBEVPlannerV2
from train_ego_only import EgoOnlyScorer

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
imgs_hd_cpu = s_hd["imgs"][idx_hd]
imgs_sd_cpu = s_sd["imgs"][idx_sd]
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
        for i in range(0, len(idx_hd), 64):
            ib = torch.from_numpy(imgs_cpu[i:i+64].copy()).to(dev, dtype=torch.float32) / 255.0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p, _ = m(ego[i:i+64], ib, projs[i:i+64], hc[i:i+64])
            out.append(p.float().sigmoid().cpu().numpy())
    return np.concatenate(out, 0)

p1 = pred(HydraBEVPlanner, "/mnt/cfs/jepa/checkpoints/hydra_bev_v1_pretrain/best.pt", imgs_sd_cpu)
p2 = pred(HydraBEVPlannerV2, "/mnt/cfs/jepa/checkpoints/hydra_bev_v2/best.pt", imgs_sd_cpu)
p2_hd = pred(HydraBEVPlannerV2, "/mnt/cfs/jepa/checkpoints/hydra_bev_v2_hd/best.pt", imgs_hd_cpu, img_h=256, img_w=512)

m_ego = EgoOnlyScorer(vocab, dim=256).to(dev)
m_ego.load_state_dict(torch.load("/mnt/cfs/jepa/checkpoints/ego_only_best.pt", map_location=dev, weights_only=False)["model"])
m_ego.eval()
with torch.no_grad():
    p_ego = m_ego(ego).sigmoid().cpu().numpy()

def eval_p(name, p, use_ego_s1=False):
    if use_ego_s1:
        p = p.copy()
        p[~cam_mask] = p_ego[~cam_mask]
    nc, dac, ddc, tlc = p[:,:,1], p[:,:,2], p[:,:,3], p[:,:,4]
    ep, ttc, hc_ = p[:,:,5], p[:,:,6], p[:,:,7]
    for pw in [1.0, 2.0, 3.0]:
        sc = (nc**pw) * (dac**pw) * ddc * tlc * (5*ep + 5*ttc + 2*hc_)/12.0
        k = sc.argmax(1)
        ch = tgt[np.arange(len(k)), k]
        print(f"{name:22s} pow={pw:.0f} | ALL={ch[:,0].mean()*100:.2f} | S1={ch[~cam_mask,0].mean()*100:.2f} | S2={ch[cam_mask,0].mean()*100:.2f} | NC={ch[:,1].mean():.3f} DAC={ch[:,2].mean():.3f} EP={ch[:,5].mean():.3f}")

eval_p("v2_hd", p2_hd, use_ego_s1=False)
eval_p("v2_hd+EgoS1", p2_hd, use_ego_s1=True)
ens = 0.50 * p2_hd + 0.25 * p2 + 0.25 * p1
eval_p("Ens(hd+v2+v1)+EgoS1", ens, use_ego_s1=True)
