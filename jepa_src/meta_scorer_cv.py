#!/usr/bin/env python3
"""6-fold log-grouped CV for score calibration & meta-scoring on NavHard Val."""
import json, sys, numpy as np, torch
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
sys.path.insert(0, "/mnt/cfs/jepa/src")
from model_hydra_bev_v2 import HydraBEVPlannerV2
from model_hydra_bev_v4 import HydraBEVPlannerV4
from train_ego_only_v2 import EgoOnlyScorerV2

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab = np.load("/mnt/cfs/jepa/configs/vocab_128.npy")
s_hd = np.load("/mnt/cfs/jepa/data/sensor_cache/navhard_cache_hd.npz")
vp = np.load("/mnt/cfs/jepa/data/val_pdm_targets_128.npz")
sm_hd = {str(t): i for i, t in enumerate(s_hd["token"])}
idx_hd = [sm_hd[str(t)] for t in vp["token"]]

ego = torch.from_numpy(s_hd["ego"][idx_hd]).float().to(dev)
imgs_hd = s_hd["imgs"][idx_hd]
projs = torch.from_numpy(s_hd["projs"][idx_hd]).float().to(dev)
hc = torch.from_numpy(s_hd["has_cam"][idx_hd]).to(dev)
tgt = vp["scores"]
cam_mask = (hc.cpu().numpy() == 1)

# Get log_name for each val token for strict log-grouped CV
splits = json.loads(Path("/mnt/cfs/jepa/configs/splits_navhard.json").read_text())
val_logs = sorted(splits["val_logs"])
tok_to_log = {}
for p in Path("/mnt/cfs/jepa/data/metric_cache_navhard").glob("*/*/*/metric_cache.pkl"):
    log_n = p.parent.parent.parent.name
    if log_n in splits["val_logs"]:
        tok_to_log[p.parent.name] = log_n
logs = np.array([tok_to_log.get(str(t), "unknown") for t in vp["token"]])

def pred_logits(cls, path, **kw):
    m = cls(vocab=vocab, dim=256, pretrained=False, **kw).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["model"])
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx_hd), 16):
            ib = torch.from_numpy(imgs_hd[i:i+16].copy()).to(dev, dtype=torch.float32) / 255.0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p, _ = m(ego[i:i+16], ib, projs[i:i+16], hc[i:i+16])
            out.append(p.float().cpu().numpy())
    return np.concatenate(out, 0)

l2 = pred_logits(HydraBEVPlannerV2, "/mnt/cfs/jepa/checkpoints/hydra_bev_v2_hd/best.pt", img_h=256, img_w=512)
l4 = pred_logits(HydraBEVPlannerV4, "/mnt/cfs/jepa/checkpoints/hydra_bev_v4_hd/best.pt", img_h=256, img_w=512)
p2 = 1.0 / (1.0 + np.exp(-l2))
p4 = 1.0 / (1.0 + np.exp(-l4))

m_ego = EgoOnlyScorerV2(vocab, dim=256).to(dev)
m_ego.load_state_dict(torch.load("/mnt/cfs/jepa/checkpoints/ego_only_v2_best.pt", map_location=dev, weights_only=False)["model"])
m_ego.eval()
with torch.no_grad():
    p_ego = m_ego(ego).sigmoid().cpu().numpy()

# 1. Arithmetic vs Geometric (logit) ensemble + direct EPDMS blend
for mode in ["prob", "logit"]:
    best = (0, "")
    for w2 in [0.5, 0.6, 0.7]:
        p = w2 * p2 + (1 - w2) * p4 if mode == "prob" else 1.0 / (1.0 + np.exp(-(w2 * l2 + (1 - w2) * l4)))
        p[~cam_mask] = p_ego[~cam_mask]
        nc, dac, ddc, tlc = p[:,:,1], p[:,:,2], p[:,:,3], p[:,:,4]
        ep, ttc, hc_ = p[:,:,5], p[:,:,6], p[:,:,7]
        for pw_nc in [1.5, 2.0, 2.5]:
            for pw_dac in [1.5, 2.0, 2.5]:
                for w_ep in [0.0, 0.15, 0.3]:
                    mult = (nc**pw_nc) * (dac**pw_dac) * ddc * tlc * (5*ep + 5*ttc + 2*hc_)/12.0
                    sc = (1 - w_ep) * mult + w_ep * p[:,:,0]
                    k = sc.argmax(1)
                    s = tgt[np.arange(len(k)), k, 0].mean() * 100
                    if s > best[0]:
                        best = (s, f"{mode} w2={w2} nc={pw_nc} dac={pw_dac} wep={w_ep} | S1={tgt[~cam_mask, k[~cam_mask], 0].mean()*100:.2f} S2={tgt[cam_mask, k[cam_mask], 0].mean()*100:.2f}")
    print(f"Best {mode}: {best[0]:.2f} | {best[1]}")

# 2. 6-fold log-grouped CV Ridge on S2 (cam_mask)
s2_idx = np.where(cam_mask)[0]
s2_logs = logs[s2_idx]
uniq_logs = sorted(set(s2_logs))
N, K, _ = p2.shape
# Features: p2 (8), p4 (8), mult2, mult4, p2*p4 safety
m2 = (p2[:,:,1]**2)*(p2[:,:,2]**2)*p2[:,:,3]*p2[:,:,4]*(5*p2[:,:,5]+5*p2[:,:,6]+2*p2[:,:,7])/12.0
m4 = (p4[:,:,1]**2)*(p4[:,:,2]**2)*p4[:,:,3]*p4[:,:,4]*(5*p4[:,:,5]+5*p4[:,:,6]+2*p4[:,:,7])/12.0
X_all = np.concatenate([p2, p4, m2[:,:,None], m4[:,:,None]], axis=-1)  # (N, K, 18)

oof_pred = np.zeros((len(s2_idx), K))
for fold_i in range(0, len(uniq_logs), 2):
    val_l = set(uniq_logs[fold_i:fold_i+2])
    va_m = np.isin(s2_logs, list(val_l))
    tr_m = ~va_m
    X_tr = X_all[s2_idx[tr_m]].reshape(-1, 18)
    y_tr = tgt[s2_idx[tr_m], :, 0].reshape(-1)
    reg = Ridge(alpha=10.0).fit(X_tr, y_tr)
    oof_pred[va_m] = reg.predict(X_all[s2_idx[va_m]].reshape(-1, 18)).reshape(-1, K)

k_oof = oof_pred.argmax(1)
s2_ridge = tgt[s2_idx, k_oof, 0].mean() * 100
# Blend Ridge OOF with mult
for a in [0.0, 0.2, 0.4, 0.6, 1.0]:
    ens_m = 0.6 * m2[s2_idx] + 0.4 * m4[s2_idx]
    sc = (1 - a) * ens_m + a * oof_pred
    k = sc.argmax(1)
    print(f"6-fold Log-CV Ridge blend a={a:.1f} -> S2={tgt[s2_idx, k, 0].mean()*100:.2f}")
