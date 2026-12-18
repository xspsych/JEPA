"""Hydra-BEV-JEPA Planner: Multi-View Geometry-Aware BEV + Temporal Ego + Trajectory Vocabulary Scorer."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


class MultiViewBackbone(nn.Module):
    """Shared ResNet-34 encoder for 5 camera views (F0, L0, R0, B0 at t=0, F0 at t=-0.5s)."""
    def __init__(self, out_dim=256, pretrained=True):
        super().__init__()
        weights = tv_models.ResNet34_Weights.DEFAULT if pretrained else None
        resnet = tv_models.resnet34(weights=weights)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1  # 64, /4
        self.layer2 = resnet.layer2  # 128, /8
        self.layer3 = resnet.layer3  # 256, /16
        self.layer4 = resnet.layer4  # 512, /32
        self.proj = nn.Sequential(
            nn.Conv2d(512 + 256, out_dim, 1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        # x: (B*V, 3, 128, 256)
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        f3 = self.layer3(x)  # (B*V, 256, 8, 16)
        f4 = self.layer4(f3)  # (B*V, 512, 4, 8)
        f4_up = F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        return self.proj(torch.cat([f3, f4_up], dim=1))  # (B*V, out_dim, 8, 16)


class GeometryBEVLift(nn.Module):
    """Project 3D BEV grid (x in [-16, 48], y in [-32, 32]) into 4 calibrated camera feature maps."""
    def __init__(self, feat_dim=256, bev_h=16, bev_w=16, img_h=128.0, img_w=256.0, orig_h=1080.0, orig_w=1920.0):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.sx = img_w / orig_w
        self.sy = img_h / orig_h
        # BEV grid centers matching build_sensor_cache.py:
        # row 0..bev_h-1 -> x from 46 down to -14; col 0..bev_w-1 -> y from 30 down to -30
        xs = torch.linspace(46.0, -14.0, bev_h)
        ys = torch.linspace(30.0, -30.0, bev_w)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        # Sample 2 height planes z=0.0m and z=1.2m
        pts = []
        for z in (0.0, 1.2):
            pts.append(torch.stack([gx, gy, torch.full_like(gx, z), torch.ones_like(gx)], dim=-1))
        # (2, bev_h, bev_w, 4) -> (bev_h*bev_w*2, 4)
        self.register_buffer("grid_pts", torch.stack(pts, dim=0).reshape(-1, 4), persistent=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(feat_dim * 2, feat_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(feat_dim, feat_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, cam_feats, projs):
        # cam_feats: (B, 4, C, Hc, Wc) for F0, L0, R0, B0
        # projs: (B, 4, 3, 4) in original 1920x1080 pixel coords
        B, V, C, Hc, Wc = cam_feats.shape
        pts = self.grid_pts.t().unsqueeze(0).unsqueeze(0).expand(B, V, -1, -1)  # (B, V, 4, N)
        uvw = torch.matmul(projs, pts)  # (B, V, 3, N)
        z = uvw[:, :, 2:3, :]  # (B, V, 1, N)
        valid = z > 0.5
        u = (uvw[:, :, 0:1, :] / z.clamp(min=0.5)) * self.sx
        v = (uvw[:, :, 1:2, :] / z.clamp(min=0.5)) * self.sy
        # Normalize to [-1, 1] for grid_sample
        u_norm = 2.0 * (u / 255.0) - 1.0
        v_norm = 2.0 * (v / 127.0) - 1.0
        in_bounds = valid & (u_norm >= -1.0) & (u_norm <= 1.0) & (v_norm >= -1.0) & (v_norm <= 1.0)
        grid = torch.stack([u_norm, v_norm], dim=-1).squeeze(2)  # (B, V, N, 2)
        grid = grid.reshape(B * V, 2, self.bev_h * self.bev_w, 2)
        sampled = F.grid_sample(
            cam_feats.reshape(B * V, C, Hc, Wc),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )  # (B*V, C, 2, H*W)
        mask = in_bounds.reshape(B * V, 1, 2, self.bev_h * self.bev_w).float()
        sampled = (sampled * mask).reshape(B, V, C, 2, self.bev_h, self.bev_w)
        weight = mask.reshape(B, V, 1, 2, self.bev_h, self.bev_w).sum(dim=1).clamp(min=1.0)
        bev_2z = sampled.sum(dim=1) / weight  # (B, C, 2, H, W)
        bev = bev_2z.reshape(B, C * 2, self.bev_h, self.bev_w)
        return self.fuse(bev)  # (B, C, H, W)


class HydraBEVPlanner(nn.Module):
    def __init__(self, vocab, dim=256, pretrained=True):
        super().__init__()
        self.register_buffer("vocab", torch.as_tensor(vocab, dtype=torch.float32))  # (K, 8, 3)
        self.vision = MultiViewBackbone(out_dim=dim, pretrained=pretrained)
        self.bev_lift = GeometryBEVLift(feat_dim=dim, bev_h=16, bev_w=16)

        # Ego history encoder: (B, 4, 11) -> (B, dim)
        self.ego_gru = nn.GRU(11, dim // 2, num_layers=2, batch_first=True)
        self.ego_proj = nn.Sequential(nn.Linear(dim // 2, dim), nn.LayerNorm(dim), nn.SiLU())

        # Temporal F0 delta fusion into BEV
        self.temp_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.SiLU())
        self.bev_pos = nn.Parameter(torch.randn(1, dim, 16, 16) * 0.02)
        self.bev_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=8, dim_feedforward=dim * 4, dropout=0.1, batch_first=True, norm_first=True),
            num_layers=2,
        )

        # Auxiliary BEV segmentation head: (B, dim, 16, 16) -> (B, 3, 64, 64)
        self.bev_head = nn.Sequential(
            nn.ConvTranspose2d(dim, dim // 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(dim // 2),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(dim // 2, dim // 4, 4, stride=2, padding=1),
            nn.BatchNorm2d(dim // 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim // 4, 3, 3, padding=1),
        )

        # Trajectory vocabulary query encoder: (K, 24) -> (K, dim)
        self.traj_enc = nn.Sequential(
            nn.Linear(24, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.traj_dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=dim, nhead=8, dim_feedforward=dim * 4, dropout=0.1, batch_first=True, norm_first=True),
            num_layers=2,
        )
        # Predict 8 PDM targets: [pdm_score, nc, dac, ddc, tlc, ep, ttc, hc]
        self.score_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(dim, 8),
        )

    def forward(self, ego, imgs, projs, has_cam=None):
        # ego: (B, 4, 11), imgs: (B, 5, 3, 128, 256) float in [0, 1], projs: (B, 4, 3, 4)
        B = ego.shape[0]
        mean = torch.tensor([0.485, 0.456, 0.406], device=imgs.device).view(1, 1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=imgs.device).view(1, 1, 3, 1, 1)
        x = (imgs - mean) / std
        feats = self.vision(x.reshape(B * 5, 3, 128, 256)).reshape(B, 5, -1, 8, 16)

        cam_now = feats[:, :4]
        f0_diff = (feats[:, 0] - feats[:, 4]).mean(dim=(-2, -1))  # (B, dim)
        if has_cam is not None:
            m = has_cam.view(B, 1, 1, 1, 1).float()
            cam_now = cam_now * m
            f0_diff = f0_diff * has_cam.view(B, 1).float()

        bev = self.bev_lift(cam_now, projs) + self.bev_pos  # (B, dim, 16, 16)
        bev_tokens = bev.flatten(2).transpose(1, 2)  # (B, 256, dim)

        _, h_n = self.ego_gru(ego)
        ego_tok = self.ego_proj(h_n[-1]).unsqueeze(1)  # (B, 1, dim)
        temp_tok = self.temp_proj(f0_diff).unsqueeze(1)  # (B, 1, dim)

        memory = self.bev_enc(torch.cat([ego_tok, temp_tok, bev_tokens], dim=1))  # (B, 258, dim)
        bev_logits = self.bev_head(memory[:, 2:].transpose(1, 2).reshape(B, -1, 16, 16))

        q = self.traj_enc(self.vocab.reshape(self.vocab.shape[0], 24)).unsqueeze(0).expand(B, -1, -1)
        q_out = self.traj_dec(q, memory)
        pred_logits = self.score_head(q_out)  # (B, K, 8)
        return pred_logits, bev_logits
