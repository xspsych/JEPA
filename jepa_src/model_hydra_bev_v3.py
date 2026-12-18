"""Hydra-BEV-JEPA v3: ConvNeXt-Tiny + Spatial Temporal BEV + Trajectory-Aligned Sampling + Ego Bypass."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


class ConvNeXtBackbone(nn.Module):
    """ConvNeXt-Tiny FPN outputting /8 feature map (16x32) for 128x256 input."""
    def __init__(self, out_dim=256, pretrained=True):
        super().__init__()
        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        m = tv_models.convnext_tiny(weights=weights)
        # features[0..1]: /4 (96), [2..3]: /8 (192), [4..5]: /16 (384), [6..7]: /32 (768)
        self.s1 = nn.Sequential(m.features[0], m.features[1])
        self.s2 = nn.Sequential(m.features[2], m.features[3])
        self.s3 = nn.Sequential(m.features[4], m.features[5])
        self.s4 = nn.Sequential(m.features[6], m.features[7])
        self.proj = nn.Sequential(
            nn.Conv2d(192 + 384 + 768, out_dim, 1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        f1 = self.s1(x)
        f2 = self.s2(f1)   # (B*V, 192, 16, 32)
        f3 = self.s3(f2)   # (B*V, 384, 8, 16)
        f4 = self.s4(f3)   # (B*V, 768, 4, 8)
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f4_up = F.interpolate(f4, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return self.proj(torch.cat([f2, f3_up, f4_up], dim=1))


class GeometryBEVLiftV3(nn.Module):
    def __init__(self, feat_dim=256, bev_h=32, bev_w=32, img_h=128.0, img_w=256.0, orig_h=1080.0, orig_w=1920.0):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.sx = img_w / orig_w
        self.sy = img_h / orig_h
        xs = torch.linspace(47.0, -15.0, bev_h)
        ys = torch.linspace(31.0, -31.0, bev_w)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        pts = [torch.stack([gx, gy, torch.full_like(gx, z), torch.ones_like(gx)], dim=-1) for z in (-0.2, 0.5, 1.5)]
        self.register_buffer("grid_pts", torch.stack(pts, dim=0).reshape(-1, 4), persistent=False)
        # Input: 3 height planes (3*C) + 1 temporal F0 diff plane (C) = 4*C
        self.fuse = nn.Sequential(
            nn.Conv2d(feat_dim * 4, feat_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(feat_dim, feat_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.SiLU(inplace=True),
        )

    def _project(self, cam_feats, projs):
        B, V, C, Hc, Wc = cam_feats.shape
        pts = self.grid_pts.t().unsqueeze(0).unsqueeze(0).expand(B, V, -1, -1)
        uvw = torch.matmul(projs, pts)
        z = uvw[:, :, 2:3, :]
        valid = z > 0.5
        u = (uvw[:, :, 0:1, :] / z.clamp(min=0.5)) * self.sx
        v = (uvw[:, :, 1:2, :] / z.clamp(min=0.5)) * self.sy
        u_norm = 2.0 * (u / 255.0) - 1.0
        v_norm = 2.0 * (v / 127.0) - 1.0
        in_bounds = valid & (u_norm >= -1.0) & (u_norm <= 1.0) & (v_norm >= -1.0) & (v_norm <= 1.0)
        grid = torch.stack([u_norm, v_norm], dim=-1).squeeze(2).reshape(B * V, 3, self.bev_h * self.bev_w, 2)
        sampled = F.grid_sample(
            cam_feats.reshape(B * V, C, Hc, Wc), grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        mask = in_bounds.reshape(B * V, 1, 3, self.bev_h * self.bev_w).float()
        sampled = (sampled * mask).reshape(B, V, C, 3, self.bev_h, self.bev_w)
        weight = mask.reshape(B, V, 1, 3, self.bev_h, self.bev_w).sum(dim=1).clamp(min=1.0)
        return sampled.sum(dim=1) / weight  # (B, C, 3, H, W)

    def forward(self, cam_now, f0_prev, projs):
        bev_3z = self._project(cam_now, projs)  # (B, C, 3, H, W)
        # Spatial temporal difference for front camera at z=0.5m (plane 1)
        f0_now_bev = self._project(cam_now[:, 0:1], projs[:, 0:1])[:, :, 1]
        f0_prev_bev = self._project(f0_prev.unsqueeze(1), projs[:, 0:1])[:, :, 1]
        temp_diff = f0_now_bev - f0_prev_bev  # (B, C, H, W)
        B, C, _, H, W = bev_3z.shape
        return self.fuse(torch.cat([bev_3z.reshape(B, C * 3, H, W), temp_diff], dim=1))


class HydraBEVPlannerV3(nn.Module):
    def __init__(self, vocab, dim=256, pretrained=True):
        super().__init__()
        self.register_buffer("vocab", torch.as_tensor(vocab, dtype=torch.float32))
        xy = self.vocab[:, :, :2]
        yaw = self.vocab[:, :, 2]
        nx, ny = -torch.sin(yaw), torch.cos(yaw)
        offsets = []
        for lat in (-1.2, 0.0, 1.2):
            px = xy[:, :, 0] + lat * nx
            py = xy[:, :, 1] + lat * ny
            u_g = (-py / 32.0).clamp(-1.0, 1.0)
            v_g = ((16.0 - px) / 32.0).clamp(-1.0, 1.0)
            offsets.append(torch.stack([u_g, v_g], dim=-1))
        self.register_buffer("traj_grid", torch.cat(offsets, dim=1), persistent=False)

        self.vision = ConvNeXtBackbone(out_dim=dim, pretrained=pretrained)
        self.bev_lift = GeometryBEVLiftV3(feat_dim=dim, bev_h=32, bev_w=32)

        self.ego_gru = nn.GRU(11, dim // 2, num_layers=2, batch_first=True)
        self.ego_proj = nn.Sequential(nn.Linear(dim // 2, dim), nn.LayerNorm(dim), nn.SiLU())

        # Dedicated Ego-Only Trajectory Scorer (clean bypass for has_cam=0 & residual for has_cam=1)
        self.ego_traj_head = nn.Sequential(
            nn.Linear(dim + 24, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(dim, 8),
        )

        self.bev_pos = nn.Parameter(torch.randn(1, dim, 32, 32) * 0.02)
        self.bev_down = nn.Sequential(
            nn.Conv2d(dim, dim, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
        )
        self.bev_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=8, dim_feedforward=dim * 4, dropout=0.1, batch_first=True, norm_first=True),
            num_layers=2,
        )

        self.bev_head = nn.Sequential(
            nn.ConvTranspose2d(dim, dim // 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim // 2, 3, 3, padding=1),
        )

        self.local_compress = nn.Conv2d(dim, dim // 4, 1, bias=False)
        self.local_traj_mlp = nn.Sequential(
            nn.Linear(8 * (dim // 4 + 3) + 24, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.traj_dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=dim, nhead=8, dim_feedforward=dim * 4, dropout=0.1, batch_first=True, norm_first=True),
            num_layers=2,
        )
        self.score_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(dim, 8),
        )

    def forward(self, ego, imgs, projs, has_cam=None):
        B = ego.shape[0]
        K = self.vocab.shape[0]
        _, h_n = self.ego_gru(ego)
        ego_vec = self.ego_proj(h_n[-1])  # (B, dim)

        traj_raw = self.vocab.reshape(1, K, 24).expand(B, -1, -1)
        ego_in = torch.cat([ego_vec.unsqueeze(1).expand(-1, K, -1), traj_raw], dim=-1)
        ego_logits = self.ego_traj_head(ego_in)  # (B, K, 8)

        mean = torch.tensor([0.485, 0.456, 0.406], device=imgs.device).view(1, 1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=imgs.device).view(1, 1, 3, 1, 1)
        x = (imgs - mean) / std
        feats = self.vision(x.reshape(B * 5, 3, 128, 256)).reshape(B, 5, -1, 16, 32)

        cam_now = feats[:, :4]
        f0_prev = feats[:, 4]
        bev_32 = self.bev_lift(cam_now, f0_prev, projs) + self.bev_pos
        bev_logits = self.bev_head(bev_32)

        bev_16 = self.bev_down(bev_32).flatten(2).transpose(1, 2)
        memory = self.bev_enc(torch.cat([ego_vec.unsqueeze(1), bev_16], dim=1))

        bev_small = torch.cat([self.local_compress(bev_32), F.avg_pool2d(bev_logits.sigmoid(), 2)], dim=1)
        grid = self.traj_grid.unsqueeze(0).expand(B, -1, -1, -1)
        sampled = F.grid_sample(bev_small, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        sampled = sampled.reshape(B, -1, K, 3, 8).mean(dim=3).permute(0, 2, 3, 1).reshape(B, K, -1)

        q = self.local_traj_mlp(torch.cat([sampled, traj_raw], dim=-1))
        q_out = self.traj_dec(q, memory)
        vis_logits = self.score_head(q_out) + 0.3 * ego_logits

        if has_cam is not None:
            m = has_cam.view(B, 1, 1).float()
            pred_logits = m * vis_logits + (1.0 - m) * ego_logits
        else:
            pred_logits = vis_logits
        return pred_logits, bev_logits
