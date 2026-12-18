"""Official NAVSIM AbstractAgent wrapper for HydraBEVPlanner."""
from pathlib import Path
import cv2
import numpy as np
import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory

from model_hydra_bev import HydraBEVPlanner

CAM_H, CAM_W = 128, 256


class HydraBEVAgent(AbstractAgent):
    def __init__(self, checkpoint_path: str, vocab_path: str = "/mnt/cfs/jepa/configs/vocab_128.npy", device: str = "cuda"):
        super().__init__(trajectory_sampling=TrajectorySampling(num_poses=8, interval_length=0.5))
        self._ckpt_path = checkpoint_path
        self._vocab = np.load(vocab_path)
        self._device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._model = None

    def name(self) -> str:
        return "HydraBEVAgent"

    def get_sensor_config(self) -> SensorConfig:
        scfg = SensorConfig.build_all_sensors()
        scfg.lidar_pc = False
        return scfg

    def initialize(self) -> None:
        ckpt = torch.load(self._ckpt_path, map_location=self._device, weights_only=False)
        dim = ckpt.get("args", {}).get("dim", 256)
        self._model = HydraBEVPlanner(vocab=self._vocab, dim=dim, pretrained=False).to(self._device)
        self._model.load_state_dict(ckpt["model"], strict=True)
        self._model.eval()

    @torch.no_grad()
    def compute_trajectory(self, agent_input: AgentInput) -> Trajectory:
        if self._model is None:
            self.initialize()

        ego = np.zeros((1, 4, 11), dtype=np.float32)
        for i, e in enumerate(agent_input.ego_statuses[:4]):
            ego[0, i, 0:3] = e.ego_pose
            ego[0, i, 3:5] = e.ego_velocity
            ego[0, i, 5:7] = e.ego_acceleration
            ego[0, i, 7:11] = e.driving_command

        imgs = np.zeros((1, 5, 3, CAM_H, CAM_W), dtype=np.float32)
        projs = np.zeros((1, 4, 3, 4), dtype=np.float32)
        has_cam = 0

        if agent_input.cameras and agent_input.cameras[-1].cam_f0.image is not None:
            has_cam = 1
            c_now = agent_input.cameras[-1]
            c_prev = agent_input.cameras[-2] if len(agent_input.cameras) >= 2 else c_now
            views = [c_now.cam_f0, c_now.cam_l0, c_now.cam_r0, c_now.cam_b0]
            for vi, v in enumerate(views):
                imgs[0, vi] = cv2.resize(v.image, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) / 255.0
                K = v.intrinsics.astype(np.float32)
                R = v.sensor2lidar_rotation.astype(np.float32)
                t = v.sensor2lidar_translation.astype(np.float32)
                Rt = np.zeros((3, 4), dtype=np.float32)
                Rt[:, :3] = R.T
                Rt[:, 3] = -R.T @ t
                projs[0, vi] = K @ Rt
            imgs[0, 4] = cv2.resize(c_prev.cam_f0.image, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) / 255.0

        ego_t = torch.from_numpy(ego).to(self._device)
        imgs_t = torch.from_numpy(imgs).to(self._device)
        projs_t = torch.from_numpy(projs).to(self._device)
        has_cam_t = torch.tensor([has_cam], dtype=torch.uint8, device=self._device)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self._device.type == "cuda")):
            pred_logits, _ = self._model(ego_t, imgs_t, projs_t, has_cam_t)
        probs = pred_logits.float().sigmoid()[0]
        nc, dac, ddc, tlc = probs[:, 1], probs[:, 2], probs[:, 3], probs[:, 4]
        ep, ttc, hc = probs[:, 5], probs[:, 6], probs[:, 7]
        epdms_hat = nc * dac * ddc * tlc * (5.0 * ep + 5.0 * ttc + 2.0 * hc) / 12.0
        comb = 0.5 * probs[:, 0] + 0.5 * epdms_hat
        best_k = int(comb.argmax().item())
        return Trajectory(self._vocab[best_k], self._trajectory_sampling)
