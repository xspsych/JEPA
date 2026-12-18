"""Within-packet QinMeng two-innovation adaptation using the complete WA-JEPA context."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from navsim.common.dataclasses import AgentInput, Trajectory
from eval.navsim_agent import WorldModelNavsimAgent
from navhard_camera_entry import CameraHistoryAgent
from scene_state import GaussianModel, State, camera_basis
from scene_two_innovations import TwoLagFilter
from scene_two_lag_stability import stabilized
from policy import fit_model


def load_filter(root):
    base=root/"scene-state-v1"
    first=root/"scene-innovation-v1/version.json"
    second=root/"scene-two-innovation-v1/version.json"
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    v0,v1,v2=[json.loads(p.read_bytes()) for p in (base/"version.json",first,second)]
    if (sha(base/"parameters.npz")!=v0["parameters_sha256"] or sha(base/"version.json")!=v1["base_version_sha256"]
            or sha(first)!=v2["parent"]):
        raise ValueError("Frozen QinMeng filter identity mismatch")
    with np.load(base/"parameters.npz") as data:
        model=GaussianModel(State(data["center"],data["driving_center"]),data["decay"],data["process"],data["sensor"])
    return stabilized(TwoLagFilter(model,np.asarray(v1["feedback"]),np.asarray(v2["second_feedback"])))[0]


def view_calibration(camera):
    return dict(cam_intrinsic=camera.intrinsics,sensor2lidar_rotation=camera.sensor2lidar_rotation,
                sensor2lidar_translation=camera.sensor2lidar_translation)


def rank_features(paths,prior,prior_pose,velocity,risk,actors):
    angle=prior_pose[2]
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    overlap=prior[1:,:2]@rotation.T+prior_pose[:2]
    mismatch=np.linalg.norm(paths[:,:7,:2]-overlap[None],axis=-1)
    xyz=np.pad(paths,((0,0),(1,0),(0,0)))
    speeds=2*np.linalg.norm(np.diff(xyz[:,:,:2],axis=1),axis=2)
    step_acc=2*np.diff(speeds,axis=1)
    yaw=np.unwrap(xyz[:,:,2],axis=1)
    return np.column_stack((mismatch.mean(1),mismatch[:,0],mismatch[:,-1],
            np.abs(speeds[:,0]-np.linalg.norm(velocity)),np.abs(step_acc).mean(1),
            np.abs(np.diff(step_acc,axis=1)).mean(1),np.abs(np.diff(yaw,n=2,axis=1)).mean(1),
            risk.any(2).sum(1), actors.any(2).sum(1),
            np.linalg.norm(paths[:,:,:2]-paths[0:1,:,:2],axis=-1).mean(1)))


def fit_selector(rows):
    xs,ys,ws=[],[],[]
    for row in rows:
        x=np.array(row["features"])
        loss=np.asarray(row["training_loss"])
        xs.append(x-x[0])
        ys.append(loss[0]-loss)
        ws.append(np.full(len(x),1/len(x)))
    return fit_model(xs,ys,ws)


def choose(bank,ranker):
    x=np.asarray(bank["features"])
    scores=np.clip((x-x[0])/np.asarray(ranker["scale"]),-6,6)@np.asarray(ranker["coef"])
    scores=np.where(bank["allowed"],scores,-np.inf)
    return int(np.argmax(scores))


def dynamics_surprise(model, dynamics, commands):
    """Whiten the latest four driving innovations with the same filter used on the full scene."""
    a,q,r=(v[-4:] for v in (model.base.decay,model.base.process,model.base.sensor))
    b,c=model.feedback[-4:],model.second[-4:]
    center=model.base.center.drive[-4:]
    previous_cmd=None
    for obs,command in zip(dynamics,commands,strict=True):
        if command!=previous_cmd:
            mean=np.asarray(obs,dtype=float)
            recent=older=np.zeros(4)
            variance=r.copy()
            value=0.
        else:
            predicted=center+a*(mean-center)+b*recent+c*older
            prior=a*a*variance+q
            older,recent=recent,np.asarray(obs)-predicted
            gain=prior/(prior+r)
            mean=predicted+gain*recent
            variance=(1-gain)*prior
            value=float(np.sqrt(np.mean(recent**2/(prior+r))))
        previous_cmd=command
    return value


class QinMengAdaptiveAgent(CameraHistoryAgent):
    def __init__(self, qinmeng_root, selector_path=None, surprise_path=None, **kwargs):
        super().__init__(**kwargs)
        self.filter=load_filter(Path(qinmeng_root))
        self.ranker=json.loads(Path(selector_path).read_bytes())["model"] if selector_path else None
        self.surprise_limit=json.loads(Path(surprise_path).read_bytes())["limit"] if surprise_path else None

    def name(self):
        return "qinmeng_within_window_state"

    def encoded(self,packet,indices):
        from scene_io import encode_context
        short=AgentInput(*[[getattr(packet,k)[i] for i in indices] for k in ("ego_statuses","cameras","lidars")])
        builder=self.get_feature_builders()[0]
        features={k:v.unsqueeze(0).to(self._device) for k,v in builder.compute_features(short).items()}
        context=encode_context(self.model,features)
        drive=np.r_[features["history_trajectory"][0].cpu().numpy().ravel(),features["ego_status"][0,4:].cpu().numpy()]
        return State(camera_basis(context.astype(float)),drive.astype(float)),features

    def decode(self,belief,features,seed):
        net=self.model
        context=torch.as_tensor(camera_basis(belief.mean.scene),device=self._device,dtype=torch.float32).reshape(1,-1,512)
        drive=torch.as_tensor(belief.mean.drive,device=self._device,dtype=torch.float32)
        inputs=dict(features,history_trajectory=drive[:12].reshape(1,4,3),
                    ego_status=torch.cat([features["ego_status"][0,:4],drive[12:]])[None],
                    ego_speed=drive[12:14].norm()[None])
        original_seed=net.flow_inference_seed
        try:
            net.flow_inference_seed=seed
            with patch.object(net,"_encode_scene_context",return_value=context):
                return net.predict_trajectory(inputs)[0].float().cpu().numpy()
        finally:
            net.flow_inference_seed=original_seed

    @torch.inference_mode()
    def bank(self,packet,base,road_path,*,training_probes=False):
        previous_cmd=None
        for step in range(4):
            indices=[max(0,j) for j in range(step-3,step+1)]
            measurement,features=self.encoded(packet,indices)
            cmd=int(features["navigation_command"].item())
            if previous_cmd!=cmd:
                belief=self.filter.start(measurement)
                depth=0
            else:
                belief=self.filter.observe(belief,measurement)
                depth+=1
            if step==2:
                prior=self.decode(belief,features,1)
            previous_cmd=cmd
        corrected=[self.decode(belief,features,s) for s in (1,2,3,4)]
        cur=packet.ego_statuses[-1]
        previous_pose=np.asarray(packet.ego_statuses[-2].ego_pose)
        cam=packet.cameras[-1].cam_f0
        options=[base,road_path,*corrected]
        if training_probes:
            options.extend(p for _,p in self.road.alternatives(base,float(np.linalg.norm(cur.ego_velocity))))
        paths=np.asarray(options,dtype=np.float32)
        executed=self.road.executed(paths,cur.ego_velocity,cur.ego_acceleration)
        risks,seen,actors=self.road.risk(executed,self.road.semantics.logits(cam.image),cam.image.shape,view_calibration(cam))
        feats=rank_features(paths,prior,previous_pose,cur.ego_velocity,risks,actors)
        allowed=[True,True]
        for risk,view,actor in zip(risks[2:],seen[2:],actors[2:],strict=True):
            allowed.append(bool(risk.any(1).sum()<=risks[1].any(1).sum() and view[risks[0]].all()
                                and not (actor & ~actors[1]).any()))
        mean=belief.mean
        return dict(paths=paths.tolist(),features=feats.tolist(),allowed=allowed,depth=depth,
                    scene_shape=list(mean.scene.shape),posterior_scene_rms=float(np.sqrt(np.mean((mean.scene-measurement.scene)**2))),
                    posterior_drive_l2=float(np.linalg.norm(mean.drive-measurement.drive)),
                    prior=prior.tolist(), posterior_seed1_xy_change=float(np.linalg.norm(paths[2,:,:2]-paths[0,:,:2],axis=1).mean()))

    @torch.inference_mode()
    def compute_trajectory(self,agent_input:AgentInput)->Trajectory:
        if self.ranker is None:
            raise ValueError("Missing frozen navtrain selector")
        base=WorldModelNavsimAgent.compute_trajectory(self,agent_input)
        cam,ego=agent_input.cameras[-1].cam_f0,agent_input.ego_statuses[-1]
        road,action=self.road.select(base.poses,cam.image,view_calibration(cam),ego.ego_velocity,ego.ego_acceleration)
        dynamics=[np.r_[e.ego_velocity,e.ego_acceleration] for e in agent_input.ego_statuses]
        commands=[int(np.argmax(e.driving_command)) for e in agent_input.ego_statuses]
        surprise=dynamics_surprise(self.filter,dynamics,commands)
        if action=="base" and surprise<=self.surprise_limit:
            return base
        bank=self.bank(agent_input,base.poses,road)
        return Trajectory(np.asarray(bank["paths"][choose(bank,self.ranker)],dtype=np.float32),base.trajectory_sampling)
