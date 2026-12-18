"""Camera-only road-edge selection after a WA-JEPA trajectory, independently per AgentInput."""
import hashlib
from pathlib import Path
import pickle

import numpy as np
import torch
from eval.navsim_agent import WorldModelNavsimAgent
from navsim.common.dataclasses import AgentInput, Trajectory
from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from threadpoolctl import threadpool_limits
from navhard_semantic_road import MODEL_SHA256, RoadSemantics


class CameraRoadPlanner:
    def __init__(self, segmentation_path, readout_path, readout_sha256):
        if hashlib.sha256(Path(segmentation_path).read_bytes()).hexdigest()!=MODEL_SHA256:
            raise ValueError("Unexpected segmentation weights")
        blob = Path(readout_path).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=readout_sha256:
            raise ValueError("Unexpected navtrain road readout")
        self.semantics = RoadSemantics(segmentation_path)
        self.readout = pickle.loads(blob)
        self.car = get_pacifica_parameters()
        self.ticks = TrajectorySampling(num_poses=40,interval_length=.1)
        self.sampling = TrajectorySampling(num_poses=8,interval_length=.5)
        self.sim = PDMSimulator(self.ticks)

    def risk(self, poses, logits, shape, calibration):
        # Four corners at half-second times in the current local rear-axle frame.
        c = self.car
        body = np.array([c.front_length+1j*c.width/2,c.front_length-1j*c.width/2,
                         -c.rear_length+1j*c.width/2,-c.rear_length-1j*c.width/2])
        center = poses[...,0]+1j*poses[...,1]
        pts = center[...,None]+np.exp(1j*poses[...,2,None])*body
        xy = np.column_stack((pts.real.ravel(),pts.imag.ravel()))
        visible,features = self.semantics.features(logits,shape,calibration,xy)
        road_risk = np.zeros(len(xy))
        actor_risk = np.zeros(len(xy), dtype=bool)
        support = (xy[:,0]>=5) & (xy[:,0]<=41) & (np.abs(xy[:,1])<=4)
        use = visible & support
        if np.any(use):
            with threadpool_limits(limits=1,user_api="openmp"):
                road_risk[use] = self.readout.predict_proba(features[support[visible]])[:,1]
        # Cityscapes person/rider/vehicle classes on the visible ray.
        actor_risk[visible] = features[:,2+11:].sum(axis=1) >= .5
        return (road_risk>=.90).reshape(pts.shape),use.reshape(pts.shape),actor_risk.reshape(pts.shape)

    def executed(self, paths, velocity, acceleration):
        start = EgoState.build_from_rear_axle(StateSE2(0.,0.,0.),StateVector2D(*velocity),
                StateVector2D(*acceleration),0.,TimePoint(0),self.car)
        samples = [get_trajectory_as_array(transform_trajectory(Trajectory(p,self.sampling),start),
                   self.ticks,start.time_point) for p in paths]
        return self.sim.simulate_proposals(np.stack(samples),start)[:,5::5,:3]

    def alternatives(self, path, speed):
        poses = np.vstack((np.zeros(3),path))
        ds = np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1)
        length = max(ds.sum(),2*self.car.length)
        u = ds.cumsum()/length
        ramp = u**3*(10-15*u+6*u**2)
        slope = 30*u**2*(1-u)**2/length
        yaw = np.unwrap(poses[:,2])
        curvature = np.divide(np.diff(yaw),ds,out=np.zeros_like(ds),where=ds>1e-6)
        normal = np.column_stack((-np.sin(yaw[1:]),np.cos(yaw[1:])))
        for scale in (.125,-.125,.25,-.25,.5,-.5):
            shift = self.car.width*scale
            forward = 1-shift*ramp*curvature
            if np.all(forward>0):
                curve = path.astype(float).copy()
                curve[:,:2] += shift*ramp[:,None]*normal
                heading = yaw[1:]+np.arctan2(shift*slope,forward)
                curve[:,2] = np.arctan2(np.sin(heading),np.cos(heading))
                yield f"lateral_{scale:g}",curve.astype(path.dtype)
        if speed>=1:
            clock = np.arange(9)*.5
            q = np.minimum(clock[1:],speed/2)
            poses[:,2] = yaw
            curve = np.column_stack([np.interp(q-q*q/speed,clock,col) for col in poses.T])
            curve[:,2] = np.arctan2(np.sin(curve[:,2]),np.cos(curve[:,2]))
            yield "yield",curve.astype(path.dtype)

    def select(self,path,rgb,calibration,velocity,acceleration):
        logits = self.semantics.logits(rgb)
        args = logits,rgb.shape,calibration
        base = self.executed([path],velocity,acceleration)
        risks,_,actors = self.risk(base,*args)
        flagged = risks[0]
        active = flagged.any(axis=1)
        if not np.any(active[1:] & active[:-1]):
            return path,"base"
        options = list(self.alternatives(path,float(np.linalg.norm(velocity))))
        if options:
            predicted = self.executed([p for _,p in options],velocity,acceleration)
            risk,seen,actor = self.risk(predicted,*args)
            for i,(label,p) in enumerate(options):
                if (not risk[i].any() and seen[i][flagged].all() and not (actor[i] & ~actors[0]).any()):
                    return p,label
        return path,"base"


class QinMengSemanticAgent(WorldModelNavsimAgent):
    def __init__(self,segmentation_path,readout_path,readout_sha256,**kwargs):
        super().__init__(**kwargs)
        self.road = CameraRoadPlanner(segmentation_path,readout_path,readout_sha256)

    def initialize(self):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        super().initialize()

    def name(self):
        return "qinmeng_wa_jepa_camera_road"

    def compute_trajectory(self,agent_input:AgentInput)->Trajectory:
        initial = super().compute_trajectory(agent_input)
        camera = agent_input.cameras[-1].cam_f0
        ego = agent_input.ego_statuses[-1]
        calibration = dict(sensor2lidar_rotation=camera.sensor2lidar_rotation,
                           sensor2lidar_translation=camera.sensor2lidar_translation,cam_intrinsic=camera.intrinsics)
        chosen,_ = self.road.select(initial.poses,camera.image,calibration,ego.ego_velocity,ego.ego_acceleration)
        return Trajectory(chosen,initial.trajectory_sampling)
