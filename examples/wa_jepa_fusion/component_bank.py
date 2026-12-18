"""Issue a common six-action bank using only the official four-frame agent packet."""
import hashlib
import pickle
from pathlib import Path

from component_cohort import DEST, IMAGE_ROOTS, MANIFEST, read
from continual_inputs import RUN, digest, save
from navhard_score import BASE, native

nav = native()
from eval.navsim_agent import WorldModelNavsimAgent
from continual_policy import CameraFeatures, features
from continual_observer import load
from continual_sleep import JOINT, alternatives, scaled
from navhard_qinmeng_agent import QinMengAdaptiveAgent, view_calibration
from navhard_qinmeng_data import original_packet

np = nav.np


class PacketAgent(WorldModelNavsimAgent):
    encoded = QinMengAdaptiveAgent.encoded
    decode = QinMengAdaptiveAgent.decode

    @nav.torch.inference_mode()
    def actions(self, packet):
        if len(packet.ego_statuses) != 4 or len(packet.cameras) != 4:
            raise ValueError("Expected the official four-frame packet")
        raw = self.compute_trajectory(packet).poses
        command = None
        for step in range(4):
            y, context = self.encoded(packet, [max(0,j) for j in range(step-3,step+1)])
            next_command = int(context["navigation_command"].item())
            belief = self.observer.start(y) if next_command != command else self.observer.observe(belief,y)
            if step == 2:
                prior = self.decode(belief,context,1)
            command = next_command
        paths = np.asarray(alternatives(raw,True),dtype=np.float32)
        paths[-1] = self.decode(belief,context,1)
        cur = packet.ego_statuses[-1]
        cam = packet.cameras[-1].cam_f0
        dynamics = np.r_[cur.ego_velocity,cur.ego_acceleration]
        road, objects, extra, allowed, xyz = self.camera.from_image(paths,dynamics,cam.image,view_calibration(cam))
        original = features(paths,packet.ego_statuses[-2].ego_pose,cur.ego_velocity,road,objects,extra,prior)
        xy = np.pad(xyz[:,:,:2],((0,0),(1,0),(0,0)))
        vel = np.diff(xy,axis=1)*2
        accel = np.diff(vel,axis=1)*2
        jerk = np.diff(accel,axis=1)*2
        extended = np.column_stack((original,xyz[:,[1,3,7]].reshape(len(paths),-1),
            np.abs(accel).max(axis=1),np.abs(jerk).max(axis=1),
            road[:,:4].mean(axis=(1,2)),road[:,4:].mean(axis=(1,2)),
            objects[:,:4].mean(axis=(1,2)),objects[:,4:].mean(axis=(1,2))))
        shared = np.r_[dynamics, cur.driving_command]
        x = np.column_stack((extended,extended-extended[0],np.tile(shared,(len(paths),1)),np.eye(len(paths))))
        if not np.isfinite(x).all() or not np.isfinite(paths).all() or not allowed[0]:
            raise ValueError("Invalid policy bank")
        return dict(paths=paths.tolist(),old=original.tolist(),x=x.tolist(),allowed=allowed.tolist())


def run():
    manifest = read(MANIFEST)
    model = BASE/"model_state_dict.pt"
    ckpt = digest(model)
    if ckpt != read(RUN/"full-encode.json")["checkpoint"]["checkpoint_sha256"]:
        raise ValueError("Public checkpoint differs")
    scripts = Path(__file__).parent
    hashes = [ckpt,digest(MANIFEST),digest(JOINT/"frozen.json"),digest(RUN/"common-observer.json")]
    hashes += [digest(scripts/f) for f in ("component_bank.py","continual_policy.py","continual_sleep.py","navhard_qinmeng_agent.py")]
    identity = hashlib.sha256("".join(hashes).encode()).hexdigest()
    nav.torch.set_num_threads(4)
    nav.torch.backends.cuda.matmul.allow_tf32 = nav.torch.backends.cudnn.allow_tf32 = True
    agent = PacketAgent(str(BASE/"upstream/configs/wa_jepa_navsim_epdms.yaml"), checkpoint_path=str(model),
        config_overrides=["model.vjepa2_ckpt=null","model.require_pretrained=false"],
        trajectory_sampling=nav.TrajectorySampling(time_horizon=4,interval_length=.5))
    agent.initialize()
    agent.observer = scaled(load(),np.asarray(read(JOINT/"frozen.json")["arms"]["dream"]["sensor_factors"]))
    agent.camera = CameraFeatures()
    prev_file = None
    for split in ("train","holdout"):
        for k,r in enumerate(manifest[split],1):
            file = DEST/"bank"/(r["token"]+".json")
            if file.exists():
                if read(file)["identity"] != identity:
                    raise ValueError("Inconsistent cached bank")
                continue
            if r["file"] != prev_file:
                source = Path(r["file"])
                if digest(source) != manifest["metadata_sha256"][r["file"]]:
                    raise ValueError("Source identity changed")
                frames = pickle.loads(source.read_bytes())
                prev_file = r["file"]
            i = r["frame"]
            if (frames[i]["token"],frames[i]["timestamp"]) != (r["token"],r["cutoff"]):
                raise ValueError("Mismatched packet origin")
            packet = original_packet(frames,i,agent.get_sensor_config(),IMAGE_ROOTS)
            save(file,dict(token=r["token"],identity=identity,**agent.actions(packet)))
            if k%10==0 or k==1 or k==len(manifest[split]):
                print(split,k,len(manifest[split]),flush=True)


if __name__=="__main__":
    run()
