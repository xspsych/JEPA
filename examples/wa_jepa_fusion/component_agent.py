"""Load the frozen local readout as a NAVSIM planner receiving a single AgentInput."""
import pickle
from pathlib import Path

from component_bank import CameraFeatures, PacketAgent, load, nav, scaled
from component_cohort import DEST, IMAGE_ROOTS, MANIFEST, read
from component_model import FROZEN, OLD, SEALED, WEIGHT_FILE, bank_path, decide
from continual_inputs import RUN, digest, save
from continual_sleep import JOINT
from navhard_qinmeng_data import original_packet
from navhard_score import BASE
from navsim.agents.abstract_agent import AbstractAgent


class ComponentAgent(AbstractAgent):
    def __init__(self):
        sampling=nav.TrajectorySampling(time_horizon=4,interval_length=.5)
        super().__init__(sampling)
        self.engine=PacketAgent(str(BASE/"upstream/configs/wa_jepa_navsim_epdms.yaml"),
            checkpoint_path=str(BASE/"model_state_dict.pt"),trajectory_sampling=sampling,
            config_overrides=["model.vjepa2_ckpt=null","model.require_pretrained=false"])
        self.last_action=None

    def name(self):
        return "qinmeng_component_selector_v1"

    def get_sensor_config(self):
        return self.engine.get_sensor_config()

    def initialize(self):
        frozen=read(FROZEN)
        old=read(OLD)
        if (digest(WEIGHT_FILE)!=frozen["weights"] or digest(OLD)!=frozen["sources"]["old"]
                or digest(JOINT/"frozen.json")!=old["observer_package"]
                or digest(Path(self.engine.checkpoint_path))!=read(RUN/"full-encode.json")["checkpoint"]["checkpoint_sha256"]):
            raise ValueError("Frozen component planner dependencies changed")
        nav.torch.set_num_threads(4)
        nav.torch.backends.cuda.matmul.allow_tf32=nav.torch.backends.cudnn.allow_tf32=True
        self.engine.initialize()
        self.engine.observer=scaled(load(),nav.np.asarray(read(JOINT/"frozen.json")["arms"]["dream"]["sensor_factors"]))
        self.engine.camera=CameraFeatures()
        self.models=pickle.loads(WEIGHT_FILE.read_bytes())
        self.old=old["models"]["dream"]

    def compute_trajectory(self,agent_input):
        bank=self.engine.actions(agent_input)
        self.last_action=decide(bank,self.models,self.old,nav.np)["actions"]["component"]
        return nav.Trajectory(nav.np.asarray(bank["paths"][self.last_action],dtype=nav.np.float32),self._trajectory_sampling)


def audit():
    # Choose the first occurrence of each served action family, independently of its score.
    rows=read(SEALED)["rows"]
    examples={}
    for r in read(MANIFEST)["holdout"]:
        examples.setdefault(rows[r["token"]]["actions"]["component"],r)
    agent=ComponentAgent()
    agent.initialize()
    cases={}
    for action,r in examples.items():
        frames=pickle.loads(Path(r["file"]).read_bytes())
        packet=original_packet(frames,r["frame"],agent.get_sensor_config(),IMAGE_ROOTS)
        actual=agent.compute_trajectory(packet)
        expected=read(bank_path(r))["paths"][action]
        error=float(abs(actual.poses-nav.np.asarray(expected)).max())
        if agent.last_action!=action or error>1e-5:
            raise ValueError("Cold planner differs from prospective choice")
        cases[r["token"]]=dict(action=action,max_error=error)
    save(DEST/"cold-entry.json",dict(weights=digest(WEIGHT_FILE),sealed_actions=digest(SEALED),examples=cases))
    print("Cold NAVSIM entry verified",cases,flush=True)


if __name__=="__main__":
    audit()
