"""Pure helper definitions from the research scripts, without dataset readers."""
import numpy as np
import torch
from qinmeng_worldmodel import failure_world as fw


# Extracted from failure70_train.py
MODES=fw.VARIANTS


SEEDS=fw.SEEDS


def weights(data,drives,mode):
    fail=data["failure"].numpy()
    current=fw.world_weights(drives,fail,np.ones(len(fail),bool),0 if mode=="uniform" else .25)
    valid=data["valid"].numpy().copy()
    if mode=="sparse":
        valid[fail,1]=False
        valid[fail,0]=data["original"].numpy()[fail]
    overall=fw.world_weights(drives,fail,valid.any(1),0 if mode=="uniform" else .25)
    ratio=valid/valid.sum(1,keepdims=True).clip(1)
    return current,overall[:,None]*torch.tensor(ratio,dtype=torch.float32)


@torch.inference_mode()
def forecast(nets,obs):
    if set(obs)!={"context","first","x","action"}:
        raise ValueError("Only observed descriptors and candidate actions belong here")
    values={}
    for name,net in nets.items():
        blocks=[]
        for j in range(0,len(obs["x"]),32):
            sl=slice(j,j+32)
            end,now,states=net.reach(*(obs[k][sl] for k in ("context","first","x")))
            terminal=net.extend(end,obs["action"][sl])
            blocks.append((now.sigmoid().numpy(),terminal.sigmoid().numpy(),states.numpy()))
        values[name]=tuple(np.concatenate(v) for v in zip(*blocks,strict=True))
    for m in MODES:
        values[m]=tuple(np.mean(v,0) for v in zip(*(values[f"{m}_{s}"] for s in SEEDS),strict=True))
    return values
