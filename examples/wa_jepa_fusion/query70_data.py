"""Build the same action inputs as the tree scorer, plus frozen spatial WA patches."""
import hashlib
from pathlib import Path
import numpy as np
import torch
import social70_train as old
from social70_train import OUT as PRIOR, H, V3, read, write, sha, tv
from qinmeng_worldmodel import trajectory_query as tq

OUT=PRIOR.parent/"query70-b"
DIMS=(4,2,16,32,64)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def checked(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def refs():
    names=["PROTOCOL.md","geometry.npz","geometry.json","context.npz","context.json",
        "../social70-v2/locked.json","../social70-v2/models.pkl","../social70-v2/MANIFEST.json",
        "../social70-v2/repeat/locked.json","../social70-v2/control.npz","../social70-v2/panel/control.npz",
        "../horizon70-v1/horizon.npz","../horizon70-v1/locked.json","../value70-v3/labels.json",
        "../../../qinmeng_worldmodel/trajectory_query.py","../../../qinmeng_worldmodel/trajectory_value.py",
        *["../../../examples/wa_jepa_fusion/query70_"+s+".py" for s in ("train","data","geometry","context")],
        *["../../../examples/wa_jepa_fusion/"+s+".py" for s in
          ("value70_train","horizon70_train","horizon70_data","social70_train")]]
    return {n:sha(OUT/n) for n in names}


class VisualBank:
    def __init__(self):
        header=read(OUT/"context.json")
        geo=read(OUT/"geometry.json")
        assert header["code"]==sha(Path(__file__).with_name("query70_context.py"))
        assert geo["code"]==sha(Path(__file__).with_name("query70_geometry.py"))
        assert header["meta"]==sha(OUT/"context.npz") and geo["data"]==sha(OUT/"geometry.npz")
        assert header["data"]==digest(header["path"])
        a=checked(OUT/"context.npz")
        b=checked(OUT/"geometry.npz")
        assert np.array_equal(a["token"],b["token"])
        self.lookup={t:i for i,t in enumerate(a["token"])}
        assert len(self.lookup)==len(a["token"])==2151
        roster=read(V3/"roster.json")["samples"]
        fit={r["token"] for r in roster if r["split"]=="fit"}
        assert set(a["token"][a["fit_index"]])<=fit and len(set(a["fit_index"]))==220
        self.data=np.load(header["path"],mmap_mode="r",allow_pickle=False)
        assert self.data.shape==(2151,*DIMS) and self.data.dtype==np.int8
        self.ratio=torch.tensor(a["scale"]/a["std"],dtype=torch.float32)
        assert torch.isfinite(self.ratio).all() and (self.ratio>0).all()
        self.uv=b["uv"]
        self.mask=b["visible"]
        assert np.isfinite(self.uv).all() and self.uv.min()>=0 and self.uv.max()<=1

    def lookup_batch(self,tokens,device):
        ids=np.array([self.lookup[t] for t in tokens])
        assert len(set(ids))==len(ids)
        data=torch.from_numpy(self.data[ids]).to(device)
        bias=[]
        for start in range(0,len(ids),32):
            ix=ids[start:start+32]
            uv=torch.from_numpy(self.uv[ix]).to(device)
            valid=torch.from_numpy(self.mask[ix]).to(device)
            bias.append(tq.footprint_bias(uv,valid).half())
        return data,torch.cat(bias),self.ratio.to(device)


def env(added=False):
    lock=read(PRIOR/"locked.json")
    assert lock["refs"]==old.files() and lock["model"]==sha(PRIOR/"models.pkl")
    nets,norm=old.restore(H/"horizon.npz",read(H/"locked.json")["stats"])
    if added:
        folder=PRIOR/"panel"
        assert sha(folder/"control.npz")==read(folder/"control.json")["data"]
        assert sha(folder/"context.npz")==read(folder/"vision.json")["context"]
        ctrl=checked(folder/"control.npz")
        z=checked(folder/"context.npz")
        context=dict(zip(z["token"],z["x"],strict=True))
    else:
        ctrl=old.load("control")
        context=old.contexts()
    return context,nets["memory"],norm,{"token":ctrl["token"]},ctrl


def descriptors(d,resources):
    a,b,_=old.common(d,resources)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return a,b.astype(np.float32)


def normalization(a,b):
    stats={}
    for name,v in (("state",a),("tail",b)):
        stats[name+"_center"]=v.mean((0,1),dtype=np.float64).astype(np.float32)
        stats[name+"_scale"]=v.std((0,1),dtype=np.float64).clip(.001).astype(np.float32)
    return stats


class Inputs:
    def __init__(self,features,stats,visual,tokens,device):
        self.device=device
        def normalize(v,key):
            z=(v-stats[key+"_center"])/stats[key+"_scale"]
            return torch.from_numpy(z.clip(-6.,6.).astype(np.float32)).to(device)
        self.state=normalize(features[0],"state")
        self.motion=normalize(features[1],"tail")
        self.raw,self.bias,self.gain=visual.lookup_batch(tokens,device)
        assert len(tokens)==len(self.state)==len(self.motion)==len(self.raw)

    def get(self,i,misalign=False):
        image=self.raw[i].float()*self.gain
        if misalign:
            image=image.roll(image.shape[-2]//2,dims=-2)
        return self.state[i],self.motion[i],image,self.bias[i]
