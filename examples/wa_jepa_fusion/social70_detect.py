"""Freeze local SSDLite detections for the four permitted WA history images per camera."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import inspect
import hashlib
import time

import horizon70_context as hc
from horizon70_context import CAMS, LAB, read, sha, save, write, torch, np, cv2
from value70_history import local_poses
import torchvision
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import nms

OUT=LAB/"social70-v2"
WEIGHT=LAB/"neighbor-instance-v1/ssdlite320.pth"
SSD_SHA="a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
CLASSES=(3,4,6,8)
MIN=.20
NMS=.45
BATCH=48


def pose(f,synthetic):
    if synthetic:
        d=f["ego_status"]
        assert d["in_global_frame"]
        return d["ego_pose"]
    q=np.asarray(f["ego2global_rotation"],float)
    w,x,y,z=q/np.linalg.norm(q)
    yaw=np.arctan2(2*(w*z-x*y),1-2*(y*y+z*z))
    return [*f["ego2global_translation"][:2],yaw]


def bind():
    train=read(hc.SRC/"roster.json")["samples"]
    ev=read(hc.ISSUE)["rows"]
    # Reuse the exact frozen WA token->(file, cutoff) binding, before image resizing.
    source=inspect.getclosurevars(hc.bind(train,ev)).nonlocals["info"]
    with np.load(hc.OUT/"context.npz",allow_pickle=False) as z:
        assert list(source)==z["token"].tolist() and len(source)==1857
    images={}
    packets=[]
    for t,(file,i) in source.items():
        synthetic=i is None
        if synthetic:
            with file.open("rb") as src:
                raw=hc.SceneReader(src).load()
            assert raw["scene_metadata"]["num_history_frames"]==4
            history=raw["frames"][:4]
        else:
            assert i>=3
            history=hc.seq(file)[i-3:i+1]
        assert len(history)==4 and history[-1]["token"]==t
        times=np.array([int(f["timestamp"]) for f in history],dtype=np.int64)
        assert np.all(np.diff(times)>0)
        poses=local_poses(np.stack([pose(f,synthetic) for f in history]).astype(float))
        frames=[]
        for f in history:
            row=[]
            for c in CAMS:
                if synthetic:
                    cam=f["camera_dict"][c.lower()]
                    path=hc.LOCAL/"data/synthetic-sensors"/cam["data_path"]
                else:
                    cam=f["cams"][c]
                    path=hc.resolve(cam["data_path"])
                k=images.setdefault(path,len(images))
                row.append((k,cam["cam_intrinsic"],cam["sensor2lidar_rotation"],cam["sensor2lidar_translation"]))
            frames.append(row)
        packets.append((t,(times-times[-1])*1.e-6,poses,frames))
    return list(images),packets


def decode(file):
    data=file.read_bytes()
    image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    h,w=image.shape[:2]
    return cv2.resize(image,(320,320),interpolation=cv2.INTER_AREA),(h,w),hashlib.sha256(data).digest()


def color(image,box):
    left,top,right,bottom=box
    dx,dy=.15*(right-left),.15*(bottom-top)
    x,y=min(319,int((left+dx)*320)),min(319,int((top+dy)*320))
    patch=image[y:max(y+1,int((bottom-dy)*320)),x:max(x+1,int((right-dx)*320))]
    sampled=patch[::max(1,patch.shape[0]//12),::max(1,patch.shape[1]//12)].reshape(-1,3)
    counts=np.bincount((sampled//32+np.array([0,8,16])).ravel(),minlength=24)
    return counts/counts.sum()


@torch.inference_mode()
def forward(net,bgr):
    # Equivalent fixed-size SSDLite input transform. Decode the 4 vehicle classes jointly.
    x=torch.from_numpy(np.stack(bgr)).cuda().flip(-1).permute(0,3,1,2).float()/255.
    x=(x-.5)/.5
    feats=list(net.backbone(x).values())
    head=net.head(feats)
    anchors=net.anchor_generator(ImageList(x,[(320,320)]*len(x)),feats)
    scores,kinds=head["cls_logits"].softmax(-1)[...,list(CLASSES)].max(-1)
    # Carry scores on the GPU until each image has at most 250 candidate boxes.
    top,idx=scores.topk(250,dim=1)
    label=torch.as_tensor(CLASSES,device=x.device)[kinds.gather(1,idx)]
    reg=head["bbox_regression"].gather(1,idx[...,None].expand(-1,-1,4)).reshape(-1,4)
    base=anchors[0][idx].reshape(-1,4)
    boxes=net.box_coder.decode_single(reg,base).clamp_(0,320).reshape(len(x),-1,4)
    output=torch.cat([boxes/320.,top[...,None],label[...,None]],-1).cpu()
    result=[]
    for image,v in zip(bgr,output,strict=True):
        valid=v[v[:,4]>=MIN]
        keep=nms(valid[:,:4],valid[:,4],NMS)
        rows=[]
        for row in valid[keep].numpy():
            if min(row[2]-row[0],row[3]-row[1])>0:
                rows.append(np.r_[row,color(image,row[:4])])
        result.append(np.asarray(rows,np.float32).reshape(-1,30))
    return result


def detect(paths):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
    assert sha(WEIGHT)==SSD_SHA
    net=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None)
    net.load_state_dict(torch.load(WEIGHT,map_location="cpu",weights_only=True))
    net.cuda().eval()
    assert net.transform.image_mean==[.5]*3 and net.transform.image_std==[.5]*3
    result=[]
    size=[]
    digest=hashlib.sha256()
    clock=time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        futures={}
        for i in range(0,len(paths),BATCH):
            for j in range(i,min(i+2*BATCH,len(paths))):
                if j not in futures:
                    futures[j]=pool.submit(decode,paths[j])
            chunk=[futures.pop(j).result() for j in range(i,min(i+BATCH,len(paths)))]
            bgr,shapes,hashes=zip(*chunk,strict=True)
            result.extend(forward(net,bgr))
            size.extend(shapes)
            digest.update(b"".join(hashes))
            if i in (0,BATCH*4) or i%(BATCH*40)==0 or len(result)==len(paths):
                print("SSD",len(result),len(paths),round(time.monotonic()-clock,2),flush=True)
    offsets=np.r_[0,np.cumsum([len(x) for x in result])]
    matrix=np.vstack(result)
    write(OUT/"detect-images.npz",path=np.array([str(p) for p in paths]),shape=np.array(size),
          offsets=offsets,records=matrix,input_digest=digest.hexdigest(),weight=SSD_SHA,
          detector=detector_digest())
    del net
    torch.cuda.empty_cache()
    print("saved images",len(paths),"detections",len(matrix),flush=True)


def detector_digest():
    data=str((CLASSES,MIN,NMS,BATCH,torch.__version__,torchvision.__version__,cv2.__version__))
    return hashlib.sha256((data+"".join(inspect.getsource(f) for f in (decode,color,forward,detect))).encode()).hexdigest()


def hash_frame(path):
    return hashlib.sha256(path.read_bytes()).digest()


def project(records,shape,view,pose):
    """Ground intersection of bottom midpoint, expressed at the current rear axle."""
    if not len(records):
        return
    _,K,R,origin=view
    h,w=shape
    c,s=np.cos(pose[2]),np.sin(pose[2])
    rotation=np.array([[c,s],[-s,c]])
    left,top,right,bottom=records[:,:4].astype(float).T
    center=(left+right)*.5
    rays=np.stack([w*center,h*bottom,np.ones_like(center)])
    directions=R@np.linalg.solve(K,rays)
    for j,row in enumerate(records):
        d=directions[:,j]
        if d[2]>=-1.e-5:
            continue
        foot=origin[:2]-d[:2]*(origin[2]/d[2])
        distance=np.linalg.norm(foot)
        if distance>65.:
            continue
        # These are visibility flags only. Do not silently replace a foot with a scale-based center.
        blocked=((bottom>bottom[j]+.01)&(top<bottom[j])&(left<center[j])&(right>center[j])).any()
        clipped=bottom[j]>=.985 or left[j]<.006 or right[j]>.994
        nominal={3:1.55,4:1.4,6:3.,8:3.}[int(row[5])]
        depth=K[1,1]*nominal/max(1.,(bottom[j]-top[j])*h)
        scale=distance/max(1.,np.linalg.norm(origin[:2]+depth*d[:2]))
        edge=bool(clipped or blocked or scale<.5 or scale>2.)
        yield foot@rotation+pose[:2],edge,row


def aggregate(paths,packets,verify):
    cache=OUT/"detect-images.npz"
    with np.load(cache,allow_pickle=False) as z:
        assert z["path"].tolist()==list(map(str,paths))
        assert z["weight"].item()==SSD_SHA==sha(WEIGHT)
        assert z["detector"].item()==detector_digest()
        shape,offset,records=z["shape"],z["offsets"],z["records"]
        digest=z["input_digest"].item()
    if verify:
        with ThreadPoolExecutor(6) as pool:
            assert hashlib.sha256(b"".join(pool.map(hash_frame,paths))).hexdigest()==digest
    assert np.all(np.diff(offset)>=0) and offset[-1]==len(records)
    assert np.isfinite(records).all() and np.isin(records[:,5],CLASSES).all()
    offsets=[]
    hits=[]
    for _,_,poses,frames in packets:
        bounds=[len(hits)]
        for frame,p in zip(frames,poses,strict=True):
            for c,view in enumerate(frame):
                k=view[0]
                raw=records[offset[k]:offset[k+1]]
                for foot,edge,row in project(raw,shape[k],view,p):
                    hits.append((foot,edge,c,row))
            bounds.append(len(hits))
        offsets.append(bounds)
    xy,edge,cam,matrix=zip(*hits,strict=True)
    values=np.stack(matrix)
    tensors=dict(token=np.asarray([p[0] for p in packets]),poses=np.stack([p[2] for p in packets]),
                 times=np.stack([p[1] for p in packets]),offsets=np.array(offsets,dtype=np.int64),
                 xy=np.stack(xy).astype(np.float32),edge=np.asarray(edge,bool),cam=np.asarray(cam,np.int8),
                 box=values[:,:4],score=values[:,4],kind=values[:,5].astype(np.int8),color=values[:,6:])
    assert np.isfinite(tensors["poses"]).all() and np.isfinite(tensors["xy"]).all()
    assert np.all(tensors["poses"][:,3]==0.) and np.all(tensors["times"][:,3]==0.)
    assert np.all(tensors["offsets"][1:,0]==tensors["offsets"][:-1,-1])
    assert (np.diff(tensors["offsets"],axis=1)>=0).all() and tensors["offsets"][-1,-1]==len(hits)
    np.testing.assert_allclose(tensors["color"].sum(1),1.,atol=1.e-6)
    path=OUT/"detect.npz"
    write(path,**tensors)
    meta=dict(data=sha(path),code=sha(Path(__file__)),weight=SSD_SHA,cache=sha(cache),images=digest,
              source=dict(train=sha(hc.SRC/"roster.json"),eval=sha(hc.ISSUE),binding=sha(Path(hc.__file__)),
                          context=sha(hc.OUT/"context.npz"),pose=sha(Path(__file__).with_name("value70_history.py"))),
              windows=len(packets),unique_images=len(paths),detections=len(records),projected=len(hits),
              cameras=CAMS,classes={"3":"car","4":"motorcycle","6":"bus","8":"truck"},
              min_score=MIN,nms=NMS,range_m=65.,edge=int(sum(edge)),torch=str(torch.__version__),
              torchvision=torchvision.__version__,cv2=cv2.__version__,
              coordinate="Contact point in latest ego frame, x forward, y left. Flat ground pinhole.",
              box="Normalized left top right bottom",color="24 bins BGR central 70 percent",
              offsets="Each row gives 5 global slice boundaries, chronological within token.")
    save(OUT/"detect.json",meta)
    print("projected",len(hits),"detections",int(sum(edge)),"uncertain",meta["data"],flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths,packets=bind()
    print("windows",len(packets),"unique images",len(paths),flush=True)
    existing=(OUT/"detect-images.npz").exists()
    if not existing:
        detect(paths)
    aggregate(paths,packets,existing)


if __name__=="__main__":
    main()
