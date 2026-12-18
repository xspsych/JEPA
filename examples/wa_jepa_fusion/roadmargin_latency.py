"""Interleaved visual margin timing on matched Hard windows, including CPU corner queries."""
from itertools import permutations
from pathlib import Path
from time import perf_counter
import roadmargin_bench as bench
from roadmargin_bench import CHANNELS, DINO, OUT, WARMUP, eight, geo, np, read, sha, stats, torch
import roadmargin_issue as rm

ROOT=rm.OUT
DEST=ROOT/"latency.json"


def load():
    rows={}
    pred={}
    for folder in ("","panel"):
        d=read(ROOT/folder/"issued.json")
        prior=rm.BASE/folder
        with np.load(prior/"predicted.npz") as f:
            np.testing.assert_array_equal(f["token"],list(d["rows"]))
            q,r=f["cf_joint"],f["risk"]
            for j,(t,row) in enumerate(d["rows"].items()):
                if row["panel"]=="hard":
                    rows[t]=row
                    pred[t]=(q[j:j+1],r[j:j+1])
    return rows,pred


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    rows,pred=load()
    rng=np.random.default_rng(20261214)
    assert len(rows)==844
    first,second=[[t for t,r in rows.items() if r["stage"]==i] for i in (0,1)]
    assert (len(first),len(second))==(68,776)
    warm=list(rng.choice(first,WARMUP,replace=False))
    test=list(rng.permutation(np.r_[rng.choice([t for t in first if t not in warm],24,replace=False),
                                  rng.choice(second,24,replace=False)]))
    tokens=warm+test
    meta=read(ROOT/"panel.json")
    assert bench.digest(meta["rgb"])==meta["rgb_sha"]
    rgb=np.load(meta["rgb"],mmap_mode="r")
    with rm.verified(ROOT/"panel.npz") as f:
        ix=rm.align(f["token"],tokens)
        def stack(key):
            return np.concatenate((f[key][ix],f["extra_"+key][ix]),1)
        images=torch.from_numpy(rgb[stack("indices")])
        matrices=torch.from_numpy(stack("projection").astype(np.float32))
    with rm.verified(ROOT/"eval_poses.npz") as f:
        corners=f["xy"][rm.align(f["token"],tokens)]
    with rm.verified(ROOT/"panel_predictions.npz") as f:
        reference={k:f[k][rm.align(f["token"],tokens)] for k in rm.VIEWS}
    heads,_=bench.heads_and_reference(read(OUT/"roster.json")["rows"],[0])
    threshold=read(rm.BASE/"locked.json")["cuts"]["cf"]
    arms=("B8_20","C8_20","B8_adaptive","C8_adaptive")
    orders=list(permutations(arms))
    schedule=orders[:WARMUP]+[orders[i] for _ in range(2) for i in rng.permutation(24)]
    assert sha(DINO / "context.json") == read(OUT / "inputs.json")["dino"]
    assert sha(DINO / "context.npz") == read(DINO / "context.json")["meta"]
    with np.load(DINO / "context.npz") as data:
        mean, basis, std = (torch.tensor(data[k], device="cuda") for k in ("mean", "basis", "std"))
    dino, (mu, sigma) = bench.network()
    xy = geo.mesh("cuda")
    coords = (xy / torch.tensor([60., 32.], device="cuda")).permute(2, 0, 1)[None].half()
    zero = xy.new_zeros(1, 1, *geo.SIZE)


    def predict(k, field):
        u = torch.cat([field.half(), coords], 1).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return sum(torch.stack(head(u), 1) for head in heads[k]) / len(heads[k])

    def infer(arm, frames, matrices, adaptive):

        rgb = frames.cuda().permute(0, 3, 1, 2).float() / 255.
        proj = matrices.cuda()[None]

        x = torch.nn.functional.interpolate(rgb, size=(224, 448), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = dino.forward_features((x - mu) / sigma)[:, 5:]
        p = (f.float() - mean) @ basis[:, :CHANNELS] / std[:CHANNELS]
        patches = p.clamp(-7, 7).transpose(1, 2).reshape(1, 32, CHANNELS, 16, 32).half().contiguous().float()
        del x, f, p
        rgb = rgb.contiguous()[None]


        def lift(z, trust, spread):
            return eight.join(*(geo.lift(rgb[:, s], patches[:, s], proj[:, s], xy, z, trust, spread)
                                for s in (slice(None, 16), slice(16, None))))

        z, trust, spread = bench.height(rgb, proj, xy)

        field = lift(z, trust, spread)

        if arm == "C8":
            field = geo.splat(field, xy, z, geo.scales(xy, trust, spread))

        output = predict(arm, field)

        if not adaptive:
            return {arm:output[0,0].cpu().numpy()}
        flat = lift(zero, zero, zero)

        reference = predict("A8", flat)

        return {arm:output[0,0].cpu().numpy(),"A8":reference[0,0].cpu().numpy()}


    trials={k:[] for k in arms}
    for j,(t,order) in enumerate(zip(tokens,schedule,strict=True)):
        row=rows[t]
        paths=np.asarray([row["paths"]])
        history=row["choices"]["history"]["action"]
        joint,risk=pred[t]
        for slot,k in enumerate(order):
            arm,band=k.split("_")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tic=perf_counter()
            grids=infer(arm,images[j],matrices[j],band=="adaptive")
            mid=perf_counter()
            query=rm.ev.Sample(corners[j:j+1],(-4.,-24.),.5,(128,112))
            assert query.inside.all()
            distances={v:query(g[None]) for v,g in grids.items()}
            edge=rm.evidence(distances,arm,band)
            p=rm.fw.propose(paths,joint,risk)
            action=rm.rm.rerank(p.utility,p.eligible,edge.cost,threshold)
            chosen=history or int(action[0])
            end=perf_counter()
            peak=torch.cuda.max_memory_allocated()/bench.MIB
            error=max(float(abs(g-reference[v][j]).max()) for v,g in grids.items())
            assert chosen==row["choices"][k]["action"]
            if j>=WARMUP:
                trials[k].append(dict(token=t,stage=row["stage"],position=slot,action=chosen,
                    total_ms=(end-tic)*1000,vision_ms=(mid-tic)*1000,reorder_ms=(end-mid)*1000,
                    peak_mib=peak,max_sdf_error_m=error))
        if j%12==0:
            print(j,flush=True)
    result={}
    for k,records in trials.items():
        assert sorted(r["position"] for r in records)==sorted(list(range(4))*12)
        result[k]={field:stats([r[field] for r in records]) for field in ("total_ms","vision_ms","reorder_ms")}
        result[k].update({field:max(r[field] for r in records) for field in ("peak_mib","max_sdf_error_m")})
    diff={a+"-vs-"+b:stats([x["total_ms"]-y["total_ms"] for x,y in zip(trials[a],trials[b],strict=True)])
          for a,b in [("C8_20","B8_20"),("C8_adaptive","B8_adaptive"),("B8_adaptive","B8_20"),("C8_adaptive","C8_20")]}
    rm.save(DEST,dict(source=sha(Path(__file__)),issued=sha(ROOT/"signatures.json"),bench=sha(Path(bench.__file__)),
        gpu=torch.cuda.get_device_name(),warmups=WARMUP,seed=20261214,arms=result,paired=diff,trials=trials,
        scope="Single decoded 32-image window and calibration from RAM to CPU action. Includes visual inference, "
              "download, corner lookup, buffer, original cf proposal from cached joint/risk and reranking. "
              "Excludes disk, decoding, LQR, camera calibration and upstream world model. All heads resident."))
    print(result,diff)


if __name__=="__main__":
    run()
