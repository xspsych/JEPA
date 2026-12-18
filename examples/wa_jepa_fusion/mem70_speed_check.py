"""Offline velocity ablation. Keep V2 paths fixed, apply the V1 velocity update without refitting."""
import json
from pathlib import Path
import mem70_v2_identity as compare
from mem70_v2_identity import V1,V2,ROOT,HIST,LABELS,ROSTER,np,sm,sha,read,old

DATA=V2/"speed_check.npz"
META=V2/"speed_check.json"


def replay_filter(obs,time,chains,tracks):
    """Causal forward scan over final chain membership only. Do not rerun data association."""
    result=tracks.copy()
    active=tracks[...,9]==1
    np.testing.assert_array_equal((chains>=0).sum(-1),tracks[...,sm.HITS])
    np.testing.assert_array_equal((chains>=0).any(-1),active)
    owner,slot=np.nonzero(active)
    seq=chains[owner,slot]
    xy=np.zeros((len(seq),2),float)
    velocity=np.zeros_like(xy)
    residual=np.zeros(len(seq),float)
    age=np.zeros(len(seq),float)
    hits=np.zeros(len(seq),int)
    stamps=time.astype(float)
    for j in range(4):
        seen=seq[:,j]>=0
        obs_id=seq[seen,j]
        assert (obs[owner[seen],j,obs_id,9]==1).all()
        if j:
            dt=stamps[owner,j]-stamps[owner,j-1]
            live=hits>0
            assert (dt[live]>0.).all() and (dt[live]<=sm.MAX_MISS_S).all()
            xy[live]+=dt[live,None]*velocity[live]
            age[live]+=dt[live]
        matched=seen&(hits>0)
        if matched.any():
            now=obs[owner[matched],j,seq[matched,j],:2].astype(float)
            delta=now-xy[matched]
            gain=np.where(hits[matched]>1,.38,.70)
            v=velocity[matched]+gain[:,None]*delta/age[matched,None]
            v*=np.minimum(1.,25./np.linalg.norm(v,axis=1).clip(.1))[:,None]
            velocity[matched]=v
            residual[matched]=.5*residual[matched]+.5*np.linalg.norm(delta,axis=1)
        xy[seen]=obs[owner[seen],j,obs_id,:2]
        age[seen]=0.
        hits[seen]+=1
    np.testing.assert_allclose(age,tracks[owner,slot,sm.MISSED],atol=2.e-7,rtol=0.)
    now=seq[:,-1]>=0
    np.testing.assert_array_equal(xy[now],tracks[owner[now],slot[now],:2])
    result[owner,slot,sm.VX:sm.VY+1]=velocity
    result[owner,slot,sm.RESID]=residual
    result[owner[~now],slot[~now],:2]=xy[~now]
    fixed=[i for i in range(2,16) if i not in (sm.VX,sm.VY,sm.RESID)]
    np.testing.assert_array_equal(result[:,:,fixed],tracks[:,:,fixed])
    np.testing.assert_array_equal(result[~active],tracks[~active])
    assert np.isfinite(result).all()
    return result


def inputs():
    files=[Path(sm.__file__),Path(old.__file__),Path(compare.__file__)]
    for f in (HIST,V1/"objects.npz",V1/"cache.npz",V1/"panel.npz",V2/"cache.npz"):
        meta=f.with_suffix(".json")
        assert sha(f)==read(meta)["data"]
        files.extend([f,meta])
    with np.load(V1/"objects.npz",allow_pickle=False) as z:
        tokens,obs,time=z["token"],z["objects"],z["time"]
    with np.load(V1/"cache.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(tokens,z["token"])
        v1=z["tracks"]
    with np.load(V2/"cache.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(tokens,z["token"])
        v2,chains=z["tracks"],z["chains"]
    with np.load(HIST,allow_pickle=False) as a,np.load(V1/"panel.npz",allow_pickle=False) as b:
        np.testing.assert_array_equal(tokens,np.concatenate((a["token"],b["token"])))
        scene=np.concatenate([np.concatenate([x["ego"],x["camera"].reshape(len(x["ego"]),4,192)],2)
                              for x in (a,b)])
    assert len(tokens)==len(set(tokens))==2151 and v1.shape==v2.shape==(2151,16,16)
    assert (np.diff(time,axis=1)>0.).all() and chains.shape==(2151,16,4)
    assert ((chains>=-1)&(chains<16)).all()
    original=np.full_like(chains,-1)
    for i in range(len(tokens)):
        state,paths,_=old.lineage(obs[i],time[i],scene[i])
        np.testing.assert_array_equal(state.tracks.astype(np.float32),v1[i])
        for k,path in enumerate(paths):
            for j,q in path:
                original[i,k,j]=q
    reconstructed=replay_filter(obs,time,original,v1)
    error=float(abs(reconstructed-v1).max())
    np.testing.assert_array_equal(reconstructed,v1)
    mixed=replay_filter(obs,time,chains,v2)
    changed=(mixed!=v2).any(-1)
    checks=dict(verified_v1_windows=len(tokens),v1_max_abs_error=error,
                v2_valid_tracks=int((v2[...,9]>0).sum()),modified_tracks=int(changed.sum()),
                modified_carried_positions=int((mixed[:,:,:2]!=v2[:,:,:2]).any(-1).sum()),
                velocity_changes=int((mixed[:,:,sm.VX:sm.VY+1]!=v2[:,:,sm.VX:sm.VY+1]).any(-1).sum()))
    if not DATA.exists():
        with DATA.open("xb") as f:
            np.savez_compressed(f,token=tokens,tracks=mixed)
    with np.load(DATA,allow_pickle=False) as z:
        assert set(z.files)=={"token","tracks"}
        np.testing.assert_array_equal(tokens,z["token"])
        np.testing.assert_array_equal(mixed,z["tracks"])
    print("verified label-free replay",checks,sha(DATA),flush=True)
    refs={f.relative_to(ROOT).as_posix():sha(f) for f in files}
    return tokens,obs,time,((v1,original),(v2,chains),(mixed,chains)),refs,checks


def summarize(keys,tables,scored,ident,xy,time):
    def pairs(j):
        return compare.velocity_pairs(keys,[tables[0],tables[j]],[scored[0],scored[j]],ident,xy,time)
    base=pairs(1)
    mixed=pairs(2)
    result={}
    for section,entry in base.items():
        assert entry["n"]==mixed[section]["n"]
        report=dict(n=entry["n"])
        for motion,w in entry.items():
            if motion=="n":
                continue
            m=mixed[section][motion]
            assert (w["n"],w["old"],w["zero"])==(m["n"],m["old"],m["zero"])
            report[motion]=dict(n=w["n"],v1=w["old"],v2=w["new"],v2_v1speed=m["new"],zero=w["zero"])
        result[section]=report
    return result,base


def main():
    tokens,obs,time,variants,refs,checks=inputs()
    # No label file is loaded or needed before the state table is finalized.
    n=1149
    tables=[compare.measured(track[:n],chain[:n],obs[:n]) for track,chain in variants]
    assert tables[1].keys()==tables[2].keys()
    assert all(tables[1][k][0]==tables[2][k][0] for k in tables[1])
    assert sha(LABELS)==read(LABELS.with_suffix(".json"))["data"]
    with np.load(LABELS,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["token"],tokens[:n])
        ident,xy=z["ident"],z["xy"]
    scored=[compare.assess(t,ident) for t in tables]
    assert scored[1]==scored[2]
    baseline=read(V2/"identity.json")
    assert baseline["source"]==sha(Path(compare.__file__))
    roster=read(ROSTER)["rows"]
    np.testing.assert_array_equal([r["token"] for r in roster],tokens[:n])
    result={}
    for section in ("test","cal"):
        keys={k for k in tables[0].keys()&tables[1].keys() if roster[k[0]]["split"]==section}
        metrics,base=summarize(keys,tables,scored,ident,xy,time)
        previous=baseline["results"][section]["velocity"]["all"]
        assert all(v==previous[k] for k,v in base.items())
        result[section]=metrics
        for part in ("common_measured","common_correct"):
            for cut in ("all","stationary","moving"):
                w=metrics[part][cut]
                print(section,part,cut,w["n"],[round(w[k]["vector_error_mps"]["mean"],4)
                        for k in ("v1","v2","v2_v1speed","zero")],flush=True)
    audit_files=(ROSTER,V2/"identity.json",LABELS,LABELS.with_suffix(".json"))
    audit_refs={p.relative_to(ROOT).as_posix():sha(p) for p in audit_files}
    assert all(sha(ROOT/key)==value for key,value in refs.items())
    info=dict(data=sha(DATA),source=sha(Path(__file__)),refs=refs,audit_refs=audit_refs,checks=checks,
              shape=list(variants[-1][0].shape),dtype=str(variants[-1][0].dtype),results=result,
              intervention="Same V2 terminal slots, measurement lineage and carried slots. Replace VX, VY, RESID and propagated positions for misses with V1 updates. No refitting or reassociation.",
              order="Same 2151 tokens and track columns as mem70-v2/cache.npz. NPZ uses no labels.",
              evaluation="Shared final raw measurement and identical elapsed time to the latest previous GT match (IoU >= 0.25) as in mem70-v2/identity.json. Vector and scalar errors in m/s.",
              groups="common_measured includes unlinked observations. common_linked, common_checkable and common_correct condition on both trackers. GT stationary <=0.3 m/s, moving >=1.0 m/s, ambiguous otherwise.",
              limits="Retrospective diagnostic on existing frames. Correlated windows and approximate projected identities. Velocity does not feed back into matching or retention in this counterfactual.")
    payload=(json.dumps(info,indent=2,allow_nan=False)+"\n").encode()
    if META.exists():
        assert META.read_bytes()==payload
    else:
        with META.open("xb") as f:
            f.write(payload)


if __name__=="__main__":
    main()
