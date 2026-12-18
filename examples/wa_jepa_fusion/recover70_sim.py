"""Generate identical sensor-independent actions on both stages, score using the frozen runtime."""
import sys,time,pickle,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from target70_sim import ns,initialize,sha,read,LAB,HARD,DEST as OLD,checksum,fetch
sys.path.insert(0,str(LAB.parents[1]))
DEST=LAB/"recover70-v2"
EXTRA=(20,21,22,23,24)


def issue():
    from qinmeng_worldmodel import recovery_actions as act
    DEST.mkdir(exist_ok=True,parents=True)
    rows=read(OLD/"bank.json")["rows"]
    for t,r in rows.items():
        assert len(r["paths"])==20
        r["paths"].extend(act.recover(r["paths"][0]).tolist())
    assert len(rows)==218
    ns.write_json(DEST/"bank.json",dict(rows=rows,source=sha(Path(act.__file__)),
        original=sha(OLD/"bank.json"),protocol=sha(DEST/"PROTOCOL.md"),actions=act.NAMES))
    return rows


def worker(task):
    import contextlib,io
    k,entries=task
    root=DEST/"native"/str(k)/"rows"
    root.mkdir(exist_ok=True,parents=True)
    pending=[]
    for t,pack,cache in entries:
        path=root/(t+".pkl")
        if not path.exists():
            pending.append((t,pack,cache))
        else:
            old=pickle.loads(path.read_bytes())
            assert old["prediction_sha256"]==pack[2] and tuple(old["cache_signature"])==ns.signature(cache)
    if pending:
        with contextlib.redirect_stderr(io.StringIO()):
            done=ns.score_batch((pending,root))
        if done!=len(pending):
            raise ValueError([t for t,_,_ in pending if not (root/(t+".pkl")).exists()])
    return len(pending)


def score_row(t,k,r):
    if k<20:
        return fetch(t,k,r)
    rec=pickle.loads((DEST/"native"/str(k)/"rows"/(t+".pkl")).read_bytes())
    df=rec["row"]
    assert rec["prediction_sha256"]==checksum(r["paths"][k]) and list(df.token)==[t] and df.iloc[0].valid
    assert int(df.iloc[0].frame_type)==r["stage"]
    return df


def run():
    rows=issue()
    paths={t:HARD/p for i in (1,2) for t,p in read(HARD/("stage%d-cache.json"%i))["paths"].items()}
    jobs=[]
    for k in EXTRA:
        args=[(t,(r["stage"],r["paths"][k],checksum(r["paths"][k])),paths[t]) for t,r in rows.items()]
        for stage in (1,0):
            part=[x for x in args if x[1][0]==stage]
            jobs.extend((k,part[i:i+3]) for i in range(0,len(part),3))
    tick=time.monotonic()
    with ProcessPoolExecutor(max_workers=3,initializer=initialize) as pool:
        n=0
        for i,count in enumerate(pool.map(worker,jobs),1):
            n+=count
            if i%25==0 or i==len(jobs):
                print(i,len(jobs),n,round(time.monotonic()-tick,2),flush=True)


if __name__=="__main__":
    run()
