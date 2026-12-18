"""Extend ONLY the parent-bank capacity diagnostic to existing additional groups."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time
from target70_sim import ns,initialize,run,HARD,A,read,sha,checksum,PRIOR,DEST
from peer_rank_paths import groups


def rosters():
    yield "pilot",groups()
    for name in ("additional","confirm-roster"):
        yield name,{tuple(g["original"]):list(map(tuple,g["branches"]))
                  for g in read(PRIOR/(name+".json"))["groups"]}


def generate():
    from target70_bank import bank
    stages,official=ns.split()
    preds=ns.read_predictions(A,stages)
    table=read(DEST/"bank.json")["rows"]
    scores=read(HARD/"stage1-cache.json")["paths"]
    out={}
    tasks=[]
    for name,pack in rosters():
        for roots,branches in pack.items():
            assert official[roots]==branches
            for t in roots:
                flag,path,src=preds[t]
                assert flag==0 and t not in out
                candidates=bank(path)
                if name=="pilot":
                    assert candidates==table[t]["paths"]
                out[t]=dict(paths=candidates,source=src,stage=0)
    assert len(out)==44
    ns.write_json(DEST/"replication-bank.json",dict(rows=out,protocol=sha(DEST/"REPLICATION.md"),
       source=sha(Path(__file__)),rosters=[sha(PRIOR/(k+".json")) for k in ("additional","confirm-roster")]))
    for k in range(1,20):
        queue=[(t,(0,v["paths"][k],checksum(v["paths"][k])),HARD/scores[t]) for t,v in out.items() if t not in table]
        assert len(queue)==28
        tasks.extend((k,queue[i:i+3]) for i in range(0,len(queue),3))
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=2,initializer=initialize) as pool:
        done=0
        for j,n in enumerate(pool.map(run,tasks),1):
            done+=n
            if j%25==0 or j==len(tasks):
                print(j,len(tasks),done,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    generate()
