"""Independently score new candidate trajectories. Never pass scores to generation."""
import contextlib,io,pickle,time,argparse
from concurrent.futures import ProcessPoolExecutor
import navhard_score as ns
from peer_rank_paths import LAB,DEST as PRIOR,A,HARD,read,checksum,sha

DEST=LAB/"target70-v1"


def initialize():
    ns.init_scores()
    import scipy
    if (ns.nav.np.__version__,scipy.__version__)!=("1.26.4","1.13.1"):
        raise RuntimeError("Use the scoring dependencies from the frozen evaluation bundle")


def fetch(t,k,r):
    if k==0:
        file=A/"reactive-score-rows"/(t+".pkl")
    elif r["stage"]==1 and k<=3:
        file=PRIOR/"hard"/str(k)/"rows"/(t+".pkl")
    else:
        file=DEST/"native"/str(k)/"rows"/(t+".pkl")
    record=pickle.loads(file.read_bytes())
    expected=r["source"] if k==0 else checksum(r["paths"][k])
    assert record["prediction_sha256"]==expected and record["row"].iloc[0].valid
    return record["row"]


def run(task):
    k,entries=task
    folder=DEST/"native"/str(k)/"rows"
    folder.mkdir(parents=True,exist_ok=True)
    pending=[]
    for t,pack,cache in entries:
        file=folder/(t+".pkl")
        if file.exists():
            old=pickle.loads(file.read_bytes())
            assert old["prediction_sha256"]==pack[2] and tuple(old["cache_signature"])==ns.signature(cache)
        else:
            pending.append((t,pack,cache))
    if pending:
        with contextlib.redirect_stderr(io.StringIO()):
            done=ns.score_batch((pending,folder))
        if done!=len(pending):
            raise RuntimeError([t for t,_,_ in pending if not (folder/(t+".pkl")).exists()])
    return len(pending)


def simulate(pairs,workers):
    rows=read(DEST/"bank.json")["rows"]
    caches={t:HARD/path for j in (1,2) for t,path in read(HARD/f"stage{j}-cache.json")["paths"].items()}
    tasks=[]
    for k in sorted({k for _,k in pairs}):
        entries=[]
        for t,which in pairs:
            if which!=k:
                continue
            path=rows[t]["paths"][k]
            entries.append((t,(rows[t]["stage"],path,checksum(path)),caches[t]))
        tasks.extend((k,entries[i:i+3]) for i in range(0,len(entries),3))
    tic=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        done=0
        for j,n in enumerate(pool.map(run,tasks)):
            done+=n
            if j%10==0 or j==len(tasks)-1:
                print(j+1,len(tasks),"scored",done,"seconds",round(time.monotonic()-tic,1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--extra",default=None)
    args=parser.parse_args()
    if args.extra:
        tasks=read(DEST/args.extra)["pairs"]
    else:
        rows=read(DEST/"bank.json")["rows"]
        tasks=[(t,k) for t,r in rows.items() if r["stage"]==0 for k in range(1,len(r["paths"]))]
    simulate(tasks,args.workers)
