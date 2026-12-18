"""Copy only the pre-existing NAVTrain split and token identities, before building sensors or labels."""
from peer_rank_paths import LAB, read, sha
from pathlib import Path
import json

OUT=LAB/"gsroad-v1"
V3=LAB/"value70-v3"


def main():
    src=V3/"roster.json"
    assert sha(src)==read(V3/"labels.json")["roster"]
    rows=[{k:r[k] for k in ("token","split","drive")} for r in read(src)["samples"]]
    assert len(rows)==len(set(r["token"] for r in rows))==1149
    sets=[{r["drive"] for r in rows if r["split"]==s} for s in ("fit","cal","test")]
    assert list(map(len,sets))==[13,3,3] and len(set.union(*sets))==19
    info=dict(rows=rows,source=sha(src),script=sha(Path(__file__)))
    OUT.mkdir(exist_ok=True)
    path=OUT/"roster.json"
    if path.exists():
        assert read(path)==info
    else:
        path.write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print(len(rows),sha(path))


if __name__=="__main__":
    main()
