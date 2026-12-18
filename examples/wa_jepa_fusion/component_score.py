"""Offline outcome receipts for frozen four-frame action banks, including path-dependent comfort."""
import argparse
import pickle
from pathlib import Path
from time import monotonic, sleep

from component_cohort import DEST, MANIFEST, read
from continual_inputs import digest, save
from navhard_score import CFG, native
from navtest_qinmeng_score import score_row


METRICS = ("no_at_fault_collisions","drivable_area_compliance","driving_direction_compliance",
           "traffic_light_compliance","ego_progress","time_to_collision_within_bound",
           "lane_keeping","history_comfort","two_frame_extended_comfort")
WEIGHTS = (5,5,2,2,2)


def scores(split,follow):
    manifest = read(MANIFEST)
    if split=="holdout":
        from component_model import verify_seal
        verify_seal(manifest)
    nav = native()
    np = nav.np
    sampler = nav.TrajectorySampling(num_poses=40,interval_length=.1)
    sim, traffic = nav.PDMSimulator(sampler),nav.LogReplayTrafficAgents(sampler)
    cfg = CFG/"pdm_scoring/scorer/pdm_scorer.yaml"
    scorer = nav.PDMScorer(sampler,nav.instantiate(nav.OmegaConf.load(cfg).config))
    processor = nav.MetricCacheProcessor(None,False,sampler)
    prev_records = {}
    prev_file = None
    for k,r in enumerate(manifest[split],1):
        t = r["token"]
        bank = DEST/"bank"/(t+".json")
        started = monotonic()
        while follow and not bank.exists() and monotonic()-started<1800:
            sleep(2)
        plans = read(bank)
        if plans["token"] != t:
            raise ValueError("Mismatched action signature")
        path = DEST/(split+"-receipts")/(t+".json")
        row_cache = path.with_suffix(".pkl")
        prev = prev_records.get(r["log"])
        adjacent = bool(prev and r["frame"]==prev["frame"]+1 and 0<r["cutoff"]-prev["cutoff"]<=550000)
        prior = prev["token"] if adjacent else None
        if path.exists():
            cached = read(path)
            if (cached["bank"],cached["previous"],cached["rows_sha256"])!=(digest(bank),prior,digest(row_cache)):
                raise ValueError("Invalid cached receipt")
            rows = pickle.loads(row_cache.read_bytes())
        else:
            if r["file"] != prev_file:
                file = Path(r["file"])
                if digest(file)!=manifest["metadata_sha256"][r["file"]]:
                    raise ValueError("Changed score metadata")
                frames = pickle.loads(file.read_bytes())
                prev_file = r["file"]
            i = r["frame"]
            scene = nav.Scene.from_scene_dict_list(frames[i-3:i+11],None,4,10,nav.SensorConfig.build_no_sensors())
            scenario = nav.NavSimScenario(scene,str(nav.MAPS),nav.MAPS.name)
            if scenario.token!=t:
                raise ValueError("Mismatched receipt origin")
            cache = processor.compute_metric_cache(scenario)
            rows = [score_row(nav,cache,p,t,sampler,sim,scorer,traffic) for p in plans["paths"]]
            values = []
            prev_rows = prev["rows"] if adjacent else [None]
            for before in prev_rows:
                after = []
                for row in rows:
                    if adjacent:
                        pair = nav.pd.concat([before,row],ignore_index=True)
                        ready = nav.create_scene_aggregators({t:prior},pair,sampler)
                    else:
                        ready = row.assign(two_frame_extended_comfort=np.nan)
                    out = nav.compute_final_scores(ready).set_index("token").loc[t]
                    v = np.array([out[m] for m in METRICS],dtype=float)
                    valid = np.isfinite(v[4:])
                    recon = v[:4].prod()*np.average(v[4:][valid],weights=np.asarray(WEIGHTS)[valid])
                    if not np.isclose(recon,out["score"],rtol=0,atol=1e-10):
                        raise ValueError(f"Component formula differs at {t}")
                    after.append([float(out["score"]),*[float(a) if np.isfinite(a) else None for a in v]])
                values.append(after)
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp = row_cache.with_suffix(".part")
            tmp.write_bytes(pickle.dumps(rows,protocol=5))
            tmp.replace(row_cache)
            save(path,dict(bank=digest(bank),previous=prior,values=values,rows_sha256=digest(row_cache)))
        prev_records[r["log"]]=dict(r,rows=rows)
        if k==1 or k%10==0 or k==len(manifest[split]):
            print(split,"scored",k,"of",len(manifest[split]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["train","holdout"])
    p.add_argument("--follow",action="store_true")
    args=p.parse_args()
    scores(args.split,args.follow)
