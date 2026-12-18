"""Offline map targets for the frozen GS road trial. No inference code imports this file."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import pickle
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from peer_rank_paths import ROOT, LAB, read, sha
from target70_sim import initialize, ns

OUT = LAB/"gsroad-v1"
V3 = LAB/"value70-v3"
CONTROL = LAB/"social70-v2"
GEOM = LAB/"query70-b"
CORNERS = ["front_left","front_right","rear_left","rear_right"]
SHAPE = (128,64)
ORIGIN = (-4.,-16.)
STEP = .5
CLIP = 8.


def configure(wide):
    global SHAPE, ORIGIN
    SHAPE = (128,112 if wide else 64)
    ORIGIN = (-4.,-24. if wide else -16.)


def start(wide):
    global nav,np,shapely,Map,Drivable,coords,transform,as_array,processor,grid,indices
    configure(wide)
    initialize()
    nav, np = ns.nav, ns.nav.np
    import shapely
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Map
    from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMDrivableMap as Drivable
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array as coords
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import BBCoordsIndex
    from navsim.evaluate.pdm_score import transform_trajectory as transform, get_trajectory_as_array as as_array
    indices = [int(BBCoordsIndex[k.upper()]) for k in CORNERS]
    processor = nav.MetricCacheProcessor(None,False,ns.simulator.proposal_sampling)
    assert processor._map_radius==100 and ns.scorer._config.human_penalty_filter
    grid = np.indices(SHAPE).reshape(2,-1).T*STEP+ORIGIN


@lru_cache(maxsize=1)
def frames(file):
    return pickle.loads(Path(file).read_bytes())


def index_boundary(road):
    ids=road.get_indices_of_map_type([Map.ROADBLOCK,Map.INTERSECTION,Map.DRIVABLE_AREA,Map.CARPARK_AREA])
    # Match PDM's layer indices directly, avoiding ambiguous numeric tokens shared by layers.
    polygons=[road._geometries[k] for k in ids]
    region=shapely.union_all(polygons)
    assert not region.is_empty and region.is_valid
    boundary=region.boundary
    segments=[]
    for ring in shapely.get_parts(boundary):
        xy=shapely.get_coordinates(ring)
        if len(xy)>1:
            segments.append(np.stack((xy[:-1],xy[1:]),axis=1))
    tree=shapely.STRtree(shapely.linestrings(np.concatenate(segments)))
    shapely.prepare(region)
    return region,tree,polygons


def distance(points,region,tree,clip=None):
    xy=points.reshape(-1,2)
    inside=shapely.contains_xy(region,xy[:,0],xy[:,1])
    ids,d=tree.query_nearest(shapely.points(xy),max_distance=clip,return_distance=True,all_matches=False)
    dist=np.full(len(xy),clip if clip else np.nan)
    dist[ids[0]]=d
    assert np.isfinite(dist).all()
    sample=xy[13::201]
    reference=shapely.distance(shapely.points(sample),region.boundary)
    if clip is not None:
        reference=reference.clip(max=clip)
    np.testing.assert_allclose(dist[13::201],reference,rtol=0.,atol=1.e-7)
    return np.where(inside,dist,-dist).reshape(points.shape[:-1])


def row(job):
    record, expected, first, offsets=job
    t=record["token"]
    f=V3/"training"/(t+".npz")
    assert sha(f)==expected
    with np.load(f,allow_pickle=False) as z:
        assert z["token"].item()==t
        paths,hard=z["paths"],z["metrics"][:,:4]
    log,i=frames(record["file"]),record["i"]
    scene=nav.Scene.from_scene_dict_list(log[i-3:i+11],None,4,10,nav.SensorConfig.build_no_sensors())
    scenario=nav.NavSimScenario(scene,str(nav.MAPS),nav.MAPS.name)
    assert scenario.token==t
    ego=scenario.initial_ego_state
    road=Drivable.from_simulation(scenario.map_api,ego,processor._map_radius)
    region,tree,polygons=index_boundary(road)
    x,y,h=ego.rear_axle.serialize()
    cs,sn=np.cos(h),np.sin(h)
    rot=np.array([[cs,sn],[-sn,cs]])
    origin=np.array([x,y])
    world_grid=grid@rot+origin
    sdf=distance(world_grid,region,tree,CLIP).reshape(SHAPE)
    # Sample the actual native 10 Hz candidate and human trajectories to flag brief exits.
    human=processor._extract_ego_future_trajectory(scenario)
    plans=[nav.Trajectory(p,ns.model_sampling) for p in paths]+[human]
    commands=[as_array(transform(p,ego),ns.simulator.proposal_sampling,ego.time_point) for p in plans]
    states=ns.simulator.simulate_proposals(np.stack(commands),ego)
    assert states.shape==(26,41,11)
    car=ego.car_footprint.vehicle_parameters
    physical=coords(states,car)[:,:,indices,:]
    dense=distance(physical,region,tree)
    # Native polygon membership is evaluated against individual features, not their union.
    p=physical.reshape(-1,2)
    inside=np.zeros(len(p),bool)
    for poly in polygons:
        inside |= shapely.contains_xy(poly,p[:,0],p[:,1])
    inside=inside.reshape(dense.shape)
    assert np.all((dense>=0)==inside), (t,"ambiguous polygon boundary")
    raw=inside.all(axis=(1,2))
    exempt=not bool(raw[-1])
    np.testing.assert_array_equal(hard[:,1],raw[:-1]|exempt,err_msg=t)
    # Independent check of the 0.5 s vehicle footprint and corner order used by the sensor branch.
    first=first.astype(float)
    a,b=np.cos(first[...,2,None]),np.sin(first[...,2,None])
    u,v=offsets.T
    ctr=first[...,None,:2]+np.stack([a*u-b*v,b*u+a*v],axis=-1)
    err=float(abs((physical[:-1,5::5]-origin)@rot.T-ctr).max())
    if err>1.e-4:
        raise ValueError(("LQR mismatch", t, err))
    return (sdf.astype("f4"),dense[:-1].astype("f4"),hard,exempt,err)


def jobs():
    import numpy as np
    roster=read(OUT/"roster.json")
    meta=read(V3/"labels.json")
    assert roster["source"]==meta["roster"]==sha(V3/"roster.json")
    assert meta["code"]==sha(Path(__file__).with_name("value70_labels.py"))
    raw=read(V3/"roster.json")["samples"]
    source={r["token"]:r for r in raw}
    rows=roster["rows"]
    assert len(set(r["token"] for r in rows))==len(rows)
    for r in rows:
        assert r=={k:source[r["token"]][k] for k in ("token","drive","split")}
    control=read(CONTROL/"control.json")
    assert control["data"]==sha(CONTROL/"control.npz")
    assert control["refs"][(V3/"labels.json").relative_to(ROOT).as_posix()]==sha(V3/"labels.json")
    geom=read(GEOM/"geometry.json")
    assert geom["points"][1:]==CORNERS
    offsets=np.array(geom["offsets_m"])[1:,:2]
    with np.load(CONTROL/"control.npz",allow_pickle=False) as z:
        first=z["first"]
        index={t:j for j,t in enumerate(z["token"])}
    tokens=[r["token"] for r in rows]
    return tokens,[(source[t],meta["files"][t],first[index[t]],offsets) for t in tokens]


def main():
    import numpy as np
    ap=argparse.ArgumentParser()
    ap.add_argument("--smoke",type=int,default=0,help="Validate first N windows and do not write any labels")
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--wide",action="store_true",help="Use 128 x 112 cells, lateral origin -24 m")
    args=ap.parse_args()
    configure(args.wide)
    target=OUT/("labels_wide.npz" if args.wide else "labels.npz")
    if not args.smoke and (target.exists() or target.with_suffix(".json").exists()):
        raise FileExistsError("Re-use frozen labels")
    tokens,items=jobs()
    if args.smoke:
        items=items[:args.smoke]
    # Group nearby frames to amortize log parsing. Restore the immutable roster order on export.
    order=sorted(range(len(items)),key=lambda i:(items[i][0]["file"],items[i][0]["i"]))
    results=[None]*len(order)
    tick=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=start,initargs=(args.wide,)) as pool:
        for j,(k,res) in enumerate(zip(order,pool.map(row,[items[i] for i in order],chunksize=4),strict=True),1):
            results[k]=res
            if j in (1,20) or j%100==0 or j==len(items):
                print(j,len(items),round(time.monotonic()-tick,2),"s",flush=True)
    sdf,dense,hard,exempt,error=[np.stack(x) for x in zip(*results,strict=True)]
    half=dense[:,:,5::5,:]
    raw=(dense>=0).all((2,3))
    assert np.array_equal(raw|exempt[:,None],hard[:,:,1])
    stats=dict(windows=len(items),raw_dac_failures=int((~raw).sum()),human_dac_exempt_windows=int(exempt.sum()),
               official_dac_failures=int((hard[:,:,1]<1).sum()),missed_by_half_second=int(((~raw)&(half>=0).all((2,3))).sum()),
               max_corner_lqr_discrepancy_m=float(error.max()))
    print(stats,flush=True)
    if args.smoke:
        return
    data=dict(token=np.array(tokens),sdf=sdf,distance=half,dense_distance=dense,hard=hard,
              human_exempt=exempt,raw_dac=raw)
    previous={}
    if args.wide and (OUT/"labels.json").is_file():
        baseline=read(OUT/"labels.json")
        assert baseline["data"]==sha(OUT/"labels.npz")
        with np.load(OUT/"labels.npz",allow_pickle=False) as z:
            for key,values in data.items():
                matching=values[:,:,16:80] if key=="sdf" else values
                np.testing.assert_array_equal(z[key],matching,err_msg=key)
        previous=dict(data=baseline["data"],source=baseline["source"],
                      exact_match="all fields including sdf[:,:,16:80]")
    temp=target.with_suffix(".pending")
    with temp.open("wb") as f:
        np.savez_compressed(f,**data)
    with np.load(temp,allow_pickle=False) as z:
        for key,values in data.items():
            np.testing.assert_array_equal(z[key],values)
    temp.replace(target)
    sources=[OUT/"roster.json",V3/"labels.json",V3/"roster.json",CONTROL/"control.json",CONTROL/"control.npz",
             GEOM/"geometry.json",Path(__file__).with_name("value70_labels.py"),
             ns.CFG/"pdm_scoring/scorer/pdm_scorer.yaml",
             ns.DEVKIT/"navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py",
             ns.DEVKIT/"navsim/planning/simulation/planner/pdm_planner/observation/pdm_occupancy_map.py"]
    report=dict(source=sha(Path(__file__)),data=sha(target),stats=stats,
          command="python -B examples/wa_jepa_fusion/gsroad_labels.py"+(" --wide" if args.wide else ""),
          original_grid=previous,
          refs={f.relative_to(ROOT).as_posix():sha(f) for f in sources},
          shapes={k:list(a.shape) for k,a in data.items()},corners=CORNERS,
          hard_fields=read(V3/"labels.json")["metrics"][:4],
          frame="Rear axle at t=0. x forward, y left. Signed distance to drivable polygon union in meters, positive inside.",
          sdf=dict(origin_m=ORIGIN,spacing_m=STEP,axes=["x","y"],clip_m=CLIP),
          distance="Native 0.5 to 4 s samples. dense_distance includes t=0 and all 40 subsequent 0.1 s controller samples.",
          scope="Labels only. Static maps and human trajectories are never model inputs. All four hard scores are from signed V3 labels. Raw DAC evaluated on 41 times, official DAC includes the native human exemption.")
    target.with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

