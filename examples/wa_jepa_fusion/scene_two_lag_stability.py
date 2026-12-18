"""Check the observer driven by fixed measurements and replay complete driving-coordinate streams."""
import numpy as np

if __package__:
    from .scene_two_innovations import TwoLagFilter
else:
    from scene_two_innovations import TwoLagFilter


def observer_radius(model):
    """Spectral radius of the steady-gain observer with the measured Y held fixed."""
    a,q,r = model.base.decay,model.base.process,model.base.sensor
    p = r.copy()
    for _ in range(64):
        pred = a*a*p+q
        gain = pred/(pred+r)
        p = (1-gain)*pred
    matrix = np.zeros((len(a),3,3))
    matrix[:,0,:] = (1-gain[:,None])*np.stack((a,model.feedback,model.second),axis=-1)
    matrix[:,1,:] = -np.stack((a,model.feedback,model.second),axis=-1)
    matrix[:,2,1] = 1
    return np.abs(np.linalg.eigvals(matrix)).max(axis=1)


def stabilized(two):
    bad = observer_radius(two)>=1
    if bad[:4].any():
        raise ValueError("This driving-only fallback cannot repair an unstable visual block")
    return TwoLagFilter(two.base,np.where(bad,0,two.feedback),np.where(bad,0,two.second)),bad


def driving_observation(frames,poses,i):
    from scene_io import native
    history = native.relative(poses[i-3:i+1],poses[i]).ravel().astype(float)
    return np.r_[history,np.asarray(frames[i]["ego_dynamic_state"],dtype=np.float32).astype(float)]


def run():
    from scene_innovation_trial import panel
    from scene_io import log_frames, native
    from scene_replay import save_arrays
    from scene_two_lag_audit import conditional_law
    from scene_two_lag_trial import DEST, digest, models, record
    one,two = models()
    safe,bad = stabilized(two)
    zero = TwoLagFilter(one.base,one.second,one.second)
    ms = (zero,one,two,safe)
    names = ("original","one","two","driving_fallback")
    logs = {r["log"]:r for r in panel() if r["role"]!="train"}
    record(DEST/"stability-version.json",dict(base=digest(DEST/"version.json"),threshold=1,
           rule="Set both feedback coefficients to zero on driving coordinates with steady observer radius >= 1",
           blocks=np.flatnonzero(bad).tolist(),radii={n:observer_radius(m).tolist() for n,m in zip(names,ms)}))
    manifest = []
    forecasts = []
    for log,r in sorted(logs.items()):
        frames = log_frames(log)
        poses = native.poses(frames)
        a = one.base.decay[4:]
        q,rv = one.base.process[4:],one.base.sensor[4:]
        center = one.base.center.drive
        current = []
        for i in range(3,len(frames)-1):
            y = driving_observation(frames,poses,i)
            cmd = int(np.argmax(frames[i]["driving_command"]))
            if (not current or cmd!=previous_cmd or
                    not 400000<frames[i]["timestamp"]-frames[i-1]["timestamp"]<550000):
                current = [(y,np.zeros_like(y),np.zeros_like(y)) for _ in ms]
                p = rv.copy()
                age = 0
            else:
                pred_var = a*a*p+q
                gain = pred_var/(pred_var+rv)
                current = [(pred+gain*(y-pred),y-pred,st[1]) for pred,st in zip(predictions,current)]
                p = (1-gain)*pred_var
                age += 1
            predictions = [center+a*(mean-center)+m.feedback[4:]*recent+m.second[4:]*older
                           for m,(mean,recent,older) in zip(ms,current)]
            forecasts.append(predictions)
            manifest.append(dict(log=log,drive=r["physical"],i=i,cmd=cmd,age=age,cutoff=frames[i]["timestamp"]))
            previous_cmd = cmd
    encoded = np.asarray(forecasts)
    checksum = save_arrays(DEST/"driving-forecasts.npz",forecasts=encoded)
    record(DEST/"driving-origins.json",dict(version=digest(DEST/"stability-version.json"),forecasts=checksum,entries=manifest))
    errors = []
    ages = []
    subjects = []
    active = None
    for idx,r in enumerate(manifest):
        if active!=r["log"]:
            frames = log_frames(r["log"])
            poses = native.poses(frames)
            active = r["log"]
        j = r["i"]+1
        if np.argmax(frames[j]["driving_command"])!=r["cmd"] or not 400000<frames[j]["timestamp"]-r["cutoff"]<550000:
            continue
        y = driving_observation(frames,poses,j)
        errors.append(encoded[idx]-y)
        ages.append(r["age"])
        subjects.append(r["drive"])
    arr = np.stack(errors)
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite driving-coordinate errors")
    by_model = {}
    for j,name in enumerate(names):
        past_xy = arr[:,j,:12].reshape(-1,4,3)[:,:3,:2]
        err_m = np.linalg.norm(past_xy,axis=-1).max(axis=1)
        by_model[name] = dict(past_xy_max_per_window_median_p95_max_m=np.percentile(err_m,[50,95,100]).tolist(),
                             windows_over_10m=int((err_m>10).sum()),
                             drives_over_10m=len({s for s,e in zip(subjects,err_m) if e>10}),
                             speed_vector_rmse_mps=float(np.sqrt(np.mean(np.sum(arr[:,j,12:14]**2,axis=1)))),
                             accel_vector_rmse_mps2=float(np.sqrt(np.mean(np.sum(arr[:,j,14:16]**2,axis=1)))))
    coeff_error,cov_error=0.,0.
    for n in range(1,9):
        _,aerr,cerr,_ = conditional_law(safe,safe.base.sensor,n,np.ones(len(safe.feedback)))
        coeff_error,cov_error=max(coeff_error,aerr),max(cov_error,cerr)
    if max(coeff_error,cov_error)>1e-8 or np.max(observer_radius(safe))>=1:
        raise ValueError("Fallback closure or observer stability failed")
    record(DEST/"stability.json",dict(origins=digest(DEST/"driving-origins.json"),targets=len(ages),drives=len(set(subjects)),
           longest_history_frames=max(ages)+1,metrics=by_model,closed_mean_map_error=coeff_error,closed_covariance_error=cov_error))
    print(len(ages),max(ages)+1,by_model,flush=True)


if __name__=="__main__":
    run()
