"""Reconstruct the augmented conditional path law from a single batch of observations."""
import numpy as np

from scene_innovation import add_scaled
from scene_memory_probe import obs_path
from scene_replay import H
from scene_state import State, observe_file
from scene_two_lag_trial import DEST, checked_chain, digest, models, publications, read, record, streams


def conditional_law(model, p, n, scales):
    means, noise, sensors = model.joint(p,H)
    y = sensors[:n].transpose(1,0,2)
    cross = noise @ y.swapaxes(-1,-2)
    gains = np.linalg.solve(y @ y.swapaxes(-1,-2),cross.swapaxes(-1,-2)).swapaxes(-1,-2)
    direct = np.concatenate((means-gains @ means[1:n+1,:,0].transpose(1,0,2),gains),axis=-1)
    # Compute the recursive filter as a map on all ancestor coordinates and observations.
    width = 3+n
    basis = np.broadcast_to(np.eye(width),(len(p),width,width))
    mean, recent, older = (basis[:,j] for j in range(3))
    a = model.base.decay
    for j in range(n):
        prior = a[:,None]*mean + model.feedback[:,None]*recent + model.second[:,None]*older
        predicted_var = a*a*p + model.base.process
        gain = predicted_var/(predicted_var+model.base.sensor)
        p = (1-gain)*predicted_var
        recent, older = basis[:,3+j]-prior, recent
        mean = prior + gain[:,None]*recent
    fresh_mean, fresh_noise, _ = model.joint(p,H-n)
    algebra = np.stack((mean,recent,older),axis=1)
    mean_error = float(np.max(np.abs(fresh_mean @ algebra - direct[n:])))
    cov_error = 0.
    blocks = 0
    for i in range(H-n+1):
        for j in range(i,H-n+1):
            conditional = noise[n+i] @ noise[n+j].swapaxes(-1,-2) - gains[n+i] @ cross[n+j].swapaxes(-1,-2)
            fresh = fresh_noise[i] @ fresh_noise[j].swapaxes(-1,-2)
            cov_error = max(cov_error,float(np.max(np.abs(fresh-conditional)*np.maximum(1,scales[:,None,None]))))
            blocks += 1
    return gains[n],mean_error,cov_error,blocks


def real_means(model,old,new,obs,gain):
    n = len(obs)
    zero = State(np.zeros_like(old.mean.scene),np.zeros_like(old.mean.drive))
    pred = model.forecast_mean(old,n)
    values = [pred,pred,zero,old.innovation if n==1 else zero]
    for k,y in enumerate(obs):
        residual = y.diff(model.forecast_mean(old,k+1))
        values = [add_scaled(v,residual,gain[:,j,k]) for j,v in enumerate(values)]
    return [max(float(np.max(np.abs(v.scene-t.scene))),float(np.max(np.abs(v.drive-t.drive))))
            for v,t in zip(values,(new.mean,new.mean,new.innovation,new.previous))]


def run():
    ms = models()
    model = ms[1]
    signed = publications()
    scales = np.ones(len(model.feedback))
    scales[:4] = read(DEST/"version.json")["camera_variance_scales"][1]
    cache = {}
    counts = {}
    worst = np.zeros(6)
    negative = None
    for stream,seq in streams():
        group = counts.setdefault(stream,dict(pairs=0,temporal_blocks=0,actual_tensor_pairs=0))
        states = [bs[1] for _,bs in checked_chain(ms,seq,stream,signed)]
        # Validate every affine map; additionally evaluate the world-sized tensors on the
        # longest overlap in each segment, including a changed parent after initialisation.
        checks = {(0,min(len(seq)-1,H-1)),(1,min(len(seq)-1,H))}
        for j,new in enumerate(states):
            for i in range(max(0,j-H+1),j):
                n = j-i
                key = states[i].variance.tobytes(),n
                if key not in cache:
                    cache[key] = conditional_law(model,states[i].variance,n,scales)
                gain,me,ce,blocks = cache[key]
                worst[-2:] = np.maximum(worst[-2:],[me,ce])
                group["pairs"] += 1
                group["temporal_blocks"] += blocks
                if (i,j) in checks:
                    observations = [observe_file(obs_path(r)) for r in seq[i+1:j+1]]
                    errors = real_means(model,states[i],new,observations,gain)
                    worst[:4] = np.maximum(worst[:4],errors)
                    group["actual_tensor_pairs"] += 1
                    if negative is None and n>=2:
                        from dataclasses import replace
                        corrupt = State(new.previous.scene.copy(),new.previous.drive)
                        corrupt.scene.flat[0] += .02
                        negative = real_means(model,states[i],replace(new,previous=corrupt),observations,gain)
    if not np.isfinite(worst).all() or worst.max()>1e-8 or negative is None or negative[3]<.019 or max(negative[:3])>1e-8:
        raise ValueError(f"Full-law audit failed: {worst}, negative control {negative}")
    record(DEST/"audit.json",dict(publications=digest(DEST/"publications.json"),counts=counts,
           error_order=["X","posterior mean","recent innovation","older innovation","future mean map","cross-time covariance"],
           max_errors=worst.tolist(),negative_control=negative))
    print(counts,worst.tolist(),flush=True)


if __name__=="__main__":
    run()
