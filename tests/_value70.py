"""Pure helper definitions from the research scripts, without dataset readers."""
import numpy as np


# Extracted from value70_history.py
DT = .5


NAMES = (
    "dx_rate_0", "dx_rate_1", "dx_rate_2", "dy_rate_0", "dy_rate_1", "dy_rate_2",
    "yaw_rate_0", "yaw_rate_1", "yaw_rate_2",
    "odo_vx_error", "odo_vy_error", "ax_innovation", "ay_innovation",
    "vx_change", "vy_change", "left", "straight", "right", "other",
    "command_changes", "yaw_rate_smoothed",
    "first_dx_error", "first_dy_error", "first_yaw_rate_error",
    "end_speed_change", "longitudinal_acc_error", "mean_yaw_rate_error",
    "lateral_acc_error",
    "along_error_1s", "cross_error_1s", "heading_error_1s",
    "along_error_2s", "cross_error_2s", "heading_error_2s",
    "along_error_4s", "cross_error_4s", "heading_error_4s",
    "command_heading", "command_lateral", "turn_reversal",
)


def wrapped(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def local_poses(poses):
    """Express world poses about the latest rear axle, x forward and y left."""
    yaw = poses[-1, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    diff = poses - poses[-1]
    diff[:, :2] = diff[:, :2] @ np.array([[c, -s], [s, c]])
    diff[:, 2] = wrapped(diff[:, 2])
    return diff


def history_features(poses, dynamics, commands, paths, *, intervals=None):
    """Four 2 Hz poses, body-frame vx/vy/ax/ay, commands, and local proposals.

    The first 21 dimensions are shared by the window. Each of the final 19
    compares one candidate to the observed motion, independently of all others.
    No realized future, map, frame ID, or evaluation stage is consumed here.
    """
    poses, dynamics, commands, paths = [np.asarray(v, dtype=np.float64)
                                       for v in (poses, dynamics, commands, paths)]
    for v, shape in ((poses, (4, 3)), (dynamics, (4, 4)), (commands, (4, 4)), (paths, (25, 8, 3))):
        if v.shape != shape or not np.isfinite(v).all():
            raise ValueError(f"Expected finite {shape} input")
    if not np.isin(commands, (0., 1.)).all() or not (commands.sum(axis=1) == 1).all():
        raise ValueError("Expected one active navigation command per observation")

    if intervals is None:
        intervals = np.full(3, DT)
    intervals = np.asarray(intervals, dtype=np.float64)
    if intervals.shape != (3,) or not np.isfinite(intervals).all() or (intervals <= 0.).any():
        raise ValueError("Observation intervals must be three positive durations")
    local = local_poses(poses)
    velocities = np.diff(local[:, :2], axis=0) / intervals[:, None]
    yaw_rates = wrapped(np.diff(local[:, 2])) / intervals
    rate = float(yaw_rates @ np.array([.2, .3, .5]))
    # Each observed velocity and acceleration is local to its own timestamp.
    c, s = np.cos(local[:, 2]), np.sin(local[:, 2])
    def rotate(v):
        return np.column_stack((v[:, 0]*c - v[:, 1]*s, v[:, 0]*s + v[:, 1]*c))
    v = rotate(dynamics[:, :2])
    acc = rotate(dynamics[:, 2:])
    odo_error = velocities[-1] - .5*(v[-1]+v[-2])
    commands_changed = np.count_nonzero(np.diff(np.argmax(commands, axis=1)))
    shared = np.r_[velocities.T.ravel(), yaw_rates, odo_error, acc[-1]-acc[:-1].mean(0),
                   v[-1]-v[0], commands[-1], commands_changed, rate]

    delta = np.diff(np.pad(paths, ((0, 0), (1, 0), (0, 0))), axis=1)
    speed = np.linalg.norm(delta[:, :, :2], axis=-1)/DT
    turn = wrapped(delta[:, :, 2])/DT
    first_error = paths[:, 0, :2] - (DT*v[-1] + .5*DT**2*acc[-1])
    initial_acc = (delta[:, 1, :2] - delta[:, 0, :2]) / DT**2
    motion = np.column_stack((first_error, turn[:, 0]-rate, speed[:, -1]-np.linalg.norm(v[-1]),
                              initial_acc[:, 0]-acc[-1, 0], turn.mean(1)-rate,
                              initial_acc[:, 1]-acc[-1, 1]))

    # Integrate the latest local velocity at the recent constant yaw rate.
    # sinc avoids a discontinuity for zero rotation and very low speeds.
    times = np.array([1., 2., 4.])
    angle = rate*times
    baseline = (v[-1, 0]+1j*v[-1, 1])*times*np.sinc(angle/(2*np.pi))*np.exp(.5j*angle)
    sample = paths[:, [1, 3, 7]]
    residual = (sample[:, :, 0]+1j*sample[:, :, 1]-baseline)*np.exp(-1j*angle)
    errors = np.stack((residual.real, residual.imag, wrapped(sample[:, :, 2]-angle)), axis=-1)
    left, straight, right, _ = commands[-1]
    heading = wrapped(paths[:, -1, 2])
    lateral = paths[:, -1, 1]
    consistency = np.column_stack(((left-right)*heading - straight*np.abs(heading),
                                   (left-right)*lateral - straight*np.abs(lateral),
                                   np.maximum(-turn*rate, 0.).mean(axis=1)))
    result = np.column_stack((np.broadcast_to(shared, (len(paths), 21)), motion,
                              errors.reshape(len(paths), 9), consistency))
    if result.shape != (25, len(NAMES)) or not np.isfinite(result).all():
        raise ValueError("Invalid history features")
    return result


def from_packet(packet, paths):
    ego = packet.ego_statuses[-4:]
    return history_features([e.ego_pose for e in ego],
                            [np.r_[e.ego_velocity, e.ego_acceleration] for e in ego],
                            [e.driving_command for e in ego], paths)


# Extracted from value70_train.py
def score(m,history):
    """Compute unpaired replay utility. Future samples deliberately omit history comfort."""
    w=np.array([5.,5.,2.,2. if history else 0.])
    return m[...,:4].prod(axis=-1)*(m[...,4:]@w)/w.sum()


def weights(drive):
    _,index,counts=np.unique(drive,return_inverse=True,return_counts=True)
    return len(drive)/(len(counts)*counts[index])


def contrast(hard,q,src,dst):
    loss=(hard[:,dst]<hard[:,src]-1.e-10).astype(float)
    delta=q[:,dst]-q[:,src]
    return loss,delta


# Extracted from value70_conditional.py
def distribution(hard,benefit,drives,balance):
    ok=(hard[:,1:]>=hard[:,:1]-1.e-10).all(axis=-1)
    valid=ok.any(axis=1)
    win=weights(drives[valid])
    positive=(benefit>.02)&ok
    other=ok&~positive
    def fraction(mask):
        return mask/np.maximum(1,mask.sum(axis=1,keepdims=True))
    w=fraction(ok)
    if balance:
        both=positive.any(axis=1)&other.any(axis=1)
        w[both]=.5*(fraction(positive)+fraction(other))[both]
    w[valid]*=win[:,None]
    return w


# Extracted from value70_runtime.py
class ArrayTrees:
    def __init__(self,archive,name):
        for k in ("roots","left","right","feature","threshold","value"):
            setattr(self,k,archive[name+"_"+k])

    def predict(self,x):
        features=np.asarray(x,dtype=np.float32)
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite forest input")
        result=[]
        for i in range(0,len(x),128):
            current=features[i:i+128]
            idx=np.broadcast_to(self.roots[None,:],(len(current),len(self.roots))).copy()
            for _ in range(20):
                sample,slot=np.where(self.left[idx]>=0)
                if len(sample)==0:
                    break
                node=idx[sample,slot]
                smaller=current[sample,self.feature[node]]<=self.threshold[node]
                idx[sample,slot]=np.where(smaller,self.left[node],self.right[node])
            if (self.left[idx]>=0).any():
                raise ValueError("Unresolved forest branches")
            result.append(self.value[idx].mean(axis=1))
        y=np.concatenate(result)
        return y[:,0] if y.shape[1]==1 else y
