"""Inspect frozen test predictions only after training. Never generate planner inputs."""
from pathlib import Path
import json
import numpy as np
from social70_labels import LAB, V3, check, read, sha

OUT = LAB / "failure70-v1"
ARMS = ("cf","uniform","sparse","no_state")
NAMES = dict(cf="完整模型", uniform="取消失败加权", sparse="去掉新增后续", no_state="无直接状态监督")
EPS_M = .05


def mean(v):
    return float(np.mean(v)) if len(v) else None


def rmse(v):
    return float(np.sqrt(np.square(v).mean())) if v.size else None


def auc(y,x,mask):
    """Window-time macro AUC and a separate pooled rank statistic. Ties earn half credit."""
    macro=[]
    for a,b,v in zip(*(arr.transpose(0,2,1).reshape(-1,25) for arr in (y,x,mask)),strict=True):
        high=b[a&v]
        low=b[~a&v]
        if len(high) and len(low):
            delta=high[:,None]-low[None,:]
            macro.append(float(((delta>0)+.5*(delta==0)).mean()))
    positive=x[mask&y]
    negative=np.sort(x[mask&~y])
    pooled=None
    if len(positive) and len(negative):
        a=np.searchsorted(negative,positive,side="left")
        b=np.searchsorted(negative,positive,side="right")
        pooled=float((a+b).mean()/(2*len(negative)))
    return dict(paired_auc=mean(macro),mixed=len(macro),pooled_auc=pooled,
                positives=len(positive),valid=int(mask.sum()))


def metrics(target,mask,guess,fields):
    """Distances compare the clipped 20 m target with its prediction, in metres."""
    err=guess-target
    gap=20.*target[...,0]
    predicted=20.*guess[...,0]
    valid=mask[...,0]
    actual_diff=gap[:,1:]-gap[:,:1]
    predicted_diff=predicted[:,1:]-predicted[:,:1]
    paired=valid[:,1:]&valid[:,:1]
    order=paired&(np.abs(actual_diff)>EPS_M)
    counts=order.sum(1)
    credit=((predicted_diff*actual_diff>0)+.5*(predicted_diff==0))*order
    active=counts>0
    overlap=auc(target[...,2]>.5,guess[...,2],mask[...,2])
    near=auc(target[...,1]>0,guess[...,1],mask[...,1])
    delta_errors=(predicted_diff-actual_diff)[paired]
    return dict(windows=len(target),rmse=rmse(err[mask]),valid=int(mask.sum()),
                channels={str(k):rmse(err[...,i][mask[...,i]]) for i,k in enumerate(fields)},
                gap_rmse_m=rmse((predicted-gap)[valid]),gap_valid=int(valid.sum()),
                delta_mae_m=mean(abs(delta_errors)),delta_rmse_m=rmse(delta_errors),
                zero_delta_mae_m=mean(abs(actual_diff[paired])),pairs=int(paired.sum()),
                delta_order=mean(credit.sum(1)[active]/counts[active]),order_pairs=int(order.sum()),
                order_window_times=int(active.sum()),overlap_auc=overlap["paired_auc"],
                near_auc=near["paired_auc"],overlap=overlap,near=near)


def evaluate(target,mask,guess,fields,drive,failed):
    check(guess.shape==target.shape==mask.shape==(183,25,4,8),"Invalid state dimensions")
    check(np.isfinite(guess).all() and (guess>=0.).all() and (guess<=1.).all(),
          "Expected probabilities or clipped state predictions in [0,1]")
    def group(index):
        return metrics(target[index],mask[index],guess[index],fields)
    out=group(slice(None))
    out["times"]={str(t+1):metrics(*(a[:,:,t:t+1] for a in (target,mask,guess)),fields)
                  for t in range(4)}
    out["drives"]={str(d):group(drive==d) for d in np.unique(drive)}
    out["failure"]=group(failed)
    out["nonfailure"]=group(~failed)
    return out


def show(v):
    return "—" if v is None else f"{v:.4f}"


def render(arms):
    ref=arms["cf"]
    lines=["# 留出窗口的未来交互状态诊断","",
           f"共 {ref['windows']} 个诊断窗口，每窗 25 个自车分支，1、2、3、4 秒各评估一次。"
           f"有 {ref['gap_valid']:,} 个有效净空样本，比较 {ref['order_pairs']:,} 对净空有明显差异的候选与原轨。"
           "只在真实标注掩码有效的位置计分。周车沿固定日志运动，未模拟其他驾驶人对自车动作的反馈。","",
           "- 状态 RMSE 对全部有效的 8 项归一化标量合并计算。净空指标按 20 米上限转换为米。"
           "净空差指各候选减第 0 条原轨的差值。净空差 MAE 使用所有成对有效值，排序计算剔除真实差值绝对值不超过 0.05 米的配对。预测平局给半分，各有效窗口和时刻的组合等权。",
           "- 重叠取车身几何相交或接触，近距取净空小于 2 米。AUC 在同一窗口、同一秒的 25 个分支间比较，只保留同时有正负样本的组合，平局计半分后等权平均。没有可比样本时显示横线。另在 JSON 列出跨窗口合并的 AUC。",
           "- 无直接状态监督组只作负对照，其状态未用几何标签标定。共享网络仍可能收到下游任务传回的梯度。几何重叠和近距均不能视为责任碰撞标签。","",
           f"若假设每个候选未来的净空都和原轨相同，净空差 MAE 为 {show(ref['zero_delta_mae_m'])} 米。",""]
    def table(title,rows):
        row=rows["cf"]
        lines.extend(["## "+title,"",
            f"窗口 {row['windows']} 个，重叠与近距 AUC 分别有 {row['overlap']['mixed']} 和 {row['near']['mixed']} 个可比窗口时刻。","",
            "|模型|状态 RMSE ↓|净空 RMSE 米 ↓|净空差 MAE 米 ↓|净空排序 ↑|重叠 AUC ↑|近距 AUC ↑|",
            "|---|---:|---:|---:|---:|---:|---:|"])
        for name,item in rows.items():
            vals=[show(item[k]) for k in ("rmse","gap_rmse_m","delta_mae_m","delta_order","overlap_auc","near_auc")]
            lines.append("|"+NAMES[name]+"|"+"|".join(vals)+"|")
        lines.append("")
    table("全部窗口",arms)
    table("原轨至少一项硬约束未满，仅作描述",{k:r["failure"] for k,r in arms.items()})
    for t in ref["times"]:
        table(t+" 秒",{k:r["times"][t] for k,r in arms.items()})
    for d in ref["drives"]:
        table(d,{k:r["drives"][d] for k,r in arms.items()})
    lines.append("[全部诊断统计](physics.json) · [状态标签与坐标核验](states.md)")
    return "\n".join(lines)+"\n"


def main():
    paths=["states.npz","states.json","test.npz","../value70-v3/roster.json",
           "../value70-v3/labels.json","../../../examples/wa_jepa_fusion/social70_labels.py"]
    if (OUT/"locked.json").is_file():
        paths.append("locked.json")
    refs={k:sha(OUT/k) for k in paths}
    check(read(OUT/"states.json")["data"]==refs["states.npz"],"Changed state targets")
    roster=read(V3/"roster.json")
    labels=read(V3/"labels.json")
    check(labels["roster"]==refs["../value70-v3/roster.json"],"Mismatched V3 roster")
    records={r["token"]:r for r in roster["samples"] if r["split"]=="test"}
    with np.load(OUT/"test.npz",allow_pickle=False) as predictions,np.load(OUT/"states.npz",allow_pickle=False) as z:
        tokens=predictions["token"]
        check(len(tokens)==len(records)==183 and set(tokens)==set(records),"Predictions must cover only test")
        where={t:i for i,t in enumerate(z["token"])}
        check(len(where)==len(z["token"])==1149,"Unexpected state roster")
        index=np.array([where[t] for t in tokens])
        check((z["split"][index]=="test").all(),"Non-test labels")
        np.testing.assert_array_equal(z["times"],[1,2,3,4])
        drive=z["drive"][index]
        np.testing.assert_array_equal(drive,[records[t]["drive"] for t in tokens])
        check(len(set(drive))==3,"Invalid diagnostic drive count")
        fields=z["fields"].tolist()
        check(fields[:3]==["clearance","near_2m","overlap"],"Unexpected target columns")
        y=z["y"][index].astype(float)
        mask=z["mask"][index]
        failure=[]
        for t in tokens:
            file=V3/"training"/(t+".npz")
            check(sha(file)==labels["files"][t],"Source label changed")
            with np.load(file,allow_pickle=False) as src:
                check(src["token"].item()==t,"Shifted V3 sample")
                failure.append(bool((src["metrics"][0,:4]<1.-1.e-10).any()))
        arms={name:evaluate(y,mask,predictions[name+"_state"].astype(float),fields,drive,np.asarray(failure))
              for name in ARMS}
    for name,row in arms.items():
        print(name,*(f"{k}={show(row[k])}" for k in ("rmse","gap_rmse_m","delta_mae_m","delta_order","overlap_auc","near_auc")),flush=True)
    check(all(sha(OUT/k)==digest for k,digest in refs.items()),"Inputs changed during evaluation")
    (OUT/"physics.md").write_text(render(arms),encoding="utf-8")
    data=dict(source=sha(Path(__file__)),refs=refs,report=sha(OUT/"physics.md"),arms=arms,
              gap_limit_m=20.,order_epsilon_m=EPS_M,near_m=2.,fields=fields,
              scope="Sealed test predictions only. Observed t0 vehicles follow logged future trajectories.",
              weighting="RMSE pooled over valid scalars. Relative gap capped per branch before subtraction. "
                        "AUC and ordering are means over informative window-time cells.",
              caveat="no_state receives no direct geometric supervision. Treat its state as a negative control.")
    (OUT/"physics.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
