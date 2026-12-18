#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
import sys
sys.path.insert(0, "/mnt/cfs/jepa/src")

test_csv = Path("/mnt/cfs/jepa/results/eval_final_ens_test.csv")
if not test_csv.exists():
    from eval_ensemble_official import run_split
    run_split("test", str(test_csv))

for name, path in [
    ("Warmup (220)", "/mnt/cfs/jepa/results/eval_final_ens_warmup.csv"),
    ("Held-out Test (780)", "/mnt/cfs/jepa/results/eval_final_ens_test.csv"),
]:
    df = pd.read_csv(path)
    print(
        f"{name:20s} | n={len(df)} | EPDMS={df['pdm_score'].mean()*100:.2f} | "
        f"NC={df['no_at_fault_collisions'].mean():.3f} DAC={df['drivable_area_compliance'].mean():.3f} "
        f"DDC={df['driving_direction_compliance'].mean():.3f} TLC={df['traffic_light_compliance'].mean():.3f} "
        f"EP={df['ego_progress'].mean():.3f} TTC={df['time_to_collision_within_bound'].mean():.3f} "
        f"HC={df['history_comfort'].mean():.3f}"
    )
