"""Issue a post-hoc two-threshold crossover using only sealed predictions and choices."""
import json
import os
from pathlib import Path

from peer_rank_paths import LAB, read, sha

VIEWS = ("B8", "C8")
VERSIONS = {"V1": LAB/"mem70-v1", "V2": LAB/"mem70-v2"}
OUT = VERSIONS["V2"]/"threshold"
CF, ADV = LAB/"failure70-v1", LAB/"advantage70-v1"
ARMS = tuple(f"{v}_{view}_{cut}" for v in VERSIONS for view in VIEWS for cut in ("high", "low"))
PRIMARY = "V2_C8_low"


def save(path, data):
    payload = (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode("utf-8")
    if path.exists():
        assert path.read_bytes() == payload, path
    else:
        with path.open("xb") as f:
            f.write(payload)


def issue(suffix, locks, cuts):
    import numpy as np
    folder = OUT/suffix
    source = CF/suffix/"issued.json"
    assert sha(source) == read(CF/"signatures.json")[source.relative_to(CF).as_posix()]
    packet = read(source)
    rows = packet["rows"]
    tokens = list(rows)
    assert len(tokens) == (294 if suffix else 708)
    anchor = np.array([r["choices"]["cf"]["action"] for r in rows.values()])
    panels = np.array([r["panel"] for r in rows.values()])
    adv = ADV/suffix/"predicted.npz"
    assert sha(adv) == read(adv.with_name("issued.json"))["refs"][adv.name]
    with np.load(adv, allow_pickle=False) as a:
        np.testing.assert_array_equal(a["token"], tokens)
        student, wa = a["joint_risk"], a["wa_risk"]
        remaining = (student <= .05).all(2) & (wa[:, :, [0, 2, 3]] <= .05).all(2)
    refs = [Path(__file__), source, CF/"signatures.json", adv, adv.with_name("issued.json")]
    coverage = None
    for version, root in VERSIONS.items():
        expected = read(root/"signatures.json")
        base = root/suffix
        files = [base/"issued.json", base/"predicted.npz", root/"locked.json"]
        for f in files:
            assert sha(f) == expected[f.relative_to(root).as_posix()]
        refs.extend([root/"signatures.json", *files])
        original = read(files[0])
        assert list(original["rows"]) == tokens
        for t, r in rows.items():
            old = original["rows"][t]
            assert all(r[k] == old[k] for k in ("paths", "panel", "fold", "source", "stage"))
            assert old["choices"]["cf"] == r["choices"]["cf"]
        with np.load(files[1], allow_pickle=False) as z:
            np.testing.assert_array_equal(z["token"], tokens)
            np.testing.assert_array_equal(z["cf"], anchor)
            complete = z["complete"]
            assert complete.dtype == np.bool_ and complete.shape == anchor.shape
            if coverage is None:
                coverage = complete.copy()
            np.testing.assert_array_equal(coverage, complete)
            free = (anchor == 0) & complete
            for view in VIEWS:
                model = view+"_memory"
                gain = z[model+"_utility"]
                allowed = z[model+"_allowed"]
                road = z[model+"_risk"]
                assert np.isfinite(gain[complete]).all() and np.isnan(gain[~complete]).all()
                assert np.isfinite(road[complete]).all() and np.isnan(road[~complete]).all()
                assert (gain[complete, 0] == 0).all() and allowed.dtype == np.bool_
                audit = remaining & (road <= .05)
                audit[:, 0] = complete
                np.testing.assert_array_equal(allowed, audit)
                net = np.where(allowed, gain, -np.inf)
                winner = net.argmax(axis=1)
                best = net.max(axis=1)

                def choose(cut):
                    return np.where(free & (best > cut), winner, anchor)

                archived = [r["choices"][model]["action"] for r in original["rows"].values()]
                np.testing.assert_array_equal(choose(locks[version][model]), archived)
                for level, threshold in cuts.items():
                    arm = f"{version}_{view}_{level}"
                    picked = choose(threshold)
                    active = picked != anchor
                    assert not active[~free].any() and allowed[active, picked[active]].all()
                    assert arm not in packet["arms"]
                    packet["arms"].append(arm)
                    for r, choice in zip(rows.values(), picked, strict=True):
                        r["choices"][arm] = {"action": int(choice)}
                    packet["gate"][arm] = dict(threshold=threshold, own_cut=locks[version][model],
                        independently_calibrated=view == "C8" and threshold == locks[version][model],
                        eligible=int((free & allowed[:, 1:].any(1)).sum()), changed=int(active.sum()),
                        changed_by_panel={k:int((active & (panels == k)).sum()) for k in ("hard", "regular", "shard")})
    assert tuple(packet["arms"][-8:]) == ARMS
    packet["fallback"] = [t for t, valid in zip(tokens, coverage, strict=True) if not valid]
    assert len(packet["fallback"]) == (0 if suffix else 7)
    packet["refs"] = {Path(os.path.relpath(f.resolve(), folder)).as_posix():sha(f) for f in refs}
    packet["scope"] = "Post-hoc threshold sensitivity only. Models, risks, anchors, coverage and candidate paths frozen."
    print(suffix or "main", {k: packet["gate"][k]["changed_by_panel"] for k in ARMS})
    return packet


def main():
    locks = {}
    for version, root in VERSIONS.items():
        assert sha(root/"locked.json") == read(root/"signatures.json")["locked.json"]
        locks[version] = read(root/"locked.json")["cuts"]
    cuts = dict(high=locks["V1"]["C8_memory"], low=locks["V2"]["C8_memory"])
    assert .388 < cuts["high"] < .389 and .137 < cuts["low"] < .138
    packets = {key: issue(key, locks, cuts) for key in ("", "panel")}
    assert packets[""]["rows"].keys().isdisjoint(packets["panel"]["rows"])
    for suffix, packet in packets.items():
        folder = OUT/suffix
        folder.mkdir(parents=True, exist_ok=True)
        assert all(sha(folder/name) == h for name, h in packet["refs"].items())
        save(folder/"issued.json", packet)
    save(OUT/"signatures.json", {k:sha(OUT/k) for k in ("issued.json", "panel/issued.json")})


if __name__ == "__main__":
    main()
