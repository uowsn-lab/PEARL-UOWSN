"""Prospective evaluation of Y-side asymmetric reception/TX protection vs static 1-frame reserve."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

from analysis.asymmetric_reserve import ASYM_CANDIDATES, AsymmetricReserve, MODES, STATIC_CONTROLS
from auv_recovery.guided_study import holdout as guided_holdout
from auv_recovery.relay_prefix import UNKNOWN, conjunction, verdict
from auv_recovery.surplus_checkpoint import SurplusCheckpoint
from auv_recovery.surplus_study import (
    BLOCK,
    DIR as SURPLUS_DIR,
    SCENARIOS,
    SCENES,
    TOPO,
    jitter,
    laboratory_ber,
    layout,
    loss_table,
    pose_choice,
    prepare,
    station_bits,
    target_of,
    worlds,
)

DIR = Path("output/evidence-frontier/asymmetric-reserve")
KEYS = (
    "final",
    "shore",
    "pre_bytes",
    "post_bytes",
    "energy",
    "time",
    "storage",
    "auv_energy4",
    "normal_bytes",
)
STATIONS = ("46053", "46086")
VAL_YEAR = 2023
VAL_BASE = 231_000_000
VAL_BLOCKS = 26
VAL_REPS = 16
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 26871
DECISION_RULE = (
    "Promote as Chapter 4 third core mechanism iff on independent validation: "
    "wrong == 0, selected beats both none and fixed_reserve on positive hits, "
    "and 95% paired 14-day weather-block bootstrap (10,000 resamples, seed=26871) "
    "lower bound > 0 vs fixed_reserve and vs none."
)


def source_path(station):
    return DIR / "sources" / f"{station}h{VAL_YEAR}.txt.gz"


def holdout_46053_46086(topo):
    series = [station_bits(source_path(s), VAL_YEAR) for s in STATIONS]
    for block in range(VAL_BLOCKS):
        for rep in range(VAL_REPS):
            seed = VAL_BASE + block * 1024 + rep
            g = max((layout(seed, topo, y_read_fraction=f) for f in (0, 0.25, 0.5)), key=pose_choice)
            rng = Random(seed * 100 + 92)
            start = block * BLOCK + rng.randrange(6, BLOCK - g.n + 1)
            obs = {node: h[start : start + g.n].tolist() for node, h in zip("XY", series)}
            losses = loss_table(rng.choice(laboratory_ber()))
            cal = jitter(g.deadline, rng)
            yield seed, VAL_YEAR, block, g, (obs, [rng.random() for _ in cal], losses, cal), target_of(g, obs)


def code_hashes():
    here = Path(__file__).parent
    return {
        name: sha256((here / name).read_bytes()).hexdigest()
        for name in ("asymmetric_reserve.py", "asymmetric_study.py")
    }


def station_hashes():
    return {s: sha256(source_path(s).read_bytes()).hexdigest() for s in STATIONS}


def trial(world, topo, modes):
    seed, year, block, g, inputs, target = world
    rows = []
    for scene in SCENES:
        arms, traffic, counters = {}, {}, {}
        for mode in modes:
            engine = AsymmetricReserve(g, inputs, seed, SCENARIOS[scene], 384, mode=mode)
            accepted = []

            def track(t, original=engine.piggyback):
                accepted.append(t)
                return original(t)

            engine.piggyback = track
            prepare(engine, False)
            assert engine.hours[0] == engine.hours[1] == engine.hours[3]
            r = engine.finish()
            assert r["final"] is None or r["final"] == target
            arms[mode] = [r[k] for k in KEYS]
            traffic[mode] = set(accepted)
            counters[mode] = dict(engine.audit)
        bg_lost = {mode: len(traffic["none"] - traffic[mode]) for mode in modes}
        rows.append(
            dict(
                seed=seed,
                year=year,
                block=block,
                topology=topo,
                scenario=scene,
                target=target,
                arms=arms,
                bg_lost=bg_lost,
                counters=counters,
            )
        )
    return rows


def select_candidate(dev_rows):
    by_cond = defaultdict(list)
    for r in dev_rows:
        by_cond[f"{r['topology']}/{r['scenario']}"].append(r)

    scores = {}
    for mode in ASYM_CANDIDATES:
        pos_rows = [r for r in dev_rows if r["target"] is not None and r["target"] >= 0]
        neg_rows = [r for r in dev_rows if r["target"] == -1]
        wrong = sum(
            r["arms"][mode][0] is not None and r["arms"][mode][0] != r["target"]
            for r in dev_rows
        )
        total_bg_lost = sum(r["bg_lost"][mode] for r in dev_rows)
        cell_rates = []
        for grp in by_cond.values():
            p = [r for r in grp if r["target"] is not None and r["target"] >= 0]
            cell_rates.append(sum(r["arms"][mode][0] == r["target"] for r in p) / len(p))
        min_cell = min(cell_rates)
        pos_hits = sum(r["arms"][mode][0] == r["target"] for r in pos_rows)
        neg_hits = sum(r["arms"][mode][0] == -1 for r in neg_rows)
        mean_pre = sum(r["arms"][mode][2] for r in dev_rows) / len(dev_rows)
        scores[mode] = [
            int(wrong == 0),
            int(total_bg_lost == 0),
            -total_bg_lost,
            min_cell,
            pos_hits,
            neg_hits,
            -mean_pre,
        ]
    winner = max(ASYM_CANDIDATES, key=scores.get)
    return winner, scores


def freeze_spec(selected, dev_scores):
    dev_path = DIR / "dev.jsonl.gz"
    return dict(
        selected=selected,
        static_controls=list(STATIC_CONTROLS),
        validation_arms=list(dict.fromkeys([*STATIC_CONTROLS, selected])),
        stations=station_hashes(),
        year=VAL_YEAR,
        seed_base=VAL_BASE,
        blocks=VAL_BLOCKS,
        reps=VAL_REPS,
        decision=DECISION_RULE,
        bootstrap=dict(samples=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED),
        development_sha256=sha256(gzip.decompress(dev_path.read_bytes())).hexdigest(),
        development_scores=dev_scores,
        code=code_hashes(),
    )


def arm_metrics(rows, mode):
    n = len(rows)
    pos = [r for r in rows if r["target"] is not None and r["target"] >= 0]
    neg = [r for r in rows if r["target"] == -1]
    unk = [r for r in rows if r["target"] is None]
    wrong = sum(
        r["arms"][mode][0] is not None and r["arms"][mode][0] != r["target"]
        for r in rows
    )
    pos_hits = sum(r["arms"][mode][0] == r["target"] for r in pos)
    neg_hits = sum(r["arms"][mode][0] == -1 for r in neg)
    gains_none = sum(
        r["arms"][mode][0] == r["target"] and r["arms"]["none"][0] != r["target"]
        for r in pos
    )
    losses_none = sum(
        r["arms"][mode][0] != r["target"] and r["arms"]["none"][0] == r["target"]
        for r in pos
    )
    gains_fixed = sum(
        r["arms"][mode][0] == r["target"] and r["arms"]["fixed_reserve"][0] != r["target"]
        for r in pos
    )
    losses_fixed = sum(
        r["arms"][mode][0] != r["target"] and r["arms"]["fixed_reserve"][0] == r["target"]
        for r in pos
    )
    by_cond = defaultdict(list)
    for r in pos:
        by_cond[f"{r['topology']}/{r['scenario']}"].append(r)
    min_cell_rate = min(
        sum(r["arms"][mode][0] == r["target"] for r in grp) / len(grp)
        for grp in by_cond.values()
    )
    means = {
        k: sum(r["arms"][mode][i] for r in rows) / n
        for i, k in enumerate(KEYS)
        if k in ("pre_bytes", "post_bytes", "normal_bytes", "time", "energy", "auv_energy4", "storage")
    }
    audit_keys = ("rx_paid", "rx_skip_useless", "rx_skip_reserve", "emergency_tx", "urgent_rf")
    audit = {k: sum(r["counters"][mode][k] for r in rows) for k in audit_keys}
    return dict(
        n=n,
        positive=dict(
            n=len(pos),
            hits=pos_hits,
            rate=pos_hits / len(pos),
            gains_vs_none=gains_none,
            losses_vs_none=losses_none,
            gains_vs_fixed_reserve=gains_fixed,
            losses_vs_fixed_reserve=losses_fixed,
            min_cell_rate=min_cell_rate,
        ),
        negative=dict(
            n=len(neg),
            hits=neg_hits,
            rate=neg_hits / len(neg) if neg else 0.0,
            gains_vs_none=sum(
                r["arms"][mode][0] == -1 and r["arms"]["none"][0] != -1 for r in neg
            ),
            losses_vs_none=sum(
                r["arms"][mode][0] != -1 and r["arms"]["none"][0] == -1 for r in neg
            ),
        ),
        wrong=wrong,
        unresolved_truth=len(unk),
        bg_lost=sum(r["bg_lost"][mode] for r in rows),
        means=means,
        audit=audit,
    )


def paired_bootstrap(rows, arm_a, arm_b):
    by_block = defaultdict(list)
    for r in rows:
        by_block[(r["year"], r["block"])].append(r)
    n_list, d_list = [], []
    gains = losses = 0
    for grp in by_block.values():
        pos = [r for r in grp if r["target"] is not None and r["target"] >= 0]
        n_list.append(len(pos))
        delta_blk = 0
        for r in pos:
            ha = r["arms"][arm_a][0] == r["target"]
            hb = r["arms"][arm_b][0] == r["target"]
            if ha and not hb:
                gains += 1
                delta_blk += 1
            elif hb and not ha:
                losses += 1
                delta_blk -= 1
        d_list.append(delta_blk)
    n_arr = np.array(n_list, dtype=float)
    d_arr = np.array(d_list, dtype=float)
    draw = np.random.default_rng(BOOTSTRAP_SEED).integers(len(d_arr), size=(BOOTSTRAP_DRAWS, len(d_arr)))
    denom = n_arr[draw].sum(axis=1)
    diff = d_arr[draw].sum(axis=1)[denom > 0] / denom[denom > 0]
    return dict(
        arm_a=arm_a,
        arm_b=arm_b,
        delta_pp=float(100.0 * d_arr.sum() / n_arr.sum()),
        ci95_pp=[float(v) for v in np.quantile(diff * 100.0, [0.025, 0.975])],
        gains=gains,
        losses=losses,
        weather_blocks=len(d_arr),
        net_positive_blocks=int((d_arr > 0).sum()),
        net_negative_blocks=int((d_arr < 0).sum()),
    )


def seed_diff(rows, arm_a, arm_b):
    gained, lost = [], []
    for r in rows:
        t = r["target"]
        if t is None or t < 0:
            continue
        ha = r["arms"][arm_a][0] == t
        hb = r["arms"][arm_b][0] == t
        entry = dict(
            seed=r["seed"],
            year=r["year"],
            block=r["block"],
            topology=r["topology"],
            scenario=r["scenario"],
            target=t,
        )
        if ha and not hb:
            gained.append(entry)
        elif hb and not ha:
            lost.append(entry)
    return dict(gained=gained, lost=lost)


def summarize_stage(rows, selected):
    modes = list(rows[0]["arms"].keys())
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[f"{r['topology']}/{r['scenario']}"].append(r)
    overall = {m: arm_metrics(rows, m) for m in modes}
    static_pool = [m for m in STATIC_CONTROLS if m in overall]
    best_static = max(
        static_pool,
        key=lambda m: (overall[m]["positive"]["hits"], overall[m]["negative"]["hits"], -overall[m]["means"]["pre_bytes"]),
    )
    fixed_pool = [m for m in ("fixed_rx3", "fixed_reserve", "fixed_reserve_end", "fixed_reserve6") if m in overall]
    best_fixed = max(
        fixed_pool,
        key=lambda m: (overall[m]["positive"]["hits"], overall[m]["negative"]["hits"], -overall[m]["means"]["pre_bytes"]),
    )
    return dict(
        overall=overall,
        best_static_arm=best_static,
        best_fixed_arm=best_fixed,
        conditions={
            cond: {m: arm_metrics(grp, m) for m in modes}
            for cond, grp in sorted(by_cond.items())
        },
        paired_bootstrap=dict(
            selected_vs_none=paired_bootstrap(rows, selected, "none"),
            selected_vs_fixed_reserve=paired_bootstrap(rows, selected, "fixed_reserve"),
            selected_vs_best_static=paired_bootstrap(rows, selected, best_static),
            selected_vs_best_fixed=paired_bootstrap(rows, selected, best_fixed),
            fixed_reserve_vs_none=paired_bootstrap(rows, "fixed_reserve", "none"),
        ),
        seed_audit=dict(
            selected_vs_none=seed_diff(rows, selected, "none"),
            selected_vs_fixed_reserve=seed_diff(rows, selected, "fixed_reserve"),
            fixed_reserve_vs_none=seed_diff(rows, "fixed_reserve", "none"),
        ),
    )


def validation_miss_breakdown(val_rows, selected):
    misses_by_mode = {}
    for arm in ("none", "fixed_reserve", selected):
        misses_by_mode[arm] = {
            (r["topology"], r["seed"], r["scenario"]): r
            for r in val_rows
            if r["target"] is not None and r["target"] >= 0 and r["arms"][arm][0] != r["target"]
        }
    all_keys = set().union(*misses_by_mode.values())
    diag = {}
    for topo in TOPO:
        for seed, year, block, g, inputs, target in holdout_46053_46086(topo):
            for scene in SCENES:
                key = (topo, seed, scene)
                if key not in all_keys:
                    continue
                row = {}
                for arm in ("none", "fixed_reserve", selected):
                    if key not in misses_by_mode[arm]:
                        continue
                    e = AsymmetricReserve(g, inputs, seed, SCENARIOS[scene], 384, mode=arm)
                    prepare(e, False)
                    e.finish()
                    ranks = [j for j, h in enumerate(e.hours[0]) if h in e.announced]
                    x = [e.obs["X"][e.hours[0][j]] for j in ranks]
                    states = [
                        e.durable[j]
                        if e.durable[j] < 2
                        else conjunction(v, 1 if e.durable[j] == 2 else UNKNOWN)
                        for j, v in zip(ranks, x, strict=True)
                    ]
                    ideal_x = verdict(states) == target
                    row[arm] = dict(
                        ideal_x=ideal_x,
                        y_rem=g.battery - e.net.spent[3],
                        p_rem=g.battery - e.external[0],
                        pre_left=e.limit - e.extra,
                        shore_states=e.shore.states[: target + 1],
                    )
                diag[f"{topo}/{seed}/{scene}"] = row
    summary = {}
    for arm in ("none", "fixed_reserve", selected):
        sub = [v[arm] for v in diag.values() if arm in v]
        summary[arm] = dict(
            misses=len(sub),
            shore_y_insufficient=sum(not x["ideal_x"] for x in sub),
            post_fault_x_blocked=sum(x["ideal_x"] for x in sub),
        )
    return dict(counts=summary, records=diag)


def diagnostic_46028_breakdown(diag_rows, selected):
    audit_path = SURPLUS_DIR.parent / "guided-pickup" / "validation-miss-audit.json"
    if not audit_path.exists():
        return None
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    by_key = {(r["topology"], r["seed"], r["scenario"]): r for r in diag_rows}
    miss_9 = []
    miss_10 = []
    for rec in audit["records"]:
        key = (rec["topology"], rec["seed"], rec["scenario"])
        row = by_key[key]
        item = dict(
            topology=rec["topology"],
            seed=rec["seed"],
            scenario=rec["scenario"],
            target=rec["target"],
            ideal_x=rec["ideal_x"],
            rescued_by={
                arm: row["arms"][arm][0] == rec["target"]
                for arm in row["arms"]
            },
        )
        if not rec["ideal_x"]:
            miss_9.append(item)
        else:
            miss_10.append(item)
    return dict(
        shore_y_misses_total=len(miss_9),
        shore_y_misses_rescued={
            arm: sum(x["rescued_by"][arm] for x in miss_9)
            for arm in diag_rows[0]["arms"]
        },
        other_misses_total=len(miss_10),
        other_misses_rescued={
            arm: sum(x["rescued_by"][arm] for x in miss_10)
            for arm in diag_rows[0]["arms"]
        },
        records=miss_9 + miss_10,
    )


def run_parallel(workers, stream_fn, modes):
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for topo in TOPO:
            for batch in pool.map(partial(trial, topo=topo, modes=modes), stream_fn(topo), chunksize=6):
                rows.extend(batch)
            print(topo, len(rows), flush=True)
    return rows


def write_jsonl_gz(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def read_jsonl_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dev", "lock", "validation", "diagnostic", "assess"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    freeze_path = DIR / "freeze.json"

    if args.stage == "dev":
        rows = run_parallel(args.workers, partial(worlds, "development", repeats=4), MODES)
        with gzip.open(SURPLUS_DIR / "fit-missions.jsonl.gz", "rt", encoding="utf-8") as stream:
            for r, old in zip(rows, map(json.loads, stream), strict=True):
                assert (r["seed"], r["topology"], r["scenario"]) == (
                    old["seed"],
                    old["topology"],
                    old["scenario"],
                )
                assert r["arms"]["none"] == old["arms"]["surplus"]
        write_jsonl_gz(DIR / "dev.jsonl.gz", rows)
        winner, scores = select_candidate(rows)
        print("dev verified against surplus/fit-missions; selected:", winner)
        for m, sc in scores.items():
            print(f"  {m:20s}: {sc}")
        return

    if args.stage == "lock":
        dev_rows = read_jsonl_gz(DIR / "dev.jsonl.gz")
        winner, scores = select_candidate(dev_rows)
        spec = freeze_spec(winner, scores)
        if freeze_path.exists():
            assert json.loads(freeze_path.read_text(encoding="utf-8")) == spec
        else:
            freeze_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print("locked:", winner, "validation_arms:", spec["validation_arms"])
        return

    if args.stage == "validation":
        spec = json.loads(freeze_path.read_text(encoding="utf-8"))
        assert spec == freeze_spec(spec["selected"], spec["development_scores"])
        modes = tuple(spec["validation_arms"])
        rows = run_parallel(args.workers, holdout_46053_46086, modes)
        write_jsonl_gz(DIR / "validation.jsonl.gz", rows)
        print("validation complete:", len(rows), "rows")
        return

    if args.stage == "diagnostic":
        spec = json.loads(freeze_path.read_text(encoding="utf-8"))
        assert spec == freeze_spec(spec["selected"], spec["development_scores"])
        assert (DIR / "validation.jsonl.gz").exists()
        modes = tuple(spec["validation_arms"])
        rows = run_parallel(args.workers, guided_holdout, modes)
        write_jsonl_gz(DIR / "diagnostic-46028-46042.jsonl.gz", rows)
        print("diagnostic complete:", len(rows), "rows")
        return

    # assess
    spec = json.loads(freeze_path.read_text(encoding="utf-8"))
    selected = spec["selected"]
    dev_rows = read_jsonl_gz(DIR / "dev.jsonl.gz")
    val_rows = read_jsonl_gz(DIR / "validation.jsonl.gz")
    diag_rows = read_jsonl_gz(DIR / "diagnostic-46028-46042.jsonl.gz")

    dev_summary = summarize_stage(dev_rows, selected)
    val_summary = summarize_stage(val_rows, selected)
    diag_summary = summarize_stage(diag_rows, selected)

    val_ov = val_summary["overall"]
    boot_none = val_summary["paired_bootstrap"]["selected_vs_none"]
    boot_fixed = val_summary["paired_bootstrap"]["selected_vs_fixed_reserve"]
    promote = bool(
        val_ov[selected]["wrong"] == 0
        and val_ov[selected]["positive"]["hits"] > val_ov["none"]["positive"]["hits"]
        and val_ov[selected]["positive"]["hits"] > val_ov["fixed_reserve"]["positive"]["hits"]
        and boot_none["ci95_pp"][0] > 0.0
        and boot_fixed["ci95_pp"][0] > 0.0
    )

    out = dict(
        selected=selected,
        freeze=spec,
        dev=dev_summary,
        validation=val_summary,
        validation_miss_breakdown=validation_miss_breakdown(val_rows, selected),
        diagnostic=diag_summary,
        diagnostic_miss_audit_46028=diagnostic_46028_breakdown(diag_rows, selected),
        promotion_decision=dict(
            promote=promote,
            criteria=dict(
                wrong_zero=val_ov[selected]["wrong"] == 0,
                beats_none_hits=val_ov[selected]["positive"]["hits"] > val_ov["none"]["positive"]["hits"],
                beats_fixed_reserve_hits=(
                    val_ov[selected]["positive"]["hits"] > val_ov["fixed_reserve"]["positive"]["hits"]
                ),
                ci95_vs_none_gt_zero=boot_none["ci95_pp"][0] > 0.0,
                ci95_vs_fixed_reserve_gt_zero=boot_fixed["ci95_pp"][0] > 0.0,
            ),
        ),
    )
    (DIR / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("assess complete; promote =", promote)
    print("validation selected vs none:", boot_none)
    print("validation selected vs fixed_reserve:", boot_fixed)


if __name__ == "__main__":
    main()
