"""Aggregate all frozen mission archives, SOTA baselines, and ablations for Chapter 6."""
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import gzip
import json
from pathlib import Path
import time

import numpy as np

from analysis.sota_baselines import load_locked_sota_specs
from auv_recovery.frontier_study import (
    POLICIES,
    SCENES,
    SCENARIOS,
    TOPO,
    atlantic,
    california,
    future_worlds,
    pacific,
    prepare,
    trace,
)
from auv_recovery.shore_worlds import worlds
from auv_recovery.surplus_checkpoint import SurplusCheckpoint
from auv_recovery.surplus_study import fresh


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "evidence-frontier"
SURPLUS_DIR = OUT_DIR / "surplus"
GUIDED_DIR = OUT_DIR / "guided-pickup"
ASYM_DIR = OUT_DIR / "asymmetric-reserve"
TUNING_PATH = OUT_DIR / "sota-tuning.json"

COHORTS = ("gulf", "atlantic", "pacific", "atlantic2021", "california", "fresh")
EXTERNAL_SOTA = ("fer_auv", "aoi_infocom", "aoii_cmdp", "lyapunov_dpp", "gamd_attn")
SOTA_POLICIES = EXTERNAL_SOTA + ("surplus",)
ABLATION_POLICIES = ("chronological", "prefix5", "baseline", "commit210", "wake7_0", "surplus")
ALL_POLICIES = (
    "fer_auv",
    "aoi_infocom",
    "aoii_cmdp",
    "lyapunov_dpp",
    "gamd_attn",
    "chronological",
    "prefix5",
    "baseline",
    "commit210",
    "wake7_0",
    "surplus",
)
ARM_FIELDS = (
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


def _extra_specs_for_stage(stage, sota_specs):
    base = [
        (name, sota_specs[name])
        for name in EXTERNAL_SOTA
    ] + [("surplus", (SurplusCheckpoint, ()))]
    if stage == "fresh":
        base += [
            ("chronological", POLICIES["chronological"]),
            ("prefix5", POLICIES["prefix5"]),
            ("commit210", POLICIES["commit210"]),
        ]
    elif stage != "fit":
        base.append(("commit210", POLICIES["commit210"]))
    return tuple(base)


def _eval_world_extra(world, stage, topo, sota_specs):
    seed, block, g, inputs, target = world[0], *world[-4:]
    arms_spec = _extra_specs_for_stage(stage, sota_specs)
    out_rows = []
    for scene in SCENES:
        arms = {}
        traffic = {}
        for name, (cls, par) in arms_spec:
            e = cls(g, inputs, seed, SCENARIOS[scene], 384, *par)
            accepted = []

            def _track(t, original=e.piggyback):
                accepted.append(t)
                return original(t)

            e.piggyback = _track
            prepare(e, False)
            assert e.hours[0] == e.hours[1] == e.hours[3]
            r = e.finish()
            assert r["final"] is None or r["final"] == target
            arms[name] = [r[k] for k in ARM_FIELDS]
            traffic[name] = set(accepted)

        surplus_t = traffic["surplus"]
        bg_vs = {
            name: [len(traffic[name] - surplus_t), len(surplus_t - traffic[name])]
            for name in EXTERNAL_SOTA
        }
        out_rows.append(
            dict(
                seed=seed,
                block=block,
                topology=topo,
                scenario=scene,
                target=target,
                battery=g.battery,
                energy4=g.energy4,
                deadline=g.deadline,
                storage_cap=128,
                arms=arms,
                bg_vs=bg_vs,
            )
        )
    return out_rows


def _stream_for(stage, topo):
    streams = {
        "fit": partial(worlds, "development", repeats=4),
        "gulf": partial(future_worlds, transfer=True),
        "atlantic": atlantic,
        "pacific": pacific,
        "atlantic2021": trace,
        "california": california,
        "fresh": fresh,
    }
    return streams[stage](topo)


def _bootstrap_ci(pos_rows, arm_name, ref_name="baseline"):
    blocks = np.zeros((26, 3))
    for r in pos_rows:
        ok = int(r["arms"][arm_name][0] == r["target"])
        ref = int(r["arms"][ref_name][0] == r["target"])
        blocks[r["block"]] += (ok, ok - ref, 1)
    idx = np.random.default_rng(193).integers(26, size=(2000, 26))
    draw = blocks[idx].sum(axis=1)
    draw = draw[draw[:, 2] > 0]
    rate_ci = (100.0 * np.quantile(draw[:, 0] / draw[:, 2], [0.025, 0.975])).tolist()
    delta_ci = (100.0 * np.quantile(draw[:, 1] / draw[:, 2], [0.025, 0.975])).tolist()
    return [round(x, 3) for x in rate_ci], [round(x, 3) for x in delta_ci]


def _paired_counts(pos_rows, arm_name, ref_name):
    gain = sum(r["arms"][arm_name][0] == r["target"] and r["arms"][ref_name][0] != r["target"] for r in pos_rows)
    loss = sum(r["arms"][arm_name][0] != r["target"] and r["arms"][ref_name][0] == r["target"] for r in pos_rows)
    return gain, loss


def _load_jsonl_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _quantiles(vals):
    arr = np.asarray(vals, dtype=float)
    return {
        "p10": round(float(np.quantile(arr, 0.10)), 3),
        "p25": round(float(np.quantile(arr, 0.25)), 3),
        "p50": round(float(np.quantile(arr, 0.50)), 3),
        "p75": round(float(np.quantile(arr, 0.75)), 3),
        "p90": round(float(np.quantile(arr, 0.90)), 3),
        "p95": round(float(np.quantile(arr, 0.95)), 3),
        "max": round(float(arr.max()), 3),
        "mean": round(float(arr.mean()), 3),
    }


def main():
    t0 = time.time()
    sota_specs = load_locked_sota_specs()
    all_stages = ("fit",) + COHORTS
    merged_by_stage = {}

    with ProcessPoolExecutor(6) as pool:
        for stage in all_stages:
            surplus_rows = _load_jsonl_gz(SURPLUS_DIR / f"{stage}-missions.jsonl.gz")
            lookup = {(r["seed"], r["topology"], r["scenario"]): r for r in surplus_rows}
            assert len(lookup) == len(surplus_rows)

            if stage != "fresh":
                frontier_rows = _load_jsonl_gz(OUT_DIR / f"{stage}-missions.jsonl.gz")
                for fr in frontier_rows:
                    key = (fr["seed"], fr["topology"], fr["scenario"])
                    sr = lookup[key]
                    assert sr["target"] == fr["target"]
                    for arm in ("baseline", "chronological", "prefix5", "wake7_0"):
                        sr["arms"][arm] = fr["arms"][arm]
                    if "commit210" in fr["arms"]:
                        sr["arms"]["commit210"] = fr["arms"]["commit210"]
                    if "oracle" in fr:
                        sr["oracle"] = fr["oracle"]
            else:
                for sr in surplus_rows:
                    sr["arms"]["wake7_0"] = sr["arms"]["wake"]

            for topo in TOPO:
                fn = partial(_eval_world_extra, stage=stage, topo=topo, sota_specs=sota_specs)
                for batch in pool.map(fn, _stream_for(stage, topo), chunksize=8):
                    for ex in batch:
                        key = (ex["seed"], ex["topology"], ex["scenario"])
                        sr = lookup[key]
                        assert sr["target"] == ex["target"]
                        assert sr["arms"]["surplus"] == ex["arms"]["surplus"], (stage, key)
                        for arm, val in ex["arms"].items():
                            if arm != "surplus":
                                sr["arms"][arm] = val
                        sr["bg_vs"] = ex["bg_vs"]
                        sr["caps"] = dict(
                            battery=ex["battery"],
                            energy4=ex["energy4"],
                            deadline=ex["deadline"],
                            storage=ex["storage_cap"],
                        )
            merged_by_stage[stage] = surplus_rows

    with (SURPLUS_DIR / "conditions.csv").open("r", encoding="utf-8-sig", newline="") as f:
        cond_csv = list(csv.DictReader(f))
    cond_map = {(r["cohort"], r["topology"], r["condition"]): r for r in cond_csv}
    fresh_oracle = json.loads((SURPLUS_DIR / "fresh-oracle.json").read_text(encoding="utf-8"))
    assessment = json.loads((SURPLUS_DIR / "assessment.json").read_text(encoding="utf-8"))

    cells = []
    macro_pos = {p: 0 for p in ALL_POLICIES}
    macro_neg = {p: 0 for p in ALL_POLICIES}
    macro_wrong = {p: 0 for p in ALL_POLICIES}
    macro_pre_bytes = {p: [] for p in ALL_POLICIES}
    macro_post_bytes = {p: [] for p in ALL_POLICIES}
    macro_time = {p: [] for p in ALL_POLICIES}
    macro_energy_pct = {p: [] for p in ALL_POLICIES}
    macro_pre_pct = {p: [] for p in ALL_POLICIES}
    macro_storage_pct = {p: [] for p in ALL_POLICIES}
    macro_auv_pct = {p: [] for p in ALL_POLICIES}
    macro_normal_bytes = {p: [] for p in ALL_POLICIES}

    eval_rows = []
    for cohort in COHORTS:
        rows = merged_by_stage[cohort]
        eval_rows.extend(rows)
        for topo in TOPO:
            for scene in SCENES:
                group = [r for r in rows if r["topology"] == topo and r["scenario"] == scene]
                pos = [r for r in group if r["target"] is not None and r["target"] >= 0]
                neg = [r for r in group if r["target"] == -1]
                cr = cond_map[(cohort, topo, scene)]
                assert len(pos) == int(cr["positive"])
                assert len(neg) == int(cr["negative_tasks"])

                arms_out = {}
                for p in ALL_POLICIES:
                    hits = sum(r["arms"][p][0] == r["target"] for r in pos)
                    early = sum(r["arms"][p][1] == r["target"] for r in pos)
                    neg_hits = sum(r["arms"][p][0] == -1 for r in neg)
                    wrong = sum(r["arms"][p][0] is not None and r["arms"][p][0] != r["target"] for r in group)
                    assert wrong == 0
                    rate_ci, delta_ci = _bootstrap_ci(pos, p, "baseline")
                    if p == "surplus":
                        rate_ci = [float(cr["ci_low"]), float(cr["ci_high"])]
                        delta_ci = [float(cr["paired_ci_low_pp"]), float(cr["paired_ci_high_pp"])]
                    arms_out[p] = dict(
                        pos_hits=hits,
                        pos_pct=round(100.0 * hits / len(pos), 2),
                        early=early,
                        post=hits - early,
                        neg_hits=neg_hits,
                        neg_pct=round(100.0 * neg_hits / len(neg), 2),
                        rate_ci=rate_ci,
                        delta_ci=delta_ci,
                        mean_pre=round(float(np.mean([r["arms"][p][2] for r in group])), 2),
                        mean_post=round(float(np.mean([r["arms"][p][3] for r in group])), 2),
                        mean_time=round(float(np.mean([r["arms"][p][5] for r in group])), 2),
                        mean_normal=round(float(np.mean([r["arms"][p][8] for r in group])), 2),
                    )
                    macro_pos[p] += hits
                    macro_neg[p] += neg_hits
                    macro_wrong[p] += wrong
                    for r in group:
                        v = r["arms"][p]
                        c = r["caps"]
                        macro_pre_bytes[p].append(v[2])
                        macro_post_bytes[p].append(v[3])
                        macro_time[p].append(v[5])
                        macro_pre_pct[p].append(100.0 * v[2] / 384.0)
                        macro_energy_pct[p].append(100.0 * v[4] / c["battery"])
                        macro_storage_pct[p].append(100.0 * v[6] / c["storage"])
                        macro_auv_pct[p].append(100.0 * v[7] / c["energy4"])
                        macro_normal_bytes[p].append(v[8])

                bg_vs_sota_arms = {
                    s: {
                        "lost": sum(r["bg_vs"][s][0] for r in group),
                        "gained": sum(r["bg_vs"][s][1] for r in group),
                    }
                    for s in EXTERNAL_SOTA
                }
                cells.append(
                    dict(
                        cohort=cohort,
                        topology=topo,
                        scenario=scene,
                        total=len(group),
                        positive=len(pos),
                        negative=len(neg),
                        paid_oracle=int(cr["paid_frame_optimum"]),
                        reallocated_oracle=int(cr["reallocated_optimum"]),
                        paired_gain=int(cr["paired_gain"]),
                        paired_loss=int(cr["paired_loss"]),
                        background_lost=int(cr["background_lost"]),
                        background_gained=int(cr["background_gained"]),
                        bg_vs_sota=bg_vs_sota_arms,
                        arms=arms_out,
                    )
                )

    total_pos = assessment["positive"]
    total_neg = assessment["negative"]
    macro = {}
    for p in ALL_POLICIES:
        cell_pcts = [100.0 * c["arms"][p]["pos_hits"] / c["positive"] for c in cells]
        pass95 = sum(1 for pct in cell_pcts if pct >= 95.0 - 1e-12)
        macro[p] = dict(
            pos_hits=macro_pos[p],
            pos_pct=round(100.0 * macro_pos[p] / total_pos, 2),
            neg_hits=macro_neg[p],
            neg_pct=round(100.0 * macro_neg[p] / total_neg, 2),
            wrong=macro_wrong[p],
            min_cell_pct=round(min(cell_pcts), 2),
            cells_ge_95=pass95,
            mean_pre=round(float(np.mean(macro_pre_bytes[p])), 2),
            mean_post=round(float(np.mean(macro_post_bytes[p])), 2),
            mean_time=round(float(np.mean(macro_time[p])), 2),
            mean_normal=round(float(np.mean(macro_normal_bytes[p])), 2),
            budget_pct=dict(
                pre_bytes=_quantiles(macro_pre_pct[p]),
                node_energy=_quantiles(macro_energy_pct[p]),
                storage=_quantiles(macro_storage_pct[p]),
                auv_energy=_quantiles(macro_auv_pct[p]),
            ),
        )

    best_sota = max(
        EXTERNAL_SOTA,
        key=lambda s: (macro[s]["pos_hits"], macro[s]["min_cell_pct"], macro[s]["neg_hits"]),
    )

    # Global paired comparison of SurplusCheckpoint against best_sota and Duty-Throttled (baseline).
    all_eval_pos = [r for r in eval_rows if r["target"] is not None and r["target"] >= 0]
    for ref_name in (best_sota, "baseline"):
        g_cnt, l_cnt = _paired_counts(all_eval_pos, "surplus", ref_name)
        macro["surplus"][f"paired_vs_{ref_name}"] = dict(gain=g_cnt, loss=l_cnt)
    macro["surplus"]["bg_vs_best_sota"] = dict(
        lost=sum(c["bg_vs_sota"][best_sota]["lost"] for c in cells),
        gained=sum(c["bg_vs_sota"][best_sota]["gained"] for c in cells),
    )

    # Cohort-level combined-stress aggregates (ring, chain, branch)
    cohort_combined = {}
    for cohort in COHORTS:
        rows = [r for r in merged_by_stage[cohort] if r["scenario"] == "combined"]
        ring_rows = [r for r in rows if r["topology"] == "standard"]
        chain_rows = [r for r in rows if r["topology"] == "chain"]
        branch_rows = [r for r in rows if r["topology"] == "branch"]
        c_ring = cond_map[(cohort, "standard", "combined")]
        c_chain = cond_map[(cohort, "chain", "combined")]
        c_branch = cond_map[(cohort, "branch", "combined")]
        ring_pos = [r for r in ring_rows if r["target"] is not None and r["target"] >= 0]
        chain_pos = [r for r in chain_rows if r["target"] is not None and r["target"] >= 0]
        branch_pos = [r for r in branch_rows if r["target"] is not None and r["target"] >= 0]

        def _agg(sub_rows, sub_pos, r_fix, r_opt, cond_row):
            res = {
                "n_pos": len(sub_pos),
                "n_neg": sum(r["target"] == -1 for r in sub_rows),
                "paid_oracle_hits": r_fix,
                "paid_oracle_pct": round(100.0 * r_fix / len(sub_pos), 2),
                "opt_oracle_hits": r_opt,
                "opt_oracle_pct": round(100.0 * r_opt / len(sub_pos), 2),
                "paired_gain": int(cond_row["paired_gain"]),
                "paired_loss": int(cond_row["paired_loss"]),
                "arms": {},
            }
            for p in ALL_POLICIES:
                hits = sum(r["arms"][p][0] == r["target"] for r in sub_pos)
                nhits = sum(r["arms"][p][0] == -1 for r in sub_rows if r["target"] == -1)
                rc, dc_base = _bootstrap_ci(sub_pos, p, "baseline")
                _, dc_sota = _bootstrap_ci(sub_pos, p, best_sota)
                pg, pl = _paired_counts(sub_pos, p, best_sota)
                if p == "surplus":
                    rc = [float(cond_row["ci_low"]), float(cond_row["ci_high"])]
                    dc_base = [float(cond_row["paired_ci_low_pp"]), float(cond_row["paired_ci_high_pp"])]
                res["arms"][p] = dict(
                    hits=hits,
                    pct=round(100.0 * hits / len(sub_pos), 2),
                    neg_hits=nhits,
                    neg_pct=round(100.0 * nhits / res["n_neg"], 2),
                    rate_ci=rc,
                    delta_ci=dc_base,
                    delta_ci_vs_sota=dc_sota,
                    paired_vs_sota=[pg, pl],
                )
            return res

        cohort_combined[cohort] = dict(
            ring=_agg(ring_rows, ring_pos, int(c_ring["paid_frame_optimum"]), int(c_ring["reallocated_optimum"]), c_ring),
            chain=_agg(chain_rows, chain_pos, int(c_chain["paid_frame_optimum"]), int(c_chain["reallocated_optimum"]), c_chain),
            branch=_agg(branch_rows, branch_pos, int(c_branch["paid_frame_optimum"]), int(c_branch["reallocated_optimum"]), c_branch),
        )

    # Topology x Stress aggregation across all 6 cohorts (Table 4)
    topo_stress = {}
    for topo in TOPO:
        for scene in SCENES:
            sub_cells = [c for c in cells if c["topology"] == topo and c["scenario"] == scene]
            sub_rows = [r for r in eval_rows if r["topology"] == topo and r["scenario"] == scene]
            pos = [r for r in sub_rows if r["target"] is not None and r["target"] >= 0]
            neg = [r for r in sub_rows if r["target"] == -1]
            r_fix = sum(c["paid_oracle"] for c in sub_cells)
            r_opt = sum(c["reallocated_oracle"] for c in sub_cells)
            entry = dict(
                n_pos=len(pos),
                n_neg=len(neg),
                paid_oracle_hits=r_fix,
                paid_oracle_pct=round(100.0 * r_fix / len(pos), 2),
                opt_oracle_hits=r_opt,
                opt_oracle_pct=round(100.0 * r_opt / len(pos), 2),
                bg_lost=sum(c["background_lost"] for c in sub_cells),
                bg_gain=sum(c["background_gained"] for c in sub_cells),
                bg_sota_lost=sum(c["bg_vs_sota"][best_sota]["lost"] for c in sub_cells),
                bg_sota_gain=sum(c["bg_vs_sota"][best_sota]["gained"] for c in sub_cells),
                arms={},
            )
            for p in ALL_POLICIES:
                hits = sum(r["arms"][p][0] == r["target"] for r in pos)
                early = sum(r["arms"][p][1] == r["target"] for r in pos)
                nhits = sum(r["arms"][p][0] == -1 for r in neg)
                entry["arms"][p] = dict(
                    hits=hits,
                    pct=round(100.0 * hits / len(pos), 2),
                    early=early,
                    post=hits - early,
                    neg_hits=nhits,
                    neg_pct=round(100.0 * nhits / len(neg), 2),
                    mean_pre=round(float(np.mean([r["arms"][p][2] for r in sub_rows])), 2),
                    mean_time=round(float(np.mean([r["arms"][p][5] for r in sub_rows])), 2),
                    mean_normal=round(float(np.mean([r["arms"][p][8] for r in sub_rows])), 2),
                )
            topo_stress[f"{topo}/{scene}"] = entry

    # Cohort x Stress background telemetry gains + mean normal bytes
    cohort_telemetry = {}
    for cohort in COHORTS:
        cohort_telemetry[cohort] = {}
        for scene in SCENES:
            sub_cells = [c for c in cells if c["cohort"] == cohort and c["scenario"] == scene]
            sub_rows = [r for r in merged_by_stage[cohort] if r["scenario"] == scene]
            cohort_telemetry[cohort][scene] = dict(
                bg_lost=sum(c["background_lost"] for c in sub_cells),
                bg_gained=sum(c["background_gained"] for c in sub_cells),
                bg_sota_lost=sum(c["bg_vs_sota"][best_sota]["lost"] for c in sub_cells),
                bg_sota_gained=sum(c["bg_vs_sota"][best_sota]["gained"] for c in sub_cells),
                baseline_normal_mean=round(float(np.mean([r["arms"]["baseline"][8] for r in sub_rows])), 2),
                best_sota_normal_mean=round(float(np.mean([r["arms"][best_sota][8] for r in sub_rows])), 2),
                surplus_normal_mean=round(float(np.mean([r["arms"]["surplus"][8] for r in sub_rows])), 2),
            )

    # ECDF of recovery latency (time slots) on fresh (California 2023) combined positive missions
    fresh_comb_pos = [
        r for r in merged_by_stage["fresh"]
        if r["scenario"] == "combined" and r["target"] is not None and r["target"] >= 0
    ]
    max_t = max(r["arms"][p][5] for r in fresh_comb_pos for p in ALL_POLICIES)
    ecdf_t = list(range(0, max_t + 1))
    ecdf_curves = {}
    for p in ALL_POLICIES:
        curve = []
        for t_cut in ecdf_t:
            certified_by_t = sum(
                1 for r in fresh_comb_pos
                if r["arms"][p][0] == r["target"] and r["arms"][p][5] <= t_cut
            )
            curve.append(round(100.0 * certified_by_t / len(fresh_comb_pos), 2))
        ecdf_curves[p] = curve

    # Oracle macro totals across 54 cells
    oracle_macro = dict(
        paid_hits=sum(c["paid_oracle"] for c in cells),
        paid_pct=round(100.0 * sum(c["paid_oracle"] for c in cells) / total_pos, 2),
        paid_min_cell_pct=round(min(100.0 * c["paid_oracle"] / c["positive"] for c in cells), 2),
        opt_hits=sum(c["reallocated_oracle"] for c in cells),
        opt_pct=round(100.0 * sum(c["reallocated_oracle"] for c in cells) / total_pos, 2),
        opt_min_cell_pct=round(min(100.0 * c["reallocated_oracle"] / c["positive"] for c in cells), 2),
    )

    # Development cohort summary (fit: 2,808 rows)
    fit_rows = merged_by_stage["fit"]
    fit_pos = [r for r in fit_rows if r["target"] is not None and r["target"] >= 0]
    fit_neg = [r for r in fit_rows if r["target"] == -1]
    dev_summary = {}
    for p in ALL_POLICIES:
        cell_rates = []
        for topo in TOPO:
            for scene in SCENES:
                sub = [r for r in fit_pos if r["topology"] == topo and r["scenario"] == scene]
                cell_rates.append(100.0 * sum(r["arms"][p][0] == r["target"] for r in sub) / len(sub))
        hits = sum(r["arms"][p][0] == r["target"] for r in fit_pos)
        nhits = sum(r["arms"][p][0] == -1 for r in fit_neg)
        dev_summary[p] = dict(
            pos_hits=hits,
            pos_pct=round(100.0 * hits / len(fit_pos), 2),
            neg_hits=nhits,
            neg_pct=round(100.0 * nhits / len(fit_neg), 2),
            min_cell_pct=round(min(cell_rates), 2),
            mean_pre=round(float(np.mean([r["arms"][p][2] for r in fit_rows])), 2),
        )

    guided_val = json.loads((GUIDED_DIR / "validation-summary.json").read_text(encoding="utf-8"))
    guided_miss = json.loads((GUIDED_DIR / "validation-miss-audit.json").read_text(encoding="utf-8"))
    asym = json.loads((ASYM_DIR / "summary.json").read_text(encoding="utf-8"))
    tuning_saved = json.loads(TUNING_PATH.read_text(encoding="utf-8")) if TUNING_PATH.exists() else {}

    out = dict(
        elapsed_sec=round(time.time() - t0, 2),
        best_sota=best_sota,
        sota_tuning={k: v["best"] for k, v in tuning_saved.items()},
        assessment=assessment,
        oracle_macro=oracle_macro,
        macro=macro,
        dev=dict(total=len(fit_rows), positive=len(fit_pos), negative=len(fit_neg), arms=dev_summary),
        cohort_combined=cohort_combined,
        topo_stress=topo_stress,
        cohort_telemetry=cohort_telemetry,
        ecdf_fresh_combined=dict(t_slots=ecdf_t, n_pos=len(fresh_comb_pos), curves=ecdf_curves),
        guided_validation=dict(overall=guided_val["overall"], miss_counts=guided_miss["counts"]),
        asymmetric_validation=dict(
            overall=asym["validation"]["overall"],
            promotion=asym["promotion_decision"],
        ),
        cells=cells,
    )
    out_path = OUT_DIR / "ch6-summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} in {out['elapsed_sec']}s (best_sota={best_sota})")
    for p in ALL_POLICIES:
        m = macro[p]
        print(
            f"  {p:14s}: pos={m['pos_hits']}/{total_pos} ({m['pos_pct']:.2f}%), "
            f"min_cell={m['min_cell_pct']:.2f}% ({m['cells_ge_95']}/54 >=95%), "
            f"neg={m['neg_hits']}/{total_neg} ({m['neg_pct']:.2f}%), wrong={m['wrong']}"
        )
    print(f"  oracle_paid   : {oracle_macro['paid_hits']}/{total_pos} ({oracle_macro['paid_pct']:.2f}%), min={oracle_macro['paid_min_cell_pct']:.2f}%")
    print(f"  oracle_opt    : {oracle_macro['opt_hits']}/{total_pos} ({oracle_macro['opt_pct']:.2f}%), min={oracle_macro['opt_min_cell_pct']:.2f}%")


if __name__ == "__main__":
    main()
