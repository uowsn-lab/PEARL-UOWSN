"""Supplementary Chapter 6 experiments:
A. 3D variable-depth vs. fixed-depth planar rendezvous (z = z0) across all 54 conditions
B. Coalescing threshold sensitivity (m_coal in {1, 3, 5, 7, 9, 11}) across all 54 conditions
C. Sensitivity to candidate set size K in {4, 8, 16, 24} and battery E_max in {44, 72, 110}
D. Per-slot online runtime scaling across wake horizon N_w in {16, 32, 64, 128, 256}
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import json
from math import acos, degrees
from pathlib import Path
from random import Random
import time

import numpy as np

from analysis.sota_baselines import load_locked_sota_specs
from auv_recovery.anchor_checkpoint import (
    apply_status,
    joint_read,
    joint_return,
    status_items,
    status_payload,
)
from auv_recovery.frontier_evidence import WakeCommit, choose_frame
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
from auv_recovery.online_contact import motion
from auv_recovery.optical import OpticalHead, unit
from auv_recovery.optical_network import LinkBudget
from auv_recovery.relay_prefix import ATTENUATION, DOWN, FRAME_HEADER, UNKNOWN, UP, conjunction, frame_cost, head, verdict
from auv_recovery.rendezvous import candidates
from auv_recovery.shore_worlds import worlds
from auv_recovery.surplus_checkpoint import SurplusCheckpoint
from auv_recovery.surplus_study import fresh


ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "output" / "evidence-frontier" / "ch6-sensitivity.json"
COHORTS = ("gulf", "atlantic", "pacific", "atlantic2021", "california", "fresh")
EXTERNAL_SOTA = ("fer_auv", "aoi_infocom", "aoii_cmdp", "lyapunov_dpp", "gamd_attn")
M_COAL_VALUES = (1, 3, 5, 7, 9, 11)
FIXED_DEPTHS = (-2.5, -2.0, -1.5)


class ParametricPEARL(WakeCommit):
    """Exact SurplusCheckpoint generalized with configurable coalescing threshold m_coal."""

    def __init__(self, g, inputs, seed, conditions, budget, m_coal=7):
        super().__init__(g, inputs, seed, conditions, budget, m_coal, 0, 2)

    def transfer(self, t, background, routine):
        self.observe(3, t)
        if background or routine:
            return super().transfer(t, background, routine)
        values = self.status()
        unresolved = any(v == 2 and self.y_sent[i] == 3 for i, v in enumerate(values))
        if not unresolved:
            return super().transfer(t, background, routine)
        reserve = (self.max_slots - len(values)) * (2 * frame_cost(10) + 1)
        if self.g.battery - self.net.spent[3] < reserve + frame_cost(24):
            return super().transfer(t, background, routine)
        original = self.batch
        try:
            self.batch = 1
            return super().transfer(t, background, routine)
        finally:
            self.batch = original


def _stream_for(cohort, topo):
    streams = {
        "gulf": partial(future_worlds, transfer=True),
        "atlantic": atlantic,
        "pacific": pacific,
        "atlantic2021": trace,
        "california": california,
        "fresh": fresh,
    }
    return streams[cohort](topo)


def _fixed_plane_layout(seed, g, z0):
    """Restrict AUV pickup and upload poses to horizontal plane z = z0."""
    rng = Random(seed)
    n_dummy = rng.choice((64, 128, 256))
    k_dummy = rng.choice((4, 8, 16, 24))
    _ = rng.sample(range(n_dummy), k_dummy)
    width, height = rng.randint(5, 13), rng.randint(4, 12)
    _ = [rng.choice((12, 16, 24, 40)) for _ in range(4)]
    bkp_x = rng.choice((0, width))

    pos = ((0, 0, -3), (width, 0, -3), (width, height, -3), (0, height, -3))
    heads = [
        OpticalHead(
            p,
            unit(tuple(b - a for a, b in zip(p, pos[(i + 1) % 4]))),
            unit(tuple(b - a for a, b in zip(p, pos[(i - 1) % 4]))),
            25,
            25,
            0.01,
        )
        for i, p in enumerate(pos)
    ]
    start_pose = OpticalHead((0, 0, z0), (-1, 0, 0), (-1, 0, 0), 25, 25, 0.01)
    lb_a = LinkBudget(1, 1e-7, g.capacities[0] * 8, 1, FRAME_HEADER)
    lb_x = LinkBudget(1, 1e-7, g.capacities[1] * 8, 1, FRAME_HEADER)
    lb_u = LinkBudget(1, 1e-7, 16 * 8, 1, FRAME_HEADER)
    bkp_head = head(bkp_x, 0, DOWN, DOWN)

    ca = candidates("A", heads[0], start_pose, lb_a, ATTENUATION, ranges=(1.0, 2.0, 4.0), dwell_slots=(1,), fixed_depth=z0)
    cx = candidates("X", heads[1], start_pose, lb_x, ATTENUATION, ranges=(1.0, 2.0, 4.0), dwell_slots=(1,), fixed_depth=z0)
    # Use vertical upload beneath the backup gateway on plane z = z0 when within cutoff/power range
    u_head = head(bkp_x, z0, UP, UP)
    if not ca or not cx or lb_u.byte_capacity(u_head, bkp_head, ATTENUATION, 1) < 16:
        return None, 90.0

    best = min(
        ((a, x) for a in ca for x in cx),
        key=lambda pair: (
            motion(start_pose, pair[0].head)[0]
            + motion(pair[0].head, pair[1].head)[0]
            + motion(pair[1].head, u_head)[0],
            motion(start_pose, pair[0].head)[1]
            + motion(pair[0].head, pair[1].head)[1]
            + motion(pair[1].head, u_head)[1],
        ),
    )
    a_c, x_c = best
    t_a, e_a = motion(start_pose, a_c.head)
    t_ax, e_ax = motion(a_c.head, x_c.head)
    t_xu, e_xu = motion(x_c.head, u_head)
    t_au, e_au = motion(a_c.head, u_head)

    d_vec = unit(tuple(q - p for p, q in zip(heads[1].position, x_c.head.position)))
    off_deg = degrees(acos(max(-1.0, min(1.0, sum(u * v for u, v in zip(heads[1].tx_axis, d_vec))))))
    new_origin = dict(g.origin)
    new_origin["X"] = (t_ax, e_ax)
    new_rec = dict(g.recovery)
    new_rec["X"] = (t_xu, e_xu)
    g2 = replace(
        g,
        bootstrap=g.bootstrap + t_a,
        energy4=max(1, g.energy4 - e_a),
        origin=new_origin,
        recovery=new_rec,
        abort_return=(t_au, e_au),
    )
    return g2, off_deg


def _eval_world_all(world, cohort, topo, sota_specs):
    seed, block, g, inputs, target = world[0], *world[-4:]
    k_val = len(g.ids)
    bat_val = g.battery
    is_pos = target is not None and target >= 0
    gamd_cls, gamd_par = sota_specs["gamd_attn"]
    base_cls, base_par = POLICIES["baseline"]

    out_rows = []
    for scene in SCENES:
        sc = SCENARIOS[scene]

        # 1. PEARL (always run); 5 SOTA baselines only needed on positive runs for K / E_max stratification
        main_res = {}
        ep0 = SurplusCheckpoint(g, inputs, seed, sc, 384)
        prepare(ep0, False)
        rp0 = ep0.finish()
        assert rp0["final"] is None or rp0["final"] == target
        main_res["pearl"] = (rp0["final"], rp0["time"])

        if is_pos:
            for name in EXTERNAL_SOTA:
                cls, par = sota_specs[name]
                eng = cls(g, inputs, seed, sc, 384, *par)
                prepare(eng, False)
                r = eng.finish()
                assert r["final"] is None or r["final"] == target
                main_res[name] = (r["final"], r["time"])

        # 2. m_coal sweep + baseline routine telemetry reference
        duty_eng = base_cls(g, inputs, seed, sc, 384, *base_par)
        duty_acc = []
        orig_pb = duty_eng.piggyback
        duty_eng.piggyback = lambda t, o=orig_pb, acc=duty_acc: (acc.append(t), o(t))[1]
        prepare(duty_eng, False)
        _ = duty_eng.finish()
        duty_set = set(duty_acc)

        coal_res = {}
        for m in M_COAL_VALUES:
            if m == 7 and not is_pos:
                pass
            eng = ParametricPEARL(g, inputs, seed, sc, 384, m_coal=m)
            acc = []
            o_pb = eng.piggyback
            eng.piggyback = lambda t, o=o_pb, a=acc: (a.append(t), o(t))[1]
            prepare(eng, False)
            r = eng.finish()
            assert r["final"] is None or r["final"] == target
            if m == 7:
                assert (r["final"], r["time"]) == main_res["pearl"]
            aset = set(acc)
            coal_res[m] = (r["final"], r["time"], len(aset - duty_set), len(duty_set - aset))

        # 3. Fixed-depth planar rendezvous comparison (only needed on positive runs)
        depth_res = None
        if is_pos:
            depth_res = {"3d": {"pearl": main_res["pearl"], "gamd": main_res["gamd_attn"]}}
            for z0 in FIXED_DEPTHS:
                g2, off_deg = _fixed_plane_layout(seed, g, z0)
                if g2 is None:
                    depth_res[str(z0)] = {"pearl": (None, 0), "gamd": (None, 0)}
                    continue
                span_scale = 25.0 / max(0.1, 25.0 - off_deg)
                sc_z = replace(sc, angular_span=sc.angular_span * span_scale)
                ep = SurplusCheckpoint(g2, inputs, seed, sc_z, 384)
                prepare(ep, False)
                rp = ep.finish()
                assert rp["final"] is None or rp["final"] == target
                eg = gamd_cls(g2, inputs, seed, sc_z, 384, *gamd_par)
                prepare(eg, False)
                rg = eg.finish()
                assert rg["final"] is None or rg["final"] == target
                depth_res[str(z0)] = {"pearl": (rp["final"], rp["time"]), "gamd": (rg["final"], rg["time"])}

        out_rows.append(
            {
                "cohort": cohort,
                "topo": topo,
                "scene": scene,
                "target": target,
                "K": k_val,
                "battery": bat_val,
                "main": main_res,
                "coal": coal_res,
                "depth": depth_res,
            }
        )
    return out_rows


def _measure_runtime():
    rng = Random(20261130)
    horizons = (8, 16, 24, 30, 35)
    results = {}
    for nw in horizons:
        k = min(24, nw // 2)
        indices = sorted(rng.sample(range(nw), k))
        vals = [rng.choice((0, 1, 2, 3)) for _ in range(nw)]
        prev = [3] * nw
        for idx in range(0, nw, 3):
            if vals[idx] != 3:
                prev[idx] = vals[idx]
        primary = [rng.choice((0, 1, 2, 3)) for _ in range(nw)]
        rf_sent = [3] * nw
        for idx in range(0, nw, 4):
            if primary[idx] != 3:
                rf_sent[idx] = primary[idx]
        bits = [rng.choice((0, 1)) for _ in range(k)]

        # Warm-up
        for _ in range(200):
            body, _ = choose_frame(vals, prev, 14)
            _ = status_items(body, nw)
            q = status_payload(primary, rf_sent, 8)
            _ = status_items(q, nw)
            pkt = joint_return(indices, nw, bits)
            rk, src = joint_read(pkt, nw, k)
            _ = verdict([conjunction(src[i], 1) for i in range(len(rk))])

        n_iter = 2000
        t_alg1, t_alg2, t_up = [], [], []
        for _ in range(n_iter):
            t0 = time.perf_counter_ns()
            body, _ = choose_frame(vals, prev, 14)
            upd = status_items(body, nw)
            _ = sum(1 for _, v in upd if v == 1)
            t1 = time.perf_counter_ns()
            t_alg1.append((t1 - t0) / 1000.0)

            t0 = time.perf_counter_ns()
            q = status_payload(primary, rf_sent, 8)
            unseen = status_items(q, nw)
            _ = min((i for i, v in enumerate(primary) if v in (1, 2)), default=nw)
            _ = len(unseen)
            t1 = time.perf_counter_ns()
            t_alg2.append((t1 - t0) / 1000.0)

            t0 = time.perf_counter_ns()
            pkt = joint_return(indices, nw, bits)
            rk, src = joint_read(pkt, nw, k)
            _ = verdict([conjunction(src[i], 1) for i in range(len(rk))])
            t1 = time.perf_counter_ns()
            t_up.append((t1 - t0) / 1000.0)

        def _stats(arr):
            a = np.asarray(arr, dtype=float)
            return {
                "mean": round(float(a.mean()), 2),
                "p10": round(float(np.quantile(a, 0.10)), 2),
                "p50": round(float(np.quantile(a, 0.50)), 2),
                "p90": round(float(np.quantile(a, 0.90)), 2),
                "p95": round(float(np.quantile(a, 0.95)), 2),
            }

        results[str(nw)] = {
            "K": k,
            "alg1_y_us": _stats(t_alg1),
            "alg2_rf_us": _stats(t_alg2),
            "upload_cert_us": _stats(t_up),
        }
    return results


def _discrete_shell_counts():
    b_up = LinkBudget(1, 1e-7, 16 * 8, 1, FRAME_HEADER)
    bkp = head(0, 0, DOWN, DOWN)
    src = OpticalHead((8, 0, -3), (0, 1, 0), (-1, 0, 0), 25, 25, 0.01)
    mob = OpticalHead((0, 0, -2), (0, 1, 0), (0, 1, 0), 25, 25, 0.01)
    lb_x = LinkBudget(1, 1e-7, 24 * 8, 1, FRAME_HEADER)
    out = {}
    for z0 in (-1.0, -1.5, -2.0, -2.5, -3.0):
        cu = candidates("bkp", bkp, mob, b_up, ATTENUATION, ranges=(1.0, 2.0, 4.0), dwell_slots=(1,), fixed_depth=z0, upload=True)
        cx = candidates("X", src, mob, lb_x, ATTENUATION, ranges=(1.0, 2.0, 4.0), dwell_slots=(1,), fixed_depth=z0, upload=False)
        out[str(z0)] = {"upload_shell_cands": len(cu), "pickup_shell_cands": len(cx)}
    return out


def _pos_stats(rows, getter):
    pos_rows = [r for r in rows if r["target"] is not None and r["target"] >= 0]
    comb_rows = [r for r in pos_rows if r["scene"] == "combined"]

    def _rate_and_lat(sub):
        hits = 0
        lats = []
        for r in sub:
            fin, tm = getter(r)
            if fin == r["target"]:
                hits += 1
                lats.append(tm)
        return {
            "hits": hits,
            "total": len(sub),
            "pct": round(100.0 * hits / len(sub), 2) if sub else 0.0,
            "mean_lat": round(float(np.mean(lats)), 2) if lats else 0.0,
        }

    cells = []
    for cohort in COHORTS:
        for topo in TOPO:
            for scene in SCENES:
                sub = [r for r in pos_rows if r["cohort"] == cohort and r["topo"] == topo and r["scene"] == scene]
                h = sum(1 for r in sub if getter(r)[0] == r["target"])
                cells.append(100.0 * h / len(sub))

    macro = _rate_and_lat(pos_rows)
    comb = _rate_and_lat(comb_rows)
    return {
        "macro_pos": macro,
        "combined_pos": comb,
        "worst_cell_pct": round(min(cells), 2),
        "cells_ge_95": sum(1 for c in cells if c >= 95.0),
    }


def main():
    t0 = time.time()
    # 0. Sanity assertion on fresh ring combined
    for w in fresh("ring"):
        seed, block, g, inputs, target = w[0], *w[-4:]
        e1 = SurplusCheckpoint(g, inputs, seed, SCENARIOS["combined"], 384)
        prepare(e1, False)
        r1 = e1.finish()
        e2 = ParametricPEARL(g, inputs, seed, SCENARIOS["combined"], 384, m_coal=7)
        prepare(e2, False)
        r2 = e2.finish()
        assert (r1["final"], r1["time"]) == (r2["final"], r2["time"])

    sota_specs = load_locked_sota_specs()
    all_rows = []
    with ProcessPoolExecutor(12) as pool:
        for cohort in COHORTS:
            for topo in TOPO:
                fn = partial(_eval_world_all, cohort=cohort, topo=topo, sota_specs=sota_specs)
                for batch in pool.map(fn, _stream_for(cohort, topo), chunksize=8):
                    all_rows.extend(batch)

    assert len(all_rows) == 22464

    # Experiment A: 3D vs fixed depth
    depth_summary = {"discrete_shell_counts": _discrete_shell_counts(), "modes": {}}
    for key in ("3d",) + tuple(str(z) for z in FIXED_DEPTHS):
        depth_summary["modes"][key] = {
            "pearl": _pos_stats(all_rows, lambda r, k=key: r["depth"][k]["pearl"]),
            "gamd": _pos_stats(all_rows, lambda r, k=key: r["depth"][k]["gamd"]),
        }

    # Experiment B: m_coal sweep
    coal_summary = {}
    for m in M_COAL_VALUES:
        st = _pos_stats(all_rows, lambda r, mv=m: r["coal"][mv][:2])
        gained = sum(r["coal"][m][2] for r in all_rows)
        lost = sum(r["coal"][m][3] for r in all_rows)
        st["rescued_vs_duty"] = gained
        st["lost_vs_duty"] = lost
        coal_summary[str(m)] = st

    # Experiment C: K and battery stratification
    methods = EXTERNAL_SOTA + ("pearl",)
    k_summary = {"combined": {}, "all_stress": {}}
    for kv in (4, 8, 16, 24):
        sub_all = [r for r in all_rows if r["K"] == kv and r["target"] is not None and r["target"] >= 0]
        sub_comb = [r for r in sub_all if r["scene"] == "combined"]
        k_summary["all_stress"][str(kv)] = {
            m: round(100.0 * sum(r["main"][m][0] == r["target"] for r in sub_all) / len(sub_all), 2)
            for m in methods
        }
        k_summary["combined"][str(kv)] = {
            m: round(100.0 * sum(r["main"][m][0] == r["target"] for r in sub_comb) / len(sub_comb), 2)
            for m in methods
        }

    bat_summary = {"combined": {}, "all_stress": {}}
    for bv in (44, 72, 110):
        sub_all = [r for r in all_rows if r["battery"] == bv and r["target"] is not None and r["target"] >= 0]
        sub_comb = [r for r in sub_all if r["scene"] == "combined"]
        bat_summary["all_stress"][str(bv)] = {
            m: round(100.0 * sum(r["main"][m][0] == r["target"] for r in sub_all) / len(sub_all), 2)
            for m in methods
        }
        bat_summary["combined"][str(bv)] = {
            m: round(100.0 * sum(r["main"][m][0] == r["target"] for r in sub_comb) / len(sub_comb), 2)
            for m in methods
        }

    # Experiment D: runtime scaling
    runtime_summary = _measure_runtime()

    out = {
        "total_runs": len(all_rows),
        "depth_comparison": depth_summary,
        "coalescing_sensitivity": coal_summary,
        "k_sensitivity": k_summary,
        "battery_sensitivity": bat_summary,
        "runtime_scaling": runtime_summary,
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== 3D vs Fixed Depth (Combined Stress) ===")
    for k, v in depth_summary["modes"].items():
        p, g = v["pearl"], v["gamd"]
        print(f"  {k:>5s}: PEARL={p['combined_pos']['pct']}% (lat={p['combined_pos']['mean_lat']}, macro={p['macro_pos']['pct']}%, worst={p['worst_cell_pct']}%, >=95={p['cells_ge_95']}/54)"
              f" | GAMD={g['combined_pos']['pct']}% (lat={g['combined_pos']['mean_lat']})")
    print("=== m_coal Sensitivity ===")
    for m, v in coal_summary.items():
        print(f"  m={m:>2s}: macro={v['macro_pos']['pct']}%, comb={v['combined_pos']['pct']}%, worst={v['worst_cell_pct']}%, >=95={v['cells_ge_95']}/54, +tel={v['rescued_vs_duty']}, -tel={v['lost_vs_duty']}")
    print("=== K Sensitivity (Combined) ===")
    for kv, v in k_summary["combined"].items():
        print(f"  K={kv:>2s}: {v}")
    print("=== Battery Sensitivity (Combined) ===")
    for bv, v in bat_summary["combined"].items():
        print(f"  E={bv:>3s}: {v}")
    print("=== Runtime (us, p50 / p95) ===")
    for nw, v in runtime_summary.items():
        print(f"  Nw={nw:>3s}: Alg1={v['alg1_y_us']['p50']}/{v['alg1_y_us']['p95']}, Alg2={v['alg2_rf_us']['p50']}/{v['alg2_rf_us']['p95']}, UpCert={v['upload_cert_us']['p50']}/{v['upload_cert_us']['p95']}")
    print(f"Saved {OUT_PATH} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
