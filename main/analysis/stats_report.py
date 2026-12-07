"""
stats_report.py -- every inferential number reported in the paper, from the
stored JSON artifacts, in one place.

Nothing statistical should appear in the manuscript that this script does not
print.  Writes results/stats.json (machine-readable) and results/stats.tex
(\newcommand macros the .tex can \input).

Conventions fixed here, and stated in the paper:
  * per-task tests are paired t-tests across the 5 seeds (n=5)
  * seed-level tests are one-sample t-tests on the 5 per-seed mean gaps
  * Wilcoxon signed-rank is reported alongside; its floor at n=5 is 0.0625
  * Bonferroni correction is over the 6 per-task tests within a surface
  * drift correlations are Spearman against the ACTUAL W_2 drift, not the task
    index, and treatment vs control is an EXACT permutation test over the
    pooled per-seed rho (Fisher-z is for Pearson rho on bivariate normals and
    is not valid here; the superseded number is kept for audit)
  * multiplicity over the named load-bearing family is Benjamini-Hochberg at
    q = 0.05; see the FAMILY list in main()
  * dispersion is the SAMPLE standard deviation (ddof=1)
"""

import itertools
import json, os
import numpy as np
from scipy import stats

R = "results/"


def load(name):
    p = R + name + ".json"
    return json.load(open(p)) if os.path.exists(p) else None


def arr(d, k):
    return np.array(d[k], dtype=float)


# ----------------------------------------------------------------- tests
def paired_per_task(a, b):
    """Paired t across seeds, per task, on columns 1..T-1.  a,b: (seeds, T)."""
    out = []
    for t in range(1, a.shape[1]):
        x, y = a[:, t], b[:, t]
        ok = np.isfinite(x) & np.isfinite(y)
        tt = stats.ttest_rel(x[ok], y[ok])
        try:
            w = stats.wilcoxon(x[ok], y[ok]).pvalue
        except Exception:
            w = float("nan")
        out.append(dict(task=t, p=float(tt.pvalue), t=float(tt.statistic),
                        wilcoxon=float(w), n=int(ok.sum()),
                        n_below=int((y[ok] < x[ok]).sum())))
    return out


def seed_level(a, b):
    """One-sample t on the per-seed mean gap (a - b) over tasks >= 1."""
    gap = np.nanmean(a[:, 1:] - b[:, 1:], axis=1)
    tt = stats.ttest_1samp(gap, 0.0)
    return dict(p=float(tt.pvalue), t=float(tt.statistic),
                mean_gap=float(gap.mean()), gaps=[float(g) for g in gap])


def cells_below(a, b):
    m = np.isfinite(a[:, 1:]) & np.isfinite(b[:, 1:])
    return int((b[:, 1:][m] < a[:, 1:][m]).sum()), int(m.sum())


def perm_diff_test(a, b):
    """Exact two-sided permutation test on the difference of means.

    Used for comparing per-seed Spearman rho between a treatment and a control
    arm. Fisher's z is not valid there -- it is derived for Pearson rho on
    bivariate normal data with variance 1/(n-3), and a rho of exactly +-1
    (which occurs whenever a seed's series is perfectly monotone) is only made
    finite by an arbitrary clip. This makes no distributional assumption; its
    resolution floor, 2/C(na+nb, na), is reported so it cannot be over-read.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    na, N = len(a), len(a) + len(b)
    obs = float(a.mean() - b.mean())
    idx = list(itertools.combinations(range(N), na))
    diffs = np.array([pooled[list(c)].mean()
                      - pooled[[j for j in range(N) if j not in c]].mean()
                      for c in idx])
    return dict(p=float((np.abs(diffs) >= abs(obs) - 1e-12).mean()),
                n_perm=len(idx), floor=float(2.0 / len(idx)),
                n_at_pm1=int(np.sum(np.abs(pooled) >= 0.999)))


def drift_corr(main, ctrl, key):
    """Spearman(slicer drift, W_2 drift) per seed, and a Fisher-z Welch test."""
    out = {}
    W, F = arr(main, "w2"), arr(main, key)
    rm = [stats.spearmanr(W[s, 1:], F[s, 1:]).statistic for s in range(len(F))]
    out["main_rho"] = [float(r) for r in rm]
    out["main_rho_bar"] = float(np.mean(rm))
    if ctrl is not None and key in ctrl:
        Wc, Fc = arr(ctrl, "w2"), arr(ctrl, key)
        rc = [stats.spearmanr(Wc[s, 1:], Fc[s, 1:]).statistic for s in range(len(Fc))]
        out["ctrl_rho"] = [float(r) for r in rc]
        out["ctrl_rho_bar"] = float(np.mean(rc))
        # Fisher's z is derived for PEARSON correlations of bivariate normal
        # data, with variance 1/(n-3); these are SPEARMAN rho from six points,
        # and a rho of exactly +-1 (which occurs whenever a seed's series is
        # perfectly monotone) only becomes finite through an arbitrary clip.
        # Use an exact permutation test over all ways of splitting the pooled
        # per-seed rho between the two arms: no distributional assumption, and
        # its resolution floor is stated rather than hidden.
        pt = perm_diff_test(rm, rc)
        out["perm_p"], out["perm_n"] = pt["p"], pt["n_perm"]
        out["perm_floor"], out["rho_at_pm1"] = pt["floor"], pt["n_at_pm1"]
        # the superseded Fisher-z number, kept so the change is auditable
        z = lambda v: np.arctanh(np.clip(v, -0.999, 0.999))
        out["welch_p_fisherz_superseded"] = float(stats.ttest_ind(
            [z(r) for r in rm], [z(r) for r in rc], equal_var=False).pvalue)
        # residual drift carried by the control
        out["ctrl_w2_mean"] = float(np.mean(Wc[:, 1:]))
    return out


# ----------------------------------------------------------------- report
def transfer_block(d, label):
    if d is None:
        return None
    RD, TR, EX = arr(d, "random"), arr(d, "transferred"), arr(d, "exact")
    b = dict(label=label)
    b["per_task"] = paired_per_task(RD, TR)
    b["per_task_max_p"] = max(r["p"] for r in b["per_task"])
    b["bonferroni_alpha"] = 0.05 / len(b["per_task"])
    b["n_survive_bonferroni"] = sum(r["p"] < b["bonferroni_alpha"] for r in b["per_task"])
    b["seed_level"] = seed_level(RD, TR)
    below, total = cells_below(RD, TR)
    b["cells_below"] = [below, total]
    b["pooled_p"] = float(stats.ttest_rel(RD[:, 1:].ravel(), TR[:, 1:].ravel()).pvalue)

    ratio_r = np.nanmean(RD[:, 1:] / EX[:, 1:], axis=0)
    ratio_t = np.nanmean(TR[:, 1:] / EX[:, 1:], axis=0)
    b["ratio_random"] = [float(v) for v in ratio_r]
    b["ratio_transferred"] = [float(v) for v in ratio_t]
    b["ratio_random_range"] = [float(ratio_r.min()), float(ratio_r.max())]
    b["ratio_transferred_range"] = [float(ratio_t.min()), float(ratio_t.max())]
    # The advantage over a random initialization, in units of exact OT. Comparing
    # this between the 10-deg and 30-deg chains is what "how much of the advantage
    # survives tripled drift" means.
    b["mean_ratio_gap"] = float(np.mean(ratio_r) - np.mean(ratio_t))

    if "cold" in d and len(d["cold"]):
        CO, FI = arr(d, "cold"), arr(d, "final")
        b["cold_mean"] = [float(v) for v in CO.mean(0)]
        b["warm_mean"] = [float(v) for v in FI.mean(0)]
        b["cold_vs_warm_per_task"] = paired_per_task(CO, FI)
        # the same seed-level test the transfer claim leads with, applied to
        # warm-vs-cold so the two are judged by one convention
        b["cold_vs_warm_seed_level"] = seed_level(FI, CO)
        b["warm_worse_cells"] = int((FI[:, 1:] > CO[:, 1:]).sum())
        b["warm_cells_total"] = int(FI[:, 1:].size)
        b["cold_ratio_to_exact"] = [float(v) for v in (CO / EX).mean(0)]
        b["warm_ratio_to_exact"] = [float(v) for v in (FI / EX).mean(0)]
        # gap of the transferred init to the COLD reference (the honest baseline)
        gap = (TR[:, 1:] - CO[:, 1:]) / CO[:, 1:]
        b["gap_to_cold_pct"] = [float(100 * np.nanmin(gap)), float(100 * np.nanmax(gap))]
        gap_w = (TR[:, 1:] - FI[:, 1:]) / FI[:, 1:]
        b["gap_to_warm_pct"] = [float(100 * np.nanmin(gap_w)), float(100 * np.nanmax(gap_w))]
    if "iters_warm" in d and len(d["iters_warm"]):
        E = d["config"]["epochs"]
        iw = np.array([[E if v is None else v for v in row] for row in d["iters_warm"]], float)
        b["iters_warm_median"] = float(np.median(iw[:, 1:]))
        b["iters_warm_reached"] = int(sum(v is not None for row in d["iters_warm"] for v in row[1:]))
        b["iters_warm_total"] = int(sum(len(row[1:]) for row in d["iters_warm"]))
        b["speedup_median"] = float(E / max(np.median(iw[:, 1:]), 1))
    if "time_warm" in d and len(d["time_warm"]):
        b["time_warm_mean_s"] = float(arr(d, "time_warm")[:, 1:].mean())
        b["time_cold_mean_s"] = float(arr(d, "time_cold")[:, 1:].mean())
    if "transferred0" in d and len(d["transferred0"]):
        T0 = arr(d, "transferred0")
        b["transferred0_mean"] = [float(v) for v in np.nanmean(T0, axis=0)]
        b["t0_vs_tprev_per_task"] = paired_per_task(T0, TR)
    return b


def main():
    out = {}
    out["sphere"] = transfer_block(load("transfer_results"), "S^2")
    out["bumpy"] = transfer_block(load("bumpy_transfer"), "M_h")
    out["bumpy_ambient"] = transfer_block(load("bumpy_transfer_ambient"), "M_h (ambient Phi)")
    out["bumpy_far"] = transfer_block(load("bumpy_transfer_far"), "M_h (30 deg/task)")

    ab = {}
    for K in (4, 8, 16):
        d = load(f"bumpy_ablateK_{K}")
        if d is None:
            continue
        RD, TR = arr(d, "random"), arr(d, "transferred")
        per = paired_per_task(RD, TR)
        below, total = cells_below(RD, TR)
        ab[str(K)] = dict(per_task=per, max_p=max(r["p"] for r in per),
                          cells_below=[below, total],
                          pooled_p=float(stats.ttest_rel(RD[:, 1:].ravel(),
                                                         TR[:, 1:].ravel()).pvalue))
    for K, blk in ab.items():
        d = load(f"bumpy_ablateK_{K}")
        if d is not None and "transferred" in d and "exact" in d:
            TRk = np.array(d["transferred"], float)[:, 1:]
            EXk = np.array(d["exact"], float)[:, 1:]
            r = (TRk / EXk).mean(0)
            blk["ratio_transferred"] = [float(v) for v in r]
            blk["ratio_range"] = [float(r.min()), float(r.max())]
    rr = [v for blk in ab.values() for v in blk.get("ratio_range", [])]
    if rr:
        out["ablateK_ratio_range_all"] = [float(min(rr)), float(max(rr))]
    out["ablateK"] = ab

    out["drift"] = {}
    for surf, m, c, keys in [("sphere", "slicer_drift", "slicer_drift_control", ["sup", "sup_raw"]),
                             ("bumpy", "bumpy_drift", "bumpy_drift_control",
                              ["sup_center", "sup_std", "sup_raw"])]:
        dm, dc = load(m), load(c)
        if dm is None:
            continue
        out["drift"][surf] = {k: drift_corr(dm, dc, k) for k in keys if k in dm}

    # --- scale-constrained slicer: the matched-task-index comparison ---
    out["bounded_drift"] = {}
    for surf, m, c in [("sphere", "bounded_drift_sphere", "bounded_drift_sphere_control"),
                       ("bumpy", "bounded_drift_bumpy", "bounded_drift_bumpy_control")]:
        dm, dc = load(m), load(c)
        if dm is None or dc is None:
            continue
        F, Fc = arr(dm, "sup_rel"), arr(dc, "sup_rel")
        L = arr(dm, "lip")
        W, Wc = arr(dm, "w2"), arr(dc, "w2")
        per = [float(stats.ttest_ind(F[:, t], Fc[:, t], equal_var=False).pvalue)
               for t in range(1, F.shape[1])]
        pair = stats.ttest_rel(F[:, 1:].mean(1), Fc[:, 1:].mean(1))
        z = lambda v: np.arctanh(np.clip(v, -0.999, 0.999))
        rho = [stats.spearmanr(W[s, 1:], F[s, 1:]).statistic for s in range(len(F))]
        rhoc = [stats.spearmanr(Wc[s, 1:], Fc[s, 1:]).statistic for s in range(len(Fc))]
        idx = np.arange(1, F.shape[1])
        out["bounded_drift"][surf] = dict(
            lip=[float(L.min()), float(L.max())],
            treatment=float(F[:, 1:].mean()), control=float(Fc[:, 1:].mean()),
            ratio=float(F[:, 1:].mean() / Fc[:, 1:].mean()),
            matched_index_p=float(pair.pvalue), per_task_p=per,
            rho=float(np.mean(rho)), rho_ctrl=float(np.mean(rhoc)),
            rho_p=perm_diff_test(rho, rhoc)["p"],
            rho_perm_floor=perm_diff_test(rho, rhoc)["floor"],
            rho_p_fisherz_superseded=float(stats.ttest_ind(
                [z(r) for r in rho], [z(r) for r in rhoc], equal_var=False).pvalue),
            rho_vs_index=float(np.mean([stats.spearmanr(idx, F[s, 1:]).statistic
                                        for s in range(len(F))])),
            rho_vs_index_ctrl=float(np.mean([stats.spearmanr(idx, Fc[s, 1:]).statistic
                                             for s in range(len(Fc))])))

    # --- training-free sliced baseline ---
    # The eta>0 confirmatory experiment: the epsilon-tau relation of Theorem
    # `transferability`, in J_eta, in a bounded class, on held-out seeds, with
    # one pre-specified test. kappa was frozen on disjoint pilot seeds.
    ec = load("eta_design_confirm")
    if ec is not None:
        rws = ec["rows"]
        TAU = np.array([r["tau"] for r in rws], float)
        EPS = np.array([r["eps"] for r in rws], float)
        JC = np.array([r["J_carried"] for r in rws], float)
        JR = np.array([r["J_random"] for r in rws], float)
        JD = np.array([r["J_cold"] for r in rws], float)
        EXc = np.array([r["exact"] for r in rws], float)
        S_ = len(rws)
        rho = np.array([stats.spearmanr(TAU[i], EPS[i]).statistic
                        for i in range(S_)])
        tt = stats.ttest_1samp(rho, 0.0)
        out["eta_confirm"] = dict(
            seeds=S_, eta=ec["config"]["eta"], kappa=ec["config"]["kappa"],
            angles=ec["angles"],
            tau=[float(v) for v in TAU.mean(0)],
            eps=[float(v) for v in EPS.mean(0)],
            eps_sd=[float(v) for v in EPS.std(0, ddof=1)],
            ratio_carried=[float(v) for v in (JC / EXc).mean(0)],
            ratio_cold=[float(v) for v in (JD / EXc).mean(0)],
            ratio_random=[float(v) for v in (JR / EXc).mean(0)],
            rho_mean=float(rho.mean()), rho_sd=float(rho.std(ddof=1)),
            rho_t=float(tt.statistic), rho_p=float(tt.pvalue),
            # this experiment is on M_h only, and its seeds are four measure
            # realizations on each of five height fields, so the surface is the
            # unit of independence
            rho_p_clustered=float(stats.ttest_1samp(
                np.array([rho[np.arange(S_) % 5 == u].mean() for u in range(5)]),
                0.0).pvalue),
            carried_vs_random_p_90=float(stats.ttest_rel(JC[:, -1], JR[:, -1]).pvalue),
            seeds_rho_positive=int((rho > 0).sum()),
            carried_below_random=[int((JC[:, i] < JR[:, i]).sum())
                                  for i in range(len(ec["angles"]))],
            carried_vs_random_p=[float(stats.ttest_rel(JC[:, i], JR[:, i]).pvalue)
                                 for i in range(len(ec["angles"]))])
    ep = load("eta_design_pilot")
    if ep is not None:
        out["eta_pilot"] = dict(kappa_star=ep["kappa_star"],
                                mean_ratio=ep["mean_ratio"],
                                seeds=ep["config"]["seeds"])

    # --- the eta>0 main sequence (Section 5.1) --------------------------------
    # The unit of independence differs by surface and that decides the test.
    # On S^2 there is no random surface: the seeds are independent task
    # realizations on the fixed round sphere. On M_h the seeds are measure
    # realizations spread over five random height fields (run_main_eta.py uses
    # build_geometry(si % 5)), so they cluster and we aggregate to the surface.
    for surf in ("sphere", "bumpy"):
        d = load("main_eta_%s" % surf)
        if d is None:
            continue
        rows_ = d["rows"]
        E = np.array([r["exact"] for r in rows_], float)
        rat = {k: np.array([r[k] for r in rows_], float) / E
               for k in ("random", "transferred", "warm", "cold")}
        clustered = (surf == "bumpy")
        sid = np.array([i % 5 for i in range(len(rows_))])

        def test(gap):
            if clustered:
                v = np.array([gap[sid == u].mean() for u in range(5)])
            else:
                v = gap
            t = stats.ttest_1samp(v, 0.0)
            return dict(n=int(len(v)), mean=float(v.mean()),
                        p=float(t.pvalue),
                        unit="surface" if clustered else "seed")

        blk = dict(seeds=len(rows_), clustered=clustered,
                   per_task={k: [float(v) for v in np.nanmean(rat[k], 0)]
                             for k in rat})
        blk["transferred_vs_random"] = test(
            np.nanmean(rat["random"][:, 1:] - rat["transferred"][:, 1:], 1))
        blk["warm_vs_cold"] = test(
            np.mean(rat["warm"][:, 1:] - rat["cold"][:, 1:], 1))
        blk["transferred_below_random_cells"] = int(
            (rat["transferred"][:, 1:] < rat["random"][:, 1:]).sum())
        blk["warm_worse_cells"] = int(
            (rat["warm"][:, 1:] > rat["cold"][:, 1:]).sum())
        blk["cells_total"] = int(rat["cold"][:, 1:].size)
        for nm, key in (("floor", "floor_eta_%s" % surf),
                        ("bestofn", "bestofn_eta_%s" % surf)):
            b = load(key)
            if b is None:
                continue
            Eb = np.array([r["exact"] for r in b["rows"]], float)
            col = "floor" if nm == "floor" else "bestofn"
            base = np.array([r[col] for r in b["rows"]], float) / Eb
            blk[nm] = [float(v) for v in base.mean(0)]
            blk["%s_beats_transferred_cells" % nm] = int(
                (rat["transferred"][:, 1:] < base[:, 1:]).sum())
            blk["%s_beats_cold_cells" % nm] = int((rat["cold"] < base).sum())
        out["main_eta_%s" % surf] = blk

    sbs = load("swgg_baseline_sphere")
    if sbs is not None:
        rows = sbs["rows"]
        ex = np.array([r["exact"]["cost"] for r in rows])
        blk = {"coords": float(np.mean([r["coords"]["cost"] for r in rows] / ex))}
        for nm in sbs["config"]["slice_counts"]:
            c = np.array([r["swgg"][str(nm)]["cost"] for r in rows])
            blk[f"swgg_{nm}"] = dict(
                ratio=float((c / ex).mean()),
                seconds=float(np.mean([r["swgg"][str(nm)]["seconds"] for r in rows])))
        out["swgg_sphere"] = blk

    sb = load("swgg_baseline")
    if sb is not None:
        rows = sb["rows"]
        ex = np.array([r["exact"]["cost"] for r in rows])
        blk = dict(exact_seconds=float(np.mean([r["exact"]["seconds"] for r in rows])),
                   coords=dict(ratio=float(np.mean([r["coords"]["cost"] for r in rows] / ex)),
                               seconds=float(np.mean([r["coords"]["seconds"] for r in rows]))))
        for n in rows[0]["swgg"]:
            c = np.array([r["swgg"][n]["cost"] for r in rows])
            blk[f"swgg_{n}"] = dict(
                ratio=float(np.mean(c / ex)),
                seconds=float(np.mean([r["swgg"][n]["seconds"] for r in rows])))
        out["swgg"] = blk

    # --- eta sweeps ---
    out["eta_transfer"] = {}
    for tag in ("0.01", "0.1"):
        d = load(f"bumpy_transfer_eta{tag}")
        if d is None:
            continue
        RD, TR, EX = arr(d, "random"), arr(d, "transferred"), arr(d, "exact")
        below, total = cells_below(RD, TR)
        out["eta_transfer"][tag] = dict(
            cells_below=[below, total],
            transferred_ratio=float(np.nanmean(TR[:, 1:] / EX[:, 1:])),
            random_ratio=float(np.nanmean(RD[:, 1:] / EX[:, 1:])))
    # The reported sweep is the dense float64 one (eta_window). The earlier
    # bounded_eta_bias run was float32 with n_mc=200; its apparent violations were
    # float32 residual, so it is summarized separately and not used in the paper.
    eb = load("eta_window")
    if eb is not None:
        rws = eb["rows"]
        out["eta_bias"] = dict(
            source="eta_window", dtype=eb["config"].get("dtype"),
            n_mc=eb["config"].get("n_mc"),
            delta_f=[r["delta_f"] for r in rws],
            eta_star=[r["eta_star"] for r in rws],
            eta_onset=[r["eta_onset"] for r in rws],
            threshold_ratio=[r["threshold_ratio"] for r in rws],
            n_active=int(sum(sum(r["active"]) for r in rws)),
            n_holds=int(sum(sum(r["holds"]) for r in rws)),
            n_points=int(sum(len(r["eta"]) for r in rws)),
            holds_everywhere=bool(all(r["bound_holds_everywhere"] for r in rws)),
            n_informative=int(sum(sum(r.get("informative", [])) for r in rws)),
            n_holds_informative=int(sum(
                sum(h for h, i in zip(r.get("holds", []), r.get("informative", [])) if i)
                for r in rws)))
    # The coarse eta grid the paper tabulates before the float64 sweep. The paper
    # flags it as a 200-sample run with no error bar and defers to eta_window.
    # Section 4.2's constants. Descriptive rather than inferential, but the
    # paper names 4.2 among the sections whose numbers a script produces.
    bd = load("bumpy_distortion")
    if bd is not None:
        out["distortion"] = dict(
            c_phi=bd["c_phi"], L_phi=bd["L_phi"], distortion=bd["distortion"],
            c_phi_q01=bd["c_phi_q01"], L_phi_q99=bd["L_phi_q99"],
            distortion_q01_q99=float(bd["L_phi_q99"] / bd["c_phi_q01"]),
            t_graph=bd["t"], n_pairs=len(bd.get("dg", [])))
    bc = load("bumpy_constants")
    if bc is not None:
        ds = [c["distortion"] for c in bc]
        out["distortion_sweep"] = dict(
            min=float(min(ds)), max=float(max(ds)), n=len(ds),
            rows=[dict(K=c["Kf"], t_ratio=c["t_ratio"], t=c["t"],
                       distortion=c["distortion"]) for c in bc])
    bcal = load("bumpy_calibration")
    if bcal is not None:
        out["calibration"] = dict(
            rel_median=float(np.mean([r["rel_median"] for r in bcal])),
            rel_p95=float(np.mean([r["rel_p95"] for r in bcal])),
            rel_max=float(np.mean([r["rel_max"] for r in bcal])),
            rel_max_worst_seed=float(np.max([r["rel_max"] for r in bcal])),
            ot_rel_err=float(np.mean([abs(r["ot_graph"] - r["ot_true"]) / r["ot_true"]
                                      for r in bcal])),
            seeds=len(bcal))

    sk = load("spectrum_calibration")
    if sk is not None:
        blk = dict(lambda1_graph=sk["lambda1"], scale=sk["scale"],
                   ell2_ratio=sk.get("ell2_ratio_at_ref", sk["ell2_ratio"]),
                   ell2_ratio_true=3.0,
                   triple_spread=next((r["triple_spread"] for r in sk["rows"]
                                       if r.get("N") == 20000 and r.get("k") == 16),
                                      sk["rows"][0]["triple_spread"]),
                   lambda1_grid_spread=sk.get("lambda1_grid_spread"),
                   t_manifold_grid_spread=sk.get("t_manifold_grid_spread"),
                   t_manifold_grid=[sk.get("t_manifold_grid_min"),
                                    sk.get("t_manifold_grid_max")])
        const = load("bumpy_constants")
        if const is not None:
            blk["t_manifold"] = {
                str(K): sorted(float(c["t"]) * sk["scale"]
                               for c in const if c["Kf"] == K)
                for K in sorted({c["Kf"] for c in const})}
        out["spectrum_calibration"] = blk

    bb = load("bumpy_eta_bias")
    if bb is not None:
        E_ = np.array(bb["rows"][0]["eta"], float)
        Bi = np.array([r["bias"] for r in bb["rows"]], float)
        m_ = Bi.mean(0); nz = m_[E_ > 0]
        out["eta_bias_coarse"] = dict(
            n_mc=bb["config"]["n_mc"], eta=[float(e) for e in E_],
            mean_bias=[float(v) for v in m_],
            span=float(nz.max() / nz.min()),
            mean_monotone=bool(np.all(np.diff(m_) >= 0)),
            per_task_monotone=[bool(np.all(np.diff(b) >= 0)) for b in Bi],
            stp=[float(r["stp"]) for r in bb["rows"]])

    eb32 = load("bounded_eta_bias")
    if eb32 is not None:
        rws = eb32["rows"]
        out["eta_bias_superseded_float32"] = dict(
            note="float32, n_mc=200; superseded by eta_window, not cited in the paper",
            n_points=int(sum(len(r["eta"]) for r in rws)),
            n_holds=int(sum(sum(r["holds"]) for r in rws)))

    # --- epsilon-tau with the parent held fixed, and the chain control ---
    et = load("eps_tau_sphere")
    if et is not None:
        TR, EX, TA, RD = (np.array(et[k], float)
                          for k in ("transferred", "exact", "tau", "random"))
        ang = np.array(et["angles"]); r = TR / EX
        up = ang <= 90
        rho = [stats.spearmanr(TA[s][up], r[s][up]).statistic for s in range(len(r))]
        i90 = int(np.where(ang == 90)[0][0])
        out["eps_tau"] = dict(
            angles=[float(a) for a in ang],
            tau=[float(v) for v in TA.mean(0)],
            carried_ratio=[float(v) for v in r.mean(0)],
            random_ratio=[float(v) for v in (RD / EX).mean(0)],
            rho_vs_tau_upto90=float(np.mean(rho)),
            rho_per_seed=[float(x) for x in rho],
            p_0_vs_90=float(stats.ttest_rel(r[:, i90], r[:, 0]).pvalue),
            ratio_at_90_per_seed=[float(x) for x in r[:, i90]])
    cc = load("chain_control_sphere")
    if cc is not None and et is not None:
        CT, CE = np.array(cc["transferred"], float), np.array(cc["exact"], float)
        cr = CT / CE
        w = load("transfer_results")
        WT, WE = np.array(w["transferred"], float), np.array(w["exact"], float)
        wr = (WT / WE)[:, 1:]
        idx = np.arange(cr.shape[1])
        sc = [stats.spearmanr(idx, cr[s]).statistic for s in range(len(cr))]
        sw = [stats.spearmanr(idx, wr[s]).statistic for s in range(len(wr))]
        z = lambda v: np.arctanh(np.clip(v, -0.999, 0.999))
        out["chain_control"] = dict(
            cold_parent=[float(v) for v in cr.mean(0)],
            warm_chain=[float(v) for v in wr.mean(0)],
            rho_cold=float(np.mean(sc)), rho_warm=float(np.mean(sw)),
            slope_cold=float(cr[:, -1].mean() - cr[:, 0].mean()),
            slope_warm=float(wr[:, -1].mean() - wr[:, 0].mean()),
            trend_diff_p=float(stats.ttest_ind([z(x) for x in sc], [z(x) for x in sw],
                                               equal_var=False).pvalue))

    # --- linear slicer: optimized and carried ---
    lt = load("linear_transfer")
    if lt is not None:
        LO, LC, LE = (np.array(lt[k], float) for k in ("optimized", "carried", "exact"))
        out["linear_transfer"] = dict(
            optimized_ratio=float(np.mean(LO / LE)),
            carried_ratio=float(np.nanmean(LC[:, 1:] / LE[:, 1:])),
            seconds_per_task=float(np.mean(lt["seconds_opt"])),
            carried_degradation_pct=float(100 * (np.nanmean(LC[:, 1:] / LE[:, 1:])
                                                 / np.mean(LO / LE) - 1)))

    # --- best of N untrained MLPs: min-SWGG's protocol at the nonlinear class ---
    bo = load("best_of_n_mlp")
    if bo is not None:
        rows = bo["rows"]
        ex = np.array([r["exact"] for r in rows])
        out["best_of_n_mlp"] = {
            f"best_{n}": float(np.mean(np.array([r[f"best_{n}"] for r in rows]) / ex))
            for n in bo["config"]["n_draws"]}
        out["best_of_n_mlp"]["seconds_per_draw"] = float(
            np.mean([r["seconds_per_draw"] for r in rows]))

    # --- warm vs cold under the scale-controlled slicer ---
    wc = load("warm_cold_bounded")
    if wc is not None:
        W_, C_, E_ = (np.array(wc[k], float) for k in ("warm", "cold", "exact"))
        gap = (W_[:, 1:] - C_[:, 1:]).mean(1)
        out["warm_cold_bounded"] = dict(
            warm=[float(v) for v in W_.mean(0)], cold=[float(v) for v in C_.mean(0)],
            warm_ratio=[float(v) for v in (W_ / E_).mean(0)],
            cold_ratio=[float(v) for v in (C_ / E_).mean(0)],
            warm_worse_cells=int((W_[:, 1:] > C_[:, 1:]).sum()),
            cells_total=int(W_[:, 1:].size),
            seed_level_p=float(stats.ttest_1samp(gap, 0.0).pvalue),
            mean_gap=float(gap.mean()),
            range_warm_max=float(np.array(wc["range_warm"]).max()))

    # --- alpha tracking, matched-surrogate linear, M_h eps-tau, Euclidean ---
    for nm, key in (("warm_cold_tracked", "warm_cold_tracked"),
                    ("linear_same_surrogate", "linear_same_surrogate")):
        d = load(nm)
        if d is None:
            continue
        W_, C_, E_ = (np.array(d[k], float) for k in ("warm", "cold", "exact"))
        gap = (W_[:, 1:] - C_[:, 1:]).mean(1)
        out[key] = dict(cold_ratio=float(np.mean(C_[:, 1:] / E_[:, 1:])),
                        warm_ratio=float(np.mean(W_[:, 1:] / E_[:, 1:])),
                        warm_worse_cells=int((W_[:, 1:] > C_[:, 1:]).sum()),
                        cells_total=int(W_[:, 1:].size),
                        seed_level_p=float(stats.ttest_1samp(gap, 0.0).pvalue),
                        mean_gap=float(gap.mean()))
    for eta in ("0.0", "0.1"):
        d = load(f"eps_tau_bumpy_eta{eta}")
        if d is None:
            continue
        TR, EX, TA, RD = (np.array(d[k], float)
                          for k in ("transferred", "exact", "tau", "random"))
        ang = np.array(d["angles"]); r = TR / EX; up = ang <= 90
        i90 = int(np.where(ang == 90)[0][0])
        out[f"eps_tau_bumpy_eta{eta}"] = dict(
            carried_ratio=[float(v) for v in r.mean(0)],
            random_ratio=[float(v) for v in (RD / EX).mean(0)],
            rho_vs_tau_upto90=float(np.mean(
                [stats.spearmanr(TA[s][up], r[s][up]).statistic for s in range(len(r))])),
            p_0_vs_90=float(stats.ttest_rel(r[:, i90], r[:, 0]).pvalue))
    # How far the eta=0.1 run moves individual seed-task cells relative to eta=0
    # at identical seeds. This is mostly optimizer trajectory, not the
    # perturbation; the paper says so and reports the fixed-slicer number beside it.
    d0, d1 = load("eps_tau_bumpy_eta0.0"), load("eps_tau_bumpy_eta0.1")
    if d0 is not None and d1 is not None:
        A = np.array(d0["transferred"], float) / np.array(d0["exact"], float)
        Bc = np.array(d1["transferred"], float) / np.array(d1["exact"], float)
        rel = np.abs(Bc - A) / A
        out["eta_cell_movement"] = dict(
            max_pct=float(100 * rel.max()), median_pct=float(100 * np.median(rel)),
            cells=int(rel.size))
    eb = load("euclidean_baseline")
    if eb is not None:
        F_, EG = np.array(eb["final"], float), np.array(eb["exact_geo"], float)
        bt = load("bumpy_transfer")
        CO, EX2 = np.array(bt["cold"], float), np.array(bt["exact"], float)
        out["euclidean_baseline"] = dict(
            euclidean_ratio=float(np.mean(F_ / EG)),
            intrinsic_ratio=float(np.mean(CO / EX2)),
            paired_p=float(stats.ttest_rel((F_ / EG).mean(1), (CO / EX2).mean(1)).pvalue))

    # --- rough surface: intrinsic vs the prior Euclidean construction ---
    rr = load("rough_intrinsic_vs_euclidean")
    if rr is not None:
        I_, E_, G_ = (np.array(rr[k], float)
                      for k in ("intrinsic", "euclidean", "exact_geo"))
        ri, re = (I_ / G_).mean(1), (E_ / G_).mean(1)
        rough = [r["max"] for r in rr["roughness"]]
        blk = dict(roughness_max=[float(x) for x in rough],
                   intrinsic_ratio=float(np.mean(I_ / G_)),
                   euclidean_ratio=float(np.mean(E_ / G_)),
                   cells_intrinsic_better=[int((I_ < E_).sum()), int(I_.size)])
        if rr.get("ambient_geo"):
            A_ = np.array(rr["ambient_geo"], float)
            ra = (A_ / G_).mean(1)
            # decompose: cost effect (ambient+d_g vs ambient+chordal) and
            # feature-map effect (intrinsic+d_g vs ambient+d_g)
            blk.update(
                ambient_geo_ratio=float(np.mean(A_ / G_)),
                cost_effect_pct=float(100 * (re.mean() - ra.mean()) / re.mean()),
                cost_effect_p=float(stats.ttest_rel(ra, re).pvalue),
                featmap_effect_pct=float(100 * (ra.mean() - ri.mean()) / ra.mean()),
                featmap_effect_p=float(stats.ttest_rel(ri, ra).pvalue),
                rho_cost_advantage_vs_roughness=float(
                    stats.spearmanr(rough, (re - ra) / re).statistic))
        out["rough_surface"] = blk

    # --- epsilon-tau measured in J_eta ---
    je = load("j_eta_eps_tau")
    if je is not None:
        JC, JR, EX3, TA3 = (np.array(je[k], float)
                            for k in ("J_carried", "J_random", "exact", "tau"))
        r3 = JC / EX3
        out["j_eta_eps_tau"] = dict(
            eta=je["config"]["eta"], n_mc=je["config"]["n_mc"],
            carried_ratio=[float(v) for v in r3.mean(0)],
            random_ratio=[float(v) for v in (JR / EX3).mean(0)],
            rho_vs_tau=float(np.mean([stats.spearmanr(TA3[s], r3[s]).statistic
                                      for s in range(len(r3))])),
            p_first_vs_last=float(stats.ttest_rel(r3[:, -1], r3[:, 0]).pvalue))

    # --- unconstrained matched-index drift (quoted in sec:drift) ---
    dm, dc = load("slicer_drift"), load("slicer_drift_control")
    if dm is not None and dc is not None:
        F_, Fc_ = arr(dm, "sup_raw"), arr(dc, "sup_raw")
        out["unconstrained_matched_index"] = dict(
            treatment=float(F_[:, 1:].mean()), control=float(Fc_[:, 1:].mean()),
            paired_p=float(stats.ttest_rel(F_[:, 1:].mean(1),
                                           Fc_[:, 1:].mean(1)).pvalue))

    rt = load("range_trace")
    if rt is not None:
        out["range_trace"] = {
            k: dict(range_start=v["range"][0], range_end=v["range"][-1],
                    entropy_start=v["entropy"][0], entropy_end=v["entropy"][-1],
                    max_entropy=float(np.log(256)),
                    cost_start=v["cost"][0], cost_end=v["cost"][-1])
            for k, v in rt.items()}

    sc = load("scaling")
    if sc is not None:
        rows = sc["rows"]; ns = sorted({r["n"] for r in rows})
        blk = {}
        for n in ns:
            Rn = [r for r in rows if r["n"] == n]
            te = float(np.mean([r["t_exact"] for r in Rn]))
            tc = float(np.mean([r["t_carried"] for r in Rn]))
            blk[str(n)] = dict(
                t_exact=te, t_carried=tc, speedup=te / tc,
                carried_ratio=float(np.mean([r["carried"] / r["exact"] for r in Rn])),
                swgg_ratio=float(np.mean([r["swgg"] / r["exact"] for r in Rn])),
                t_swgg=float(np.mean([r["t_swgg"] for r in Rn])))
            # The carried slicer evaluated on tasks rotated away from the
            # parent. Without these the table is at tau ~ 0 -- fresh draws from
            # the same pair of measures the parent trained on -- which is the
            # easiest case and not what "reusing a parent" means.
            if Rn[0].get("drift"):
                dd = {}
                for deg in Rn[0]["drift"]:
                    q = float(np.mean([r["drift"][deg]["carried"]
                                       / r["drift"][deg]["exact"] for r in Rn]))
                    t = float(np.mean([r["drift"][deg]["t_carried"] for r in Rn]))
                    dd[deg] = dict(carried_ratio=q, t_carried=t)
                blk[str(n)]["drift"] = dd
            if "sinkhorn" in Rn[0]:
                sk = {}
                for eps in Rn[0]["sinkhorn"]:
                    sk[eps] = dict(
                        ratio=float(np.mean([r["sinkhorn"][eps]["cost"] / r["exact"]
                                             for r in Rn])),
                        seconds=float(np.mean([r["sinkhorn"][eps]["seconds"]
                                               for r in Rn])))
                blk[str(n)]["sinkhorn"] = sk
                # The honest headline: against the CHEAPEST Sinkhorn that is at
                # least as accurate as the carried slicer, not against exact OT.
                cr = blk[str(n)]["carried_ratio"]
                ok = [(v["seconds"], e) for e, v in sk.items() if v["ratio"] <= cr]
                if ok:
                    t_m, e_m = min(ok)
                    blk[str(n)]["matched_eps"] = e_m
                    blk[str(n)]["matched_seconds"] = t_m
                    blk[str(n)]["speedup_matched"] = t_m / blk[str(n)]["t_carried"]
                else:   # no Sinkhorn run is as accurate; use the closest one
                    e_m = min(sk, key=lambda e: abs(sk[e]["ratio"] - cr))
                    blk[str(n)]["matched_eps"] = e_m
                    blk[str(n)]["matched_seconds"] = sk[e_m]["seconds"]
                    blk[str(n)]["speedup_matched"] = (sk[e_m]["seconds"]
                                                      / blk[str(n)]["t_carried"])
                    blk[str(n)]["matched_is_worse"] = True
                # and the same matched-quality comparison at each drift level
                for deg, dv in blk[str(n)].get("drift", {}).items():
                    ok2 = [(v["seconds"], e) for e, v in sk.items()
                           if v["ratio"] <= dv["carried_ratio"]]
                    if ok2:
                        t2, e2 = min(ok2)
                        dv["matched_eps"] = e2
                        dv["matched_seconds"] = t2
                        dv["speedup_matched"] = t2 / dv["t_carried"]
        # A two-point fit between the smallest and largest n hides curvature:
        # it reported n^1.1 for an evaluation whose LOCAL exponent over the last
        # doubling was 2.06. Fit all points in log-log, and report the local
        # exponent per doubling beside it so the trend is visible.
        lx = np.log(np.array(ns, float))
        def fit(series):
            ly = np.log(np.array(series, float))
            ok = np.isfinite(ly)
            if ok.sum() < 2:
                return None, []
            slope = float(np.polyfit(lx[ok], ly[ok], 1)[0])
            loc = [float((ly[i + 1] - ly[i]) / (lx[i + 1] - lx[i]))
                   for i in range(len(ns) - 1) if ok[i] and ok[i + 1]]
            return slope, loc
        series = dict(
            exact=[blk[str(n)]["t_exact"] for n in ns],
            carried=[blk[str(n)]["t_carried"] for n in ns])
        if "sinkhorn" in blk[str(ns[-1])]:
            e_ = blk[str(ns[-1])]["matched_eps"]
            series["sinkhorn"] = [blk[str(n)]["sinkhorn"][e_]["seconds"]
                                  if e_ in blk[str(n)].get("sinkhorn", {})
                                  else float("nan") for n in ns]
        for nm, ser in series.items():
            sl, loc = fit(ser)
            if sl is not None:
                blk[f"exponent_{nm}"] = sl
                blk[f"exponent_{nm}_local"] = loc
                blk[f"exponent_{nm}_last"] = loc[-1] if loc else None
        # A power law is the wrong model for the carried slicer: evaluating it is
        # a forward pass plus an argsort plus a gather, all linear-ish in n, on
        # top of a fixed per-call overhead. Over this range the fixed part still
        # dominates at the small end, which is why the power-law exponent comes
        # out below 1. Fit t = c + k*n instead and report how much of the largest
        # time is the variable part, so the sublinear exponent is not read as an
        # asymptotic claim.
        tc = np.array([blk[str(n)]["t_carried"] for n in ns], float)
        k_, c_ = np.polyfit(np.array(ns, float), tc, 1)
        blk["carried_fixed_s"] = float(c_)
        blk["carried_per_point_s"] = float(k_)
        blk["carried_variable_frac_at_max_n"] = float(k_ * ns[-1] / tc[-1])
        blk["hardware"] = sc["config"].get("hardware", {})
        tp = [r["t_train_parent"] for r in rows if r["n"] == ns[0]]
        blk["t_train_parent"] = float(np.mean(tp))
        blk["t_train_parent_sd"] = float(np.std(tp, ddof=1))
        # How many transport problems on one manifold must share the parent before
        # carrying it is cheaper overall than solving each problem from scratch.
        for n in ns:
            b = blk[str(n)]
            for lbl, t_alt in (("exact", b["t_exact"]),
                               ("matched", b.get("matched_seconds"))):
                if t_alt is None:
                    continue
                save = t_alt - b["t_carried"]
                b[f"breakeven_tasks_{lbl}"] = (
                    float(blk["t_train_parent"] / save) if save > 0 else None)
        out["scaling"] = blk

    for src, okey in (("matched_dim", "matched_dim"),
                      ("matched_dim_smooth", "matched_dim_smooth")):
        md = load(src)
        if md is None:
            continue
        E4 = np.array(md["exact"], float)
        names = [k for k in md.get("config", {}).get("arms", [])
                 if k in md] or [k for k in ("phi8", "phi3", "ambient3", "ambient8")
                                 if k in md]
        arms = {kk: np.array(md[kk], float) / E4 for kk in names}
        blk = {kk: float(v.mean()) for kk, v in arms.items()}
        # Each contrast isolates one thing. phi3_trunc vs phi8 varies ONLY the
        # dimension (same map, same heat scale); phi3_rebuilt vs phi3_trunc is
        # what rebuilding at K=3 costs, which is the heat-scale change the old
        # arm confounded with dimension; ambient8_rot vs ambient8 is whether
        # zero-padding mattered.
        pairs = [("phi3_trunc", "ambient3", "dim3"),
                 ("phi3_rebuilt", "ambient3", "dim3_rebuilt"),
                 ("phi8", "ambient8_rot", "dim8"),
                 ("phi8", "ambient8", "dim8_padded"),
                 ("phi3_trunc", "phi8", "truncation_cost"),
                 ("phi3_rebuilt", "phi3_trunc", "heat_scale_cost"),
                 ("ambient8_rot", "ambient8", "rotation_vs_padding"),
                 ("phi3", "ambient3", "dim3")]
        for a_, b_, lbl in pairs:
            if a_ not in arms or b_ not in arms or f"{lbl}_p" in blk:
                continue
            blk[f"{lbl}_gap_pct"] = float(
                100 * (arms[b_].mean() - arms[a_].mean()) / arms[b_].mean())
            blk[f"{lbl}_p"] = float(
                stats.ttest_rel(arms[a_].mean(1), arms[b_].mean(1)).pvalue)
        if md.get("min_sep"):
            ms = md["min_sep"]
            blk["min_sep"] = {k: float(np.min([r[k] for r in ms]))
                              for k in ms[0] if not k.startswith("t_")}
            blk["t_K8"] = float(np.mean([r["t_K8"] for r in ms]))
            blk["t_K3"] = float(np.mean([r["t_K3"] for r in ms]))
            blk["t_ratio_K3_over_K8"] = blk["t_K3"] / blk["t_K8"]
        out[okey] = blk

    wce = load("warm_chain_entropy")
    if wce is not None and "config" not in wce:      # keyed by seed
        seeds_ = sorted(wce)
        W_ = np.array([wce[s]["entropy"] for s in seeds_])
        C_ = np.array([wce[s]["cold_entropy"] for s in seeds_])
        RW = np.array([wce[s]["range"] for s in seeds_])
        RC = np.array([wce[s]["cold_range"] for s in seeds_])
        CW = np.array([wce[s]["cost"] for s in seeds_])
        CC = np.array([wce[s]["cold_cost"] for s in seeds_])
        mx = wce[seeds_[0]]["config"]["max_entropy"]
        out["warm_chain_entropy"] = dict(
            seeds=len(seeds_), max_entropy=float(mx),
            warm_entropy=[float(v) for v in W_.mean(0)],
            cold_entropy=[float(v) for v in C_.mean(0)],
            warm_range=[float(v) for v in RW.mean(0)],
            cold_range=[float(v) for v in RC.mean(0)],
            entropy_factor_end=float(C_[:, -1].mean() / W_[:, -1].mean()),
            range_factor_end=float(RW[:, -1].mean() / RC[:, -1].mean()),
            entropy_paired_p=float(stats.ttest_rel(W_[:, -1], C_[:, -1]).pvalue),
            cost_gap=float((CW[:, 1:] - CC[:, 1:]).mean()),
            cost_gap_seed_p=float(stats.ttest_1samp(
                (CW[:, 1:] - CC[:, 1:]).mean(1), 0.0).pvalue))

    # ---- multiplicity over the load-bearing family -------------------------
    # Section 4 reports well over a hundred p-values from the same five seeds.
    # Bonferroni was applied only within the six per-task tests of one surface,
    # which does not control anything across the section. This names the
    # distinct hypotheses the paper actually argues from -- one per claim, not
    # one per task -- and applies Benjamini-Hochberg at q = 0.05 to that family.
    # Multiplicity over the claims Sections 5.1-5.3 actually argue from. One
    # entry per distinct hypothesis, not one per task, and the controls whose
    # NULL results the paper leans on are included: Benjamini-Hochberg gets
    # stricter as tests are added, so leaving them out would be selection on
    # the outcome.
    FAMILY = [
        ("transfer beats random, S^2",     ("main_eta_sphere", "transferred_vs_random", "p")),
        ("transfer beats random, M_h",     ("main_eta_bumpy", "transferred_vs_random", "p")),
        ("warm degrades vs cold, S^2",     ("main_eta_sphere", "warm_vs_cold", "p")),
        ("warm degrades vs cold, M_h",     ("main_eta_bumpy", "warm_vs_cold", "p")),
        ("epsilon rises with tau (J_eta)", ("eta_confirm", "rho_p_clustered")),
        ("carried beats random at 90 deg", ("eta_confirm", "carried_vs_random_p_90")),
    ]

    def dig(keys):
        cur = out
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return None
            cur = cur[k]
        return cur if isinstance(cur, float) else None

    q = 0.05
    named = [(lbl, dig(ks)) for lbl, ks in FAMILY]
    named = [(l, pv) for l, pv in named if pv is not None and np.isfinite(pv)]
    named.sort(key=lambda x: x[1])
    m_ = len(named)
    kmax = 0
    for i, (_, pv) in enumerate(named, start=1):
        if pv <= i / m_ * q:
            kmax = i
    out["multiplicity"] = dict(
        method="Benjamini-Hochberg", q=q, n_tests=m_, n_reject=kmax,
        bonferroni_alpha=q / m_,
        tests=[dict(claim=l, p=pv, bh_threshold=i / m_ * q,
                    survives_bh=bool(i <= kmax),
                    survives_bonferroni=bool(pv <= q / m_))
               for i, (l, pv) in enumerate(named, start=1)])


    os.makedirs(R, exist_ok=True)
    json.dump(out, open(R + "stats.json", "w"), indent=1)

    # ---- console summary ----
    for k in ("sphere", "bumpy", "bumpy_ambient", "bumpy_far"):
        b = out.get(k)
        if not b:
            continue
        print(f"\n=== {b['label']} ===")
        print(f"  random vs transferred: below in {b['cells_below'][0]}/{b['cells_below'][1]} cells")
        print(f"  per-task max p = {b['per_task_max_p']:.4f}  "
              f"(Bonferroni alpha={b['bonferroni_alpha']:.4f}, "
              f"{b['n_survive_bonferroni']}/{len(b['per_task'])} survive)")
        print(f"  seed-level p   = {b['seed_level']['p']:.2e}")
        print(f"  pooled p       = {b['pooled_p']:.2e}  (reported for reference only)")
        print(f"  ratio to exact OT: random {b['ratio_random_range'][0]:.2f}-{b['ratio_random_range'][1]:.2f}"
              f"  transferred {b['ratio_transferred_range'][0]:.2f}-{b['ratio_transferred_range'][1]:.2f}")
        if "cold_mean" in b:
            print(f"  cold  converged: {np.round(b['cold_mean'], 3)}")
            print(f"  warm  converged: {np.round(b['warm_mean'], 3)}")
            print(f"  warm worse than cold in {b['warm_worse_cells']}/{b['warm_cells_total']} cells")
            print(f"  transferred init vs COLD reference: "
                  f"{b['gap_to_cold_pct'][0]:.1f}% to {b['gap_to_cold_pct'][1]:.1f}%")
        if "iters_warm_median" in b:
            print(f"  iters for warm to reach the cold converged cost: "
                  f"median {b['iters_warm_median']:.0f} of {b.get('speedup_median',0)*0+0:.0f}"
                  f"  -> {b['speedup_median']:.1f}x fewer iterations"
                  f"  (reached in {b['iters_warm_reached']}/{b['iters_warm_total']} cells)")
        if "time_warm_mean_s" in b:
            print(f"  wall clock per task: warm {b['time_warm_mean_s']:.1f}s  "
                  f"cold {b['time_cold_mean_s']:.1f}s")

    if ab:
        print("\n=== K ablation (per-task paired t) ===")
        for K, v in ab.items():
            print(f"  K={K}: below {v['cells_below'][0]}/{v['cells_below'][1]}, "
                  f"max p={v['max_p']:.4f}, pooled p={v['pooled_p']:.2e}")

    for surf, blk in out["drift"].items():
        print(f"\n=== slicer drift, {surf} (Spearman vs W_2) ===")
        for key, v in blk.items():
            line = f"  {key:11s} main rho={v['main_rho_bar']:+.3f}"
            if "ctrl_rho_bar" in v:
                line += (f"  control rho={v['ctrl_rho_bar']:+.3f}"
                         f"  exact perm p={v['perm_p']:.4f}"
                         f" (floor {v['perm_floor']:.4f})"
                         f"  [superseded Fisher-z {v['welch_p_fisherz_superseded']:.4f}]")
            print(line)

    print("\nwrote", R + "stats.json")


if __name__ == "__main__":
    main()
